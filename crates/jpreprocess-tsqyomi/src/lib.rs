//! tsqyomi を使って文脈に応じた読みを選ぶ、jpreprocess 用のトークナイザー。
//!
//! Lindera の最適経路が示す単語境界を使い、表層形が完全に一致する辞書項目を候補にします。
//! 単語の分割、未知語の扱い、コストが同じ場合の処理の違いにより、
//! pyopenjtalk-plus とは異なる読みを選ぶことがあります。

use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use jpreprocess_core::{
    token::{Token, Tokenizer},
    word_entry::WordEntry,
    JPreprocessResult,
};
use jpreprocess_dictionary::{
    dictionary::word_encoding::JPreprocessDictionaryWordEncoding,
    word_data::PrefixDictionary as WordData,
};
use lindera_dictionary::{
    error::LinderaErrorKind,
    viterbi::{LexType, WordEntry as LexiconEntry, WordId},
};
use lindera_segmenter::segmenter::Segmenter;
use tsqyomi::{Tsqyomi, TsqyomiError};

pub mod diagnostics;
mod inference;
mod types;

pub use types::{CandidateConnection, CandidateNode, CandidatePath, MeCabMorph, ReadingAnalysis};

#[derive(Debug, thiserror::Error)]
pub enum TsqyomiTokenizerError {
    #[error(transparent)]
    Prediction(#[from] TsqyomiError),
    #[error("Lindera segmentation: {0}")]
    Segmentation(#[source] Box<dyn std::error::Error + Send + Sync>),
    #[error("invalid Lindera token offsets ({0}, {1})")]
    InvalidTokenOffsets(usize, usize),
    #[error("Lindera segmentation omitted non-whitespace text: {0:?}")]
    MissingToken(String),
    #[error("dictionary entry {id} is missing for {surface:?}")]
    MissingWord { surface: String, id: u32 },
    #[error("invalid dictionary entry {id} for {surface:?}: {source}")]
    InvalidWord {
        surface: String,
        id: u32,
        source: jpreprocess_core::error::DictionaryCodecError,
    },
    #[error("invalid user dictionary records for {0:?}")]
    InvalidUserEntries(String),
    #[error("user dictionary token returned without a user dictionary")]
    MissingUserDictionary,
    #[error("target spans must be nonempty and within the normalized text: ({0}, {1})")]
    InvalidTargetSpan(usize, usize),
    #[error("MeCab feature does not start with its surface and a comma: {0:?}")]
    InvalidFeature(String),
    #[error("MeCab feature for {surface:?} must have 12 dictionary columns, got {count}")]
    InvalidFeatureColumns { surface: String, count: usize },
}

pub struct TsqyomiTokenizer {
    segmenter: Segmenter,
    connection_cost_scale: Option<f64>,
    userdic_reading_protection: bool,
    model: Arc<Tsqyomi>,
}

impl TsqyomiTokenizer {
    /// 呼び出し元が読み込んだモデルを使う。`Arc::clone` で複数のトークナイザー間で共有できる。
    pub fn new(segmenter: Segmenter, model: Arc<Tsqyomi>) -> Self {
        let costs = segmenter.dictionary.connection_cost_matrix.costs();
        // shortcut: evenly sample the table to bound startup work; revisit if samples miss relevant costs.
        let mut sample: Vec<_> = costs
            .iter()
            .step_by(costs.len().div_ceil(4096).max(1))
            .map(|cost| cost.get())
            .collect();
        sample.sort_unstable();
        let connection_cost_scale = sample.len().checked_sub(1).and_then(|last| {
            let iqr = f64::from(sample[last * 3 / 4]) - f64::from(sample[last / 4]);
            // Convert the IQR to a robust estimate in standard-deviation units.
            (iqr > 0.0).then_some(iqr / 1.349)
        });
        Self {
            segmenter,
            connection_cost_scale,
            userdic_reading_protection: false,
            model,
        }
    }

    /// 有効にすると、候補経路に含められるユーザー辞書の項目が覆う範囲では、tsqyomi で読みを変更しない。
    pub fn with_userdic_reading_protection(mut self, protect: bool) -> Self {
        self.userdic_reading_protection = protect;
        self
    }

    fn connection_cost(&self, right_id: u32, left_id: u32) -> i64 {
        i64::from(
            self.segmenter
                .dictionary
                .connection_cost_matrix
                .cost(right_id, left_id),
        )
    }

    fn lookup(&self, surface: &str) -> Result<Vec<LexiconEntry>, TsqyomiTokenizerError> {
        let mut entries = Vec::new();
        if let Some(user) = &self.segmenter.user_dictionary {
            let dictionary = &user.dict;
            for matched in dictionary
                .da
                .find_overlapping_iter(surface)
                .filter(|matched| matched.start() == 0 && matched.end() == surface.len())
            {
                let (offset, count) = dictionary.decode_val(matched.value());
                // Lindera 7 exposes lookup and the serialized block, but not its entry decoder.
                const ENTRY_BYTES: usize = 10;
                let start = offset as usize * ENTRY_BYTES;
                let end = start + count as usize * ENTRY_BYTES;
                let records = dictionary
                    .vals_data
                    .get(start..end)
                    .ok_or_else(|| TsqyomiTokenizerError::InvalidUserEntries(surface.to_owned()))?;
                for &[a, b, c, d, e, f, g, h, i, j] in records.as_chunks::<ENTRY_BYTES>().0 {
                    entries.push(LexiconEntry::new(
                        WordId::new(LexType::User, u32::from_le_bytes([a, b, c, d])),
                        i16::from_le_bytes([e, f]),
                        u16::from_le_bytes([g, h]),
                        u16::from_le_bytes([i, j]),
                    ));
                }
            }
        }
        entries.extend(
            self.segmenter
                .dictionary
                .prefix_dictionary
                .find_surface_iter(surface),
        );
        Ok(entries)
    }

    fn base_analysis(
        &self,
        normalized_text: &str,
    ) -> Result<ReadingAnalysis, TsqyomiTokenizerError> {
        let boundaries: Vec<_> = normalized_text
            .char_indices()
            .map(|(byte, _)| byte)
            .chain([normalized_text.len()])
            .collect();
        let tokens = self
            .segmenter
            .segment(normalized_text.into())
            .map_err(|source| TsqyomiTokenizerError::Segmentation(Box::new(source)))?;
        let mut morphs = Vec::with_capacity(tokens.len());
        let mut cursor = 0;
        for token in tokens {
            let invalid_offsets =
                || TsqyomiTokenizerError::InvalidTokenOffsets(token.byte_start, token.byte_end);
            let start = boundaries
                .binary_search(&token.byte_start)
                .map_err(|_| invalid_offsets())?;
            let end = boundaries
                .binary_search(&token.byte_end)
                .map_err(|_| invalid_offsets())?;
            if start < cursor || end <= start {
                return Err(invalid_offsets());
            }
            if start > cursor {
                morphs.push(whitespace_morph(
                    &normalized_text[boundaries[cursor]..token.byte_start],
                    (cursor, start),
                )?);
            }
            let surface = &normalized_text[token.byte_start..token.byte_end];
            let word_id = token.word_id;
            let entry = if word_id.is_unknown() {
                self.segmenter
                    .dictionary
                    .unknown_dictionary
                    .word_entry(word_id.id())
            } else {
                self.lookup(surface)?
                    .into_iter()
                    .find(|entry| entry.word_id() == word_id)
                    .ok_or_else(|| missing_word(surface, word_id))?
            };
            let columns = self.details(surface, word_id)?;
            morphs.push(make_morph(surface, columns, (start, end), &entry));
            cursor = end;
        }
        let end = boundaries.len() - 1;
        if cursor < end {
            morphs.push(whitespace_morph(
                &normalized_text[boundaries[cursor]..],
                (cursor, end),
            )?);
        }

        let mut cumulative = 0;
        let mut previous_right_id = 0;
        for morph in &mut morphs {
            morph.link_cost =
                self.connection_cost(previous_right_id, morph.left_id) + morph.word_cost;
            cumulative += morph.link_cost;
            morph.node_cost = cumulative;
            previous_right_id = morph.right_id;
        }
        let (features, feature_index_by_morph) = base_features(&morphs);
        Ok(ReadingAnalysis {
            normalized_text: normalized_text.to_owned(),
            features,
            morphs,
            feature_index_by_morph,
            nodes: Vec::new(),
            paths: Vec::new(),
            connections: Vec::new(),
        })
    }

    fn details(
        &self,
        surface: &str,
        word_id: WordId,
    ) -> Result<Vec<String>, TsqyomiTokenizerError> {
        let dictionary = &self.segmenter.dictionary;
        let id = word_id.id() as usize;
        let details = match word_id.lex_type() {
            LexType::Unknown => {
                let unknown = &dictionary.unknown_dictionary;
                if unknown.words_idx_data.get(id).is_none() {
                    // Dictionaries without unknown details use jpreprocess's default POS.
                    vec!["名詞", "*", "*", "*", "*", "*", "*"]
                } else {
                    unknown
                        .word_details(word_id.id())
                        .ok_or_else(|| missing_word(surface, word_id))?
                }
            }
            LexType::System => {
                let prefix = &*dictionary.prefix_dictionary;
                if is_jpreprocess_dictionary(prefix) {
                    return decode_details(prefix, surface, word_id);
                }
                dictionary.word_details(id)
            }
            LexType::User => {
                let user = self
                    .segmenter
                    .user_dictionary
                    .as_ref()
                    .ok_or(TsqyomiTokenizerError::MissingUserDictionary)?;
                if is_jpreprocess_dictionary(&user.dict) {
                    return decode_details(&user.dict, surface, word_id);
                }
                user.word_details(id)
            }
        };
        if details.is_empty() || details == ["UNK"] {
            return Err(missing_word(surface, word_id));
        }
        let mut columns: Vec<_> = details.into_iter().map(str::to_owned).collect();
        columns.resize(12, String::new());
        Ok(columns)
    }

    /// 読みを推定する前の辞書の最適経路と、それ以外の候補を調べる。
    pub fn analyze_candidates(
        &self,
        normalized_text: &str,
        target_spans: &[(usize, usize)],
    ) -> Result<ReadingAnalysis, TsqyomiTokenizerError> {
        let mut analysis = self.base_analysis(normalized_text)?;
        let bytes: Vec<_> = normalized_text
            .char_indices()
            .map(|(byte, _)| byte)
            .chain([normalized_text.len()])
            .collect();
        let previous_by_start: HashMap<_, _> = analysis
            .morphs
            .iter()
            .enumerate()
            .map(|(i, morph)| {
                (
                    morph.char_span.0,
                    i.checked_sub(1).map(|left| &analysis.morphs[left]),
                )
            })
            .collect();
        let next_by_end: HashMap<_, _> = analysis
            .morphs
            .iter()
            .enumerate()
            .map(|(i, morph)| (morph.char_span.1, analysis.morphs.get(i + 1)))
            .collect();
        // Public prefix lookup recovers all single-node replacements at the fixed best-path boundaries.
        for char_span @ (start, end) in target_spans.iter().copied().collect::<BTreeSet<_>>() {
            if start >= end || end >= bytes.len() {
                return Err(TsqyomiTokenizerError::InvalidTargetSpan(start, end));
            }
            let (Some(previous), Some(next)) =
                (previous_by_start.get(&start), next_by_end.get(&end))
            else {
                continue;
            };
            let surface = &normalized_text[bytes[start]..bytes[end]];
            let previous_right = previous.map_or(0, |morph| morph.right_id);
            let next_left = next.map_or(0, |morph| morph.left_id);
            let next_cost = next.map_or(0, |morph| morph.word_cost);
            for entry in self.lookup(surface)? {
                let columns = self.details(surface, entry.word_id())?;
                let morph = make_morph(surface, columns, char_span, &entry);
                let Some(pronunciation) = morph
                    .features
                    .get(9)
                    .filter(|pron| !pron.is_empty() && pron.as_str() != "*")
                else {
                    continue;
                };
                let node_id = analysis.nodes.len();
                let feature = morph.features.join(",");
                let left_boundary_cost =
                    self.connection_cost(previous_right, morph.left_id) + morph.word_cost;
                let right_boundary_cost = self.connection_cost(morph.right_id, next_left);
                analysis.nodes.push(CandidateNode {
                    node_id,
                    surface: surface.to_owned(),
                    feature: feature.clone(),
                    pronunciation: pronunciation.clone(),
                    char_span,
                    pos_id: morph.pos_id,
                    left_id: morph.left_id,
                    right_id: morph.right_id,
                    word_cost: morph.word_cost,
                    dictionary_index: morph.dictionary_index,
                    is_unknown: morph.is_unknown,
                    is_ignored: morph.is_ignored,
                    is_reading_protected: entry.word_id().lex_type() == LexType::User
                        && self.userdic_reading_protection,
                });
                analysis.paths.push(CandidatePath {
                    path_id: node_id,
                    node_ids: vec![node_id],
                    char_span,
                    surface: surface.to_owned(),
                    pronunciation: pronunciation.clone(),
                    features: vec![feature],
                    left_boundary_cost,
                    right_boundary_cost,
                    right_link_cost: right_boundary_cost + next_cost,
                    boundary_cost: left_boundary_cost + right_boundary_cost,
                });
            }
        }
        let mut nodes_by_start = HashMap::<_, Vec<_>>::new();
        for node in &analysis.nodes {
            nodes_by_start
                .entry(node.char_span.0)
                .or_default()
                .push(node);
        }
        for left in &analysis.nodes {
            if let Some(rights) = nodes_by_start.get(&left.char_span.1) {
                for right in rights {
                    analysis.connections.push(CandidateConnection {
                        left_node_id: left.node_id,
                        right_node_id: right.node_id,
                        cost: self.connection_cost(left.right_id, right.left_id) + right.word_cost,
                    });
                }
            }
        }
        Ok(analysis)
    }
}

impl Tokenizer for TsqyomiTokenizer {
    fn tokenize<'a>(&'a self, text: &'a str) -> JPreprocessResult<Vec<impl 'a + Token>> {
        let normalized = jpreprocess::normalize_text_for_naist_jdic(text);
        let (features, morphs) = inference::select(&normalized, self).map_err(jpreprocess_error)?;
        let morph_count = morphs.iter().filter(|morph| !morph.is_ignored).count();
        let morphs = morphs.into_iter().filter(|morph| !morph.is_ignored);
        assert_eq!(
            features.len(),
            morph_count,
            "each non-ignored Lindera morph must own one feature"
        );
        features
            .into_iter()
            .zip(morphs)
            .map(|(feature, morph)| {
                let columns =
                    parse_feature_columns(&feature, &morph.surface).map_err(jpreprocess_error)?;
                let entry = WordEntry::load(&columns)?;
                Ok((morph.surface, entry))
            })
            .collect::<JPreprocessResult<Vec<_>>>()
    }
}

fn jpreprocess_error(
    error: impl std::error::Error + Send + Sync + 'static,
) -> jpreprocess_core::JPreprocessError {
    LinderaErrorKind::Content.with_error(error).into()
}

fn missing_word(surface: &str, word_id: WordId) -> TsqyomiTokenizerError {
    TsqyomiTokenizerError::MissingWord {
        surface: surface.to_owned(),
        id: word_id.id(),
    }
}

fn is_jpreprocess_dictionary(prefix: impl WordData) -> bool {
    prefix
        .dict_ident()
        .is_some_and(|ident| ident.starts_with("jpreprocess "))
}

fn decode_details(
    prefix: impl WordData,
    surface: &str,
    word_id: WordId,
) -> Result<Vec<String>, TsqyomiTokenizerError> {
    let data = prefix
        .word_data(word_id.id() as usize)
        .ok_or_else(|| missing_word(surface, word_id))?;
    let entry = JPreprocessDictionaryWordEncoding::deserialize(data).map_err(|source| {
        TsqyomiTokenizerError::InvalidWord {
            surface: surface.to_owned(),
            id: word_id.id(),
            source,
        }
    })?;
    let mut fields = entry.to_str_vec(surface.to_owned()).into_iter();
    let pos = fields.next().expect("WordEntry always has a POS block");
    let mut columns: Vec<_> = pos.split(',').map(str::to_owned).collect();
    columns.extend(fields);
    Ok(columns)
}

fn make_morph(
    surface: &str,
    columns: Vec<String>,
    char_span: (usize, usize),
    entry: &LexiconEntry,
) -> MeCabMorph {
    let is_ignored = surface.chars().all(char::is_whitespace)
        || matches!(columns.as_slice(), [pos, group, ..] if pos == "記号" && group == "空白");
    let dictionary_index = match entry.word_id().lex_type() {
        LexType::System => 0,
        LexType::User => 1,
        LexType::Unknown => 255,
    };
    MeCabMorph {
        surface: surface.to_owned(),
        features: std::iter::once(surface.to_owned()).chain(columns).collect(),
        char_span,
        // Lindera exposes connection IDs, not the MeCab POS ID.
        pos_id: 0,
        left_id: entry.left_id(),
        right_id: entry.right_id(),
        word_cost: i64::from(entry.word_cost()),
        link_cost: 0,
        node_cost: 0,
        is_unknown: entry.word_id().is_unknown(),
        is_ignored,
        dictionary_index,
        is_tsqyomi_selected: false,
        is_tsqyomi_target: false,
    }
}

fn whitespace_morph(
    surface: &str,
    char_span: (usize, usize),
) -> Result<MeCabMorph, TsqyomiTokenizerError> {
    if !surface.chars().all(char::is_whitespace) {
        return Err(TsqyomiTokenizerError::MissingToken(surface.to_owned()));
    }
    // Some Segmenter configurations skip whitespace. Keep an ignored morph to retain its span.
    let mut columns = vec![String::new(); 12];
    columns[0] = "記号".into();
    columns[1] = "空白".into();
    let entry = LexiconEntry::new(WordId::new(LexType::Unknown, u32::MAX), 0, 0, 0);
    Ok(make_morph(surface, columns, char_span, &entry))
}

fn base_features(morphs: &[MeCabMorph]) -> (Vec<String>, Vec<Option<usize>>) {
    let mut features = Vec::new();
    let mut indices = Vec::new();
    let mut previous_was_number = false;
    let mut number_space = false;
    for morph in morphs {
        if morph.is_ignored {
            indices.push(None);
            number_space = previous_was_number;
            continue;
        }
        indices.push(Some(features.len()));
        let is_number = matches!(morph.features.as_slice(), [_, pos, group, ..] if pos == "名詞" && group == "数");
        if is_number && number_space {
            let mut columns = morph.features.clone();
            assert_eq!(
                columns.len(),
                13,
                "expected 12 dictionary columns plus surface"
            );
            columns[12] = "0".into();
            features.push(columns.join(","));
        } else {
            features.push(morph.features.join(","));
        }
        previous_was_number = is_number;
        number_space = false;
    }
    (features, indices)
}

fn parse_feature_columns<'a>(
    feature: &'a str,
    surface: &str,
) -> Result<Vec<&'a str>, TsqyomiTokenizerError> {
    let details = feature
        .strip_prefix(surface)
        .and_then(|rest| rest.strip_prefix(','))
        .ok_or_else(|| TsqyomiTokenizerError::InvalidFeature(feature.to_owned()))?;
    let mut columns: Vec<_> = details.split(',').collect();
    // A CSV dictionary may store the comma surface itself again in the original-form field.
    if surface.contains(',')
        && columns.len() > 12
        && columns[6..].starts_with(&surface.split(',').collect::<Vec<_>>())
    {
        let end = 6 + surface.split(',').count();
        let start_byte = details
            .splitn(7, ',')
            .take(6)
            .map(|value| value.len() + 1)
            .sum();
        let original = &details[start_byte..start_byte + surface.len()];
        columns.splice(6..end, [original]);
    }
    if columns.len() != 12 {
        return Err(TsqyomiTokenizerError::InvalidFeatureColumns {
            surface: surface.to_owned(),
            count: columns.len(),
        });
    }
    Ok(columns)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_feature_columns_preserves_comma_surfaces() {
        for original in ["*", ","] {
            let feature = format!(",,記号,読点,*,*,*,*,{original},*,*,*/*,*,*");
            let columns = parse_feature_columns(&feature, ",").unwrap();
            assert_eq!(columns.len(), 12);
            assert_eq!(columns[0], "記号");
            assert_eq!(columns[6], original);
            WordEntry::load(&columns).unwrap();
        }
        assert!(parse_feature_columns(",,記号", ",").is_err());
    }

    #[test]
    fn base_features_ignores_space_and_keeps_numeric_boundary() {
        let entry = LexiconEntry::new(WordId::new(LexType::System, 0), 0, 0, 0);
        let number = |surface: &str, span| {
            let mut details = vec!["*".to_owned(); 12];
            details[0] = "名詞".to_owned();
            details[1] = "数".to_owned();
            make_morph(surface, details, span, &entry)
        };
        let (features, indices) = base_features(&[
            number("１", (0, 1)),
            whitespace_morph(" ", (1, 2)).unwrap(),
            number("２", (2, 3)),
        ]);
        assert_eq!(indices, [Some(0), None, Some(1)]);
        assert_eq!(parse_feature_columns(&features[1], "２").unwrap()[11], "0");
        assert!(whitespace_morph("非", (0, 1)).is_err());
    }
}
