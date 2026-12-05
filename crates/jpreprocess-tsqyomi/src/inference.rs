//! 辞書の候補を絞り込み、文脈に応じて読みを選ぶ。

use std::collections::{BTreeMap, HashMap, HashSet};

use tsqyomi::{
    canonicalize_pronunciation, ReadingPrediction, Segment, TsqyomiError, TsqyomiMetadata,
};

use crate::diagnostics::{self, TargetDiagnostic, TargetDiagnosticOutcome as Outcome};
use crate::types::{
    char_boundaries, feature_columns, CandidateNode, CandidatePath, MeCabMorph, ReadingAnalysis,
};
use crate::{TsqyomiTokenizer, TsqyomiTokenizerError};

type Span = (usize, usize);
type Nodes<'a> = HashMap<usize, &'a CandidateNode>;
type ConnectionCosts = HashMap<(usize, usize), i64>;

#[derive(Clone)]
struct ReadingTarget {
    char_span: Span,
    surface: String,
    pronunciations: Vec<String>,
}

struct ResolvedTarget<'a> {
    target: ReadingTarget,
    morph_range: Span,
    span_paths: Vec<&'a CandidatePath>,
    selected_pronunciation: Option<String>,
    score_margin: Option<f32>,
    was_preserved: bool,
}

impl<'a> ResolvedTarget<'a> {
    fn selected_paths(&self) -> impl Iterator<Item = &'a CandidatePath> + '_ {
        self.span_paths.iter().copied().filter(|path| {
            self.selected_pronunciation.as_deref() == Some(path.pronunciation.as_str())
        })
    }

    fn record(&self, text: &str, outcome: Outcome) {
        if !diagnostics::is_recording() {
            return;
        }
        diagnostics::record(TargetDiagnostic {
            segment_text: text.to_owned(),
            char_span: self.target.char_span,
            surface: self.target.surface.clone(),
            outcome,
            reachable_pronunciations: self.target.pronunciations.clone(),
            selected_pronunciation: self.selected_pronunciation.clone(),
            score_margin: self.score_margin,
            was_preserved: self.was_preserved,
        });
    }
}

fn default_path_pronunciation(morphs: &[MeCabMorph], (start, end): Span) -> Option<String> {
    let mut pronunciation = None;
    for morph in morphs[start..end].iter().filter(|morph| !morph.is_ignored) {
        pronunciation
            .get_or_insert_with(String::new)
            .push_str(morph.features.get(9)?);
    }
    pronunciation
}

pub(crate) fn select(
    normalized: &str,
    tokenizer: &TsqyomiTokenizer,
) -> Result<(Vec<String>, Vec<MeCabMorph>), TsqyomiTokenizerError> {
    let model = &tokenizer.model;
    let metadata = model.metadata();
    let char_bytes = char_boundaries(normalized);
    let target_spans = find_target_spans(normalized, metadata.surfaces_by_first_character());
    if target_spans.is_empty() {
        let analysis = tokenizer.base_analysis(normalized)?;
        return Ok((analysis.features, analysis.morphs));
    }
    let processing_segments = split_target_processing_segments(normalized, &target_spans);
    if processing_segments.len() > 1 {
        let (mut features, mut morphs) = (Vec::new(), Vec::new());
        for (start, end) in processing_segments {
            let diagnostic_start = diagnostics::record_count();
            let (segment_features, segment_morphs) =
                select(&normalized[char_bytes[start]..char_bytes[end]], tokenizer)?;
            diagnostics::rebase_recording_char_spans(diagnostic_start, start);
            features.extend(segment_features);
            morphs.extend(segment_morphs.into_iter().map(|mut morph| {
                morph.char_span.0 += start;
                morph.char_span.1 += start;
                morph
            }));
        }
        return Ok((features, morphs));
    }

    let analysis = tokenizer.analyze_candidates(normalized, &target_spans)?;
    Ok(select_from_analysis(
        analysis,
        target_spans,
        metadata,
        tokenizer.connection_cost_scale,
        |text, targets| {
            let char_bytes = char_boundaries(text);
            let pronunciations: Vec<Vec<_>> = targets
                .iter()
                .map(|target| target.pronunciations.iter().map(String::as_str).collect())
                .collect();
            let mut segments = Vec::new();
            let mut cursor = 0;
            for (target, candidates) in targets.iter().zip(&pronunciations) {
                let (start, end) = target.char_span;
                segments.push(Segment::Context(
                    &text[char_bytes[cursor]..char_bytes[start]],
                ));
                segments.push(Segment::Target {
                    text: &target.surface,
                    candidates,
                });
                cursor = end;
            }
            segments.push(Segment::Context(&text[char_bytes[cursor]..]));
            model.predict(&segments)
        },
    )?)
}

fn select_from_analysis(
    mut analysis: ReadingAnalysis,
    target_spans: Vec<Span>,
    metadata: &TsqyomiMetadata,
    connection_cost_scale: Option<f64>,
    predict: impl FnOnce(&str, &[ReadingTarget]) -> Result<Vec<ReadingPrediction>, TsqyomiError>,
) -> Result<(Vec<String>, Vec<MeCabMorph>), TsqyomiError> {
    let normalized = &analysis.normalized_text;
    let char_bytes = char_boundaries(normalized);
    let nodes = analysis
        .nodes
        .iter()
        .map(|node| (node.node_id, node))
        .collect::<Nodes<'_>>();
    let mut targets = Vec::new();
    for char_span @ (start, end) in target_spans {
        let surface = &normalized[char_bytes[start]..char_bytes[end]];
        let allowed = &metadata.class_index_by_surface_and_pronunciation[surface];
        let mut target = ResolvedTarget {
            target: ReadingTarget {
                char_span,
                surface: surface.to_owned(),
                pronunciations: Vec::new(),
            },
            morph_range: (0, 0),
            span_paths: Vec::new(),
            selected_pronunciation: None,
            score_margin: None,
            was_preserved: false,
        };
        let Some(morph_range) = find_exact_morph_range(&analysis.morphs, char_span) else {
            target.record(normalized, Outcome::NoExactMorphRange);
            continue;
        };
        target.morph_range = morph_range;
        let (paths, protected) =
            eligible_span_paths(&analysis.paths, char_span, surface, allowed, &nodes);
        target.span_paths = paths;
        let mut seen = HashSet::new();
        target.target.pronunciations.extend(
            target
                .span_paths
                .iter()
                .map(|path| &path.pronunciation)
                .filter(|pronunciation| seen.insert(pronunciation.as_str()))
                .cloned(),
        );
        if target.target.pronunciations.len() < 2 {
            target.record(
                normalized,
                if protected {
                    Outcome::ReadingProtected
                } else {
                    Outcome::LatticeReachableLt2
                },
            );
            continue;
        }
        let class_indices: HashSet<_> = target
            .target
            .pronunciations
            .iter()
            .map(|pronunciation| allowed[&canonicalize_pronunciation(pronunciation)])
            .collect();
        let default = default_path_pronunciation(&analysis.morphs, morph_range);
        if class_indices.len() == 1
            || default.as_deref().zip(connection_cost_scale).is_some_and(
                |(pronunciation, scale)| {
                    prefer_default_by_cost(&target.span_paths, allowed, pronunciation, scale)
                },
            )
        {
            target.selected_pronunciation = default;
            target.was_preserved = true;
            target.record(normalized, Outcome::DictionaryDefaultProtected);
            continue;
        }
        targets.push(target);
    }
    if targets.is_empty() {
        return Ok((analysis.features, analysis.morphs));
    }
    let reading_targets: Vec<_> = targets.iter().map(|target| target.target.clone()).collect();
    let predictions = predict(normalized, &reading_targets)?;
    assert_eq!(
        targets.len(),
        predictions.len(),
        "one prediction per target"
    );
    for (target, mut prediction) in targets.iter_mut().zip(predictions) {
        prediction.scores.sort_by(|a, b| b.total_cmp(a));
        target.score_margin = match prediction.scores.as_slice() {
            [first, second, ..] => Some(first - second),
            _ => None,
        };
        target.selected_pronunciation = Some(prediction.pronunciation);
    }
    targets.retain(|target| {
        let selected = target
            .selected_pronunciation
            .as_ref()
            .expect("resolved pronunciation");
        if !target.target.pronunciations.contains(selected) {
            target.record(normalized, Outcome::DictionaryDefaultProtected);
            return false;
        }
        let (start, end) = target.morph_range;
        let classes = &metadata.class_index_by_surface_and_pronunciation[&target.target.surface];
        let default = default_path_pronunciation(&analysis.morphs, target.morph_range);
        if default.is_some_and(|pronunciation| {
            classes.get(&canonicalize_pronunciation(&pronunciation))
                == Some(&classes[&canonicalize_pronunciation(selected)])
        }) {
            for morph in &mut analysis.morphs[start..end] {
                morph.is_tsqyomi_target = true;
            }
            target.record(normalized, Outcome::Applied);
            return false;
        }
        true
    });

    let connections: ConnectionCosts = analysis
        .connections
        .iter()
        .map(|connection| {
            (
                (connection.left_node_id, connection.right_node_id),
                connection.cost,
            )
        })
        .collect();
    let mut selected_paths = Vec::new();
    for group in group_adjacent_targets(&mut targets) {
        let paths = select_joint_paths(&connections, group);
        if paths.is_empty() {
            for target in group {
                target.record(normalized, Outcome::JointPathDropped);
            }
        }
        selected_paths.extend(group.iter().zip(paths));
    }
    let mut applied = HashMap::new();
    for (target, path) in selected_paths.into_iter().rev() {
        let (start, end) = target.morph_range;
        let mut indices = analysis.feature_index_by_morph[start..end]
            .iter()
            .flatten()
            .copied();
        let Some(first) = indices.next() else {
            target.record(normalized, Outcome::NoFeatureReplaced);
            continue;
        };
        let last = indices.next_back().unwrap_or(first);
        analysis
            .features
            .splice(first..=last, path.features.iter().cloned());
        applied.insert(start, (end, path));
        target.record(normalized, Outcome::Applied);
    }
    let morphs = reconstruct_morphs(analysis.morphs, &applied, &nodes, &connections);
    Ok((analysis.features, morphs))
}

fn find_target_spans(text: &str, surfaces: &HashMap<char, Vec<String>>) -> Vec<Span> {
    let mut selected = Vec::new();
    let mut last_end = 0;
    for (start, (byte, character)) in text.char_indices().enumerate() {
        if start < last_end {
            continue;
        }
        if let Some(surface) = surfaces.get(&character).and_then(|surfaces| {
            surfaces
                .iter()
                .find(|surface| text[byte..].starts_with(surface.as_str()))
        }) {
            last_end = start + surface.chars().count();
            selected.push((start, last_end));
        }
    }
    selected
}

fn split_target_processing_segments(text: &str, target_spans: &[Span]) -> Vec<Span> {
    let (openings, closings) = matched_delimiter_indices(text);
    let mut sentences = Vec::new();
    let mut start = 0;
    let mut depth = 0;
    let mut len = 0;
    for (index, character) in text.chars().enumerate() {
        len = index + 1;
        if openings.contains(&index) {
            depth += 1;
        }
        if depth == 0 && "。！？!?\n".contains(character) {
            sentences.push((start, len));
            start = len;
        }
        if closings.contains(&index) {
            depth -= 1;
        }
    }
    if start < len {
        sentences.push((start, len));
    }
    if sentences.len() <= 1 {
        return vec![(0, len)];
    }
    let mut segments: Vec<Span> = Vec::new();
    let mut previous_had_target = true;
    for (start, end) in sentences {
        let has_target = target_spans
            .iter()
            .any(|&(left, right)| start <= left && right <= end);
        if !has_target && !previous_had_target {
            segments.last_mut().expect("previous sentence exists").1 = end;
        } else {
            segments.push((start, end));
        }
        previous_had_target = has_target;
    }
    segments
}

fn matched_delimiter_indices(text: &str) -> (HashSet<usize>, HashSet<usize>) {
    let mut stack = Vec::new();
    let mut openings = HashSet::new();
    let mut closings = HashSet::new();
    for (index, character) in text.chars().enumerate() {
        let closing = match character {
            '「' => '」',
            '『' => '』',
            '（' => '）',
            '(' => ')',
            '［' => '］',
            '[' => ']',
            '【' => '】',
            '〈' => '〉',
            '《' => '》',
            '“' => '”',
            '‘' => '’',
            _ => {
                if stack
                    .last()
                    .is_some_and(|&(closing, _)| closing == character)
                {
                    let (_, opening) = stack.pop().expect("matched opening");
                    openings.insert(opening);
                    closings.insert(index);
                }
                continue;
            }
        };
        stack.push((closing, index));
    }
    (openings, closings)
}

fn find_exact_morph_range(morphs: &[MeCabMorph], (start, end): Span) -> Option<Span> {
    let mut starts = morphs
        .iter()
        .enumerate()
        .filter_map(|(i, morph)| (morph.char_span.0 == start).then_some(i));
    let first = starts.next()?;
    if starts.next().is_some() {
        return None;
    }
    let mut cursor = start;
    for (i, morph) in morphs.iter().enumerate().skip(first) {
        let (left, right) = morph.char_span;
        if left != cursor || right > end {
            return None;
        }
        cursor = right;
        if cursor == end {
            return Some((first, i + 1));
        }
    }
    None
}

fn eligible_span_paths<'a>(
    paths: &'a [CandidatePath],
    char_span: Span,
    surface: &str,
    allowed: &HashMap<String, usize>,
    nodes: &Nodes<'_>,
) -> (Vec<&'a CandidatePath>, bool) {
    let mut eligible = Vec::new();
    for path in paths
        .iter()
        .filter(|path| path.char_span == char_span && path.surface == surface)
    {
        let node = &nodes[&path.node_ids[0]];
        if node.is_reading_protected {
            return (Vec::new(), true);
        }
        if !node.is_ignored
            && allowed.contains_key(&canonicalize_pronunciation(&path.pronunciation))
        {
            eligible.push(path);
        }
    }
    (eligible, false)
}

fn prefer_default_by_cost(
    paths: &[&CandidatePath],
    allowed: &HashMap<String, usize>,
    default: &str,
    scale: f64,
) -> bool {
    const MIN_DEFAULT_WEIGHT: f64 = 0.95;
    let Some(&default_class) = allowed.get(&canonicalize_pronunciation(default)) else {
        return false;
    };
    let class = |path: &CandidatePath| allowed[&canonicalize_pronunciation(&path.pronunciation)];
    let Some(best_default) = paths
        .iter()
        .copied()
        .filter(|path| class(path) == default_class)
        .min_by_key(|path| path.boundary_cost)
    else {
        return false;
    };
    let mut gaps = BTreeMap::<_, i64>::new();
    for path in paths {
        let class = class(path);
        if class == default_class {
            continue;
        }
        // A high word cost alone is not evidence of poor contextual fit.
        let gap = (path.boundary_cost - best_default.boundary_cost)
            .min(path.right_boundary_cost - best_default.right_boundary_cost);
        gaps.entry(class)
            .and_modify(|best| *best = (*best).min(gap))
            .or_insert(gap);
    }
    // Count each reading class once, using its strongest competing path.
    let alternative_weight: f64 = gaps
        .values()
        .map(|&gap| (-(gap as f64) / scale).exp())
        .sum();
    1.0 / (1.0 + alternative_weight) >= MIN_DEFAULT_WEIGHT
}

fn group_adjacent_targets<'a, 'p>(
    targets: &'a mut [ResolvedTarget<'p>],
) -> impl Iterator<Item = &'a [ResolvedTarget<'p>]> {
    targets.sort_by_key(|target| target.morph_range);
    targets.chunk_by(|left, right| left.morph_range.1 == right.morph_range.0)
}

struct PathState<'a> {
    cost: i64,
    ids: Vec<usize>,
    paths: Vec<&'a CandidatePath>,
}

fn select_joint_paths<'a>(
    connections: &ConnectionCosts,
    targets: &[ResolvedTarget<'a>],
) -> Vec<&'a CandidatePath> {
    let Some(first) = targets.first() else {
        return Vec::new();
    };
    if targets.len() == 1 {
        return first
            .selected_paths()
            .min_by_key(|path| (path.boundary_cost, path.path_id))
            .into_iter()
            .collect();
    }
    let mut states: Vec<_> = first
        .selected_paths()
        .map(|path| PathState {
            cost: path.left_boundary_cost,
            ids: vec![path.path_id],
            paths: vec![path],
        })
        .collect();
    for target in &targets[1..] {
        states = target
            .selected_paths()
            .filter_map(|right| {
                let (cost, best) = states
                    .iter()
                    .filter_map(|left| {
                        let left_id = *left
                            .paths
                            .last()
                            .expect("nonempty path state")
                            .node_ids
                            .last()
                            .expect("nonempty path");
                        connections
                            .get(&(left_id, right.node_ids[0]))
                            .map(|link| (left.cost + link, left))
                    })
                    .min_by(|(cost_a, a), (cost_b, b)| (cost_a, &a.ids).cmp(&(cost_b, &b.ids)))?;
                let mut ids = best.ids.clone();
                ids.push(right.path_id);
                let mut paths = best.paths.clone();
                paths.push(right);
                Some(PathState { cost, ids, paths })
            })
            .collect();
        if states.is_empty() {
            break;
        }
    }
    states
        .into_iter()
        .min_by(|a, b| {
            let cost = |state: &PathState<'_>| {
                state.cost
                    + state
                        .paths
                        .last()
                        .expect("nonempty state")
                        .right_boundary_cost
            };
            (cost(a), &a.ids).cmp(&(cost(b), &b.ids))
        })
        .map(|state| state.paths)
        .unwrap_or_default()
}

fn reconstruct_morphs(
    morphs: Vec<MeCabMorph>,
    applied: &HashMap<usize, (usize, &CandidatePath)>,
    nodes: &Nodes<'_>,
    connections: &ConnectionCosts,
) -> Vec<MeCabMorph> {
    let mut selected = Vec::with_capacity(morphs.len());
    let mut morphs = morphs.into_iter().enumerate();
    let mut cumulative = 0;
    let mut previous_node = None;
    let mut pending_link = None;
    while let Some((index, mut morph)) = morphs.next() {
        if let Some(&(end, path)) = applied.get(&index) {
            // The reference only publishes single-node replacements.
            assert_eq!(path.node_ids.len(), 1, "expected a single-node replacement");
            let node = nodes[&path.node_ids[0]];
            let link = previous_node.map_or(path.left_boundary_cost, |left| {
                connections[&(left, node.node_id)]
            });
            cumulative += link;
            selected.push(MeCabMorph {
                surface: node.surface.clone(),
                features: feature_columns(&node.feature, &node.surface),
                char_span: node.char_span,
                pos_id: node.pos_id,
                left_id: node.left_id,
                right_id: node.right_id,
                word_cost: node.word_cost,
                link_cost: link,
                node_cost: cumulative,
                is_unknown: node.is_unknown,
                is_ignored: node.is_ignored,
                dictionary_index: node.dictionary_index,
                is_tsqyomi_selected: true,
                is_tsqyomi_target: true,
            });
            if end - index > 1 {
                morphs
                    .nth(end - index - 2)
                    .expect("replacement spans existing morphs");
            }
            previous_node = Some(node.node_id);
            pending_link = Some(path.right_link_cost);
            continue;
        }
        morph.link_cost = pending_link.take().unwrap_or(morph.link_cost);
        cumulative += morph.link_cost;
        morph.node_cost = cumulative;
        selected.push(morph);
        previous_node = None;
    }
    selected
}

#[cfg(test)]
mod tests {

    use serde_json::json;

    use super::*;
    use crate::{CandidateConnection, ReadingAnalysis};

    fn morph(surface: &str, start: usize, pos: &[&str], pron: &str) -> MeCabMorph {
        let mut features = vec!["*".to_owned(); 13];
        features[0] = surface.to_owned();
        for (index, field) in pos.iter().enumerate() {
            features[index + 1] = (*field).to_owned();
        }
        features[9] = pron.to_owned();
        MeCabMorph {
            surface: surface.to_owned(),
            features,
            char_span: (start, start + surface.chars().count()),
            pos_id: 0,
            left_id: 0,
            right_id: 0,
            word_cost: 0,
            link_cost: 1,
            node_cost: 1,
            is_unknown: false,
            is_ignored: false,
            dictionary_index: 0,
            is_tsqyomi_selected: false,
            is_tsqyomi_target: false,
        }
    }

    fn candidate(
        node_id: usize,
        morph: MeCabMorph,
        left: i64,
        right: i64,
        right_link: i64,
    ) -> (CandidateNode, CandidatePath) {
        let pronunciation = morph.features[9].clone();
        let feature = morph.features.join(",");
        let node = CandidateNode {
            node_id,
            surface: morph.surface.clone(),
            feature: feature.clone(),
            pronunciation: pronunciation.clone(),
            char_span: morph.char_span,
            pos_id: 0,
            left_id: 0,
            right_id: 0,
            word_cost: 0,
            dictionary_index: 0,
            is_unknown: false,
            is_ignored: false,
            is_reading_protected: false,
        };
        let path = CandidatePath {
            path_id: node_id,
            node_ids: vec![node_id],
            char_span: morph.char_span,
            surface: morph.surface,
            pronunciation,
            features: vec![feature],
            left_boundary_cost: left,
            right_boundary_cost: right,
            right_link_cost: right_link,
            boundary_cost: left + right,
        };
        (node, path)
    }

    fn metadata(classes: serde_json::Value) -> TsqyomiMetadata {
        serde_json::from_value(json!({"schema_version":"v3", "model_max_length":256, "class_index_by_surface_and_pronunciation":classes})).unwrap()
    }

    #[test]
    fn canonicalize_pronunciation_changes_only_the_dictionary_aliases() {
        assert_eq!(canonicalize_pronunciation("ヒヅキヲミヂ"), "ヒズキオミジ");
    }

    #[test]
    fn find_target_spans_prefers_longest_match_and_counts_unicode_scalars() {
        let metadata = metadata(json!({"日":{"ヒ":0,"ビ":1},"日本":{"ニホン":2,"ニッポン":3}}));
        assert_eq!(
            find_target_spans("🌸日本日", metadata.surfaces_by_first_character()),
            [(1, 3), (3, 4)]
        );
    }

    #[test]
    fn split_target_processing_segments_matches_nested_delimiters_only() {
        for (text, expected) in [
            (
                "🌸。前置き。彼は「（仕事の最中だ。）と記した。」と語った。後続です。",
                vec![
                    "🌸。前置き。",
                    "彼は「（仕事の最中だ。）と記した。」と語った。",
                    "後続です。",
                ],
            ),
            (
                "前置き。彼は「仕事の最中だ。後続です。",
                vec!["前置き。", "彼は「仕事の最中だ。", "後続です。"],
            ),
        ] {
            let start = text[..text.find("最中").unwrap()].chars().count();
            let bytes = char_boundaries(text);
            let segments: Vec<_> = split_target_processing_segments(text, &[(start, start + 2)])
                .into_iter()
                .map(|(start, end)| &text[bytes[start]..bytes[end]])
                .collect();
            assert_eq!(segments, expected);
        }
    }

    #[test]
    fn preserves_default_only_when_it_outweighs_the_combined_alternatives() {
        let classes = HashMap::from([
            ("オリ".to_owned(), 0),
            ("クダリ".to_owned(), 1),
            ("サガリ".to_owned(), 2),
        ]);
        let (_, default) = candidate(0, morph("下り", 0, &[], "オリ"), 3976, -7302, 0);
        let (_, alternative) = candidate(1, morph("下り", 0, &[], "クダリ"), 3872, -3283, 0);
        let (_, word_cost_only) = candidate(2, morph("下り", 0, &[], "クダリ"), 8976, -7302, 0);
        let (_, another_class) = candidate(3, morph("下り", 0, &[], "サガリ"), 3872, -3283, 0);
        let prefer =
            |paths: &[&CandidatePath]| prefer_default_by_cost(paths, &classes, "オリ", 1300.0);
        assert!(prefer(&[&default, &alternative, &alternative]));
        assert!(!prefer(&[&default, &alternative, &another_class]));
        assert!(!prefer(&[&default, &word_cost_only]));
    }

    fn analysis_fixture() -> ReadingAnalysis {
        let pos = &["名詞", "一般"];
        let morphs = vec![
            morph("素", 0, pos, "ス"),
            morph("振り", 1, pos, "ブリ"),
            morph("人気", 3, pos, "ニンキ"),
            morph("店", 5, pos, "ミセ"),
        ];
        let (nodes, paths) = [
            candidate(0, morph("素振り", 0, pos, "スブリ"), 0, 0, 0),
            candidate(1, morph("素振り", 0, pos, "ソブリ"), 9, 1, 2),
            candidate(2, morph("人気", 3, pos, "ニンキ"), 0, 0, 0),
            candidate(3, morph("人気", 3, pos, "ヒトケ"), 0, 8, 11),
            candidate(4, morph("人気", 3, pos, "ヒトケ"), 0, 8, 12),
        ]
        .into_iter()
        .unzip();
        ReadingAnalysis {
            normalized_text: "素振り人気店".into(),
            features: morphs
                .iter()
                .map(|morph| morph.features.join(","))
                .collect(),
            feature_index_by_morph: (0..morphs.len()).map(Some).collect(),
            morphs,
            nodes,
            paths,
            connections: vec![
                CandidateConnection {
                    left_node_id: 1,
                    right_node_id: 3,
                    cost: 10,
                },
                CandidateConnection {
                    left_node_id: 1,
                    right_node_id: 4,
                    cost: 3,
                },
            ],
        }
    }

    #[test]
    fn select_joint_paths_uses_links_and_stable_path_ids() {
        let fixture = analysis_fixture();
        fn target<'a>(span_paths: Vec<&'a CandidatePath>, selected: &str) -> ResolvedTarget<'a> {
            ResolvedTarget {
                target: ReadingTarget {
                    char_span: span_paths[0].char_span,
                    surface: span_paths[0].surface.clone(),
                    pronunciations: vec![selected.to_owned()],
                },
                morph_range: (0, 1),
                span_paths,
                selected_pronunciation: Some(selected.to_owned()),
                score_margin: None,
                was_preserved: false,
            }
        }
        let paths = &fixture.paths;
        let targets = [
            target(vec![&paths[0], &paths[1]], "ソブリ"),
            target(vec![&paths[4], &paths[3]], "ヒトケ"),
        ];
        let connections = HashMap::from([((1, 3), 5), ((1, 4), 5)]);
        assert_eq!(
            select_joint_paths(&connections, &targets),
            [&paths[1], &paths[3]]
        );
        assert!(select_joint_paths(&HashMap::new(), &targets).is_empty());
    }

    #[test]
    fn select_replaces_features_backward_and_reconstructs_costs_forward() {
        let analyzer = analysis_fixture();
        let metadata =
            metadata(json!({"素振り":{"スブリ":0,"ソブリ":1},"人気":{"ニンキ":2,"ヒトケ":3}}));
        let predict = |_: &str, targets: &[ReadingTarget]| {
            assert_eq!(
                targets
                    .iter()
                    .map(|target| target.char_span)
                    .collect::<Vec<_>>(),
                [(0, 3), (3, 5)]
            );
            Ok(["ソブリ", "ヒトケ"]
                .into_iter()
                .map(|pronunciation| ReadingPrediction {
                    segment_index: 0,
                    candidate_index: 0,
                    pronunciation: pronunciation.to_owned(),
                    scores: vec![0.0, 2.0],
                })
                .collect())
        };
        diagnostics::start_recording();
        let (features, morphs) = select_from_analysis(
            analyzer.clone(),
            find_target_spans(
                &analyzer.normalized_text,
                metadata.surfaces_by_first_character(),
            ),
            &metadata,
            None,
            predict,
        )
        .unwrap();
        assert_eq!(
            morphs
                .iter()
                .map(|morph| morph.surface.as_str())
                .collect::<Vec<_>>(),
            ["素振り", "人気", "店"]
        );
        assert_eq!(
            morphs
                .iter()
                .map(|morph| (morph.link_cost, morph.node_cost))
                .collect::<Vec<_>>(),
            [(9, 9), (3, 12), (12, 24)]
        );
        assert!(morphs[..2]
            .iter()
            .all(|morph| morph.is_tsqyomi_selected && morph.is_tsqyomi_target));
        assert!(!morphs[2].is_tsqyomi_target);
        assert_eq!(
            features,
            morphs
                .iter()
                .map(|morph| morph.features.join(","))
                .collect::<Vec<_>>()
        );
        let records = diagnostics::stop_recording();
        assert_eq!(
            records
                .iter()
                .map(|record| record.char_span)
                .collect::<Vec<_>>(),
            [(3, 5), (0, 3)]
        );
        assert!(records
            .iter()
            .all(|record| record.outcome == Outcome::Applied && record.score_margin == Some(2.0)));
    }

    #[test]
    fn select_marks_same_class_as_default_and_protects_user_candidates() {
        let mut analyzer = analysis_fixture();
        analyzer.nodes[2].is_reading_protected = true;
        let metadata =
            metadata(json!({"素振り":{"スブリ":0,"ソブリ":1},"人気":{"ニンキ":2,"ヒトケ":3}}));
        let predict = |_: &str, targets: &[ReadingTarget]| {
            assert_eq!(targets.len(), 1);
            Ok(vec![ReadingPrediction {
                segment_index: 0,
                candidate_index: 0,
                pronunciation: "スブリ".into(),
                scores: vec![2.0, 0.0],
            }])
        };
        diagnostics::start_recording();
        let (features, morphs) = select_from_analysis(
            analyzer.clone(),
            find_target_spans(
                &analyzer.normalized_text,
                metadata.surfaces_by_first_character(),
            ),
            &metadata,
            None,
            predict,
        )
        .unwrap();
        assert_eq!(features, analyzer.features);
        assert_eq!(morphs.len(), 4);
        assert!(morphs[..2]
            .iter()
            .all(|morph| morph.is_tsqyomi_target && !morph.is_tsqyomi_selected));
        assert!(!morphs[2].is_tsqyomi_target);
        let records = diagnostics::stop_recording();
        assert_eq!(records[0].outcome, Outcome::ReadingProtected);
        assert_eq!(records[1].outcome, Outcome::Applied);
    }
}
