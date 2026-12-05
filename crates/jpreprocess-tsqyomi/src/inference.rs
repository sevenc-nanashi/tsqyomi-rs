//! Dictionary candidate filtering and contextual reading selection.

use std::collections::{HashMap, HashSet};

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
        let mut reachable = self.target.pronunciations.clone();
        if let Some(pronunciation) = &self.selected_pronunciation {
            if outcome == Outcome::DictionaryDefaultProtected && !reachable.contains(pronunciation)
            {
                reachable.insert(0, pronunciation.clone());
            }
        }
        diagnostics::record(TargetDiagnostic {
            segment_text: text.to_owned(),
            char_span: self.target.char_span,
            surface: self.target.surface.clone(),
            outcome,
            reachable_pronunciations: reachable,
            selected_pronunciation: self.selected_pronunciation.clone(),
            score_margin: self.score_margin,
            was_preserved: self.was_preserved,
        });
    }
}

fn has_pos(morph: &MeCabMorph, pos: &[&str]) -> bool {
    columns_match(&morph.features, 1, pos)
}

fn columns_match(columns: &[String], start: usize, values: &[&str]) -> bool {
    columns
        .get(start..start + values.len())
        .is_some_and(|fields| fields == values)
}

fn contiguous(left: &MeCabMorph, right: &MeCabMorph) -> bool {
    left.char_span.1 == right.char_span.0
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

fn is_general_counter_suffix(morph: &MeCabMorph) -> bool {
    has_pos(morph, &["名詞", "接尾", "助数詞"])
}

fn is_minute_counter_suffix(morph: &MeCabMorph) -> bool {
    morph.surface == "分" && is_general_counter_suffix(morph)
}

fn is_hour_counter_suffix(morph: &MeCabMorph) -> bool {
    morph.surface == "時" && is_general_counter_suffix(morph)
}

fn is_duration_kan_suffix(morph: &MeCabMorph) -> bool {
    morph.surface == "間" && has_pos(morph, &["名詞", "接尾"])
}

fn is_hour_duration_head_morph(morph: &MeCabMorph) -> bool {
    if morph.surface.ends_with("時間") && has_pos(morph, &["名詞", "一般"]) {
        return true;
    }
    morph.surface != "何時"
        && morph.surface.ends_with('時')
        && (has_pos(morph, &["名詞", "一般"]) || has_pos(morph, &["名詞", "固有名詞", "地域"]))
}

fn is_numeral(morph: &MeCabMorph) -> bool {
    has_pos(morph, &["名詞", "数"])
}

fn is_duration_month_morph(morphs: &[MeCabMorph], index: usize) -> bool {
    let morph = &morphs[index];
    if morph.surface != "一月" || !has_pos(morph, &["名詞", "一般"]) {
        return false;
    }
    if index >= 2 {
        let modifier = &morphs[index - 2];
        let previous = &morphs[index - 1];
        if previous.surface == "の"
            && matches!(
                modifier.surface.as_str(),
                "前年" | "去年" | "昨年" | "今年" | "来年" | "翌年" | "再来年" | "次"
            )
            && contiguous(modifier, previous)
            && contiguous(previous, morph)
        {
            return false;
        }
    }
    morphs.get(index + 1).is_some_and(|following| {
        contiguous(morph, following)
            && matches!(
                following.surface.as_str(),
                "間" | "前"
                    | "後"
                    | "以内"
                    | "以上"
                    | "以下"
                    | "未満"
                    | "程度"
                    | "ほど"
                    | "くらい"
                    | "ぐらい"
            )
    })
}

fn is_contiguous_go_suffix_morph(morph: &MeCabMorph, previous: &MeCabMorph) -> bool {
    has_pos(previous, &["名詞"])
        && contiguous(previous, morph)
        && morph.surface == "後"
        && has_pos(morph, &["名詞", "接尾", "副詞可能"])
        && columns_match(&morph.features, 9, &["ゴ"])
}

fn find_dictionary_owned_quantity_ranges(morphs: &[MeCabMorph]) -> Vec<Span> {
    let mut protected = Vec::new();
    let mut index = 0;
    while let Some(morph) = morphs.get(index) {
        let next = |offset: usize| morphs.get(index + offset);
        if is_duration_month_morph(morphs, index) {
            protected.push(morph.char_span);
            index += 1;
            continue;
        }
        // 日中 is a compound reading only when 日 isn't part of a numeric expression.
        if let (Some(day), Some(middle)) = (next(1), next(2)) {
            if is_numeral(morph)
                && day.surface == "日"
                && middle.surface == "中"
                && contiguous(morph, day)
                && contiguous(day, middle)
            {
                protected.push((day.char_span.0, middle.char_span.1));
                index += 3;
                continue;
            }
        }
        if morph.surface == "何分"
            || (is_hour_duration_head_morph(morph) && morph.surface.ends_with("時間"))
        {
            protected.push(morph.char_span);
            index += 1;
            continue;
        }
        if let Some(following) = next(1).filter(|following| contiguous(morph, following)) {
            if is_hour_duration_head_morph(morph)
                && is_duration_kan_suffix(following)
                && has_pos(following, &["名詞", "接尾", "一般"])
            {
                protected.push((morph.char_span.0, following.char_span.1));
                index += 2;
                continue;
            }
            if morph.surface == "何時間" {
                if following.surface == "何分" {
                    protected.push(following.char_span);
                    index += 2;
                    continue;
                }
                if let Some(minute) = next(2) {
                    if following.surface == "何"
                        && contiguous(following, minute)
                        && is_minute_counter_suffix(minute)
                    {
                        protected.push((following.char_span.0, minute.char_span.1));
                        index += 3;
                        continue;
                    }
                }
            }
            if morph.surface == "何" {
                if is_minute_counter_suffix(following) {
                    protected.push((morph.char_span.0, following.char_span.1));
                    index += 2;
                    continue;
                }
                if is_hour_counter_suffix(following) {
                    if let Some(third) = next(2).filter(|third| contiguous(following, third)) {
                        if let Some(fourth) = next(3).filter(|fourth| contiguous(third, fourth)) {
                            if third.surface == "何" && is_minute_counter_suffix(fourth) {
                                protected.push((morph.char_span.0, fourth.char_span.1));
                                index += 4;
                                continue;
                            }
                            if third.surface == "まで"
                                && is_contiguous_go_suffix_morph(fourth, third)
                            {
                                protected.push((morph.char_span.0, third.char_span.1));
                                index += 3;
                                continue;
                            }
                        }
                        if is_contiguous_go_suffix_morph(third, following) {
                            protected.push((morph.char_span.0, third.char_span.1));
                            index += 3;
                            continue;
                        }
                    }
                }
                if is_numeral(morph)
                    && is_general_counter_suffix(following)
                    && !matches!(following.surface.as_str(), "人" | "色" | "時" | "手")
                {
                    protected.push((morph.char_span.0, following.char_span.1));
                    index += 2;
                    continue;
                }
            }
            if morph.surface == "何時" && is_duration_kan_suffix(following) {
                protected.push((morph.char_span.0, following.char_span.1));
                index += 2;
                continue;
            }
        }
        if !is_numeral(morph) {
            index += 1;
            continue;
        }
        let mut number_end = index + 1;
        while morphs
            .get(number_end)
            .is_some_and(|next| is_numeral(next) && contiguous(&morphs[number_end - 1], next))
        {
            number_end += 1;
        }
        if let Some(counter) = morphs
            .get(number_end)
            .filter(|counter| contiguous(&morphs[number_end - 1], counter))
        {
            if is_hour_counter_suffix(counter) {
                if let Some(duration) = morphs.get(number_end + 1) {
                    if contiguous(counter, duration) && is_duration_kan_suffix(duration) {
                        protected.push((morph.char_span.0, duration.char_span.1));
                    }
                }
            }
            if number_end > index + 1 && is_minute_counter_suffix(counter) {
                protected.push((morph.char_span.0, counter.char_span.1));
            }
        }
        index = number_end;
    }
    for pair in morphs.windows(2) {
        let (previous, morph) = (&pair[0], &pair[1]);
        if is_contiguous_go_suffix_morph(morph, previous)
            && !protected
                .iter()
                .any(|&(start, end)| start <= morph.char_span.0 && morph.char_span.1 <= end)
        {
            protected.push(morph.char_span);
        }
    }
    let mut seen = HashSet::new();
    protected.retain(|span| seen.insert(*span));
    protected
}

fn is_hiragana_word(text: &str) -> bool {
    !text.is_empty() && text.chars().all(|c| ('ぁ'..='ゖ').contains(&c))
}

fn single_pronunciation<'a>(paths: impl Iterator<Item = &'a CandidatePath>) -> Option<&'a str> {
    let mut pronunciations = paths.map(|path| path.pronunciation.as_str());
    let first = pronunciations.next()?;
    pronunciations
        .all(|pronunciation| pronunciation == first)
        .then_some(first)
}

fn resolve_selected_pronunciations(
    metadata: &TsqyomiMetadata,
    targets: &mut [ResolvedTarget<'_>],
    predictions: Vec<ReadingPrediction>,
    morphs: &[MeCabMorph],
) {
    assert_eq!(
        targets.len(),
        predictions.len(),
        "one prediction per target"
    );
    let preserve_pairs: HashSet<_> = metadata
        .preserve_dictionary_default_pronunciations
        .iter()
        .map(|(surface, pronunciation)| (surface.as_str(), pronunciation.as_str()))
        .collect();
    for (target, mut prediction) in targets.iter_mut().zip(predictions) {
        let (start, end) = target.morph_range;
        let (char_start, char_end) = target.target.char_span;
        let default_pronunciation = default_path_pronunciation(morphs, (start, end));
        let default_morphs = &morphs[start..end];
        let previous = start.checked_sub(1).map(|index| &morphs[index]);
        let before_previous = start.checked_sub(2).map(|index| &morphs[index]);
        let following = morphs.get(end);
        let is_inflection_fragment =
            previous
                .zip(before_previous)
                .is_some_and(|(previous, before)| {
                    has_pos(previous, &["名詞", "一般"])
                        && is_hiragana_word(&previous.surface)
                        && has_pos(before, &["動詞"])
                        && contiguous(before, previous)
                        && previous.char_span.1 == char_start
                });
        let is_compound_suffix_default = matches!(default_morphs, [morph] if has_pos(morph, &["名詞", "接尾"]))
            && previous.is_some_and(|previous| {
                has_pos(previous, &["名詞"])
                    && previous
                        .features
                        .get(2)
                        .is_some_and(|pos| pos != "副詞可能")
                    && previous.char_span.1 == char_start
            })
            && !is_inflection_fragment
            && default_pronunciation
                .as_ref()
                .is_some_and(|default| !target.target.pronunciations.contains(default));

        // 「後を」 favors the independent noun, but not in a compound such as 「選挙後を」.
        if target.target.surface == "後"
            && following.is_some_and(|following| {
                following.char_span.0 == char_end
                    && following.surface == "を"
                    && has_pos(following, &["助詞", "格助詞"])
            })
            && !previous.is_some_and(|previous| {
                previous.char_span.1 == char_start && has_pos(previous, &["名詞"])
            })
        {
            if let Some(pronunciation) = single_pronunciation(target.span_paths.iter().copied().filter(|path| {
                matches!(&path.features[..], [feature] if columns_match(&feature_columns(feature, &path.surface), 1, &["名詞", "副詞可能"]))
            })) {
                prediction.pronunciation = pronunciation.to_owned();
            }
        }
        if target.target.surface == "表"
            && previous
                .zip(before_previous)
                .is_some_and(|(previous, before)| {
                    previous.surface == "回"
                        && is_general_counter_suffix(previous)
                        && is_numeral(before)
                        && contiguous(before, previous)
                        && previous.char_span.1 == char_start
                })
        {
            if let Some(pronunciation) = single_pronunciation(
                target
                    .span_paths
                    .iter()
                    .copied()
                    .filter(|path| canonicalize_pronunciation(&path.pronunciation) == "オモテ"),
            ) {
                prediction.pronunciation = pronunciation.to_owned();
            }
        }
        let is_juubun_adjective = target.target.surface == "十分"
            && matches!(default_morphs, [morph] if has_pos(morph, &["名詞", "形容動詞語幹"]))
            && following.is_some_and(|following| {
                following.char_span.0 == char_end
                    && matches!(following.surface.as_str(), "に" | "な")
            });
        let is_toki_noun = target.target.surface == "時"
            && (previous.is_some_and(|previous| {
                previous.char_span.1 == char_start && has_pos(previous, &["助詞", "連体化"])
            }) || following.is_some_and(|following| {
                following.char_span.0 == char_end && following.surface == "あたかも"
            }));
        if let Some(default) = default_pronunciation {
            if is_juubun_adjective
                || is_toki_noun
                || (prediction.pronunciation != default
                    && (preserve_pairs
                        .contains(&(target.target.surface.as_str(), default.as_str()))
                        || is_compound_suffix_default))
            {
                prediction.pronunciation = default;
                target.was_preserved = true;
            }
        }
        prediction.scores.sort_by(|a, b| b.total_cmp(a));
        target.score_margin = match prediction.scores.as_slice() {
            [first, second, ..] => Some(first - second),
            _ => None,
        };
        target.selected_pronunciation = Some(prediction.pronunciation);
    }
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
    predict: impl FnOnce(&str, &[ReadingTarget]) -> Result<Vec<ReadingPrediction>, TsqyomiError>,
) -> Result<(Vec<String>, Vec<MeCabMorph>), TsqyomiError> {
    let normalized = &analysis.normalized_text;
    let char_bytes = char_boundaries(normalized);
    let nodes = analysis
        .nodes
        .iter()
        .map(|node| (node.node_id, node))
        .collect::<Nodes<'_>>();
    let dictionary_ranges = find_dictionary_owned_quantity_ranges(&analysis.morphs);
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
        if is_inside_numeral_run(&analysis.morphs, morph_range)
            || dictionary_ranges
                .iter()
                .any(|&(left, right)| left <= start && end <= right)
        {
            target.selected_pronunciation =
                default_path_pronunciation(&analysis.morphs, morph_range);
            target.was_preserved = true;
            target.record(normalized, Outcome::DictionaryDefaultProtected);
            continue;
        }
        let (paths, protected) =
            eligible_span_paths(&analysis.paths, char_span, surface, allowed, &nodes);
        target.span_paths = filter_inflection_paths(&analysis.morphs, morph_range, paths);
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
        if class_indices.len() == 1 {
            target.selected_pronunciation =
                default_path_pronunciation(&analysis.morphs, morph_range);
            target.was_preserved = true;
            // In this diagnostic the reachable list comes from the lattice, not the default.
            let diagnostic = TargetDiagnostic {
                segment_text: normalized.clone(),
                char_span,
                surface: surface.to_owned(),
                outcome: Outcome::DictionaryDefaultProtected,
                reachable_pronunciations: target.target.pronunciations,
                selected_pronunciation: target.selected_pronunciation,
                score_margin: None,
                was_preserved: true,
            };
            diagnostics::record(diagnostic);
            continue;
        }
        targets.push(target);
    }
    if targets.is_empty() {
        return Ok((analysis.features, analysis.morphs));
    }
    let reading_targets: Vec<_> = targets.iter().map(|target| target.target.clone()).collect();
    let predictions = predict(normalized, &reading_targets)?;
    resolve_selected_pronunciations(metadata, &mut targets, predictions, &analysis.morphs);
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

fn is_inside_numeral_run(morphs: &[MeCabMorph], (start, end): Span) -> bool {
    (start > 0
        && is_numeral(&morphs[start - 1])
        && is_numeral(&morphs[start])
        && contiguous(&morphs[start - 1], &morphs[start]))
        || (end < morphs.len()
            && is_numeral(&morphs[end - 1])
            && is_numeral(&morphs[end])
            && contiguous(&morphs[end - 1], &morphs[end]))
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

fn filter_inflection_paths<'a>(
    morphs: &[MeCabMorph],
    (start, end): Span,
    mut paths: Vec<&'a CandidatePath>,
) -> Vec<&'a CandidatePath> {
    if end - start != 1 || end == morphs.len() {
        return paths;
    }
    let (morph, following) = (&morphs[start], &morphs[end]);
    if !has_pos(morph, &["動詞"])
        || !columns_match(&morph.features, 5, &["一段"])
        || !contiguous(morph, following)
    {
        return paths;
    }
    let past_or_te = morph
        .features
        .get(6)
        .is_some_and(|form| form.starts_with("連用"))
        && ((matches!(following.surface.as_str(), "て" | "で")
            && has_pos(following, &["助詞", "接続助詞"]))
            || columns_match(&following.features, 5, &["特殊・タ"]));
    let negative = columns_match(&morph.features, 6, &["未然形"])
        && has_pos(following, &["助動詞"])
        && columns_match(&following.features, 5, &["特殊・ヌ"]);
    if past_or_te || negative {
        paths.retain(|path| {
            let [feature] = &path.features[..] else {
                return false;
            };
            let features = feature_columns(feature, &path.surface);
            let expected_form = if negative {
                "未然形"
            } else if features
                .get(5)
                .is_some_and(|kind| kind.starts_with("五段") && kind != "五段・サ行")
            {
                "連用タ接続"
            } else {
                "連用形"
            };
            columns_match(&features, 1, &["動詞"]) && columns_match(&features, 6, &[expected_form])
        });
    }
    paths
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
        assert!(is_hiragana_word("ぐる"));
        assert!(!is_hiragana_word("ぐル"));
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
    fn find_dictionary_owned_quantity_ranges_protects_only_deterministic_expressions() {
        let numeral = &["名詞", "数"];
        let counter = &["名詞", "接尾", "助数詞"];
        let go = &["名詞", "接尾", "副詞可能"];
        let general = &["名詞", "一般"];
        let duration = &["名詞", "接尾", "一般"];
        for (morphs, expected) in [
            (
                vec![
                    morph("何", 0, numeral, "ナン"),
                    morph("時", 1, counter, "ジ"),
                    morph("何", 2, numeral, "ナン"),
                    morph("分", 3, counter, "プン"),
                ],
                vec![(0, 4)],
            ),
            (
                vec![
                    morph("何", 0, numeral, "ナン"),
                    morph("時", 1, counter, "ジ"),
                    morph("後", 2, go, "ゴ"),
                ],
                vec![(0, 3)],
            ),
            (
                vec![
                    morph("何", 0, numeral, "ナン"),
                    morph("人", 1, counter, "ニン"),
                ],
                vec![],
            ),
            (
                vec![
                    morph("何", 0, numeral, "ナン"),
                    morph("枚", 1, counter, "マイ"),
                ],
                vec![(0, 2)],
            ),
            (
                vec![
                    morph("何時", 0, general, "ナンジ"),
                    morph("間", 2, duration, "カン"),
                ],
                vec![(0, 3)],
            ),
            (
                vec![
                    morph("三", 0, numeral, "サン"),
                    morph("時", 1, counter, "ジ"),
                    morph("間", 2, duration, "カン"),
                ],
                vec![(0, 3)],
            ),
            (
                vec![
                    morph("十", 0, numeral, "ジュウ"),
                    morph("二", 1, numeral, "ニ"),
                    morph("分", 2, counter, "フン"),
                ],
                vec![(0, 3)],
            ),
            (
                vec![
                    morph("十", 0, numeral, "ジュウ"),
                    morph("二", 2, numeral, "ニ"),
                    morph("分", 3, counter, "フン"),
                ],
                vec![],
            ),
            (
                vec![
                    morph("１", 0, numeral, "イチ"),
                    morph("日", 1, counter, "ニチ"),
                    morph("中", 2, general, "ジュウ"),
                ],
                vec![(1, 3)],
            ),
            (
                vec![
                    morph("一月", 0, general, "ヒトツキ"),
                    morph("前", 2, duration, "マエ"),
                ],
                vec![(0, 2)],
            ),
            (
                vec![
                    morph("来年", 0, general, "ライネン"),
                    morph("の", 2, &["助詞", "連体化"], "ノ"),
                    morph("一月", 3, general, "ヒトツキ"),
                    morph("前", 5, general, "マエ"),
                ],
                vec![],
            ),
        ] {
            assert_eq!(
                find_dictionary_owned_quantity_ranges(&morphs),
                expected,
                "{morphs:?}"
            );
        }
    }

    #[test]
    fn filter_inflection_paths_rejects_godan_continuative_without_te_form() {
        let ichidan = &["動詞", "自立", "*", "*", "一段", "連用形"];
        let godan = &["動詞", "自立", "*", "*", "五段・ラ行", "連用形"];
        let morphs = [
            morph("下り", 0, ichidan, "オリ"),
            morph("て", 2, &["助詞", "接続助詞"], "テ"),
        ];
        let (_, allowed) = candidate(0, morphs[0].clone(), 0, 0, 0);
        let (_, rejected) = candidate(1, morph("下り", 0, godan, "クダリ"), 0, 0, 0);
        assert_eq!(
            filter_inflection_paths(&morphs, (0, 1), vec![&allowed, &rejected]),
            [&allowed]
        );
    }

    #[test]
    fn resolve_selected_pronunciations_applies_morphological_overrides() {
        let noun = ["名詞", "一般"];
        let cases = [
            (
                vec![
                    morph("後", 0, &["名詞", "接尾", "副詞可能"], "ゴ"),
                    morph("を", 1, &["助詞", "格助詞"], "オ"),
                ],
                0,
                "ゴ",
                "アト",
                ["名詞", "副詞可能"],
                false,
            ),
            (
                vec![
                    morph("三", 0, &["名詞", "数"], "サン"),
                    morph("回", 1, &["名詞", "接尾", "助数詞"], "カイ"),
                    morph("表", 2, &noun, "ヒョウ"),
                ],
                2,
                "ヒョウ",
                "オモテ",
                noun,
                false,
            ),
            (
                vec![
                    morph("十分", 0, &["名詞", "形容動詞語幹"], "ジュウブン"),
                    morph("に", 2, &["助詞", "格助詞"], "ニ"),
                ],
                0,
                "ジップン",
                "ジュウブン",
                noun,
                true,
            ),
            (
                vec![
                    morph("の", 0, &["助詞", "連体化"], "ノ"),
                    morph("時", 1, &noun, "トキ"),
                ],
                1,
                "ジ",
                "トキ",
                noun,
                true,
            ),
        ];
        let metadata = metadata(json!({}));
        for (morphs, index, model_pronunciation, expected, candidate_pos, preserved) in cases {
            let base = &morphs[index];
            let (_, path) = candidate(
                0,
                morph(&base.surface, base.char_span.0, &candidate_pos, expected),
                0,
                0,
                0,
            );
            let mut target = ResolvedTarget {
                target: ReadingTarget {
                    char_span: base.char_span,
                    surface: base.surface.clone(),
                    pronunciations: vec![model_pronunciation.into(), expected.into()],
                },
                morph_range: (index, index + 1),
                span_paths: vec![&path],
                selected_pronunciation: None,
                score_margin: None,
                was_preserved: false,
            };
            resolve_selected_pronunciations(
                &metadata,
                std::slice::from_mut(&mut target),
                vec![ReadingPrediction {
                    segment_index: 0,
                    candidate_index: 0,
                    pronunciation: model_pronunciation.into(),
                    scores: vec![0.0, 2.5],
                }],
                &morphs,
            );
            assert_eq!(target.selected_pronunciation.as_deref(), Some(expected));
            assert_eq!(target.was_preserved, preserved);
            assert_eq!(target.score_margin, Some(2.5));
        }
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
