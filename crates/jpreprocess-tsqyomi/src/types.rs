//! All `char_span` fields are half-open Unicode scalar ranges in normalized text.

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MeCabMorph {
    pub surface: String,
    /// The surface followed by the dictionary columns.
    pub features: Vec<String>,
    pub char_span: (usize, usize),
    pub pos_id: u32,
    pub left_id: u32,
    pub right_id: u32,
    pub word_cost: i64,
    pub link_cost: i64,
    pub node_cost: i64,
    pub is_unknown: bool,
    pub is_ignored: bool,
    pub dictionary_index: usize,
    pub is_tsqyomi_selected: bool,
    pub is_tsqyomi_target: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CandidateNode {
    pub node_id: usize,
    pub surface: String,
    pub feature: String,
    pub pronunciation: String,
    pub char_span: (usize, usize),
    pub pos_id: u32,
    pub left_id: u32,
    pub right_id: u32,
    pub word_cost: i64,
    pub dictionary_index: usize,
    pub is_unknown: bool,
    pub is_ignored: bool,
    pub is_reading_protected: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CandidatePath {
    pub path_id: usize,
    /// The reference analyzer publishes single-node replacement paths.
    pub node_ids: Vec<usize>,
    pub char_span: (usize, usize),
    pub surface: String,
    pub pronunciation: String,
    pub features: Vec<String>,
    pub left_boundary_cost: i64,
    pub right_boundary_cost: i64,
    pub right_link_cost: i64,
    pub boundary_cost: i64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CandidateConnection {
    pub left_node_id: usize,
    pub right_node_id: usize,
    pub cost: i64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReadingAnalysis {
    pub normalized_text: String,
    pub features: Vec<String>,
    pub morphs: Vec<MeCabMorph>,
    pub feature_index_by_morph: Vec<Option<usize>>,
    pub nodes: Vec<CandidateNode>,
    pub paths: Vec<CandidatePath>,
    pub connections: Vec<CandidateConnection>,
}

pub(crate) fn char_boundaries(text: &str) -> Vec<usize> {
    text.char_indices()
        .map(|(byte, _)| byte)
        .chain([text.len()])
        .collect()
}

pub(crate) fn feature_columns(feature: &str, surface: &str) -> Vec<String> {
    let details = feature
        .strip_prefix(surface)
        .and_then(|tail| tail.strip_prefix(','))
        .expect("candidate feature must start with its surface and a comma");
    std::iter::once(surface)
        .chain(details.split(','))
        .map(str::to_owned)
        .collect()
}
