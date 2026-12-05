//! Model metadata and contextual prediction.

use std::cmp::Reverse;
use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::path::Path;
use std::sync::{Arc, Mutex};

use serde::Deserialize;
use tokenizers::Tokenizer;
use tract_onnx::prelude::*;
use tract_onnx::tract_hir::infer::Factoid;

#[derive(Debug, thiserror::Error)]
pub enum TsqyomiError {
    #[error("all targets do not fit in one model input window")]
    TargetWindowOverflow,
    #[error("invalid tsqyomi metadata: {0}")]
    InvalidMetadata(&'static str),
    #[error("invalid tsqyomi ONNX contract: {0}")]
    InvalidOnnxContract(String),
    #[error("invalid tsqyomi target: {0}")]
    InvalidTarget(String),
    #[error("tsqyomi tokenizer: {0}")]
    Tokenizer(#[source] tokenizers::Error),
    #[error("tsqyomi ONNX: {0:#}")]
    Onnx(#[from] TractError),
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
}

impl TsqyomiError {
    pub fn is_target_window_overflow(&self) -> bool {
        matches!(self, Self::TargetWindowOverflow)
    }
}

/// An ordered piece of the input text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Segment<'a> {
    /// Text used as context, without selecting a reading.
    Context(&'a str),
    /// Text whose reading is selected from the supplied candidates.
    Target {
        text: &'a str,
        candidates: &'a [&'a str],
    },
}

struct ReadingTarget<'a> {
    char_span: (usize, usize),
    surface: &'a str,
    pronunciations: &'a [&'a str],
    segment_index: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ReadingPrediction {
    /// Index of the candidate segment in the entire input.
    pub segment_index: usize,
    /// Index of the selected reading in that segment's candidates.
    pub candidate_index: usize,
    /// The selected candidate, with its original spelling.
    pub pronunciation: String,
    /// Scores in the input candidate order.
    pub scores: Vec<f32>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(try_from = "RawMetadata")]
pub struct TsqyomiMetadata {
    pub schema_version: String,
    pub model_max_length: usize,
    pub leading_token_id: Option<u32>,
    pub trailing_token_id: Option<u32>,
    pub class_index_by_surface_and_pronunciation: HashMap<String, HashMap<String, usize>>,
    pub preserve_dictionary_default_pronunciations: Vec<(String, String)>,
    surfaces_by_first_character: HashMap<char, Vec<String>>,
}

#[derive(Deserialize)]
struct RawMetadata {
    schema_version: String,
    model_max_length: usize,
    leading_token_id: Option<u32>,
    trailing_token_id: Option<u32>,
    class_index_by_surface_and_pronunciation: HashMap<String, HashMap<String, usize>>,
    #[serde(default)]
    preserve_dictionary_default_pronunciations: Vec<(String, String)>,
}

impl TryFrom<RawMetadata> for TsqyomiMetadata {
    type Error = TsqyomiError;

    fn try_from(raw: RawMetadata) -> Result<Self, Self::Error> {
        use TsqyomiError::InvalidMetadata;
        if raw.schema_version != "v3" {
            return Err(InvalidMetadata("schema_version must be v3"));
        }
        if raw.leading_token_id.is_some() != raw.trailing_token_id.is_some() {
            return Err(InvalidMetadata(
                "leading_token_id and trailing_token_id must be specified together",
            ));
        }
        let mut surfaces_by_first_character: HashMap<char, Vec<String>> = HashMap::new();
        for (surface, pronunciations) in &raw.class_index_by_surface_and_pronunciation {
            let first = surface
                .chars()
                .next()
                .ok_or(InvalidMetadata("model-scored surfaces must not be empty"))?;
            if pronunciations.len() < 2 {
                return Err(InvalidMetadata(
                    "each model-scored surface must have at least two pronunciations",
                ));
            }
            surfaces_by_first_character
                .entry(first)
                .or_default()
                .push(surface.clone());
        }
        for surfaces in surfaces_by_first_character.values_mut() {
            surfaces.sort_by(|left, right| {
                (Reverse(left.chars().count()), left).cmp(&(Reverse(right.chars().count()), right))
            });
        }
        Ok(Self {
            schema_version: raw.schema_version,
            model_max_length: raw.model_max_length,
            leading_token_id: raw.leading_token_id,
            trailing_token_id: raw.trailing_token_id,
            class_index_by_surface_and_pronunciation: raw.class_index_by_surface_and_pronunciation,
            preserve_dictionary_default_pronunciations: raw
                .preserve_dictionary_default_pronunciations,
            surfaces_by_first_character,
        })
    }
}

impl TsqyomiMetadata {
    pub fn load(path: &Path) -> Result<Self, TsqyomiError> {
        Ok(serde_json::from_slice(&fs::read(path)?)?)
    }

    pub fn surfaces_by_first_character(&self) -> &HashMap<char, Vec<String>> {
        &self.surfaces_by_first_character
    }

    pub fn model_scored_surfaces(&self) -> impl Iterator<Item = &str> {
        self.class_index_by_surface_and_pronunciation
            .keys()
            .map(String::as_str)
    }

    fn validate_class_count(&self, count: usize) -> Result<(), TsqyomiError> {
        let referenced: BTreeSet<_> = self
            .class_index_by_surface_and_pronunciation
            .values()
            .flat_map(|classes| classes.values().copied())
            .collect();
        if !referenced.into_iter().eq(0..count) {
            return Err(TsqyomiError::InvalidOnnxContract(
                "metadata must reference every ONNX output class exactly by index".into(),
            ));
        }
        Ok(())
    }
}

const INPUTS: [(&str, DatumType); 3] = [
    ("input_ids", DatumType::I64),
    ("attention_mask", DatumType::I64),
    ("target_mask", DatumType::Bool),
];

struct ModelWindow {
    input_ids: Vec<i64>,
    target_mask: Vec<bool>,
    /// Targets in text order, represented by their original indices.
    ordered_targets: Vec<usize>,
}

/// A loaded reading model. Share it with `Arc` if needed; dropping it releases its resources.
pub struct Tsqyomi {
    tokenizer: Tokenizer,
    model: InferenceModel,
    metadata: TsqyomiMetadata,
    boundary_ids: [u32; 2],
    input_indices: [usize; 3],
    plans: Mutex<HashMap<(usize, usize), Arc<TypedRunnableModel>>>,
}

impl Tsqyomi {
    /// Load a model from an explicit directory instead of the embedded assets.
    pub fn load_from_dir(model_dir: &Path) -> Result<Self, TsqyomiError> {
        let metadata = TsqyomiMetadata::load(&model_dir.join("metadata.json"))?;
        let tokenizer = Tokenizer::from_file(model_dir.join("tokenizer.json"))
            .map_err(TsqyomiError::Tokenizer)?;
        let model = crate::onnx::load(
            fs::File::open(model_dir.join("model.onnx"))?,
            Some(model_dir),
        )?;
        Self::new(tokenizer, model, metadata)
    }

    /// Load the model assets embedded at build time without accessing the filesystem.
    pub fn load() -> Result<Self, TsqyomiError> {
        let metadata = serde_json::from_slice(include_bytes!(concat!(
            env!("TSQYOMI_EMBEDDED_MODEL_DIR"),
            "/metadata.json"
        )))?;
        let tokenizer = Tokenizer::from_bytes(include_bytes!(concat!(
            env!("TSQYOMI_EMBEDDED_MODEL_DIR"),
            "/tokenizer.json"
        )))
        .map_err(TsqyomiError::Tokenizer)?;
        let model = crate::onnx::load(
            &include_bytes!(concat!(env!("TSQYOMI_EMBEDDED_MODEL_DIR"), "/model.onnx"))[..],
            None,
        )?;
        Self::new(tokenizer, model, metadata)
    }

    fn new(
        mut tokenizer: Tokenizer,
        model: InferenceModel,
        metadata: TsqyomiMetadata,
    ) -> Result<Self, TsqyomiError> {
        Self::validate_onnx_contract(&model, &metadata)?;
        let input_indices = INPUTS.map(|(name, _)| {
            model
                .input_outlets()
                .expect("validated inputs")
                .iter()
                .position(|&outlet| outlet_name(&model, outlet) == name)
                .expect("validated input name")
        });
        tokenizer
            .with_truncation(None)
            .map_err(TsqyomiError::Tokenizer)?;
        tokenizer.with_padding(None);
        let boundary_ids = match (metadata.leading_token_id, metadata.trailing_token_id) {
            (Some(leading), Some(trailing)) => [leading, trailing],
            (None, None) => {
                let empty = tokenizer
                    .encode_char_offsets("", true)
                    .map_err(TsqyomiError::Tokenizer)?;
                match (empty.get_ids(), empty.get_special_tokens_mask()) {
                    ([leading, trailing], [1, 1]) => [*leading, *trailing],
                    _ => {
                        return Err(TsqyomiError::InvalidMetadata(
                            "tokenizer must add one leading and one trailing special token",
                        ))
                    }
                }
            }
            _ => {
                return Err(TsqyomiError::InvalidMetadata(
                    "leading_token_id and trailing_token_id must be specified together",
                ))
            }
        };
        Ok(Self {
            tokenizer,
            model,
            metadata,
            boundary_ids,
            input_indices,
            plans: Mutex::new(HashMap::new()),
        })
    }

    pub fn metadata(&self) -> &TsqyomiMetadata {
        &self.metadata
    }

    fn validate_onnx_contract(
        model: &InferenceModel,
        metadata: &TsqyomiMetadata,
    ) -> Result<(), TsqyomiError> {
        use TsqyomiError::InvalidOnnxContract;
        let inputs = model.input_outlets()?;
        if inputs.len() != INPUTS.len() {
            return Err(InvalidOnnxContract(
                "expected exactly input_ids, attention_mask, and target_mask".into(),
            ));
        }
        for (name, datum_type) in INPUTS {
            let Some(outlet) = inputs
                .iter()
                .copied()
                .find(|&outlet| outlet_name(model, outlet) == name)
            else {
                return Err(InvalidOnnxContract(format!("missing input {name}")));
            };
            if model.outlet_fact(outlet)?.datum_type.concretize() != Some(datum_type) {
                return Err(InvalidOnnxContract(format!(
                    "input {name} must have dtype {datum_type:?}"
                )));
            }
        }
        let outputs = model.output_outlets()?;
        if !matches!(outputs, [outlet] if outlet_name(model, *outlet) == "reading_class_logits") {
            return Err(InvalidOnnxContract(
                "expected only the reading_class_logits output".into(),
            ));
        }
        let fact = model.output_fact(0)?;
        if fact.datum_type.concretize() != Some(DatumType::F32) {
            return Err(InvalidOnnxContract(
                "reading_class_logits must be float32".into(),
            ));
        }
        if fact.shape.rank().concretize() != Some(3) {
            return Err(InvalidOnnxContract(
                "reading_class_logits must have rank 3".into(),
            ));
        }
        if let Some(class_count) = fact
            .shape
            .dim(2)
            .and_then(|d| d.concretize())
            .and_then(|d| d.to_i64().ok())
        {
            metadata.validate_class_count(
                usize::try_from(class_count)
                    .map_err(|_| InvalidOnnxContract("invalid class dimension".into()))?,
            )?;
        }
        Ok(())
    }

    /// Predict one reading per candidate segment, in input order.
    pub fn predict(
        &self,
        segments: &[Segment<'_>],
    ) -> Result<Vec<ReadingPrediction>, TsqyomiError> {
        let mut text = String::new();
        let mut targets = Vec::new();
        let mut end = 0;
        for (segment_index, &segment) in segments.iter().enumerate() {
            let start = end;
            let surface = match segment {
                Segment::Context(text) | Segment::Target { text, .. } => text,
            };
            end += surface.chars().count();
            text.push_str(surface);
            if let Segment::Target { candidates, .. } = segment {
                targets.push(ReadingTarget {
                    char_span: (start, end),
                    surface,
                    pronunciations: candidates,
                    segment_index,
                });
            }
        }
        if targets.is_empty() {
            return Ok(Vec::new());
        }
        self.predict_with_boundaries(&text, &char_boundaries(&text), &targets)
    }

    fn predict_with_boundaries(
        &self,
        text: &str,
        char_bytes: &[usize],
        targets: &[ReadingTarget],
    ) -> Result<Vec<ReadingPrediction>, TsqyomiError> {
        match self.build_window(text, char_bytes, targets) {
            Ok(window) => self.run_window(window, targets),
            Err(TsqyomiError::TargetWindowOverflow) if targets.len() > 1 => {
                let (left, right) = targets.split_at(targets.len() / 2);
                let mut predictions = self.predict_with_boundaries(text, char_bytes, left)?;
                predictions.extend(self.predict_with_boundaries(text, char_bytes, right)?);
                Ok(predictions)
            }
            Err(error) => Err(error),
        }
    }

    fn build_window(
        &self,
        text: &str,
        char_bytes: &[usize],
        targets: &[ReadingTarget],
    ) -> Result<ModelWindow, TsqyomiError> {
        use TsqyomiError::InvalidTarget;
        assert!(!targets.is_empty());
        let mut ordered_targets: Vec<_> = (0..targets.len()).collect();
        ordered_targets.sort_by_key(|&index| targets[index].char_span);
        let mut boundaries = BTreeSet::from([0, char_bytes.len() - 1]);
        let mut previous_end = 0;
        for &index in &ordered_targets {
            let target = &targets[index];
            let (start, end) = target.char_span;
            if start >= end
                || end >= char_bytes.len()
                || text[char_bytes[start]..char_bytes[end]] != *target.surface
            {
                return Err(InvalidTarget("target span does not match surface".into()));
            }
            if previous_end > start {
                return Err(InvalidTarget("targets must not overlap".into()));
            }
            if target.pronunciations.is_empty() {
                return Err(InvalidTarget(
                    "target pronunciations must not be empty".into(),
                ));
            }
            previous_end = end;
            boundaries.extend([start, end]);
        }

        // Encode each part separately so context tokens cannot absorb a target boundary.
        let boundaries: Vec<_> = boundaries.into_iter().collect();
        let mut content_ids = Vec::new();
        let mut offsets = Vec::new();
        for segment in boundaries.windows(2) {
            let (start, end) = (segment[0], segment[1]);
            let encoding = self
                .tokenizer
                .encode_char_offsets(&text[char_bytes[start]..char_bytes[end]], false)
                .map_err(TsqyomiError::Tokenizer)?;
            content_ids.extend_from_slice(encoding.get_ids());
            offsets.extend(
                encoding
                    .get_offsets()
                    .iter()
                    .map(|&(a, b)| (start + a, start + b)),
            );
        }
        let mut positions = Vec::with_capacity(targets.len());
        for &index in &ordered_targets {
            let (start, end) = targets[index].char_span;
            let tokens: Vec<_> = offsets
                .iter()
                .enumerate()
                .filter_map(|(i, &(a, b))| (a < end && b > start).then_some(i))
                .collect();
            if tokens.is_empty() {
                return Err(InvalidTarget(
                    "tokenizer did not preserve target span".into(),
                ));
            }
            positions.push(tokens);
        }
        let required_start = positions
            .iter()
            .map(|p| p[0])
            .min()
            .expect("nonempty targets");
        let required_end = positions
            .iter()
            .map(|p| p[p.len() - 1])
            .max()
            .expect("nonempty targets")
            + 1;
        let capacity = self.metadata.model_max_length.saturating_sub(2);
        let spare = capacity
            .checked_sub(required_end - required_start)
            .ok_or(TsqyomiError::TargetWindowOverflow)?;
        let start = required_start
            .saturating_sub(spare / 2)
            .min(content_ids.len().saturating_sub(capacity));
        let end = content_ids.len().min(start.saturating_add(capacity));
        let input_ids: Vec<i64> = [self.boundary_ids[0]]
            .into_iter()
            .chain(content_ids[start..end].iter().copied())
            .chain([self.boundary_ids[1]])
            .map(i64::from)
            .collect();
        let mut target_mask = vec![false; targets.len() * input_ids.len()];
        for (row, tokens) in positions.into_iter().enumerate() {
            for token in tokens {
                if !(start..end).contains(&token) {
                    return Err(InvalidTarget(
                        "target span was truncated from the shared model input".into(),
                    ));
                }
                target_mask[row * input_ids.len() + token - start + 1] = true;
            }
        }
        Ok(ModelWindow {
            input_ids,
            target_mask,
            ordered_targets,
        })
    }

    fn plan(
        &self,
        sequence_len: usize,
        target_count: usize,
    ) -> Result<Arc<TypedRunnableModel>, TsqyomiError> {
        let mut plans = self.plans.lock().expect("ONNX plan cache lock poisoned");
        let shape = (sequence_len, target_count);
        if let Some(plan) = plans.get(&shape) {
            return Ok(Arc::clone(plan));
        }
        let [ids, attention, mask] = self.input_indices;
        let mut model = self
            .model
            .clone()
            .with_input_fact(
                ids,
                InferenceFact::dt_shape(DatumType::I64, [1, sequence_len]),
            )?
            .with_input_fact(
                attention,
                InferenceFact::dt_shape(DatumType::I64, [1, sequence_len]),
            )?
            .with_input_fact(
                mask,
                InferenceFact::dt_shape(DatumType::Bool, [1, target_count, sequence_len]),
            )?;
        // The public symbolic shape has been checked; infer the shape of this window.
        model.set_output_fact(0, InferenceFact::dt(DatumType::F32))?;
        let plan = model.into_typed()?.into_optimized()?.into_runnable()?;
        // A document may use many shapes; don't retain a runnable graph for every one.
        if plans.len() >= 8 {
            plans.clear();
        }
        plans.insert(shape, Arc::clone(&plan));
        Ok(plan)
    }

    fn run_window(
        &self,
        window: ModelWindow,
        targets: &[ReadingTarget],
    ) -> Result<Vec<ReadingPrediction>, TsqyomiError> {
        let sequence_len = window.input_ids.len();
        let mut inputs = [
            Tensor::from_shape(&[1, sequence_len], &window.input_ids)?.into_tvalue(),
            Tensor::from_shape(&[1, sequence_len], &vec![1_i64; sequence_len])?.into_tvalue(),
            Tensor::from_shape(&[1, targets.len(), sequence_len], &window.target_mask)?
                .into_tvalue(),
        ]
        .into_iter()
        .zip(self.input_indices)
        .collect::<Vec<_>>();
        inputs.sort_by_key(|(_, index)| *index);
        let outputs = self
            .plan(sequence_len, targets.len())?
            .run(inputs.into_iter().map(|(value, _)| value).collect())?;
        let logits = outputs[0].to_plain_array_view::<f32>()?;
        let [1, target_count, class_count] = *logits.shape() else {
            return Err(TsqyomiError::InvalidOnnxContract(
                "runtime output must be [1, targets, classes]".into(),
            ));
        };
        if target_count != targets.len() {
            return Err(TsqyomiError::InvalidOnnxContract(
                "runtime target count does not match input".into(),
            ));
        }
        self.metadata.validate_class_count(class_count)?;
        let mut predictions = vec![None; targets.len()];
        for (row, index) in window.ordered_targets.into_iter().enumerate() {
            let target = &targets[index];
            let classes = self
                .metadata
                .class_index_by_surface_and_pronunciation
                .get(target.surface)
                .ok_or_else(|| {
                    TsqyomiError::InvalidTarget(format!(
                        "metadata has no reading classes for surface: {}",
                        target.surface
                    ))
                })?;
            let scores = target.pronunciations.iter().map(|pronunciation| {
                let class = classes.get(&canonicalize_pronunciation(pronunciation)).ok_or_else(|| TsqyomiError::InvalidTarget(
                    format!("metadata has no reading classes for pronunciation: {}/{pronunciation}", target.surface)))?;
                Ok(logits[[0, row, *class]])
            }).collect::<Result<Vec<_>, TsqyomiError>>()?;
            // As with NumPy argmax, preserve the first candidate on ties and pick the first NaN.
            let best = (1..scores.len()).fold(0, |best, next| {
                if !scores[best].is_nan() && (scores[next].is_nan() || scores[next] > scores[best])
                {
                    next
                } else {
                    best
                }
            });
            predictions[index] = Some(ReadingPrediction {
                segment_index: target.segment_index,
                candidate_index: best,
                pronunciation: target.pronunciations[best].to_owned(),
                scores,
            });
        }
        Ok(predictions
            .into_iter()
            .map(|p| p.expect("one prediction per target"))
            .collect())
    }
}

/// Normalize kana to the pronunciation spelling used by the model's class map.
pub fn canonicalize_pronunciation(pronunciation: &str) -> String {
    pronunciation
        .chars()
        .map(|character| match character {
            'を' | 'ヲ' => 'オ',
            'づ' | 'ヅ' => 'ズ',
            'ぢ' | 'ヂ' => 'ジ',
            'ぁ'..='ゖ' | 'ゝ'..='ゞ' => {
                char::from_u32(u32::from(character) + 0x60).expect("katakana counterpart")
            }
            _ => character,
        })
        .collect()
}

fn char_boundaries(text: &str) -> Vec<usize> {
    text.char_indices()
        .map(|(byte, _)| byte)
        .chain([text.len()])
        .collect()
}

fn outlet_name(model: &InferenceModel, outlet: OutletId) -> &str {
    model
        .outlet_label(outlet)
        .unwrap_or(&model.node(outlet.node).name)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};

    fn metadata_payload() -> Value {
        json!({
            "schema_version": "v3", "model_max_length": 6, "leading_token_id": 6, "trailing_token_id": 4,
            "class_index_by_surface_and_pronunciation": {"人気": {"ニンキ": 0, "ヒトケ": 1}},
            "unknown": true
        })
    }

    fn contract_model(mask_type: DatumType, output_shape: &[usize]) -> InferenceModel {
        let mut model = InferenceModel::default();
        let inputs = [
            model
                .add_source("attention_mask", InferenceFact::dt(DatumType::I64))
                .unwrap(),
            model
                .add_source("target_mask", InferenceFact::dt(mask_type))
                .unwrap(),
            model
                .add_source("input_ids", InferenceFact::dt(DatumType::I64))
                .unwrap(),
        ];
        let output = model
            .add_source(
                "reading_class_logits",
                InferenceFact::dt_shape(DatumType::F32, output_shape),
            )
            .unwrap();
        model.set_input_outlets(&inputs).unwrap();
        model.select_output_outlets(&[output]).unwrap();
        model
    }

    #[test]
    fn metadata_ignores_unknown_fields_and_indexes_longest_scalar_surface_first() {
        let mut metadata = metadata_payload();
        metadata["class_index_by_surface_and_pronunciation"]["人"] = json!({"ヒト": 0, "ジン": 1});
        metadata["class_index_by_surface_and_pronunciation"]["人気者"] =
            json!({"ニンキモノ": 0, "ヒトケモノ": 1});
        metadata["class_index_by_surface_and_pronunciation"]["人事"] =
            json!({"ヒトゴト": 0, "ジンジ": 1});
        let metadata: TsqyomiMetadata = serde_json::from_value(metadata).unwrap();
        assert_eq!(
            metadata.surfaces_by_first_character()[&'人'],
            ["人気者", "人事", "人気", "人"]
        );
    }

    #[test]
    fn metadata_rejects_wrong_schema_unpaired_tokens_and_invalid_classes() {
        for (key, value) in [
            ("schema_version", json!("v2")),
            ("leading_token_id", Value::Null),
            ("trailing_token_id", Value::Null),
            (
                "class_index_by_surface_and_pronunciation",
                json!({"人気": {"ニンキ": 0, "ヒトケ": -1}}),
            ),
            (
                "class_index_by_surface_and_pronunciation",
                json!({"人気": {"ニンキ": 0}}),
            ),
            (
                "class_index_by_surface_and_pronunciation",
                json!({"": {"ニンキ": 0, "ヒトケ": 1}}),
            ),
        ] {
            let mut metadata = metadata_payload();
            metadata[key] = value;
            assert!(
                serde_json::from_value::<TsqyomiMetadata>(metadata).is_err(),
                "accepted invalid {key}"
            );
        }
    }

    #[test]
    fn validate_onnx_contract_checks_dtypes_rank_and_class_coverage() {
        let metadata = serde_json::from_value(metadata_payload()).unwrap();
        let valid = contract_model(DatumType::Bool, &[1, 1, 2]);
        Tsqyomi::validate_onnx_contract(&valid, &metadata).unwrap();
        for model in [
            contract_model(DatumType::I64, &[1, 1, 2]),
            contract_model(DatumType::Bool, &[1, 2]),
            contract_model(DatumType::Bool, &[1, 1, 3]),
        ] {
            assert!(matches!(
                Tsqyomi::validate_onnx_contract(&model, &metadata),
                Err(TsqyomiError::InvalidOnnxContract(_))
            ));
        }
    }

    #[test]
    fn build_window_uses_scalar_offsets_and_checks_required_context() {
        let tokenizer = Tokenizer::from_bytes(
            br#"{
            "model":{"type":"WordLevel","vocab":{"[UNK]":0,"x":1,"z":2},"unk_token":"[UNK]"},
            "pre_tokenizer":{"type":"WhitespaceSplit"}
        }"#,
        )
        .unwrap();
        let model = Tsqyomi::new(
            tokenizer,
            contract_model(DatumType::Bool, &[1, 1, 2]),
            serde_json::from_value(metadata_payload()).unwrap(),
        )
        .unwrap();
        let make_target = |span| ReadingTarget {
            char_span: span,
            surface: "人気",
            pronunciations: &["ニンキ", "ヒトケ"],
            segment_index: 0,
        };
        let text = "🌸 人気 x x x x 人気 z";
        let char_bytes = char_boundaries(text);
        let left = make_target((2, 4));
        let right = make_target((13, 15));
        let window = model
            .build_window(text, &char_bytes, std::slice::from_ref(&left))
            .unwrap();
        assert_eq!(window.input_ids, [6, 0, 0, 1, 1, 4]);
        assert_eq!(
            window.target_mask,
            [false, false, true, false, false, false]
        );
        let error = model
            .build_window(text, &char_bytes, &[right, left])
            .err()
            .expect("expected overflow");
        assert!(error.is_target_window_overflow());
    }
}
