//! Contextual Japanese reading selection against a morphological dictionary.
//!
//! The build script downloads and embeds the pinned v6 model. Set `HF_HUB_CACHE`
//! to choose the download cache, or `TSQYOMI_MODEL_DIR` to the absolute path of a
//! directory containing `model.onnx`, `tokenizer.json`, and `metadata.json` to
//! build without downloading model assets. [`Tsqyomi::load`] uses the embedded
//! model without network or filesystem access at runtime.
//!
//! Ported from [pyopenjtalk-plus at `674ba8f`](https://github.com/tsukumijima/pyopenjtalk-plus/tree/674ba8fb7e27e9eca0ef649ff59f2394bb691ce5/pyopenjtalk/tsqyomi).

mod model;
mod onnx;

pub use model::{
    canonicalize_pronunciation, ReadingPrediction, Segment, Tsqyomi, TsqyomiError, TsqyomiMetadata,
};
