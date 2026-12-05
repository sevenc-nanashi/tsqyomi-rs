//! 文脈を考慮して読みを選択するライブラリ。
//!
//! [pyopenjtalk-plusのtsqyomi](https://github.com/tsukumijima/pyopenjtalk-plus/tree/674ba8fb7e27e9eca0ef649ff59f2394bb691ce5/pyopenjtalk/tsqyomi) の Rust 移植版です。

mod model;
mod onnx;

pub use model::{
    canonicalize_pronunciation, ReadingPrediction, Segment, Tsqyomi, TsqyomiError, TsqyomiMetadata,
};
