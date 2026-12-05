use tsqyomi::{Segment, Tsqyomi, TsqyomiError};

#[test]
fn real_v6_model_predicts_multiple_shapes_in_input_order() -> Result<(), TsqyomiError> {
    let model = Tsqyomi::load()?;
    let target = Segment::Target {
        text: "人気",
        candidates: &["にんき", "ひとけ"],
    };
    let predictions = model.predict(&[
        target,
        Segment::Context("の店。夜は"),
        target,
        Segment::Context("がない。"),
    ])?;
    assert_eq!(predictions[0].pronunciation, "にんき");
    assert_eq!(predictions[1].pronunciation, "ひとけ");
    assert_eq!(predictions[1].segment_index, 2);
    assert_eq!(predictions[1].candidate_index, 1);
    assert!(predictions
        .iter()
        .flat_map(|prediction| &prediction.scores)
        .all(|score| score.is_finite()));
    assert_eq!(
        model.predict(&[target, Segment::Context("の店。")])?[0].pronunciation,
        "にんき"
    );
    Ok(())
}
