//! Optional, thread-local diagnostics for reading selection.

use std::cell::RefCell;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TargetDiagnosticOutcome {
    Applied,
    NoExactMorphRange,
    ReadingProtected,
    DictionaryDefaultProtected,
    LatticeReachableLt2,
    JointPathDropped,
    NoFeatureReplaced,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TargetDiagnostic {
    pub segment_text: String,
    /// Half-open Unicode scalar range, rebased to the normalized input text.
    pub char_span: (usize, usize),
    pub surface: String,
    pub outcome: TargetDiagnosticOutcome,
    pub reachable_pronunciations: Vec<String>,
    pub selected_pronunciation: Option<String>,
    pub score_margin: Option<f32>,
    pub was_preserved: bool,
}

thread_local! {
    static RECORDS: RefCell<Option<Vec<TargetDiagnostic>>> = const { RefCell::new(None) };
}

pub fn start_recording() {
    RECORDS.set(Some(Vec::new()));
}

pub fn stop_recording() -> Vec<TargetDiagnostic> {
    RECORDS.take().unwrap_or_default()
}

pub fn is_recording() -> bool {
    RECORDS.with_borrow(Option::is_some)
}

pub fn record_count() -> usize {
    RECORDS.with_borrow(|records| records.as_ref().map_or(0, Vec::len))
}

pub fn record(diagnostic: TargetDiagnostic) {
    RECORDS.with_borrow_mut(|records| {
        if let Some(records) = records {
            records.push(diagnostic);
        }
    });
}

pub fn rebase_recording_char_spans(start_index: usize, char_offset: usize) {
    map_spans(start_index, |(start, end)| {
        (start + char_offset, end + char_offset)
    });
}

pub fn remap_recording_char_spans(start_index: usize, char_positions: &[usize]) {
    map_spans(start_index, |(start, end)| {
        (char_positions[start], char_positions[end - 1] + 1)
    });
}

fn map_spans(start_index: usize, map: impl Fn((usize, usize)) -> (usize, usize)) {
    RECORDS.with_borrow_mut(|records| {
        if let Some(records) = records {
            for diagnostic in records.iter_mut().skip(start_index) {
                diagnostic.char_span = map(diagnostic.char_span);
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn diagnostic() -> TargetDiagnostic {
        TargetDiagnostic {
            segment_text: "青空".into(),
            char_span: (0, 2),
            surface: "青空".into(),
            outcome: TargetDiagnosticOutcome::Applied,
            reachable_pronunciations: vec![],
            selected_pronunciation: None,
            score_margin: None,
            was_preserved: false,
        }
    }

    #[test]
    fn diagnostics_are_thread_local_and_rebase_only_new_spans() {
        start_recording();
        record(diagnostic());
        std::thread::spawn(|| {
            assert!(!is_recording());
            record(diagnostic());
            assert!(stop_recording().is_empty());
            start_recording();
            record(diagnostic());
            remap_recording_char_spans(0, &[1, 3]);
            assert_eq!(stop_recording()[0].char_span, (1, 4));
        })
        .join()
        .unwrap();
        let start = record_count();
        record(diagnostic());
        rebase_recording_char_spans(start, 5);
        let records = stop_recording();
        assert_eq!(records[0].char_span, (0, 2));
        assert_eq!(records[1].char_span, (5, 7));
        assert!(!is_recording());
    }
}
