//! `cargo run -p jpreprocess-tsqyomi --example jpreprocess-repl` で起動します。
//! `夜は人気がない。` や `この店は人気がある。` を入力すると、tsqyomi の有無で読みと処理時間を比較できます。

use std::{
    error::Error,
    io::{self, IsTerminal},
    sync::Arc,
    time::Instant,
};

use jpreprocess::JPreprocess;
use jpreprocess_core::{token::Tokenizer, JPreprocessResult};
use jpreprocess_tsqyomi::TsqyomiTokenizer;
use lindera_segmenter::{mode::Mode, segmenter::Segmenter};
use rustyline::{error::ReadlineError, DefaultEditor};
use similar::{capture_diff_slices, Algorithm, DiffTag};
use tsqyomi::Tsqyomi;
use unicode_width::UnicodeWidthStr;

fn main() -> Result<(), Box<dyn Error>> {
    let dictionary = jpreprocess_pyopenjtalk_plus_dict::load()?;
    let baseline = JPreprocess::with_dictionaries(dictionary.clone(), None);
    let segmenter = Segmenter::new(Mode::Normal, dictionary, None);
    let tokenizer = TsqyomiTokenizer::new(segmenter, Arc::new(Tsqyomi::load()?));
    let frontend = JPreprocess::from_tokenizer(tokenizer);

    let stdin = io::stdin();
    let stdout_is_terminal = io::stdout().is_terminal();
    let color = stdout_is_terminal && std::env::var_os("NO_COLOR").is_none();
    let mut editor = (stdin.is_terminal() && stdout_is_terminal)
        .then(DefaultEditor::new)
        .transpose()?;
    let mut lines = stdin.lines();
    loop {
        let line = if let Some(editor) = &mut editor {
            match editor.readline("> ") {
                Ok(line) => line,
                Err(ReadlineError::Eof | ReadlineError::Interrupted) => break,
                Err(error) => return Err(error.into()),
            }
        } else {
            let Some(line) = lines.next().transpose()? else {
                break;
            };
            line
        };
        let text = line.trim();
        if text.is_empty() {
            continue;
        }
        let off = read_text(&baseline, text);
        let on = read_text(&frontend, text);
        let compare = off.is_ok() && on.is_ok();
        let (left_title, left) = reading_column("tsqyomi OFF", off);
        let (right_title, right) = reading_column("tsqyomi ON", on);
        let title_width = left_title.width().max(right_title.width());
        let mut rows = ["原文", &left_title, &right_title]
            .map(|title| format!("{title}{}", " ".repeat(title_width - title.width())));
        let [left_surfaces, right_surfaces] = [left.as_slice(), right.as_slice()].map(|phrases| {
            phrases
                .iter()
                .map(|phrase| phrase.surface.as_str())
                .collect::<Vec<_>>()
        });
        for op in capture_diff_slices(Algorithm::Myers, &left_surfaces, &right_surfaces) {
            let (tag, a, b) = op.as_tag_tuple();
            let (a, b) = (&left[a], &right[b]);
            if tag == DiffTag::Equal {
                for (off, on) in a.iter().zip(b) {
                    let changed = compare && off.pronunciation != on.pronunciation;
                    append_column(
                        &mut rows,
                        [&off.surface, &off.pronunciation, &on.pronunciation],
                        changed,
                        color,
                    );
                }
            } else {
                // Keep a split or merged phrase in the same column on all three rows.
                let [off_surface, on_surface] = [a, b].map(|phrases| {
                    phrases
                        .iter()
                        .map(|phrase| phrase.surface.as_str())
                        .collect::<String>()
                });
                let surface = match (off_surface.as_str(), on_surface.as_str()) {
                    ("", right) => right.to_owned(),
                    (left, "") => left.to_owned(),
                    (left, right) if left == right => left.to_owned(),
                    (left, right) => format!("{left} / {right}"),
                };
                let [off, on] = [a, b].map(|phrases| {
                    phrases
                        .iter()
                        .map(|phrase| phrase.pronunciation.as_str())
                        .collect::<Vec<_>>()
                        .join(" / ")
                });
                append_column(&mut rows, [&surface, &off, &on], compare, color);
            }
        }
        for row in rows {
            println!("{}", row.trim_end());
        }
    }
    Ok(())
}

fn append_column(rows: &mut [String; 3], cells: [&str; 3], changed: bool, color: bool) {
    let width = cells
        .iter()
        .map(|cell| cell.width())
        .max()
        .expect("three rows");
    for ((row, cell), highlight) in
        rows.iter_mut()
            .zip(cells)
            .zip([None, Some("\x1b[31m"), Some("\x1b[32m")])
    {
        row.push_str(if changed && !color { " ≠ " } else { " │ " });
        if let Some(highlight) = highlight.filter(|_| changed && color && !cell.is_empty()) {
            row.push_str(highlight);
            row.push_str(cell);
            row.push_str("\x1b[0m");
        } else {
            row.push_str(cell);
        }
        row.push_str(&" ".repeat(width - cell.width()));
    }
}

struct AccentPhrase {
    surface: String,
    pronunciation: String,
}

fn read_text(
    frontend: &JPreprocess<impl Tokenizer>,
    text: &str,
) -> JPreprocessResult<(f64, Vec<AccentPhrase>)> {
    let before = Instant::now();
    let mut njd = frontend.text_to_njd(text)?;
    njd.preprocess();
    let elapsed_ms = before.elapsed().as_secs_f64() * 1000.0;
    let readings = njd
        .nodes
        .chunk_by(|_, next| next.get_chain_flag() == Some(true))
        .map(|phrase| AccentPhrase {
            surface: phrase.iter().map(|node| node.get_string()).collect(),
            pronunciation: phrase
                .iter()
                .map(|node| node.get_pron().to_string())
                .collect(),
        })
        .collect();
    Ok((elapsed_ms, readings))
}

fn reading_column(
    label: &str,
    result: JPreprocessResult<(f64, Vec<AccentPhrase>)>,
) -> (String, Vec<AccentPhrase>) {
    match result {
        Ok((elapsed_ms, readings)) => (format!("[{label}] took {elapsed_ms:.3} ms"), readings),
        Err(error) => (format!("[{label}] {error}"), Vec::new()),
    }
}
