//! `cargo run -p jpreprocess-tsqyomi --example jpreprocess-repl` で起動します。
//! `夜は人気がない。` や `この店は人気がある。` を入力すると、tsqyomi の有無で読みと処理時間を比較できます。

use std::{
    error::Error,
    io::{self, IsTerminal},
    sync::Arc,
    time::Instant,
};

use jpreprocess::{kind::JPreprocessDictionaryKind, JPreprocess, SystemDictionaryConfig};
use jpreprocess_core::{token::Tokenizer, JPreprocessResult};
use jpreprocess_tsqyomi::TsqyomiTokenizer;
use lindera_segmenter::{mode::Mode, segmenter::Segmenter};
use rustyline::{error::ReadlineError, DefaultEditor};
use similar::{capture_diff_slices, Algorithm, DiffTag};
use tsqyomi::Tsqyomi;
use unicode_width::UnicodeWidthStr;

fn main() -> Result<(), Box<dyn Error>> {
    let dictionary =
        SystemDictionaryConfig::Bundled(JPreprocessDictionaryKind::NaistJdic).load()?;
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
        let width = left
            .iter()
            .fold(left_title.width(), |width, cell| width.max(cell.width()));
        print_row(&left_title, &right_title, width, false, color);
        for op in capture_diff_slices(Algorithm::Myers, &left, &right) {
            let (tag, a, b) = op.as_tag_tuple();
            let (a, b) = (&left[a], &right[b]);
            for i in 0..a.len().max(b.len()) {
                print_row(
                    a.get(i).map_or("", String::as_str),
                    b.get(i).map_or("", String::as_str),
                    width,
                    compare && tag != DiffTag::Equal,
                    color,
                );
            }
        }
    }
    Ok(())
}

fn read_text(
    frontend: &JPreprocess<impl Tokenizer>,
    text: &str,
) -> JPreprocessResult<(f64, Vec<String>)> {
    let before = Instant::now();
    let mut njd = frontend.text_to_njd(text)?;
    njd.preprocess();
    let elapsed_ms = before.elapsed().as_secs_f64() * 1000.0;
    let readings = njd
        .nodes
        .iter()
        .map(|node| format!("{} → {}", node.get_string(), node.get_pron()))
        .collect();
    Ok((elapsed_ms, readings))
}

fn reading_column(
    label: &str,
    result: JPreprocessResult<(f64, Vec<String>)>,
) -> (String, Vec<String>) {
    match result {
        Ok((elapsed_ms, readings)) => (format!("[{label}] took {elapsed_ms:.3} ms"), readings),
        Err(error) => (format!("[{label}]"), vec![error.to_string()]),
    }
}

fn print_row(left: &str, right: &str, width: usize, changed: bool, color: bool) {
    let padding = width - left.width();
    if changed && color {
        println!(
            "\x1b[31m{left}\x1b[0m{:padding$} ≠ \x1b[32m{right}\x1b[0m",
            ""
        );
    } else {
        let separator = if changed { '≠' } else { '│' };
        println!("{left}{:padding$} {separator} {right}", "");
    }
}
