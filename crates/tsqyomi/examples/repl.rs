//! `cargo run -p tsqyomi --example repl` で起動します。
//! `夜は[人気:にんき|ひとけ]がない。` と入力すると、「人気」の読みを推定します。

use std::io::{self, IsTerminal};

use rustyline::{error::ReadlineError, DefaultEditor};
use tsqyomi::{Segment, Tsqyomi};

struct Part<'a> {
    text: &'a str,
    candidates: Vec<&'a str>,
}

fn parse(mut line: &str) -> Result<Vec<Part<'_>>, &'static str> {
    let mut parts = Vec::new();
    loop {
        let (context, target) = match line.split_once('[') {
            Some((context, rest)) => (context, Some(rest)),
            None => (line, None),
        };
        if context.contains(']') {
            return Err("unexpected ']'");
        }
        if !context.is_empty() {
            parts.push(Part {
                text: context,
                candidates: Vec::new(),
            });
        }
        let Some(target) = target else {
            return Ok(parts);
        };
        let (body, rest) = target.split_once(']').ok_or("missing ']'")?;
        if body.contains('[') {
            return Err("nested '[' is not supported");
        }
        let (text, readings) = body
            .split_once(':')
            .ok_or("expected [surface:reading|reading]")?;
        let candidates: Vec<_> = readings.split('|').map(str::trim).collect();
        if text.trim().is_empty() || candidates.iter().any(|reading| reading.is_empty()) {
            return Err("surface and readings cannot be empty");
        }
        parts.push(Part { text, candidates });
        line = rest;
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = Tsqyomi::load()?;
    let stdin = io::stdin();
    let mut editor = (stdin.is_terminal() && io::stdout().is_terminal())
        .then(DefaultEditor::new)
        .transpose()?;
    let mut lines = stdin.lines();
    println!("[表記:読み候補1|読み候補2] の形式で入力してください。");
    println!("例：[人気:にんき|ひとけ]のない街にある[人気:にんき|ひとけ]のあるカフェ。");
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
        if line.trim().is_empty() {
            continue;
        }
        let parts = match parse(&line) {
            Ok(parts) => parts,
            Err(error) => {
                eprintln!("{error}");
                continue;
            }
        };
        let segments: Vec<_> = parts
            .iter()
            .map(|part| {
                if part.candidates.is_empty() {
                    Segment::Context(part.text)
                } else {
                    Segment::Target {
                        text: part.text,
                        candidates: &part.candidates,
                    }
                }
            })
            .collect();
        let before = std::time::Instant::now();
        match model.predict(&segments) {
            Ok(predictions) if predictions.is_empty() => {
                eprintln!("expected [surface:reading|reading]")
            }
            Ok(predictions) => {
                for prediction in predictions {
                    println!(
                        "{} → {}",
                        parts[prediction.segment_index].text, prediction.pronunciation
                    );
                }
                println!("took {} ms", before.elapsed().as_millis());
            }
            Err(error) => eprintln!("{error}"),
        }
    }
    Ok(())
}
