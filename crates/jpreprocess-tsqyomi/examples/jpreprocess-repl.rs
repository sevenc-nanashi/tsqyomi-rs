//! `cargo run -p jpreprocess-tsqyomi --example jpreprocess-repl` で起動します。
//! `夜は人気がない。` や `この店は人気がある。` を入力してみてください。

use std::{
    error::Error,
    io::{self, BufRead, IsTerminal, Write},
    sync::Arc,
};

use jpreprocess::{kind::JPreprocessDictionaryKind, JPreprocess, SystemDictionaryConfig};
use jpreprocess_tsqyomi::TsqyomiTokenizer;
use lindera_segmenter::{mode::Mode, segmenter::Segmenter};
use tsqyomi::Tsqyomi;

fn main() -> Result<(), Box<dyn Error>> {
    let dictionary =
        SystemDictionaryConfig::Bundled(JPreprocessDictionaryKind::NaistJdic).load()?;
    let segmenter = Segmenter::new(Mode::Normal, dictionary, None);
    let tokenizer = TsqyomiTokenizer::new(segmenter, Arc::new(Tsqyomi::load()?));
    let frontend = JPreprocess::from_tokenizer(tokenizer);

    let stdin = io::stdin();
    let interactive = stdin.is_terminal();
    let mut lines = stdin.lock().lines();
    loop {
        if interactive {
            print!("> ");
            io::stdout().flush()?;
        }
        let Some(line) = lines.next().transpose()? else {
            break;
        };
        let text = line.trim();
        if text.is_empty() {
            continue;
        }
        let before = std::time::Instant::now();
        match frontend.text_to_njd(text) {
            Ok(mut njd) => {
                njd.preprocess();
                for node in &njd.nodes {
                    println!("{} → {}", node.get_string(), node.get_pron());
                }
                println!("took {} ms", before.elapsed().as_millis());
            }
            Err(error) => eprintln!("{error}"),
        }
    }
    Ok(())
}
