use std::env;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;

const REPOSITORY: &str = "tsukumijima/tsqyomi-models";
const REVISION: &str = "917a89d2c93420d1c43213c1e0232b25f7a6aa5f";
const ASSETS: [&str; 3] = ["model.onnx", "tokenizer.json", "metadata.json"];

fn main() -> Result<(), Box<dyn std::error::Error>> {
    for name in [
        "TSQYOMI_MODEL_DIR",
        "HF_HUB_CACHE",
        "HF_HOME",
        "HOME",
        "USERPROFILE",
    ] {
        println!("cargo:rerun-if-env-changed={name}");
    }
    let directory = match env::var_os("TSQYOMI_MODEL_DIR") {
        Some(directory) => PathBuf::from(directory),
        None => download()?,
    }
    .canonicalize()?;
    let directory = directory
        .to_str()
        .ok_or("tsqyomi model directory must be UTF-8")?;
    for asset in ASSETS {
        println!(
            "cargo:rerun-if-changed={}",
            Path::new(directory).join(asset).display()
        );
    }
    println!("cargo:rustc-env=TSQYOMI_EMBEDDED_MODEL_DIR={directory}");
    Ok(())
}

fn cache_root() -> Result<PathBuf, &'static str> {
    env::var_os("HF_HUB_CACHE")
        .map(PathBuf::from)
        .or_else(|| env::var_os("HF_HOME").map(|home| PathBuf::from(home).join("hub")))
        .or_else(|| {
            env::var_os("HOME")
                .or_else(|| env::var_os("USERPROFILE"))
                .map(|home| PathBuf::from(home).join(".cache/huggingface/hub"))
        })
        .ok_or("no Hugging Face cache directory could be determined")
}

fn download() -> Result<PathBuf, Box<dyn std::error::Error>> {
    let directory = cache_root()?
        .join(format!("models--{}", REPOSITORY.replace('/', "--")))
        .join("snapshots")
        .join(REVISION)
        .join("v6");
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .https_only(true)
        .tls_config(
            ureq::tls::TlsConfig::builder()
                .unversioned_rustls_crypto_provider(Arc::new(rustls_rustcrypto::provider()))
                .build(),
        )
        .build()
        .into();
    for asset in ASSETS {
        let path = directory.join(asset);
        if path.is_file() {
            continue;
        }
        fs::create_dir_all(&directory)?;
        let url = format!("https://huggingface.co/{REPOSITORY}/resolve/{REVISION}/v6/{asset}");
        let mut response = agent
            .get(&url)
            .call()
            .map_err(|source| format!("could not download tsqyomi asset {asset}: {source}"))?;
        let mut temporary = tempfile::NamedTempFile::new_in(&directory)?;
        io::copy(&mut response.body_mut().as_reader(), &mut temporary)?;
        temporary.as_file().sync_all()?;
        match temporary.persist_noclobber(&path) {
            Ok(_) => {}
            Err(error) if error.error.kind() == io::ErrorKind::AlreadyExists && path.is_file() => {}
            Err(error) => return Err(error.error.into()),
        }
    }
    Ok(directory)
}
