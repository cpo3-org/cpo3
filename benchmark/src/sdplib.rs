use std::fs::{self, File};
use std::path::Path;
use std::process::Command;

use anyhow::{Result, ensure};
use tempfile::tempdir_in;

use crate::fetch;

const URL: &str = "http://euler.nmt.edu/~brian/sdplib/sdplib.zip";
const SHA256: &str = "2589686bd3494b627e8786a226be45e98f5567626bd6e367ba8b72d52fb82259";

pub fn fetch(problem: Option<&str>) -> Result<()> {
    let cache = Path::new(env!("CARGO_MANIFEST_DIR")).join(".cache/sdplib");
    let mut cases = include_str!("../sdplib.sha256")
        .lines()
        .map(|line| line.split_once("  ").unwrap())
        .filter(|(_, name)| {
            let id = name.strip_suffix(".dat-s").unwrap();
            problem.is_none_or(|p| id.eq_ignore_ascii_case(p))
        })
        .peekable();
    ensure!(
        cases.peek().is_some(),
        "unknown sdplib problem '{}'",
        problem.unwrap_or("")
    );

    fs::create_dir_all(&cache)?;
    let work = tempdir_in(&cache)?;
    let zip = work.path().join("sdplib.zip");
    for (digest, name) in cases {
        let path = cache.join(name);
        if !path.is_file() || !fetch::matches_hash(File::open(&path)?, digest)? {
            if !zip.exists() {
                // The author's server only supports HTTP. Verify before unpacking.
                let bytes = fetch::download(URL)?;
                fetch::check_hash(&bytes, SHA256, "sdplib.zip")?;
                fs::write(&zip, bytes)?;
                fetch::run(Command::new("unzip").current_dir(work.path()).args([
                    "-qj",
                    "sdplib.zip",
                    "sdplib/*.dat-s",
                ]))?;
            }
            let source = work.path().join(name);
            ensure!(
                fetch::matches_hash(File::open(&source)?, digest)?,
                "SHA-256 mismatch for {name}"
            );
            fs::rename(source, &path)?;
        }
        println!("{}", path.display());
    }
    Ok(())
}
