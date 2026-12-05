use std::fs::{self, File};
use std::path::Path;
use std::process::Command;

use anyhow::{Context, Result, ensure};
use tempfile::tempdir_in;

use crate::fetch;

pub fn fetch(problem: Option<&str>) -> Result<()> {
    let mut cases = include_str!("../cblib.sha256")
        .lines()
        .map(|line| line.split_once("  ").unwrap())
        .filter(|(_, name)| {
            let id = name.strip_suffix(".cbf.gz").unwrap();
            problem.is_none_or(|p| id.eq_ignore_ascii_case(p))
        })
        .peekable();
    ensure!(
        cases.peek().is_some(),
        "unknown cblib problem '{}'",
        problem.unwrap_or("")
    );

    let cache = Path::new(env!("CARGO_MANIFEST_DIR")).join(".cache/cblib");
    fs::create_dir_all(&cache)?;
    let mut missing = Vec::new();
    for (digest, name) in cases {
        let path = cache.join(name);
        if path.is_file() && fetch::matches_hash(File::open(&path)?, digest)? {
            println!("{}", path.display());
        } else {
            missing.push((digest, name));
        }
    }

    // Reuse curl connections across files and publish each batch after checking its downloads.
    for batch in missing.chunks(8) {
        let work = tempdir_in(&cache)?;
        let mut curl = Command::new("curl");
        curl.current_dir(work.path()).args([
            "--fail",
            "--silent",
            "--show-error",
            "--location",
            "--retry",
            "2",
            "--parallel",
            "--remote-name-all",
        ]);
        for (_, name) in batch {
            curl.arg(format!("https://cblib.zib.de/download/all/{name}"));
        }
        fetch::run(&mut curl).context("downloading CBLIB archives")?;
        for (digest, name) in batch {
            let downloaded = work.path().join(name);
            let file =
                File::open(&downloaded).with_context(|| format!("opening downloaded {name}"))?;
            ensure!(
                fetch::matches_hash(file, digest)?,
                "SHA-256 mismatch for {name}"
            );
            let path = cache.join(name);
            fs::rename(downloaded, &path)?;
            println!("{}", path.display());
        }
    }
    Ok(())
}
