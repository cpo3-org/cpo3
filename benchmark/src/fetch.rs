use std::fs::{self, File};
use std::io::{self, Write};
use std::path::Path;
use std::process::Command;

use anyhow::{Context, Result, ensure};
use flate2::{Compression, read::MultiGzDecoder, write::GzEncoder};
use sha2::{Digest, Sha256};
use tempfile::{NamedTempFile, tempdir};

pub fn collection(
    collection: &str,
    problem: Option<&str>,
    catalog: &str,
    load: impl Fn(&str, &Path) -> Result<Vec<u8>>,
) -> Result<()> {
    write_collection(collection, problem, catalog, |source, work, out| {
        out.write_all(&load(source, work)?)?;
        Ok(())
    })
}

pub fn write_collection(
    collection: &str,
    problem: Option<&str>,
    catalog: &str,
    write_mps: impl Fn(&str, &Path, &mut dyn Write) -> Result<()>,
) -> Result<()> {
    let mut cases = catalog
        .lines()
        .map(|line| {
            let (digest, source) = line.split_once("  ").unwrap();
            let id = Path::new(source).file_stem().unwrap().to_str().unwrap();
            (id, digest, source)
        })
        .filter(|(id, _, _)| problem.is_none_or(|p| id.eq_ignore_ascii_case(p)))
        .peekable();
    ensure!(
        cases.peek().is_some(),
        "unknown {collection} problem '{}'",
        problem.unwrap_or("")
    );

    let cache = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(".cache")
        .join(collection);
    fs::create_dir_all(&cache)?;
    let work = tempdir()?;
    for (id, digest, source) in cases {
        let archive = cache.join(format!("{id}.mps.gz"));
        if !is_cached(&archive, digest)? {
            let mut tmp = NamedTempFile::new_in(&cache)?;
            let gz = GzEncoder::new(&mut tmp, Compression::default());
            let mut out = io::BufWriter::new(gz);
            write_mps(source, work.path(), &mut out)
                .with_context(|| format!("fetching {collection}/{id}"))?;
            out.into_inner().map_err(|e| e.into_error())?.finish()?;
            ensure!(is_cached(tmp.path(), digest)?, "SHA-256 mismatch for {id}");
            tmp.persist(&archive)?;
        }
        println!("{}", archive.display());
    }
    Ok(())
}

fn is_cached(path: &Path, expected: &str) -> Result<bool> {
    let file = match File::open(path) {
        Ok(file) => file,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(error) => return Err(error.into()),
    };
    Ok(matches_hash(MultiGzDecoder::new(file), expected).unwrap_or(false))
}

pub fn matches_hash(mut reader: impl io::Read, expected: &str) -> io::Result<bool> {
    let mut hash = Sha256::new();
    io::copy(&mut reader, &mut hash)?;
    Ok(format!("{:x}", hash.finalize()) == expected)
}

pub fn run(cmd: &mut Command) -> Result<Vec<u8>> {
    let program = cmd.get_program().to_string_lossy().into_owned();
    let output = cmd
        .output()
        .with_context(|| format!("starting {program}"))?;
    ensure!(
        output.status.success(),
        "{program} {}: {}",
        output.status,
        String::from_utf8_lossy(&output.stderr).trim()
    );
    Ok(output.stdout)
}

pub fn download(url: &str) -> Result<Vec<u8>> {
    run(Command::new("curl").args([
        "--fail",
        "--silent",
        "--show-error",
        "--location",
        "--compressed",
        url,
    ]))
    .with_context(|| format!("downloading {url}"))
}

pub fn check_hash(bytes: &[u8], digest: &str, name: &str) -> Result<()> {
    ensure!(
        format!("{:x}", Sha256::digest(bytes)) == digest,
        "SHA-256 mismatch for {name}"
    );
    Ok(())
}
