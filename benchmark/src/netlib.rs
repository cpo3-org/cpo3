use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, ensure};
use flate2::{Compression, read::MultiGzDecoder, write::GzEncoder};
use sha2::{Digest, Sha256};
use tempfile::{NamedTempFile, tempdir};

const CATALOG: &str = include_str!("../netlib.sha256");

pub fn fetch(problem: Option<&str>) -> Result<()> {
    let requested = problem.map(|id| format!("{}.mps", id.to_ascii_uppercase()));
    let mut cases = CATALOG
        .lines()
        .map(|line| line.split_once("  ").unwrap())
        .filter(|(_, file)| requested.as_deref().is_none_or(|name| name == *file))
        .peekable();
    ensure!(
        cases.peek().is_some(),
        "unknown Netlib problem '{}'",
        problem.unwrap_or("")
    );

    let cache = Path::new(env!("CARGO_MANIFEST_DIR")).join(".cache/netlib");
    fs::create_dir_all(&cache)?;
    let work = tempdir()?;
    for (digest, filename) in cases {
        let archive = cache.join(format!("{filename}.gz"));
        if !is_cached(&archive, digest)? {
            let id = filename.strip_suffix(".mps").unwrap().to_ascii_lowercase();
            let mut mps =
                expand(&id, work.path()).with_context(|| format!("fetching netlib/{id}"))?;
            // Native Windows generators write CRLF. The reference MPS files use LF.
            if cfg!(windows) {
                mps.retain(|&byte| byte != b'\r');
            }
            check_hash(&mps, digest, filename)?;
            let mut tmp = NamedTempFile::new_in(&cache)?;
            let mut gz = GzEncoder::new(&mut tmp, Compression::default());
            gz.write_all(&mps)?;
            gz.finish()?;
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
    let mut hash = Sha256::new();
    Ok(io::copy(&mut MultiGzDecoder::new(file), &mut hash).is_ok()
        && format!("{:x}", hash.finalize()) == expected)
}

fn run(cmd: &mut Command) -> Result<Vec<u8>> {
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

fn download(path: &str) -> Result<Vec<u8>> {
    let url = format!("https://netlib.org/lp/{path}");
    run(Command::new("curl").args([
        "--fail",
        "--silent",
        "--show-error",
        "--location",
        "--compressed",
        &url,
    ]))
    .with_context(|| format!("downloading {url}"))
}

fn check_hash(bytes: &[u8], digest: &str, name: &str) -> Result<()> {
    ensure!(
        format!("{:x}", Sha256::digest(bytes)) == digest,
        "SHA-256 mismatch for {name}"
    );
    Ok(())
}

// Verify executable source from Netlib before compiling or unpacking it.
fn source(path: &str, digest: &str) -> Result<Vec<u8>> {
    let bytes = download(path)?;
    check_hash(&bytes, digest, path)?;
    Ok(bytes)
}

fn compile(work: &Path, path: &str, digest: &str, compiler: &str, flag: &str) -> Result<PathBuf> {
    let src = work.join(Path::new(path).file_name().unwrap());
    let exe = src.with_extension(std::env::consts::EXE_EXTENSION);
    if !exe.exists() {
        fs::write(&src, source(path, digest)?)?;
        run(Command::new(compiler)
            .arg(flag)
            .arg(src)
            .arg("-o")
            .arg(&exe))?;
    }
    Ok(exe)
}

fn emps(work: &Path) -> Result<PathBuf> {
    compile(
        work,
        "data/emps.c",
        "fee41f544f6873a5e12bc598947828dc9964ef0676162e4df55e915760e2be22",
        "cc",
        "-O2",
    )
}

fn expand(id: &str, work: &Path) -> Result<Vec<u8>> {
    match id {
        "qap8" | "qap12" | "qap15" => {
            let exe = compile(
                work,
                "generators/qap/newlp.f",
                "b3960f5faa55dd21a0badbb9aeb6304804c77ef88481e7e9c97f9469fa56746a",
                "gfortran",
                "-std=legacy",
            )?;
            let data = work.join("qap.dat");
            fs::write(
                &data,
                download(&format!("generators/qap/data.{}", &id[3..]))?,
            )?;
            run(Command::new(exe).current_dir(work).stdin(File::open(data)?))
        }
        "truss" | "stocfor3" => from_bundle(id, work),
        _ => {
            let input = work.join("input.emps");
            fs::write(&input, download(&format!("data/{id}"))?)?;
            run(Command::new(emps(work)?).arg(input))
        }
    }
}

fn from_bundle(id: &str, work: &Path) -> Result<Vec<u8>> {
    let digest = if id == "truss" {
        "9dca453b079f8babf2fadf049096248e8603f0ec6069acd903526b163ba87a09"
    } else {
        "fc98b30f35af5524a76d3d774b4569ecf8a6328a2a2f9f731354929e704671fe"
    };
    let bundle = source(&format!("data/{id}"), digest)?;
    let dir = work.join(id);
    fs::create_dir(&dir)?;
    // Netlib's published bundles use sh and sed to extract the Fortran and its inputs.
    fs::write(dir.join("unpack.sh"), bundle)?;
    run(Command::new("sh").current_dir(&dir).arg("unpack.sh"))?;
    let exe = dir.join(format!("generate{}", std::env::consts::EXE_SUFFIX));
    let mut compiler = Command::new("gfortran");
    compiler
        .current_dir(&dir)
        .args(["-std=legacy", "-o"])
        .arg(&exe);
    if id == "truss" {
        run(compiler.arg("truss.f"))?;
        run(Command::new(exe).current_dir(&dir))?;
        return Ok(fs::read(dir.join("mps"))?);
    }

    // STOCFOR3 reads Fortran units 1–3 and writes consecutive MPS sections to units 11–15.
    // The generic ABS intrinsic accepts the generator's two-byte integers with gfortran.
    run(compiler.args(["-cpp", "-DIABS=ABS", "std2mps.f", "input.f"]))?;
    fs::rename(dir.join("time7.frs"), dir.join("fort.1"))?;
    fs::write(
        dir.join("fort.2"),
        run(Command::new(emps(work)?).arg(dir.join("core.mpc")))?,
    )?;
    fs::rename(dir.join("stoch3.frs"), dir.join("fort.3"))?;
    run(Command::new(exe).current_dir(&dir))?;
    let mut mps = Vec::new();
    for unit in 11..=15 {
        mps.extend(fs::read(dir.join(format!("fort.{unit}")))?);
    }
    Ok(mps)
}
