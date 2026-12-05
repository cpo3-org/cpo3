use std::fs;
use std::path::Path;
use std::process::Command;

use anyhow::Result;

use crate::fetch;

pub fn fetch(problem: Option<&str>) -> Result<()> {
    fetch::collection(
        "maros-meszaros",
        problem,
        include_str!("../maros-meszaros.sha256"),
        read_qps,
    )
}

fn read_qps(source: &str, work: &Path) -> Result<Vec<u8>> {
    let (bundle, member) = source.split_once('/').unwrap();
    let zip = work.join(format!("{bundle}.ZIP"));
    if !zip.exists() {
        let url = format!("https://www.doc.ic.ac.uk/~im/{bundle}.ZIP");
        fs::write(&zip, fetch::download(&url)?)?;
    }

    let mut qps = fetch::run(Command::new("unzip").arg("-p").arg(zip).arg(member))?;
    // The authors distribute DOS text. The cached MPS files use LF.
    qps.retain(|&byte| byte != b'\r');
    Ok(qps)
}
