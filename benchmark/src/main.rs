mod netlib;

use anyhow::{Result, ensure};
use clap::Parser;

#[derive(Parser)]
#[command(bin_name = "cargo benchmark", about = "Manage cpo3 benchmark data")]
enum Cli {
    /// Download one problem or a whole collection into benchmark/.cache/.
    Fetch {
        /// For example, netlib/afiro or netlib.
        #[arg(value_name = "COLLECTION[/PROBLEM]")]
        target: String,
    },
}

fn main() -> Result<()> {
    let Cli::Fetch { target } = Cli::parse();
    let (collection, problem) = target
        .split_once('/')
        .map_or((target.as_str(), None), |(c, p)| (c, Some(p)));
    ensure!(collection == "netlib", "unknown collection '{collection}'");
    netlib::fetch(problem)
}
