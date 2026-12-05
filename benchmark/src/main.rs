mod fetch;
mod maros_meszaros;
mod netlib;

use anyhow::{Result, bail};
use clap::Parser;

#[derive(Parser)]
#[command(bin_name = "cargo benchmark", about = "Manage cpo3 benchmark data")]
enum Cli {
    /// Download one problem or a whole collection into benchmark/.cache/.
    Fetch {
        /// A netlib or maros-meszaros collection or problem, e.g. maros-meszaros/qafiro.
        #[arg(value_name = "COLLECTION[/PROBLEM]")]
        target: String,
    },
}

fn main() -> Result<()> {
    let Cli::Fetch { target } = Cli::parse();
    let (collection, problem) = target
        .split_once('/')
        .map_or((target.as_str(), None), |(c, p)| (c, Some(p)));
    match collection {
        "netlib" => netlib::fetch(problem),
        "maros-meszaros" => maros_meszaros::fetch(problem),
        _ => bail!("unknown collection '{collection}'"),
    }
}
