mod cblib;
mod fetch;
mod maros_meszaros;
mod miplib;
mod netlib;
mod qplib;
mod sdplib;

use anyhow::{Result, bail};
use clap::Parser;

#[derive(Parser)]
#[command(bin_name = "cargo benchmark", about = "Manage cpo3 benchmark data")]
enum Cli {
    /// Download one problem or a whole collection into benchmark/.cache/.
    Fetch {
        /// A collection (netlib, kennington, maros-meszaros, qplib, miplib, cblib, sdplib) or a problem, e.g. netlib/afiro.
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
        "kennington" => netlib::fetch_kennington(problem),
        "maros-meszaros" => maros_meszaros::fetch(problem),
        "qplib" => qplib::fetch(problem),
        "miplib" => miplib::fetch(problem),
        "cblib" => cblib::fetch(problem),
        "sdplib" => sdplib::fetch(problem),
        _ => bail!("unknown collection '{collection}'"),
    }
}
