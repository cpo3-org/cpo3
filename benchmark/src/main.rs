use std::{env, process::ExitCode};

const USAGE: &str = "Usage: cargo benchmark fetch <collection>[/<problem>]";

fn main() -> ExitCode {
    let mut args = env::args().skip(1);
    match (args.next().as_deref(), args.next().as_deref()) {
        (None | Some("-h" | "--help"), None) | (Some("fetch"), Some("-h" | "--help")) => {
            println!("{USAGE}");
            ExitCode::SUCCESS
        }
        (Some("fetch"), Some(_)) if args.next().is_none() => {
            eprintln!("Benchmark downloads are not implemented yet.");
            ExitCode::FAILURE
        }
        _ => {
            eprintln!("{USAGE}");
            ExitCode::from(2)
        }
    }
}
