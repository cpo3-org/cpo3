use std::{env, path::PathBuf};

use gungraun::{
    BinaryBenchmarkConfig, Callgrind, Command, EntryPoint, binary_benchmark,
    binary_benchmark_group, main,
};

#[binary_benchmark]
#[bench::sc50a("sc50a")]
#[bench::lotfi("lotfi")]
#[bench::primalc5("primalc5")]
#[bench::soc2d("soc2d")]
#[bench::soc3d("soc3d")]
fn solve(problem: &str) -> Command {
    let results = PathBuf::from(env::var_os("SOLVE_RESULTS").unwrap());
    Command::new(env::var_os("SOLVE_BINARY").unwrap())
        .arg(problem)
        .arg(env::var_os("SOLVE_INPUTS").unwrap())
        .arg(results.join(format!("{problem}.json")))
        .build()
}

binary_benchmark_group!(name = problems, benchmarks = [solve]);
main!(
    config = BinaryBenchmarkConfig::default()
        .tool(Callgrind::default().entry_point(EntryPoint::Custom("counted_solve".into()))),
    binary_benchmark_groups = problems
);
