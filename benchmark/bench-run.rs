use std::{env, fs, path::PathBuf};

use cpo3::{LinearSolver, Problem, Settings, Solution, SolveError, Solver};
use gungraun::{LibraryBenchmarkConfig, library_benchmark, library_benchmark_group, main};
use serde_json::json;

struct Case {
    name: &'static str,
    problem: Problem,
    settings: Settings,
}

fn results_dir() -> PathBuf {
    PathBuf::from(env::var_os("SOLVE_RESULTS").expect("SOLVE_RESULTS must be set"))
}

fn settings() -> Settings {
    Settings {
        linear_solver: LinearSolver::Faer,
        threads: 1,
        ..Settings::default()
    }
}

fn fixture_case(fixture: &'static str) -> Case {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("fixtures")
        .join(fixture);
    let (name, format) = fixture.split_once('.').unwrap();
    let problem = match format {
        "cbf.gz" => cpo3::cbf::read(path).unwrap(),
        "mps.gz" => cpo3::mps::read(path).unwrap(),
        _ => panic!("unsupported fixture format: {fixture}"),
    };
    Case {
        name,
        problem,
        settings: settings(),
    }
}

#[library_benchmark(teardown = record)]
#[bench::sc50a(fixture_case("SC50A.mps.gz"))]
#[bench::lotfi(fixture_case("LOTFI.mps.gz"))]
#[bench::afiro(fixture_case("AFIRO.mps.gz"))]
#[bench::scfxm1(fixture_case("SCFXM1.mps.gz"))]
#[bench::primalc5(fixture_case("PRIMALC5.mps.gz"))]
#[bench::qafiro(fixture_case("QAFIRO.mps.gz"))]
#[bench::cvxqp1_s(fixture_case("CVXQP1_S.mps.gz"))]
#[bench::sambal(fixture_case("sambal.cbf.gz"))]
#[bench::nql30(fixture_case("nql30.cbf.gz"))]
#[bench::chainsing_1000_3(fixture_case("chainsing-1000-3.cbf.gz"))]
fn solve(case: Case) -> (&'static str, Result<Solution, SolveError>) {
    let solution = Solver::new(case.problem, case.settings).and_then(|mut solver| solver.solve());
    (case.name, solution)
}

fn record((name, result): (&str, Result<Solution, SolveError>)) {
    let json = match result {
        Ok(solution) => json!({
            "iterations": solution.info().iters,
            "status": solution.status().as_str(),
        }),
        Err(error) => {
            eprintln!("{name}: {error}");
            json!({ "iterations": null, "status": "solve_error" })
        }
    };

    let dir = results_dir();
    fs::create_dir_all(&dir).unwrap();
    let path = dir.join(format!("{name}.json"));
    fs::write(path, json.to_string()).unwrap();
}

library_benchmark_group!(name = problems, benchmarks = [solve]);
main!(
    config = LibraryBenchmarkConfig::default().pass_through_env("SOLVE_RESULTS"),
    library_benchmark_groups = problems
);
