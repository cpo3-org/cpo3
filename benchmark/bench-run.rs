use std::{env, fs, path::PathBuf};

use cpo3::{LinearSolver, Problem, Settings, Solution, SolveError};
use gungraun::{LibraryBenchmarkConfig, library_benchmark, library_benchmark_group, main};
use serde_json::json;

struct Case {
    id: &'static str,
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
        presolve: false,
        ..Settings::default()
    }
}

fn fixture_case(id: &'static str, fixture: &str) -> Case {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("fixtures")
        .join(fixture);
    let problem = if fixture.ends_with(".cbf.gz") {
        cpo3::cbf::read(path).unwrap()
    } else {
        cpo3::mps::read(path).unwrap()
    };
    Case {
        id,
        problem,
        settings: settings(),
    }
}

#[library_benchmark(teardown = record)]
#[bench::sc50a(fixture_case("sc50a", "SC50A.mps.gz"))]
#[bench::lotfi(fixture_case("lotfi", "LOTFI.mps.gz"))]
#[bench::afiro(fixture_case("afiro", "AFIRO.mps.gz"))]
#[bench::scfxm1(fixture_case("scfxm1", "SCFXM1.mps.gz"))]
#[bench::primalc5(fixture_case("primalc5", "PRIMALC5.mps.gz"))]
#[bench::qafiro(fixture_case("qafiro", "QAFIRO.mps.gz"))]
#[bench::cvxqp1_s(fixture_case("cvxqp1_s", "CVXQP1_S.mps.gz"))]
#[bench::sambal(fixture_case("sambal", "sambal.cbf.gz"))]
#[bench::nql30(fixture_case("nql30", "nql30.cbf.gz"))]
fn solve(case: Case) -> (Case, Result<Solution, SolveError>) {
    let solution = cpo3::solve(&case.problem, &case.settings);
    (case, solution)
}

fn record((case, result): (Case, Result<Solution, SolveError>)) {
    let json = match result {
        Ok(solution) => json!({
            "iterations": solution.info().iters,
            "status": solution.status().as_str(),
        }),
        Err(error) => {
            eprintln!("{}: {error}", case.id);
            json!({ "iterations": null, "status": "solve_error" })
        }
    };

    let dir = results_dir();
    fs::create_dir_all(&dir).unwrap();
    let path = dir.join(format!("{}.json", case.id));
    fs::write(path, json.to_string()).unwrap();
}

library_benchmark_group!(name = problems, benchmarks = [solve]);
main!(
    config = LibraryBenchmarkConfig::default().pass_through_env("SOLVE_RESULTS"),
    library_benchmark_groups = problems
);
