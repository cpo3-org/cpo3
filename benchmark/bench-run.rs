use std::{env, fs, io::Read, path::PathBuf};

use cpo3::{Cone, CscMatrix, LinearSolver, Problem, Settings, Solution, SolveError};
use flate2::read::GzDecoder;
use gungraun::{LibraryBenchmarkConfig, library_benchmark, library_benchmark_group, main};
use mps::Parser;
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

fn mps_case(id: &'static str, fixture: &str) -> Case {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("fixtures")
        .join(fixture);
    let mut contents = String::new();
    GzDecoder::new(fs::File::open(path).unwrap())
        .read_to_string(&mut contents)
        .unwrap();
    let parsed = Parser::parse(&contents).unwrap();
    Case {
        id,
        problem: cpo3::mps::from_parser(&parsed).unwrap(),
        settings: settings(),
    }
}

fn soc_case(id: &'static str, cost: f64, row: usize, value: f64, b: Vec<f64>) -> Case {
    let dim = b.len();
    let a = CscMatrix::from_parts(dim, 1, vec![0, 1], vec![row], vec![value]);
    Case {
        id,
        problem: Problem::new(None, vec![cost], a, b, vec![Cone::SecondOrder(dim)]).unwrap(),
        settings: Settings {
            ruiz_iters: 10,
            max_iters: 20,
            ..settings()
        },
    }
}

#[library_benchmark(teardown = record)]
#[bench::sc50a(mps_case("sc50a", "SC50A.mps.gz"))]
#[bench::lotfi(mps_case("lotfi", "LOTFI.mps.gz"))]
#[bench::afiro(mps_case("afiro", "AFIRO.mps.gz"))]
#[bench::scfxm1(mps_case("scfxm1", "SCFXM1.mps.gz"))]
#[bench::primalc5(mps_case("primalc5", "PRIMALC5.mps.gz"))]
#[bench::qafiro(mps_case("qafiro", "QAFIRO.mps.gz"))]
#[bench::cvxqp1_s(mps_case("cvxqp1_s", "CVXQP1_S.mps.gz"))]
#[bench::soc2d(soc_case("soc2d", 50.0, 0, -1.0, vec![300.0, 300.0]))]
#[bench::soc3d(soc_case("soc3d", 20.0, 1, 1.0, vec![122.0, 0.0, 120.0]))]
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
