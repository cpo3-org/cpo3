use std::{env, fs, path::PathBuf, process};

use cpo3::{Cone, CscMatrix, LinearSolver, Problem, Settings, Solution, SolveError, mps};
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

fn mps_case(id: &'static str, fixture: &str) -> Case {
    let archive = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("benchmarks/data")
        .join(fixture);
    let inputs = results_dir().join("inputs");
    fs::create_dir_all(&inputs).unwrap();
    let path = inputs.join(archive.file_stem().unwrap());
    let status = process::Command::new("gzip")
        .arg("-dc")
        .arg(&archive)
        .stdout(fs::File::create(&path).unwrap())
        .status()
        .expect("could not run gzip");
    assert!(status.success(), "failed to unpack {}", archive.display());
    Case {
        id,
        problem: mps::read(path).unwrap(),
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
#[bench::sc50a(mps_case("sc50a", "netlib/SC50A.mps.gz"))]
#[bench::lotfi(mps_case("lotfi", "netlib/LOTFI.mps.gz"))]
#[bench::afiro(mps_case("afiro", "netlib/AFIRO.mps.gz"))]
#[bench::scfxm1(mps_case("scfxm1", "netlib/SCFXM1.mps.gz"))]
#[bench::primalc5(mps_case("primalc5", "maros-meszaros/PRIMALC5.mps.gz"))]
#[bench::qafiro(mps_case("qafiro", "maros-meszaros/QAFIRO.mps.gz"))]
#[bench::cvxqp1_s(mps_case("cvxqp1_s", "maros-meszaros/CVXQP1_S.mps.gz"))]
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

    let path = results_dir().join(format!("{}.json", case.id));
    fs::write(path, json.to_string()).unwrap();
}

library_benchmark_group!(name = problems, benchmarks = [solve]);
main!(
    config = LibraryBenchmarkConfig::default()
        .pass_through_env("SOLVE_RESULTS")
        .valgrind_args(["--trace-children=no"]), // gzip only prepares fixtures.
    library_benchmark_groups = problems
);
