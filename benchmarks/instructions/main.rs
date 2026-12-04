use std::{env, fs, path::PathBuf, process};

use cpo3::{Cone, CscMatrix, LinearSolver, Problem, Settings, Solution, SolveError, mps};
use gungraun::{LibraryBenchmarkConfig, library_benchmark, library_benchmark_group, main};

struct Case {
    id: &'static str,
    problem: Problem,
    settings: Settings,
}

fn results_dir() -> PathBuf {
    PathBuf::from(env::var_os("SOLVE_RESULTS").expect("SOLVE_RESULTS must be set"))
}

fn read_mps(fixture: &str) -> Problem {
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
    mps::read_with(
        path,
        mps::MpsOptions {
            first_named_set: true,
        },
    )
    .unwrap()
}

fn prepare(id: &'static str) -> Box<Case> {
    let mut settings = Settings {
        linear_solver: LinearSolver::Faer,
        threads: 1,
        presolve: false,
        ..Settings::default()
    };
    let problem = match id {
        "sc50a" => read_mps("netlib/SC50A.mps.gz"),
        "lotfi" => read_mps("netlib/LOTFI.mps.gz"),
        "primalc5" => read_mps("maros-meszaros/PRIMALC5.mps.gz"),
        "soc2d" | "soc3d" => {
            settings.ruiz_iters = 10;
            settings.max_iters = 20;
            let (c, row, value, b) = if id == "soc2d" {
                (50.0, 0, -1.0, vec![300.0, 300.0])
            } else {
                (20.0, 1, 1.0, vec![122.0, 0.0, 120.0])
            };
            let dim = b.len();
            let a = CscMatrix::from_parts(dim, 1, vec![0, 1], vec![row], vec![value]);
            Problem::new(None, vec![c], a, b, vec![Cone::SecondOrder(dim)]).unwrap()
        }
        _ => unreachable!("unknown benchmark {id}"),
    };
    Box::new(Case {
        id,
        problem,
        settings,
    })
}

#[library_benchmark(setup = prepare, teardown = record)]
#[bench::sc50a("sc50a")]
#[bench::lotfi("lotfi")]
#[bench::primalc5("primalc5")]
#[bench::soc2d("soc2d")]
#[bench::soc3d("soc3d")]
fn solve(case: Box<Case>) -> (Box<Case>, Result<Solution, SolveError>) {
    let solution = cpo3::solve(&case.problem, &case.settings);
    // Drop the input and solution in teardown, outside the instruction count.
    (case, solution)
}

fn record((case, solution): (Box<Case>, Result<Solution, SolveError>)) {
    let (iters, status) = match solution {
        Ok(solution) => (
            solution.info().iters.to_string(),
            solution.status().as_str(),
        ),
        Err(error) => {
            eprintln!("{}: {error}", case.id);
            (String::from("null"), "solve_error")
        }
    };
    fs::write(
        results_dir().join(format!("{}.json", case.id)),
        format!(r#"{{"iterations":{iters},"status":"{status}"}}"#),
    )
    .unwrap();
}

library_benchmark_group!(name = problems, benchmarks = [solve]);
main!(
    config = LibraryBenchmarkConfig::default()
        .pass_through_env("SOLVE_RESULTS")
        .valgrind_args(["--trace-children=no"]), // gzip only prepares fixtures.
    library_benchmark_groups = problems
);
