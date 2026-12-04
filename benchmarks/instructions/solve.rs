use std::{env, error::Error, fs, path::Path};

use cpo3::{Cone, CscMatrix, LinearSolver, Problem, Settings, Solution, SolveError, mps, solve};

// Callgrind toggles collection at this symbol, after input parsing and before reporting.
#[inline(never)]
#[unsafe(no_mangle)]
fn counted_solve(problem: &Problem, settings: &Settings) -> Result<Solution, SolveError> {
    solve(problem, settings)
}

fn main() -> Result<(), Box<dyn Error>> {
    let [name, inputs, output]: [String; 3] = env::args()
        .skip(1)
        .collect::<Vec<_>>()
        .try_into()
        .expect("expected problem name, input directory and result path");
    let mut settings = Settings {
        linear_solver: LinearSolver::Faer,
        threads: 1,
        presolve: false,
        ..Settings::default()
    };
    let problem = match name.as_str() {
        "soc2d" | "soc3d" => {
            settings.ruiz_iters = 10;
            settings.max_iters = 20;
            let (c, row, value, b) = if name == "soc2d" {
                (50.0, 0, -1.0, vec![300.0, 300.0])
            } else {
                (20.0, 1, 1.0, vec![122.0, 0.0, 120.0])
            };
            let dim = b.len();
            let a = CscMatrix::from_parts(dim, 1, vec![0, 1], vec![row], vec![value]);
            Problem::new(None, vec![c], a, b, vec![Cone::SecondOrder(dim)])?
        }
        _ => mps::read_with(
            Path::new(&inputs).join(format!("{}.mps", name.to_ascii_uppercase())),
            mps::MpsOptions {
                first_named_set: true,
            },
        )?,
    };
    let (iters, status) = match counted_solve(&problem, &settings) {
        Ok(solution) => (
            solution.info().iters.to_string(),
            solution.status().as_str(),
        ),
        Err(error) => {
            eprintln!("{name}: {error}");
            (String::from("null"), "solve_error")
        }
    };
    fs::write(
        output,
        format!(r#"{{"iterations":{iters},"status":"{status}"}}"#),
    )?;
    Ok(())
}
