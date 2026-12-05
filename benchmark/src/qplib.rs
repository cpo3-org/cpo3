use std::io::Write;
use std::str::FromStr;

use anyhow::{Context, Result, bail, ensure};

use crate::fetch;

pub fn fetch(problem: Option<&str>) -> Result<()> {
    fetch::collection(
        "qplib",
        problem,
        include_str!("../qplib.sha256"),
        |source, _| {
            let bytes = fetch::download(&format!("https://qplib.zib.de/qplib/{source}"))?;
            to_mps(std::str::from_utf8(&bytes)?)
        },
    )
}

// The catalogue uses the continuous QP subset of https://qplib.zib.de/doc.html.
fn to_mps(text: &str) -> Result<Vec<u8>> {
    let mut fields = Fields(text.lines().flat_map(|line| {
        line.split_once('#')
            .map_or(line, |(data, _)| data)
            .split_ascii_whitespace()
    }));
    let name = fields.token()?;
    let kind = fields.token()?;
    ensure!(
        matches!(kind, "DCL" | "CCL" | "CCB"),
        "unsupported QPLIB type {kind}"
    );
    ensure!(
        fields.token()? == "minimize",
        "expected a minimization problem"
    );
    let n = fields.number()?;
    let m = if kind.ends_with('B') {
        0
    } else {
        fields.number()?
    };
    let mut hessian = fields.triplets(n, n)?;
    let objective = fields.vector(n)?;
    ensure!(
        fields.number::<f64>()? == 0.0,
        "unsupported objective offset"
    );
    let mut matrix = if m > 0 {
        fields.triplets(m, n)?
    } else {
        Vec::new()
    };
    let infinity: f64 = fields.number()?;
    let rows = fields.constraint_rows(m, infinity)?;
    let lower = fields.vector(n)?;
    let upper = fields.vector(n)?;

    let mut row_index = vec![0; m];
    for (i, &(_, original, _)) in rows.iter().enumerate() {
        row_index[original] = i;
    }
    for (row, _, value) in &mut matrix {
        *row = row_index[*row];
        if rows[*row].0 == Row::Lower {
            *value = -*value;
        }
    }
    matrix.sort_unstable_by_key(|&(row, col, _)| (col, row));
    hessian.sort_unstable_by_key(|&(row, col, _)| (row, col));

    let mut out = Vec::new();
    writeln!(out, "NAME {name}\nROWS\n N OBJ")?;
    for (i, &(kind, _, _)) in rows.iter().enumerate() {
        let code = if kind == Row::Equal { 'E' } else { 'L' };
        writeln!(out, " {code} R{i}")?;
    }
    writeln!(out, "COLUMNS")?;
    let mut entries = matrix.into_iter().peekable();
    for (j, q) in objective.into_iter().enumerate() {
        let x = format!("X{j}");
        entry(&mut out, &x, "OBJ", q)?;
        while let Some((i, _, a)) = entries.next_if(|&(_, col, _)| col == j) {
            if a != 0.0 {
                entry(&mut out, &x, &format!("R{i}"), a)?;
            }
        }
    }
    writeln!(out, "RHS")?;
    for (i, &(_, _, rhs)) in rows.iter().enumerate() {
        entry(&mut out, "RHS1", &format!("R{i}"), rhs)?;
    }
    writeln!(out, "BOUNDS")?;
    for (j, (lo, hi)) in lower.into_iter().zip(upper).enumerate() {
        let x = format!("X{j}");
        writeln!(out, " FR BND       {x}")?;
        if lo > -infinity {
            writeln!(out, " LO BND       {x:<30}{}", number(lo))?;
        }
        if hi < infinity {
            writeln!(out, " UP BND       {x:<30}{}", number(hi))?;
        }
    }
    writeln!(out, "QUADOBJ")?;
    // Transpose the supplied lower triangle without rescaling off-diagonal terms.
    for (i, j, h) in hessian {
        if h != 0.0 {
            entry(&mut out, &format!("X{j}"), &format!("X{i}"), h)?;
        }
    }
    writeln!(out, "ENDATA")?;
    Ok(out)
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Row {
    Equal,
    Upper,
    Lower,
}

fn entry(out: &mut Vec<u8>, column: &str, row: &str, value: f64) -> std::io::Result<()> {
    writeln!(out, "    {column:<10}{row:<30}{}", number(value))
}

// Match the reference MPS writer's %.17g, including its choice of exponent notation.
fn number(value: f64) -> String {
    if value.fract() == 0.0 && value.abs() < 1e17 {
        return format!("{value:.0}");
    }
    let sci = format!("{value:.16e}");
    let Some((digits, exponent)) = sci.split_once('e') else {
        return sci;
    };
    let exponent: i32 = exponent.parse().unwrap();
    if !(-4..17).contains(&exponent) {
        let mantissa = digits.trim_end_matches('0').trim_end_matches('.');
        return format!("{mantissa}e{exponent:+03}");
    }
    let precision = (16 - exponent) as usize;
    format!("{value:.precision$}")
        .trim_end_matches('0')
        .trim_end_matches('.')
        .to_owned()
}

struct Fields<I>(I);

impl<'a, I: Iterator<Item = &'a str>> Fields<I> {
    fn token(&mut self) -> Result<&'a str> {
        self.0.next().context("unexpected end of QPLIB data")
    }

    fn number<T: FromStr>(&mut self) -> Result<T> {
        let token = self.token()?;
        token
            .parse()
            .ok()
            .with_context(|| format!("invalid QPLIB number '{token}'"))
    }

    fn index(&mut self, len: usize) -> Result<usize> {
        let i: usize = self.number()?;
        ensure!((1..=len).contains(&i), "index {i} outside 1..={len}");
        Ok(i - 1)
    }

    fn vector(&mut self, len: usize) -> Result<Vec<f64>> {
        let mut values = vec![self.number()?; len];
        for _ in 0..self.number::<usize>()? {
            let index = self.index(len)?;
            values[index] = self.number()?;
        }
        Ok(values)
    }

    fn constraint_rows(&mut self, m: usize, infinity: f64) -> Result<Vec<(Row, usize, f64)>> {
        if m == 0 {
            return Ok(Vec::new());
        }
        let lower = self.vector(m)?;
        let upper = self.vector(m)?;
        let mut rows = Vec::with_capacity(m);
        for (i, (lo, hi)) in lower.into_iter().zip(upper).enumerate() {
            let (kind, rhs) = if lo == hi {
                (Row::Equal, hi)
            } else if lo == -infinity && hi < infinity {
                (Row::Upper, hi)
            } else if hi == infinity && lo > -infinity {
                (Row::Lower, -lo)
            } else {
                bail!(
                    "unsupported constraint bounds [{lo}, {hi}] for row {}",
                    i + 1
                );
            };
            rows.push((kind, i, rhs));
        }
        // The reference MPS groups equalities, upper bounds and negated lower bounds in that order.
        rows.sort_by_key(|&(kind, _, _)| kind);
        Ok(rows)
    }

    fn triplets(&mut self, rows: usize, cols: usize) -> Result<Vec<(usize, usize, f64)>> {
        (0..self.number::<usize>()?)
            .map(|_| Ok((self.index(rows)?, self.index(cols)?, self.number()?)))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_quadratic_coefficients_and_negates_lower_rows() -> Result<()> {
        let source = concat!(
            "example\nCCL\nminimize\n2\n2\n",
            "3\n1 1 4\n2 1 1\n2 2 3\n", // lower triangle of the Hessian
            "0.25\n1\n2 -2\n0\n",       // linear objective and constant
            "2\n1 2 2\n2 1 7\n",        // constraint coefficients
            "1e20\n5\n1\n2 6\n1e20\n1\n2 6\n", // 2 x₁ ≥ 5, 7 x₀ = 6
            "-1e20\n0\n1e20\n0\n",      // both variables are free
        );
        let mut file = tempfile::NamedTempFile::new()?;
        file.write_all(&to_mps(source)?)?;
        let problem = cpo3::mps::read(file.path())?;
        assert_eq!(problem.p().unwrap().values(), &[4.0, 1.0, 3.0]);
        assert_eq!(problem.c(), &[0.25, -2.0]);
        assert_eq!(problem.a().values(), &[7.0, -2.0]);
        assert_eq!(problem.b(), &[6.0, -5.0]);
        Ok(())
    }
}
