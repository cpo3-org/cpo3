use super::*;
use crate::{Point, Update, linear_algebra::matmul};
use std::f64::consts::SQRT_2;

fn cycle() -> Problem {
    // A four-cycle has one fill edge. Include two isolated vertices.
    let mut b = vec![0.; packed(6)];
    for i in 0..4 {
        b[index(i, (i + 1) % 4)] = SQRT_2;
    }
    let a = CscMatrix::from_parts(
        packed(6),
        1,
        vec![0, 6],
        (0..6).map(|i| index(i, i)).collect(),
        vec![-1.; 6],
    );
    Problem::new(None, vec![1.], a, b, vec![Cone::PositiveSemidefinite(6)]).unwrap()
}

#[test]
fn fill_is_constrained_and_can_be_updated() {
    let p = cycle();
    let d = Decomposition::new(&p).unwrap();
    assert_eq!(d.copies.len(), 3);
    assert_eq!(d.problem.constraint_count(), 14);
    assert_eq!(d.problem.variable_count(), 4);
    let fill = index(1, 3);
    assert!(d.owner[fill].is_some());
    assert!(d.owner[index(0, 2)].is_none());
    let mut b = p.b().to_vec();
    b[fill] = 0.125;
    let q = p
        .updated(Update {
            b: Some(b),
            ..Default::default()
        })
        .unwrap();
    let next = d.updated(&q, false).unwrap();
    assert!(next.a().matches_pattern(d.problem.a()));
    assert_eq!(next.b()[d.owner[fill].unwrap()], 0.125);
    assert_eq!(next.b().iter().filter(|&&x| x == 0.125).count(), 1);
}

#[test]
fn singular_separator_and_warm_start_round_trip() {
    let p = cycle();
    let d = Decomposition::new(&p).unwrap();
    // t=2 gives a singular slack. A rank-one dual on the cycle
    // makes the shared 2 × 2 principal block singular as well.
    let mut y = vec![0.; packed(6)];
    for j in 0..4 {
        for i in 0..=j {
            y[index(i, j)] = if i == j {
                1.
            } else if (i + j) % 2 == 0 {
                SQRT_2
            } else {
                -SQRT_2
            };
        }
    }
    let x = vec![2.];
    let s = p
        .b()
        .iter()
        .zip(matmul(p.a(), &x))
        .map(|(b, ax)| b - ax)
        .collect();
    let point = Point { x, y, s };
    let mut warm = d.warm_start(&point).unwrap();
    for ((ax, s), b) in matmul(d.problem.a(), &warm.x)
        .iter()
        .zip(&warm.s)
        .zip(d.problem.b())
    {
        assert!((ax + s - b).abs() < 1e-13);
    }
    d.recover(&mut warm.x, &mut warm.y, &mut warm.s);
    d.complete_dual(&mut warm.y).unwrap();
    assert_eq!(point.x, warm.x);
    for (a, b) in point
        .s
        .iter()
        .chain(&point.y)
        .zip(warm.s.iter().chain(&warm.y))
    {
        assert!((a - b).abs() < 1e-13);
    }
}

#[test]
fn dense_and_expensive_decompositions_are_skipped() {
    assert!(graph::decompose(5, &[true; 15]).is_none());
    // A path of order three requires 6 clique coordinates plus one copy.
    let mut path = [true; 6];
    path[index(0, 2)] = false;
    assert!(graph::decompose(3, &path).is_none());
}
