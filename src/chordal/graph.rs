//! Minimum-degree elimination and a parent-first clique forest.

use super::{index, packed};

/// The separator is shared with an earlier clique. The residual vertices
/// appear for the first time here and partition the original vertices.
#[derive(Debug)]
pub(super) struct Clique {
    pub residual: Vec<usize>,
    pub separator: Vec<usize>,
    parent: Option<usize>,
}

impl Clique {
    pub fn order(&self) -> usize {
        self.residual.len() + self.separator.len()
    }

    pub fn vertices(&self) -> impl Iterator<Item = usize> + '_ {
        self.residual.iter().chain(&self.separator).copied()
    }
}

// Each PSD scaling block occupies a dense triangle in the KKT matrix.
// One extra variable per shared entry adds a diagonal and two coefficients.
fn storage(n: usize) -> u128 {
    let d = packed(n) as u128;
    d * (d + 1) / 2
}

pub(super) fn decompose(n: usize, edges: &[bool]) -> Option<Vec<Clique>> {
    if n < 2 || (0..n).all(|j| (0..j).all(|i| edges[index(i, j)])) {
        return None;
    }
    let order = elimination(n, edges);
    let mut cliques = maximal_cliques(&order);
    // A merge adds edges but removes all copies of the shared triangle.
    // Work upwards so each decision includes the cost of earlier merges.
    for i in (0..cliques.len()).rev() {
        let (ancestors, rest) = cliques.split_at_mut(i);
        let child = &mut rest[0];
        let Some(parent) = child.parent else { continue };
        let parent = &mut ancestors[parent];
        let merged = parent.order() + child.residual.len();
        let links = packed(child.separator.len());
        if storage(merged) <= storage(parent.order()) + storage(child.order()) + 3 * links as u128 {
            parent.residual.append(&mut child.residual);
        }
    }
    cliques.retain(|c| !c.residual.is_empty());
    // Reject decompositions that increase the KKT order or fail to save
    // storage. Count both clique coordinates and additional variables.
    let mut dim = 0;
    let mut entries = 0;
    for c in &cliques {
        let links = packed(c.separator.len());
        dim += packed(c.order()) + links;
        entries += storage(c.order()) + 3 * links as u128;
    }
    (dim <= packed(n) && entries < storage(n)).then_some(cliques)
}

/// The later neighbors of each eliminated vertex form a clique after fill.
fn elimination(n: usize, edges: &[bool]) -> Vec<(usize, Vec<usize>)> {
    let mut graph = edges.to_vec();
    let mut degree = vec![0; n];
    for j in 0..n {
        for i in 0..j {
            if graph[index(i, j)] {
                degree[i] += 1;
                degree[j] += 1;
            }
        }
    }
    let mut active: Vec<_> = (0..n).collect();
    let mut order = Vec::with_capacity(n);
    while !active.is_empty() {
        let v = *active.iter().min_by_key(|&&i| degree[i]).unwrap();
        // No more fill is possible once even the minimum-degree vertex
        // is adjacent to every remaining vertex.
        if degree[v] + 1 == active.len() {
            for (i, &u) in active.iter().enumerate() {
                order.push((u, active[i + 1..].to_vec()));
            }
            break;
        }
        active.retain(|&i| i != v);
        let neighbors: Vec<_> = active
            .iter()
            .copied()
            .filter(|&i| graph[index(v, i)])
            .collect();
        for (k, &j) in neighbors.iter().enumerate() {
            degree[j] -= 1;
            for &i in &neighbors[..k] {
                let edge = &mut graph[index(i, j)];
                if !*edge {
                    *edge = true;
                    degree[i] += 1;
                    degree[j] += 1;
                }
            }
        }
        order.push((v, neighbors));
    }
    order
}

/// Visit the elimination order backwards. All later neighbors belong to
/// the clique that introduced the first of them. Extend that clique when
/// it is contained in the new one, otherwise attach a child.
fn maximal_cliques(order: &[(usize, Vec<usize>)]) -> Vec<Clique> {
    let mut position = vec![0; order.len()];
    for (i, &(v, _)) in order.iter().enumerate() {
        position[v] = i;
    }
    let mut owner = vec![0usize; order.len()];
    let mut cliques: Vec<Clique> = Vec::new();
    for (v, separator) in order.iter().rev() {
        let parent = separator
            .iter()
            .min_by_key(|&&u| position[u])
            .map(|&u| owner[u]);
        if let Some(p) = parent
            && cliques[p].order() == separator.len()
        {
            cliques[p].residual.push(*v);
            owner[*v] = p;
        } else {
            owner[*v] = cliques.len();
            cliques.push(Clique {
                residual: vec![*v],
                separator: separator.clone(),
                parent,
            });
        }
    }
    cliques
}
