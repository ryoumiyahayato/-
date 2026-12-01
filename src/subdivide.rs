//! Bounded, conforming triangle subdivision before deformation.

use std::collections::BTreeMap;

use crate::mesh::{Mesh, Vertex};

pub const DEFAULT_MAX_ITERATIONS: u8 = 4;
pub const DEFAULT_MAX_TRIANGLES: usize = 200_000;
/// Absolute pass limit, even when an untrusted UI requests more.
pub const MAX_ITERATIONS: u8 = 16;

/// Split every overlong edge, sharing one midpoint per indexed edge.
///
/// Each pass first marks edges globally, then splits every adjacent triangle.
/// A pass is applied only if its entire result fits the triangle budget, so
/// stopping at a limit never introduces T-junctions. A budget-limited result
/// can still contain edges longer than `max_edge_len`.
///
/// The effective triangle budget is at most `DEFAULT_MAX_TRIANGLES`. This
/// routine does not simplify an input already at or above that budget.
/// Vertex attributes at existing OBJ seams remain separate, but coincident
/// seam edges receive identical split positions.
///
/// # Panics
/// Panics for a nonpositive/nonfinite threshold or invalid triangle indices.
pub fn subdivide_to_max_edge(
    mesh: &Mesh,
    max_edge_len: f32,
    max_iterations: u8,
    max_triangles: usize,
) -> Mesh {
    assert!(max_edge_len.is_finite() && max_edge_len > 0.0);
    assert_eq!(mesh.indices.len() % 3, 0, "indices must be triangles");
    assert!(mesh.indices.iter().all(|&i| (i as usize) < mesh.vertices.len()));
    let limit = max_triangles.min(DEFAULT_MAX_TRIANGLES);
    let mut result = mesh.clone();
    let threshold_sq = f64::from(max_edge_len).powi(2);
    let mut changed = false;

    for _ in 0..max_iterations.min(MAX_ITERATIONS) {
        if result.indices.len() / 3 >= limit {
            break;
        }
        let mut midpoints = BTreeMap::<(u32, u32), u32>::new();
        for triangle in result.indices.chunks_exact(3) {
            for (a, b) in edges(triangle) {
                let p = result.vertices[a as usize].position;
                let q = result.vertices[b as usize].position;
                let distance_sq: f64 = (0..3)
                    .map(|i| (f64::from(p[i]) - f64::from(q[i])).powi(2))
                    .sum();
                if distance_sq > threshold_sq {
                    midpoints.entry(edge(a, b)).or_insert(0);
                }
            }
        }
        if midpoints.is_empty() {
            break;
        }
        let mut projected = result.indices.len() / 3;
        for triangle in result.indices.chunks_exact(3) {
            projected += edges(triangle)
                .iter()
                .filter(|&&(a, b)| midpoints.contains_key(&edge(a, b)))
                .count();
            if projected > limit {
                break;
            }
        }
        if projected > limit
            || result.vertices.len().saturating_add(midpoints.len()) > u32::MAX as usize
        {
            break;
        }

        for (&(a, b), index) in &mut midpoints {
            *index = result.vertices.len() as u32;
            result.vertices.push(midpoint(
                result.vertices[a as usize],
                result.vertices[b as usize],
            ));
        }
        let mut indices = Vec::with_capacity(projected * 3);
        for triangle in result.indices.chunks_exact(3) {
            let [a, b, c] = [triangle[0], triangle[1], triangle[2]];
            let ab = midpoints.get(&edge(a, b)).copied();
            let bc = midpoints.get(&edge(b, c)).copied();
            let ca = midpoints.get(&edge(c, a)).copied();
            match (ab, bc, ca) {
                (None, None, None) => indices.extend_from_slice(&[a, b, c]),
                (Some(m), None, None) => indices.extend_from_slice(&[a, m, c, m, b, c]),
                (None, Some(m), None) => indices.extend_from_slice(&[b, m, a, m, c, a]),
                (None, None, Some(m)) => indices.extend_from_slice(&[c, m, b, m, a, b]),
                (Some(ab), Some(bc), None) => {
                    indices.extend_from_slice(&[b, bc, ab, a, ab, c, ab, bc, c]);
                }
                (None, Some(bc), Some(ca)) => {
                    indices.extend_from_slice(&[c, ca, bc, b, bc, a, bc, ca, a]);
                }
                (Some(ab), None, Some(ca)) => {
                    indices.extend_from_slice(&[a, ab, ca, c, ca, b, ca, ab, b]);
                }
                (Some(ab), Some(bc), Some(ca)) => {
                    indices.extend_from_slice(&[a, ab, ca, ab, b, bc, ca, bc, c, ab, bc, ca]);
                }
            }
        }
        result.indices = indices;
        changed = true;
    }
    if changed {
        result.recompute_normals();
    }
    result
}

fn edge(a: u32, b: u32) -> (u32, u32) {
    (a.min(b), a.max(b))
}

fn edges(triangle: &[u32]) -> [(u32, u32); 3] {
    [(triangle[0], triangle[1]), (triangle[1], triangle[2]), (triangle[2], triangle[0])]
}

fn midpoint(a: Vertex, b: Vertex) -> Vertex {
    let average = |x: f32, y: f32| ((f64::from(x) + f64::from(y)) * 0.5) as f32;
    let mut normal = [0.0_f64; 3];
    for (i, value) in normal.iter_mut().enumerate() {
        *value = f64::from(a.normal[i]) + f64::from(b.normal[i]);
    }
    let length = normal.iter().map(|n| n * n).sum::<f64>().sqrt();
    let normal = if length > 0.0 && length.is_finite() {
        normal.map(|n| (n / length) as f32)
    } else {
        [0.0, 0.0, 1.0]
    };
    Vertex {
        position: std::array::from_fn(|i| average(a.position[i], b.position[i])),
        normal,
        uv: std::array::from_fn(|i| average(a.uv[i], b.uv[i])),
    }
}
