//! Regional relief removal with an inward C1 feather band.
//!
//! Regions are measured in the selected reference plane. Protrusions are erased
//! regardless of face orientation; facing selects base samples and recesses.

use std::collections::HashSet;

use crate::{Mesh, ReferencePlane};

#[derive(Clone, Debug, PartialEq)]
pub enum EraseRegion {
    Circle { center: [f32; 2], radius: f32 },
    /// A nondegenerate simple polygon, implicitly closed. Either winding works.
    Polygon { points: Vec<[f32; 2]> },
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EraseDirection {
    /// Lower outward protrusions; leave existing recesses alone.
    #[default]
    InwardToBase,
    /// Level protrusions and raise facing recesses, leaving the backing alone.
    FlattenAll,
}

#[derive(Clone, Debug, PartialEq)]
pub struct EraseParams {
    pub region: EraseRegion,
    pub direction: EraseDirection,
    pub plane: ReferencePlane,
    /// The outward height-axis direction, exactly +1 or -1.
    pub pull_direction: f32,
    /// Width inside the boundary; zero disables feathering. Outside stays fixed.
    pub feather_width: f32,
    /// Absolute height in the selected plane. None estimates it from the ring.
    pub base_height: Option<f32>,
    pub crease_angle_deg: f32,
}

impl Default for EraseParams {
    fn default() -> Self {
        Self {
            region: EraseRegion::Circle { center: [0.0; 2], radius: 1.0 },
            direction: EraseDirection::InwardToBase,
            plane: ReferencePlane::AutoThinAxis,
            pull_direction: 1.0,
            feather_width: 0.1,
            base_height: None,
            crease_angle_deg: 35.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EraseDiagnostics {
    /// Source vertices whose position changed, before any normal/UV splitting.
    pub affected_vertices: usize,
    /// Affected source vertices that reached the base exactly, without feathering.
    pub clamped_vertices: usize,
    /// The resolved height, including an explicitly supplied base_height.
    pub estimated_base_height: f32,
}

impl EraseParams {
    pub fn validation_error(&self) -> Option<&'static str> {
        if self.pull_direction != 1.0 && self.pull_direction != -1.0 {
            return Some("pull direction must be +1 or -1");
        }
        if !self.feather_width.is_finite() || self.feather_width < 0.0 {
            return Some("feather width must be finite and nonnegative");
        }
        if self.base_height.is_some_and(|height| !height.is_finite()) {
            return Some("base height must be finite");
        }
        if !self.crease_angle_deg.is_finite() || !(0.0..=180.0).contains(&self.crease_angle_deg) {
            return Some("crease angle must be within [0, 180] degrees");
        }
        match &self.region {
            EraseRegion::Circle { center, radius } => {
                if !center.iter().all(|value| value.is_finite()) || !radius.is_finite() || *radius <= 0.0 {
                    return Some("circle center must be finite and radius positive and finite");
                }
            }
            EraseRegion::Polygon { points } => {
                if points.len() < 3 || !points.iter().flatten().all(|value| value.is_finite()) {
                    return Some("polygon needs at least three finite points");
                }
                // Translate before summing to avoid cancellation far from the origin.
                let origin = points[0].map(f64::from);
                let area: f64 = (0..points.len()).map(|i| {
                    let a = points[i].map(f64::from);
                    let b = points[(i + 1) % points.len()].map(f64::from);
                    (a[0] - origin[0]) * (b[1] - origin[1])
                        - (a[1] - origin[1]) * (b[0] - origin[0])
                }).sum();
                if area == 0.0 { return Some("polygon must enclose nonzero area"); }
            }
        }
        None
    }

    /// Panics with a parameter-specific message for invalid input.
    pub fn validate(&self) {
        if let Some(message) = self.validation_error() { panic!("{message}"); }
    }
}

/// Erase relief without deleting triangles or changing planar coordinates.
///
/// The boundary and exterior stay exactly fixed. The interior feather weight is
/// `t*t*(3-2*t)`, where t is distance inside / feather_width. Automatic base
/// estimation takes the median of unique facing positions within feather_width
/// of either side of the boundary. With zero feather width, samples must lie on
/// the boundary itself. If an editable region has no ring samples, this panics
/// asking for an explicit base or a wider band instead of guessing from unrelated
/// geometry. If neither editable vertices nor ring samples exist, positions stay
/// fixed and automatic base resolves to 0. A ring containing sculpted detail may
/// also need an explicit base height.
///
/// Above-base protrusions are edited regardless of face orientation, including
/// vertical sides and downward-facing undersides. Only raising below-base
/// recesses in FlattenAll and automatic base sampling use a facing mask, derived
/// from triangle winding rather than potentially stale vertex normals. Coincident
/// seam vertices share that decision, preserving geometric seams. Meshes require
/// finite positions and valid triangles; outward winding is required for base
/// sampling/recess selection. An unindexed point cloud treats all points as
/// facing. No remeshing or intersection repair is performed. An explicit base
/// must stay outside the backing; folded/overhanging input can collapse at base.
pub fn erase_region(mesh: &Mesh, params: &EraseParams) -> (Mesh, EraseDiagnostics) {
    params.validate();
    assert!(mesh.indices.len() % 3 == 0, "indices must describe triangles");
    assert!(mesh.indices.iter().all(|&index| (index as usize) < mesh.vertices.len()), "invalid mesh index");
    assert!(mesh.vertices.iter().all(|vertex| vertex.position.iter().all(|value| value.is_finite())), "mesh positions must be finite");
    let plane = match params.plane {
        ReferencePlane::AutoThinAxis => mesh.detect_reference_plane(),
        plane => plane,
    };
    let [u, v, h] = axes(plane);
    let facing = facing_positions(mesh, h, f64::from(params.pull_direction));
    let selected: Vec<bool> = mesh.vertices.iter().map(|vertex| {
        mesh.indices.is_empty() || facing.contains(&position_key(vertex.position))
    }).collect();
    let distances: Vec<f64> = mesh.vertices.iter().map(|vertex| {
        signed_distance(&params.region, [f64::from(vertex.position[u]), f64::from(vertex.position[v])])
    }).collect();
    let base = params.base_height.unwrap_or_else(|| {
        estimate_base(mesh, &selected, &distances, h, f64::from(params.feather_width))
    });
    let mut diagnostics = EraseDiagnostics {
        affected_vertices: 0, clamped_vertices: 0, estimated_base_height: base,
    };
    let mut vertices = mesh.vertices.clone();
    for (index, vertex) in vertices.iter_mut().enumerate() {
        let distance = distances[index];
        if distance <= 0.0 { continue; }
        let before = vertex.position[h];
        let outward = f64::from(params.pull_direction) * (f64::from(before) - f64::from(base));
        if outward <= 0.0
            && (params.direction == EraseDirection::InwardToBase || !selected[index])
        { continue; }
        let t = if params.feather_width == 0.0 { 1.0 }
            else { (distance / f64::from(params.feather_width)).min(1.0) };
        let weight = t * t * (3.0 - 2.0 * t);
        let after = if t == 1.0 { base }
            else { (f64::from(before) + weight * (f64::from(base) - f64::from(before))) as f32 };
        if after != before {
            vertex.position[h] = after;
            diagnostics.affected_vertices += 1;
            diagnostics.clamped_vertices += usize::from(t == 1.0);
        }
    }
    let mut result = Mesh::new(vertices, mesh.indices.clone());
    result.recompute_normals_with_crease(params.crease_angle_deg);
    (result, diagnostics)
}

fn axes(plane: ReferencePlane) -> [usize; 3] {
    match plane {
        ReferencePlane::XY => [0, 1, 2],
        ReferencePlane::XZ => [0, 2, 1],
        ReferencePlane::YZ => [1, 2, 0],
        ReferencePlane::AutoThinAxis => unreachable!(),
    }
}

fn position_key(position: [f32; 3]) -> [u32; 3] {
    position.map(|value| if value == 0.0 { 0 } else { value.to_bits() })
}

fn facing_positions(mesh: &Mesh, height: usize, pull: f64) -> HashSet<[u32; 3]> {
    let mut facing = HashSet::new();
    // Cyclic axes make the projected cross product equal the world height normal.
    let u = (height + 1) % 3;
    let v = (height + 2) % 3;
    for triangle in mesh.indices.chunks_exact(3) {
        let [a, b, c] = [triangle[0], triangle[1], triangle[2]]
            .map(|index| mesh.vertices[index as usize].position.map(f64::from));
        let normal_height = (b[u] - a[u]) * (c[v] - a[v]) - (b[v] - a[v]) * (c[u] - a[u]);
        if pull * normal_height > 0.0 {
            for &index in triangle { facing.insert(position_key(mesh.vertices[index as usize].position)); }
        }
    }
    facing
}

fn estimate_base(mesh: &Mesh, selected: &[bool], distances: &[f64], height: usize, band: f64) -> f32 {
    let mut seen = HashSet::new();
    let mut samples: Vec<f64> = mesh.vertices.iter().enumerate().filter_map(|(index, vertex)| {
        if selected[index] && distances[index].abs() <= band
            && seen.insert(position_key(vertex.position))
        { Some(f64::from(vertex.position[height])) } else { None }
    }).collect();
    if samples.is_empty() {
        if !distances.iter().any(|&distance| distance > 0.0) {
            return 0.0;
        }
        panic!("no base samples on the boundary ring; supply base_height or increase feather_width");
    }
    let middle = samples.len() / 2;
    samples.select_nth_unstable_by(middle, f64::total_cmp);
    let median = if samples.len() % 2 == 0 {
        let lower = samples[..middle].iter().copied().fold(f64::NEG_INFINITY, f64::max);
        (lower + samples[middle]) * 0.5
    } else { samples[middle] };
    median as f32
}

// Positive inside, zero on the boundary, negative outside.
fn signed_distance(region: &EraseRegion, point: [f64; 2]) -> f64 {
    match region {
        EraseRegion::Circle { center, radius } => f64::from(*radius)
            - (point[0] - f64::from(center[0])).hypot(point[1] - f64::from(center[1])),
        EraseRegion::Polygon { points } => {
            let mut inside = false;
            let mut distance_squared = f64::INFINITY;
            for i in 0..points.len() {
                let a = points[i].map(f64::from);
                let b = points[(i + 1) % points.len()].map(f64::from);
                let edge = [b[0] - a[0], b[1] - a[1]];
                let delta = [point[0] - a[0], point[1] - a[1]];
                let length_squared = edge[0] * edge[0] + edge[1] * edge[1];
                let t = if length_squared == 0.0 { 0.0 }
                    else { ((delta[0] * edge[0] + delta[1] * edge[1]) / length_squared).clamp(0.0, 1.0) };
                distance_squared = distance_squared.min((delta[0] - t * edge[0]).powi(2) + (delta[1] - t * edge[1]).powi(2));
                if (a[1] > point[1]) != (b[1] > point[1])
                    && delta[0] < edge[0] * delta[1] / edge[1]
                { inside = !inside; }
            }
            if inside { distance_squared.sqrt() } else { -distance_squared.sqrt() }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn circle_and_polygon_erase_use_boundary_base_and_keep_panel_closed() {
        let mesh = Mesh::vertical_relief_panel(2.0, 2.0, 0.2, 4, 4);
        for region in [
            EraseRegion::Circle { center: [0.0; 2], radius: 1.0 },
            EraseRegion::Polygon { points: vec![[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]] },
        ] {
            let params = EraseParams { region, plane: ReferencePlane::XY, feather_width: 0.1, ..Default::default() };
            let (erased, diagnostics) = erase_region(&mesh, &params);
            assert!((diagnostics.estimated_base_height - 0.1).abs() < 1e-6);
            assert!(diagnostics.affected_vertices > 0);
            assert_eq!(diagnostics.affected_vertices, diagnostics.clamped_vertices);
            assert_eq!(erased.vertices[12].position[2], diagnostics.estimated_base_height);
            for (index, original) in mesh.vertices.iter().enumerate() {
                let position = original.position;
                let d = signed_distance(&params.region, [f64::from(position[0]), f64::from(position[1])]);
                if d <= 0.0 || index >= 25 { assert_eq!(erased.vertices[index].position, position); }
                assert!(erased.vertices[index].normal.iter().all(|value| value.is_finite()));
            }
            assert_eq!(erased.indices.len(), mesh.indices.len());
            crate::tests::assert_watertight(&erased);
            // Explicit inward erasure must also remove above-base geometry whose
            // incidences all face downward, such as an ornament's underside.
            let mut reversed = mesh.clone();
            for triangle in reversed.indices.chunks_exact_mut(3) { triangle.swap(1, 2); }
            let (reversed, _) = erase_region(&reversed, &EraseParams {
                base_height: Some(0.1), ..params.clone()
            });
            assert_eq!(reversed.vertices[12].position[2], 0.1);
            // Zero feather uses the exactly sampled ring and remains watertight.
            let (hard, d) = erase_region(&mesh, &EraseParams { feather_width: 0.0, ..params });
            assert!((d.estimated_base_height - 0.1).abs() < 1e-6);
            crate::tests::assert_watertight(&hard);
        }
    }

    #[test]
    fn inward_erase_preserves_recesses_and_feathers_on_every_plane_and_side() {
        for plane in [ReferencePlane::XY, ReferencePlane::XZ, ReferencePlane::YZ] {
            for pull in [-1.0, 1.0] {
                let mut source = Mesh::vertical_relief_panel(2.0, 2.0, 0.2, 4, 4);
                source.vertices[12].position[2] = 0.06;
                let [u, v, h] = axes(plane);
                for vertex in &mut source.vertices {
                    let [x, y, z] = vertex.position;
                    vertex.position[u] = x;
                    vertex.position[v] = y;
                    vertex.position[h] = pull * z;
                }
                if (plane == ReferencePlane::XZ) != (pull < 0.0) {
                    for triangle in source.indices.chunks_exact_mut(3) { triangle.swap(1, 2); }
                }
                let source = Mesh::new(source.vertices, source.indices);
                let params = EraseParams {
                    region: EraseRegion::Circle { center: [0.0; 2], radius: 0.75 },
                    plane, pull_direction: pull, feather_width: 0.5,
                    base_height: Some(pull * 0.1), ..Default::default()
                };
                let (inward, diagnostics) = erase_region(&source, &params);
                assert!(diagnostics.affected_vertices > 0);
                assert_eq!(inward.vertices[12].position, source.vertices[12].position);
                let expected = (source.vertices[13].position[h] + pull * 0.1) * 0.5;
                assert!((inward.vertices[13].position[h] - expected).abs() < 1e-6);
                for (before, after) in source.vertices.iter().zip(&inward.vertices) {
                    if pull * (before.position[h] - pull * 0.1) <= 0.0 {
                        assert_eq!(after.position, before.position);
                    }
                }
                crate::tests::assert_watertight(&inward);
                let (all, _) = erase_region(&source, &EraseParams { direction: EraseDirection::FlattenAll, ..params });
                assert_eq!(all.vertices[12].position[h], pull * 0.1);
                for index in 25..source.vertices.len() { assert_eq!(all.vertices[index].position, source.vertices[index].position); }
                crate::tests::assert_watertight(&all);
            }
        }
    }
}
