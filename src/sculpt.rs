//! Compact 3D brush strokes with shared motion across coincident mesh seams.

use std::collections::HashMap;

use crate::{Mesh, ReferencePlane};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum BrushFalloff {
    #[default]
    Smoothstep,
    /// A Gaussian normalized to one at the center and zero at the radius.
    Gaussian,
    Linear,
    /// Constant center followed by smoothstep. One gives a hard, flat brush.
    FlatTop { inner_ratio: f32 },
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum BrushDirection {
    #[default]
    SurfaceNormal,
    /// Positive height axis: XY -> +Z, XZ -> +Y, YZ -> +X.
    PlaneNormal(ReferencePlane),
    /// Normalized before use; must be finite and nonzero.
    Custom([f32; 3]),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BrushStroke {
    pub center: [f32; 3],
    pub radius: f32,
    /// Signed distance at full brush strength, in mesh coordinate units.
    pub strength: f32,
    pub falloff: BrushFalloff,
    pub direction: BrushDirection,
    pub crease_angle_deg: f32,
}

impl Default for BrushStroke {
    fn default() -> Self {
        Self {
            center: [0.0; 3], radius: 1.0, strength: 0.1,
            falloff: BrushFalloff::Smoothstep, direction: BrushDirection::SurfaceNormal,
            crease_angle_deg: 35.0,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SculptDiagnostics {
    /// Source vertex indices whose FINAL position differs from the sequence input.
    /// Crease copies appended during final normal reconstruction are not counted.
    pub affected_vertices: usize,
    /// Maximum Euclidean NET displacement from the sequence input, not path length.
    pub max_displacement: f32,
}

impl BrushStroke {
    pub fn validation_error(&self) -> Option<&'static str> {
        if !self.center.iter().all(|value| value.is_finite()) {
            return Some("brush center must be finite");
        }
        if !self.radius.is_finite() || self.radius <= 0.0 {
            return Some("brush radius must be positive and finite");
        }
        if !self.strength.is_finite() { return Some("brush strength must be finite"); }
        if !self.crease_angle_deg.is_finite() || !(0.0..=180.0).contains(&self.crease_angle_deg) {
            return Some("crease angle must be within [0, 180] degrees");
        }
        if let BrushFalloff::FlatTop { inner_ratio } = self.falloff {
            if !inner_ratio.is_finite() || !(0.0..=1.0).contains(&inner_ratio) {
                return Some("flat-top inner ratio must be within [0, 1]");
            }
        }
        if let BrushDirection::Custom(direction) = self.direction {
            if !direction.iter().all(|value| value.is_finite()) || normalized(direction.map(f64::from)).is_none() {
                return Some("custom brush direction must be finite and nonzero");
            }
        }
        None
    }

    pub fn validate(&self) {
        if let Some(message) = self.validation_error() { panic!("{message}"); }
    }
}

/// Apply one stroke; see apply_brush_strokes for seam, normal and validation rules.
pub fn apply_brush_stroke(mesh: &Mesh, stroke: &BrushStroke) -> (Mesh, SculptDiagnostics) {
    apply_brush_strokes(mesh, std::slice::from_ref(stroke))
}

/// Apply strokes in order in CURRENT 3D mesh coordinates.
///
/// The boundary and exterior of each sphere retain their positions and UVs.
/// Shading normals are reconstructed globally, so an exterior vertex adjacent
/// to a moved triangle can receive an updated normal. No triangles are removed.
/// Coincident normal/UV seam copies receive identical motion and remain closed.
/// Large strokes can still fold or self-intersect the surface; this is not a
/// remesher or collision solver.
///
/// SurfaceNormal uses each supplied normal, normalized, on the initial mesh.
/// At coincident positions, normalized supplied normals are averaged to obtain
/// one shared displacement direction. A cancelling/zero aggregate falls back
/// to area-weighted geometric normals, then +Z for degenerate/unindexed points.
/// After geometry changes, subsequent normal strokes refresh unsplit geometric
/// normals. Crease-aware reconstruction happens exactly once at the end, using
/// the LAST stroke's crease angle. An empty sequence returns an unchanged clone.
///
/// All strokes and finite vertex attributes are validated before processing.
/// Malformed triangles, invalid parameters, or coordinates/displacement that
/// cannot fit f32 panic with a descriptive message instead of returning NaNs.
pub fn apply_brush_strokes(mesh: &Mesh, strokes: &[BrushStroke]) -> (Mesh, SculptDiagnostics) {
    for stroke in strokes { stroke.validate(); }
    assert!(mesh.indices.len() % 3 == 0, "indices must describe triangles");
    assert!(mesh.indices.iter().all(|&i| (i as usize) < mesh.vertices.len()), "invalid mesh index");
    assert!(mesh.vertices.iter().all(|vertex| {
        vertex.position.iter().chain(vertex.normal.iter()).chain(vertex.uv.iter()).all(|value| value.is_finite())
    }), "brush input vertex attributes must be finite");
    assert!(mesh.bounds_min.iter().chain(mesh.bounds_max.iter()).all(|value| value.is_finite()),
        "brush input bounds must be finite");
    let Some(last) = strokes.last() else { return (mesh.clone(), SculptDiagnostics::default()); };
    let mut result = Mesh::new(mesh.vertices.clone(), mesh.indices.clone());
    let mut normals_dirty = false;
    for stroke in strokes {
        if stroke.strength == 0.0 { continue; }
        let uniform_direction = match stroke.direction {
            BrushDirection::SurfaceNormal => None,
            BrushDirection::Custom(direction) => normalized(direction.map(f64::from)),
            BrushDirection::PlaneNormal(plane) => {
                let plane = if plane == ReferencePlane::AutoThinAxis { result.detect_reference_plane() } else { plane };
                Some(match plane {
                    ReferencePlane::XY => [0.0, 0.0, 1.0],
                    ReferencePlane::XZ => [0.0, 1.0, 0.0],
                    ReferencePlane::YZ => [1.0, 0.0, 0.0],
                    ReferencePlane::AutoThinAxis => unreachable!(),
                })
            }
        };
        let normals = if uniform_direction.is_none() {
            if normals_dirty {
                result.recompute_normals();
                normals_dirty = false;
            }
            shared_normals(&result)
        } else { HashMap::new() };
        for vertex in &mut result.vertices {
            let before = vertex.position;
            let delta = [f64::from(before[0]) - f64::from(stroke.center[0]),
                f64::from(before[1]) - f64::from(stroke.center[1]),
                f64::from(before[2]) - f64::from(stroke.center[2])];
            let distance = delta[0].hypot(delta[1]).hypot(delta[2]);
            if distance >= f64::from(stroke.radius) { continue; }
            let weight = weight(stroke.falloff, distance / f64::from(stroke.radius));
            let direction = uniform_direction.unwrap_or_else(|| normals[&position_key(before)]);
            let amount = f64::from(stroke.strength) * weight;
            let after = [
                (f64::from(before[0]) + amount * direction[0]) as f32,
                (f64::from(before[1]) + amount * direction[1]) as f32,
                (f64::from(before[2]) + amount * direction[2]) as f32,
            ];
            assert!(after.iter().all(|value| value.is_finite()), "sculpted positions must fit f32");
            normals_dirty |= after != before;
            vertex.position = after;
        }
        // Move the buffers, without allocating another mesh, to refresh bounds.
        result = Mesh::new(result.vertices, result.indices);
    }
    let mut diagnostics = SculptDiagnostics::default();
    let mut maximum = 0.0_f64;
    for (before, after) in mesh.vertices.iter().zip(&result.vertices) {
        if before.position != after.position {
            diagnostics.affected_vertices += 1;
            let delta = [f64::from(after.position[0]) - f64::from(before.position[0]),
                f64::from(after.position[1]) - f64::from(before.position[1]),
                f64::from(after.position[2]) - f64::from(before.position[2])];
            maximum = maximum.max(delta[0].hypot(delta[1]).hypot(delta[2]));
        }
    }
    diagnostics.max_displacement = maximum as f32;
    assert!(diagnostics.max_displacement.is_finite(), "sculpt displacement must fit f32");
    result.recompute_normals_with_crease(last.crease_angle_deg);
    (result, diagnostics)
}

fn position_key(position: [f32; 3]) -> [u32; 3] {
    position.map(|value| if value == 0.0 { 0 } else { value.to_bits() })
}

fn normalized(vector: [f64; 3]) -> Option<[f64; 3]> {
    let length = vector[0].hypot(vector[1]).hypot(vector[2]);
    if length > 0.0 && length.is_finite() { Some(vector.map(|v| v / length)) } else { None }
}

fn shared_normals(mesh: &Mesh) -> HashMap<[u32; 3], [f64; 3]> {
    let mut normals = HashMap::<[u32; 3], [f64; 3]>::new();
    for vertex in &mesh.vertices {
        let sum = normals.entry(position_key(vertex.position)).or_insert([0.0; 3]);
        if let Some(normal) = normalized(vertex.normal.map(f64::from)) {
            for axis in 0..3 { sum[axis] += normal[axis]; }
        }
    }
    if normals.values().any(|&normal| normalized(normal).is_none()) {
        let mut geometric = HashMap::<[u32; 3], [f64; 3]>::new();
        for triangle in mesh.indices.chunks_exact(3) {
            let [a, b, c] = [triangle[0], triangle[1], triangle[2]]
                .map(|index| mesh.vertices[index as usize].position.map(f64::from));
            let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            let normal = [ab[1] * ac[2] - ab[2] * ac[1], ab[2] * ac[0] - ab[0] * ac[2], ab[0] * ac[1] - ab[1] * ac[0]];
            for &index in triangle {
                let key = position_key(mesh.vertices[index as usize].position);
                let sum = geometric.entry(key).or_insert([0.0; 3]);
                for axis in 0..3 { sum[axis] += normal[axis]; }
            }
        }
        for (key, normal) in &mut normals {
            if normalized(*normal).is_none() { *normal = geometric.get(key).copied().unwrap_or([0.0, 0.0, 1.0]); }
        }
    }
    for normal in normals.values_mut() { *normal = normalized(*normal).unwrap_or([0.0, 0.0, 1.0]); }
    normals
}

fn weight(falloff: BrushFalloff, distance: f64) -> f64 {
    let smooth = |t: f64| 1.0 - t * t * (3.0 - 2.0 * t);
    match falloff {
        BrushFalloff::Smoothstep => smooth(distance),
        BrushFalloff::Gaussian => {
            let edge = (-4.0_f64).exp();
            ((-4.0 * distance * distance).exp() - edge) / (1.0 - edge)
        }
        BrushFalloff::Linear => 1.0 - distance,
        BrushFalloff::FlatTop { inner_ratio } => {
            let inner = f64::from(inner_ratio);
            if distance <= inner { 1.0 } else { smooth((distance - inner) / (1.0 - inner)) }
        }
    }.clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn brush_raises_and_indents_inside_only_and_retains_closed_panel() {
        let panel = Mesh::vertical_relief_panel(2.0, 2.0, 0.2, 4, 4);
        let center = panel.vertices[12].position;
        for falloff in [BrushFalloff::Smoothstep, BrushFalloff::Gaussian,
            BrushFalloff::Linear, BrushFalloff::FlatTop { inner_ratio: 0.4 }]
        {
            for strength in [-0.025, 0.025] {
                for direction in [BrushDirection::PlaneNormal(ReferencePlane::XY), BrushDirection::Custom([0.0, 0.0, 5.0])] {
                    let stroke = BrushStroke { center, radius: 0.8, strength, falloff, direction, ..Default::default() };
                    let (sculpted, diagnostics) = apply_brush_stroke(&panel, &stroke);
                    assert!((sculpted.vertices[12].position[2] - center[2] - strength).abs() < 1e-6);
                    assert!(diagnostics.affected_vertices > 0);
                    assert!((diagnostics.max_displacement - strength.abs()).abs() < 1e-6);
                    for (before, after) in panel.vertices.iter().zip(&sculpted.vertices) {
                        let p = before.position;
                        let distance = (f64::from(p[0] - center[0])).hypot(f64::from(p[1] - center[1])).hypot(f64::from(p[2] - center[2]));
                        assert_eq!(after.uv, before.uv);
                        if distance >= f64::from(stroke.radius) { assert_eq!(after.position, before.position); }
                    }
                    crate::tests::assert_watertight(&sculpted);
                }
            }
        }
    }

    #[test]
    fn stroke_sequence_keeps_split_seams_closed_and_outputs_finite() {
        let mut panel = Mesh::vertical_relief_panel(2.0, 2.0, 0.2, 4, 4);
        panel.recompute_normals_with_crease(0.0);
        assert!(panel.vertices.len() > 50);
        let strokes = [
            BrushStroke { center: [-1.0, -1.0, 0.1], radius: 0.8, strength: 0.02,
                falloff: BrushFalloff::Gaussian, ..Default::default() },
            BrushStroke { center: [0.0, 0.2, 0.125], radius: 0.7, strength: -0.015,
                direction: BrushDirection::PlaneNormal(ReferencePlane::XZ), falloff: BrushFalloff::Linear, ..Default::default() },
            BrushStroke { center: [0.3, 0.0, 0.125], radius: 0.75, strength: 0.02,
                direction: BrushDirection::Custom([1.0, 1.0, 2.0]), falloff: BrushFalloff::FlatTop { inner_ratio: 0.3 }, ..Default::default() },
            BrushStroke { center: [0.0, 0.0, 0.125], radius: 0.65, strength: -0.01,
                crease_angle_deg: 60.0, ..Default::default() },
        ];
        let (sculpted, diagnostics) = apply_brush_strokes(&panel, &strokes);
        assert!(diagnostics.affected_vertices > 0 && diagnostics.affected_vertices <= panel.vertices.len());
        assert!(diagnostics.max_displacement > 0.0 && diagnostics.max_displacement.is_finite());
        assert!(sculpted.vertices.iter().all(|vertex| vertex.position.iter().chain(vertex.normal.iter())
            .chain(vertex.uv.iter()).all(|value| value.is_finite())));
        let mut seams = HashMap::<[u32; 3], [f32; 3]>::new();
        for (before, after) in panel.vertices.iter().zip(&sculpted.vertices) {
            let shared = seams.entry(position_key(before.position)).or_insert(after.position);
            assert_eq!(*shared, after.position);
        }
        crate::tests::assert_watertight(&sculpted);
        let (unchanged, diagnostics) = apply_brush_strokes(&panel, &[]);
        assert_eq!(unchanged, panel);
        assert_eq!(diagnostics, SculptDiagnostics::default());
        // A supplied nonunit normal retains its direction on an unindexed input.
        let point = Mesh::new(vec![crate::Vertex { position: [0.0; 3], normal: [0.0, 2.0, 0.0], uv: [0.0; 2] }], vec![]);
        let (raised, _) = apply_brush_stroke(&point, &BrushStroke { strength: 0.1, ..Default::default() });
        assert_eq!(raised.vertices[0].position, [0.0, 0.1, 0.0]);
    }
}
