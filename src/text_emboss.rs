//! Dependency-free stroke lettering, projected SDF stamping and text solids.

use std::collections::HashSet;

use crate::{Mesh, ReferencePlane};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TextAlign {
    Left,
    #[default]
    Center,
    Right,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TextStampParams {
    pub text: String,
    /// Horizontal alignment anchor and vertical cap-height midpoint in U/V.
    pub center: [f32; 2],
    pub plane: ReferencePlane,
    pub pull_direction: f32,
    pub letter_height: f32,
    /// Full width of each capsule stroke, in model units.
    pub stroke_width: f32,
    /// Extra advance between characters, relative to letter_height.
    pub letter_spacing: f32,
    /// Positive embosses, negative debosses, in the outward plane direction.
    pub depth: f32,
    /// Smoothstep transition measured inward from the capsule boundary.
    pub bevel_width: f32,
    pub rotation_deg: f32,
    pub align: TextAlign,
    pub crease_angle_deg: f32,
}

impl Default for TextStampParams {
    fn default() -> Self {
        Self {
            text: String::from("TEXT"), center: [0.0; 2], plane: ReferencePlane::AutoThinAxis,
            pull_direction: 1.0, letter_height: 1.0, stroke_width: 0.1,
            letter_spacing: 0.25, depth: 0.1, bevel_width: 0.02,
            rotation_deg: 0.0, align: TextAlign::Center, crease_angle_deg: 35.0,
        }
    }
}

impl TextStampParams {
    pub fn validation_error(&self) -> Option<&'static str> {
        if !self.center.iter().all(|value| value.is_finite()) { return Some("text center must be finite"); }
        if self.pull_direction != 1.0 && self.pull_direction != -1.0 { return Some("pull direction must be +1 or -1"); }
        if !self.letter_height.is_finite() || self.letter_height <= 0.0 { return Some("letter height must be finite and positive"); }
        if !self.stroke_width.is_finite() || self.stroke_width <= 0.0 { return Some("stroke width must be finite and positive"); }
        if !self.letter_spacing.is_finite() || self.letter_spacing < 0.0 { return Some("letter spacing must be finite and nonnegative"); }
        if !self.depth.is_finite() { return Some("text depth must be finite"); }
        if !self.bevel_width.is_finite() || self.bevel_width < 0.0 { return Some("bevel width must be finite and nonnegative"); }
        if !self.rotation_deg.is_finite() { return Some("text rotation must be finite"); }
        if !self.crease_angle_deg.is_finite() || !(0.0..=180.0).contains(&self.crease_angle_deg) {
            return Some("crease angle must be within [0, 180] degrees");
        }
        if !self.text.chars().all(|character| glyph_strokes(character.to_ascii_uppercase()).is_some()) {
            return Some("text supports only ASCII A-Z, a-z, 0-9, space, and - . / : _");
        }
        None
    }

    pub fn validate(&self) {
        if let Some(message) = self.validation_error() { panic!("{message}"); }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TextStampDiagnostics {
    /// Changed source vertices, before any crease-related duplication.
    pub affected_vertices: usize,
    /// Rendered non-space characters. Lowercase is rendered as uppercase.
    pub glyph_count: usize,
    pub max_displacement: f32,
}

/// Stamp the union of built-in stroke capsules onto the outward-facing surface.
///
/// Each capsule distance is evaluated analytically in the chosen U/V plane.
/// Inside the strokes, smoothstep over bevel_width controls signed depth;
/// a zero bevel uses full depth everywhere strictly inside. Glyph intersections
/// combine by minimum capsule distance, so overlapping strokes do not add depth.
/// The transition has zero slope at its outer edge and full-depth boundary.
///
/// Displacement follows the selected plane normal, so this is also suitable for
/// curved height-field surfaces. Outward facing is derived from triangle winding;
/// the reverse-facing backing stays fixed. Coincident seam copies share that
/// decision. Unindexed inputs treat all points as facing. Outside/boundary
/// positions and UVs stay fixed; reconstructed normals can change nearby shading.
/// No triangles are added: sufficiently sampled input is needed to resolve text.
/// Large depths can cross the backing; no collision or intersection repair is done.
///
/// Invalid parameters, nonfinite attributes, malformed triangles or unrepresentable
/// output positions panic. An empty/space-only string or zero depth is a no-op.
pub fn stamp_text_sdf(mesh: &Mesh, params: &TextStampParams) -> (Mesh, TextStampDiagnostics) {
    params.validate();
    validate_text_mesh(mesh);
    let layout = layout_text(params);
    let mut diagnostics = TextStampDiagnostics { glyph_count: layout.glyph_count, ..Default::default() };
    if layout.glyphs.is_empty() || params.depth == 0.0 { return (mesh.clone(), diagnostics); }
    let plane = match params.plane {
        ReferencePlane::AutoThinAxis => mesh.detect_reference_plane(),
        plane => plane,
    };
    let [u, v, h] = text_axes(plane);
    let facing = text_facing_positions(mesh, h, f64::from(params.pull_direction));
    let mut vertices = mesh.vertices.clone();
    let radius = f64::from(params.stroke_width) * 0.5;
    let mut maximum = 0.0_f64;
    for vertex in &mut vertices {
        if !mesh.indices.is_empty() && !facing.contains(&text_position_key(vertex.position)) { continue; }
        let point = [f64::from(vertex.position[u]), f64::from(vertex.position[v])];
        let distance = text_distance(&layout, point, radius);
        if distance >= 0.0 { continue; }
        let t = if params.bevel_width == 0.0 { 1.0 }
            else { (-distance / f64::from(params.bevel_width)).min(1.0) };
        let weight = t * t * (3.0 - 2.0 * t);
        let before = vertex.position[h];
        let after = (f64::from(before) + f64::from(params.depth) * f64::from(params.pull_direction) * weight) as f32;
        assert!(after.is_finite(), "text displacement must fit finite f32 coordinates");
        if after != before {
            vertex.position[h] = after;
            diagnostics.affected_vertices += 1;
            maximum = maximum.max((f64::from(after) - f64::from(before)).abs());
        }
    }
    diagnostics.max_displacement = maximum as f32;
    assert!(diagnostics.max_displacement.is_finite(), "text displacement must fit f32");
    if diagnostics.affected_vertices == 0 { return (mesh.clone(), diagnostics); }
    let mut result = Mesh::new(vertices, mesh.indices.clone());
    result.recompute_normals_with_crease(params.crease_angle_deg);
    (result, diagnostics)
}

fn validate_text_mesh(mesh: &Mesh) {
    assert!(mesh.indices.len() % 3 == 0, "indices must describe triangles");
    assert!(mesh.indices.iter().all(|&index| (index as usize) < mesh.vertices.len()), "invalid mesh index");
    assert!(mesh.vertices.iter().all(|vertex| vertex.position.iter().chain(vertex.normal.iter())
        .chain(vertex.uv.iter()).all(|value| value.is_finite())), "text input vertex attributes must be finite");
    assert!(mesh.bounds_min.iter().chain(mesh.bounds_max.iter()).all(|value| value.is_finite()), "text input bounds must be finite");
}

fn text_axes(plane: ReferencePlane) -> [usize; 3] {
    match plane {
        ReferencePlane::XY => [0, 1, 2], ReferencePlane::XZ => [0, 2, 1],
        ReferencePlane::YZ => [1, 2, 0], ReferencePlane::AutoThinAxis => unreachable!(),
    }
}

fn text_position_key(position: [f32; 3]) -> [u32; 3] {
    position.map(|value| if value == 0.0 { 0 } else { value.to_bits() })
}

fn text_facing_positions(mesh: &Mesh, height: usize, pull: f64) -> HashSet<[u32; 3]> {
    let mut result = HashSet::new();
    let u = (height + 1) % 3;
    let v = (height + 2) % 3;
    for triangle in mesh.indices.chunks_exact(3) {
        let [a, b, c] = [triangle[0], triangle[1], triangle[2]]
            .map(|index| mesh.vertices[index as usize].position.map(f64::from));
        let component = (b[u] - a[u]) * (c[v] - a[v]) - (b[v] - a[v]) * (c[u] - a[u]);
        if pull * component > 0.0 {
            for &index in triangle { result.insert(text_position_key(mesh.vertices[index as usize].position)); }
        }
    }
    result
}

#[derive(Clone, Copy)]
struct TextSegment { a: [f64; 2], b: [f64; 2] }

struct LaidOutGlyph {
    segments: Vec<TextSegment>,
    bounds_min: [f64; 2],
    bounds_max: [f64; 2],
}

struct TextLayout { glyphs: Vec<LaidOutGlyph>, glyph_count: usize }

// A monospaced 4x6 centerline box. Alignment includes end caps and whitespace
// advances; the vertical anchor is the center of the nominal cap-height box.
fn layout_text(params: &TextStampParams) -> TextLayout {
    let count = params.text.chars().count();
    if count == 0 { return TextLayout { glyphs: Vec::new(), glyph_count: 0 }; }
    let height = f64::from(params.letter_height);
    let unit = height / 6.0;
    let width = 4.0 * unit;
    let gap = height * f64::from(params.letter_spacing);
    let radius = f64::from(params.stroke_width) * 0.5;
    let advance_width = count as f64 * width + (count - 1) as f64 * gap;
    let shift = match params.align {
        TextAlign::Left => radius, TextAlign::Center => -advance_width * 0.5,
        TextAlign::Right => -advance_width - radius,
    };
    let (sin, cos) = f64::from(params.rotation_deg).rem_euclid(360.0).to_radians().sin_cos();
    let mut glyphs = Vec::new();
    for (index, character) in params.text.chars().enumerate() {
        let strokes = glyph_strokes(character.to_ascii_uppercase()).expect("text must be validated before layout");
        if strokes.is_empty() { continue; }
        let start = shift + index as f64 * (width + gap);
        let transform = |point: [u8; 2]| {
            let x = start + f64::from(point[0]) * unit;
            let y = f64::from(point[1]) * unit - height * 0.5;
            [f64::from(params.center[0]) + cos * x - sin * y,
             f64::from(params.center[1]) + sin * x + cos * y]
        };
        let mut bounds_min = [f64::INFINITY; 2];
        let mut bounds_max = [f64::NEG_INFINITY; 2];
        let segments = strokes.iter().map(|stroke| {
            let a = transform([stroke[0], stroke[1]]);
            let b = transform([stroke[2], stroke[3]]);
            for point in [a, b] { for axis in 0..2 {
                bounds_min[axis] = bounds_min[axis].min(point[axis] - radius);
                bounds_max[axis] = bounds_max[axis].max(point[axis] + radius);
            } }
            TextSegment { a, b }
        }).collect();
        glyphs.push(LaidOutGlyph { segments, bounds_min, bounds_max });
    }
    TextLayout { glyph_count: glyphs.len(), glyphs }
}

fn capsule_distance(point: [f64; 2], segment: TextSegment, radius: f64) -> f64 {
    let edge = [segment.b[0] - segment.a[0], segment.b[1] - segment.a[1]];
    let delta = [point[0] - segment.a[0], point[1] - segment.a[1]];
    let squared = edge[0] * edge[0] + edge[1] * edge[1];
    let t = if squared == 0.0 { 0.0 }
        else { ((delta[0] * edge[0] + delta[1] * edge[1]) / squared).clamp(0.0, 1.0) };
    (delta[0] - t * edge[0]).hypot(delta[1] - t * edge[1]) - radius
}

fn text_distance(layout: &TextLayout, point: [f64; 2], radius: f64) -> f64 {
    let mut distance = f64::INFINITY;
    for glyph in &layout.glyphs {
        // The enclosing box gives a signed lower bound. It cheaply rejects
        // distant glyphs without replacing positive capsule distances by infinity,
        // which is important when a contour/extrusion interpolates boundary cuts.
        let q: [f64; 2] = std::array::from_fn(|axis| {
            let center = (glyph.bounds_min[axis] + glyph.bounds_max[axis]) * 0.5;
            (point[axis] - center).abs() - (glyph.bounds_max[axis] - glyph.bounds_min[axis]) * 0.5
        });
        let lower_bound = q[0].max(0.0).hypot(q[1].max(0.0)) + q[0].max(q[1]).min(0.0);
        if lower_bound >= distance { continue; }
        for &segment in &glyph.segments { distance = distance.min(capsule_distance(point, segment, radius)); }
    }
    distance
}

// Integer stroke endpoints make the built-in vector alphabet compact and exact.
// Curves are intentionally represented by short polylines; every segment is
// rendered as a round-ended capsule. Zero-length segments produce punctuation dots.
fn glyph_strokes(character: char) -> Option<&'static [[u8; 4]]> {
    Some(match character {
        'A' => &[[0,0,2,6],[2,6,4,0],[1,3,3,3]],
        'B' => &[[0,0,0,6],[0,6,3,6],[3,6,4,5],[4,5,4,4],[4,4,3,3],[3,3,0,3],[3,3,4,2],[4,2,4,1],[4,1,3,0],[3,0,0,0]],
        'C' => &[[4,5,3,6],[3,6,1,6],[1,6,0,5],[0,5,0,1],[0,1,1,0],[1,0,3,0],[3,0,4,1]],
        'D' => &[[0,0,0,6],[0,6,2,6],[2,6,4,4],[4,4,4,2],[4,2,2,0],[2,0,0,0]],
        'E' => &[[0,0,0,6],[0,6,4,6],[0,3,3,3],[0,0,4,0]],
        'F' => &[[0,0,0,6],[0,6,4,6],[0,3,3,3]],
        'G' => &[[4,5,3,6],[3,6,1,6],[1,6,0,5],[0,5,0,1],[0,1,1,0],[1,0,3,0],[3,0,4,1],[4,1,4,3],[4,3,2,3]],
        'H' => &[[0,0,0,6],[4,0,4,6],[0,3,4,3]],
        'I' => &[[0,6,4,6],[2,6,2,0],[0,0,4,0]],
        'J' => &[[0,6,4,6],[4,6,4,1],[4,1,3,0],[3,0,1,0],[1,0,0,1],[0,1,0,2]],
        'K' => &[[0,0,0,6],[0,3,4,6],[0,3,4,0]],
        'L' => &[[0,6,0,0],[0,0,4,0]],
        'M' => &[[0,0,0,6],[0,6,2,3],[2,3,4,6],[4,6,4,0]],
        'N' => &[[0,0,0,6],[0,6,4,0],[4,0,4,6]],
        'O' | '0' => &[[1,0,3,0],[3,0,4,1],[4,1,4,5],[4,5,3,6],[3,6,1,6],[1,6,0,5],[0,5,0,1],[0,1,1,0]],
        'P' => &[[0,0,0,6],[0,6,3,6],[3,6,4,5],[4,5,4,4],[4,4,3,3],[3,3,0,3]],
        'Q' => &[[1,0,3,0],[3,0,4,1],[4,1,4,5],[4,5,3,6],[3,6,1,6],[1,6,0,5],[0,5,0,1],[0,1,1,0],[2,2,4,0]],
        'R' => &[[0,0,0,6],[0,6,3,6],[3,6,4,5],[4,5,4,4],[4,4,3,3],[3,3,0,3],[2,3,4,0]],
        'S' | '5' => &[[4,6,0,6],[0,6,0,3],[0,3,3,3],[3,3,4,2],[4,2,4,1],[4,1,3,0],[3,0,0,0]],
        'T' => &[[0,6,4,6],[2,6,2,0]],
        'U' => &[[0,6,0,1],[0,1,1,0],[1,0,3,0],[3,0,4,1],[4,1,4,6]],
        'V' => &[[0,6,2,0],[2,0,4,6]],
        'W' => &[[0,6,1,0],[1,0,2,3],[2,3,3,0],[3,0,4,6]],
        'X' => &[[0,0,4,6],[0,6,4,0]],
        'Y' => &[[0,6,2,3],[4,6,2,3],[2,3,2,0]],
        'Z' | '2' => &[[0,6,4,6],[4,6,0,0],[0,0,4,0]],
        '1' => &[[0,4,2,6],[2,6,2,0],[0,0,4,0]],
        '3' => &[[0,6,3,6],[3,6,4,5],[4,5,4,1],[4,1,3,0],[3,0,0,0],[1,3,4,3]],
        '4' => &[[0,6,0,3],[0,3,4,3],[4,6,4,0]],
        '6' => &[[4,6,1,6],[1,6,0,5],[0,5,0,1],[0,1,1,0],[1,0,3,0],[3,0,4,1],[4,1,4,2],[4,2,3,3],[3,3,0,3]],
        '7' => &[[0,6,4,6],[4,6,1,0]],
        '8' => &[[1,0,3,0],[3,0,4,1],[4,1,4,5],[4,5,3,6],[3,6,1,6],[1,6,0,5],[0,5,0,1],[0,1,1,0],[0,3,4,3]],
        '9' => &[[4,0,4,5],[4,5,3,6],[3,6,1,6],[1,6,0,5],[0,5,0,4],[0,4,1,3],[1,3,4,3]],
        '-' => &[[0,3,4,3]], '.' => &[[2,0,2,0]], '/' => &[[0,0,4,6]],
        ':' => &[[2,2,2,2],[2,4,2,4]], '_' => &[[0,0,4,0]],
        ' ' => &[], _ => return None,
    })
}

#[cfg(test)]
mod stamp_tests {
    use super::*;

    #[test]
    fn hi_emboss_and_deboss_keep_exterior_backing_and_closed_panel() {
        let panel = Mesh::vertical_relief_panel(3.0, 2.0, 0.2, 24, 16);
        let side = panel.vertices.len() / 2;
        for depth in [-0.025, 0.025] {
            let params = TextStampParams { text: String::from("HI"), plane: ReferencePlane::XY,
                depth, letter_height: 1.0, stroke_width: 0.2, bevel_width: 0.025,
                ..Default::default() };
            let layout = layout_text(&params);
            let (stamped, diagnostics) = stamp_text_sdf(&panel, &params);
            assert_eq!(diagnostics.glyph_count, 2);
            assert!(diagnostics.affected_vertices > 0);
            assert!((diagnostics.max_displacement - depth.abs()).abs() < 1e-6);
            for (index, (before, after)) in panel.vertices.iter().zip(&stamped.vertices).enumerate() {
                let distance = text_distance(&layout, [f64::from(before.position[0]), f64::from(before.position[1])], 0.1);
                assert_eq!(after.uv, before.uv);
                assert_eq!(after.position[0], before.position[0]);
                assert_eq!(after.position[1], before.position[1]);
                if distance >= 0.0 || index >= side {
                    assert_eq!(after.position, before.position);
                } else { assert!((after.position[2] - before.position[2]) * depth >= 0.0); }
            }
            assert!(stamped.vertices.iter().all(|vertex| vertex.position.iter().chain(vertex.normal.iter()).all(|value| value.is_finite())));
            crate::tests::assert_watertight(&stamped);
            let lower = TextStampParams { text: String::from("hi"), ..params.clone() };
            assert_eq!(stamp_text_sdf(&panel, &lower).0, stamped);
        }
        assert!(TextStampParams { text: String::from("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789 -./:_"), ..Default::default() }.validation_error().is_none());
        assert!(TextStampParams { text: String::from("?"), ..Default::default() }.validation_error().is_some());
        let (empty, diagnostics) = stamp_text_sdf(&panel, &TextStampParams { text: String::from("   "), ..Default::default() });
        assert_eq!(empty, panel);
        assert_eq!(diagnostics, TextStampDiagnostics::default());
    }
}

/// Build a closed text solid by extruding the union of the stroke footprints.
///
/// A shared triangulated grid clips the analytic capsule field to a polygonal
/// contour. Its step is at most stroke_width/3 and letter_height/16; holes and
/// stroke joins share one cap mesh, with walls only at the union boundary. There
/// are no overlapping internal stroke prisms and no CSG operations. This is a
/// bounded polygonal approximation, whereas stamping evaluates capsule distances
/// directly at the source vertices. At most 65,536 grid cells are allowed;
/// excessive text length/detail produces a descriptive panic before allocation.
///
/// The base is height zero on the selected plane; the other cap is at
/// depth*pull_direction. AutoThinAxis resolves to XY because there is no input
/// mesh. Caps are flat and walls vertical; bevel_width applies to SDF stamping,
/// not to this standalone extrusion. Empty/space-only text or zero depth returns
/// an empty mesh. Finite f32 coordinates and a noncollapsed contour are required.
pub fn generate_extruded_text_mesh(params: &TextStampParams) -> Mesh {
    params.validate();
    if params.depth == 0.0 { return Mesh::new(Vec::new(), Vec::new()); }
    // Tessellate before rotation so long rotated text does not create a large
    // mostly-empty axis-aligned grid. Alignment still uses the common layout.
    let local = TextStampParams { center: [0.0; 2], rotation_deg: 0.0, ..params.clone() };
    let layout = layout_text(&local);
    if layout.glyphs.is_empty() { return Mesh::new(Vec::new(), Vec::new()); }
    let radius = f64::from(params.stroke_width) * 0.5;
    let step = (f64::from(params.stroke_width) / 3.0).min(f64::from(params.letter_height) / 16.0);
    let mut lower = [f64::INFINITY; 2];
    let mut upper = [f64::NEG_INFINITY; 2];
    for glyph in &layout.glyphs { for axis in 0..2 {
        lower[axis] = lower[axis].min(glyph.bounds_min[axis] - step);
        upper[axis] = upper[axis].max(glyph.bounds_max[axis] + step);
    } }
    let counts: [f64; 2] = std::array::from_fn(|axis| ((upper[axis] - lower[axis]) / step).ceil().max(1.0));
    assert!(counts.iter().all(|count| count.is_finite() && *count <= 65_536.0)
        && counts[0] * counts[1] <= 65_536.0,
        "text extrusion exceeds 65536 grid cells; shorten text or increase stroke width relative to letter height");
    let [nx, ny] = counts.map(|value| value as usize);
    let mut grid = TextGrid { lower, step: [(upper[0] - lower[0]) / nx as f64,
        (upper[1] - lower[1]) / ny as f64], columns: nx + 1, values: Vec::with_capacity((nx + 1) * (ny + 1)) };
    for index in 0..(nx + 1) * (ny + 1) {
        let distance = text_distance(&layout, grid.point(index), radius);
        assert!(distance.is_finite(), "text contour distances must remain finite");
        grid.values.push(distance);
    }
    let mut lookup = std::collections::HashMap::<(usize, usize), u32>::new();
    let mut points = Vec::<[f64; 2]>::new();
    let mut caps = Vec::<u32>::new();
    for y in 0..ny { for x in 0..nx {
        let a = y * grid.columns + x;
        let b = a + 1;
        let c = a + grid.columns;
        for triangle in [[a, b, c + 1], [a, c + 1, c]] {
            clip_text_triangle(triangle, &grid, &mut lookup, &mut points, &mut caps);
        }
    } }
    drop(lookup);
    drop(grid);

    // Quantize shared contour points once, then weld exact f32 coincidences.
    // This also removes sub-ulp slivers at contour/grid intersections.
    let (sin, cos) = f64::from(params.rotation_deg).rem_euclid(360.0).to_radians().sin_cos();
    let mut welded = std::collections::HashMap::<[u32; 2], u32>::new();
    let mut planar = Vec::<[f32; 2]>::new();
    let mut remap = Vec::with_capacity(points.len());
    for p in points {
        let uv = [(f64::from(params.center[0]) + cos * p[0] - sin * p[1]) as f32,
            (f64::from(params.center[1]) + sin * p[0] + cos * p[1]) as f32];
        assert!(uv.iter().all(|value| value.is_finite()), "extruded text positions must fit f32");
        let key = uv.map(|value| if value == 0.0 { 0 } else { value.to_bits() });
        let index = *welded.entry(key).or_insert_with(|| { planar.push(uv); (planar.len() - 1) as u32 });
        remap.push(index);
    }
    drop(welded);
    let mut clean_caps = Vec::with_capacity(caps.len());
    let mut seen = HashSet::new();
    for triangle in caps.chunks_exact(3) {
        let ids = [triangle[0], triangle[1], triangle[2]].map(|i| remap[i as usize]);
        let [a, b, c] = ids.map(|i| planar[i as usize].map(f64::from));
        if text_area(a, b, c) <= 0.0 { continue; }
        let mut key = ids;
        key.sort_unstable();
        if seen.insert(key) { clean_caps.extend_from_slice(&ids); }
    }
    drop(seen);
    drop(caps);
    assert!(!clean_caps.is_empty(), "text extrusion collapses at f32 precision");
    let mut used = vec![false; planar.len()];
    for &index in &clean_caps { used[index as usize] = true; }
    let mut compact = Vec::new();
    remap.clear();
    remap.resize(planar.len(), 0);
    for (index, point) in planar.into_iter().enumerate() {
        if used[index] { remap[index] = compact.len() as u32; compact.push(point); }
    }
    for index in &mut clean_caps { *index = remap[*index as usize]; }

    // A directed cap boundary has exactly one incoming and one outgoing edge
    // per boundary vertex. Reject f32-collapsed point contacts rather than emit
    // a four-face vertical seam that is not a closed manifold.
    let mut edges = std::collections::HashMap::<(u32, u32), (u32, u32, usize, i32)>::new();
    for triangle in clean_caps.chunks_exact(3) {
        for (a, b) in [(triangle[0], triangle[1]), (triangle[1], triangle[2]), (triangle[2], triangle[0])] {
            let entry = edges.entry((a.min(b), a.max(b))).or_insert((a, b, 0, 0));
            entry.2 += 1;
            entry.3 += if a < b { 1 } else { -1 };
        }
    }
    let mut boundary: Vec<(u32, u32)> = Vec::new();
    let mut incidence = vec![[0_usize; 2]; compact.len()];
    for (_, (a, b, count, balance)) in edges {
        assert!(count == 1 || (count == 2 && balance == 0), "text contour becomes nonmanifold at f32 precision");
        if count == 1 { boundary.push((a, b)); incidence[a as usize][1] += 1; incidence[b as usize][0] += 1; }
    }
    assert!(incidence.iter().all(|&degree| degree == [0, 0] || degree == [1, 1]),
        "text contour has a collapsed point contact; increase stroke width or adjust spacing");
    boundary.sort_unstable();
    let plane = match params.plane { ReferencePlane::AutoThinAxis => ReferencePlane::XY, plane => plane };
    let [u, v, h] = text_axes(plane);
    let height = params.depth * params.pull_direction;
    let levels = [height.min(0.0), height.max(0.0)];
    let side = compact.len() as u32;
    let mut vertices = Vec::with_capacity(2 * compact.len());
    for level in levels { for point in &compact {
        let mut position = [0.0; 3];
        position[u] = point[0]; position[v] = point[1]; position[h] = level;
        vertices.push(crate::Vertex { position, normal: [0.0; 3], uv: [0.0; 2] });
    } }
    let mut indices = Vec::with_capacity(clean_caps.len() * 2 + boundary.len() * 6);
    for triangle in clean_caps.chunks_exact(3) {
        let [a, b, c] = [triangle[0], triangle[1], triangle[2]];
        indices.extend_from_slice(&[a, c, b, a + side, b + side, c + side]);
    }
    for (a, b) in boundary { indices.extend_from_slice(&[a, b, b + side, a, b + side, a + side]); }
    if plane == ReferencePlane::XZ { for triangle in indices.chunks_exact_mut(3) { triangle.swap(1, 2); } }
    let mut mesh = Mesh::new(vertices, indices);
    mesh.recompute_normals_with_crease(params.crease_angle_deg);
    mesh
}

struct TextGrid {
    lower: [f64; 2], step: [f64; 2], columns: usize, values: Vec<f64>,
}

impl TextGrid {
    fn point(&self, index: usize) -> [f64; 2] {
        [self.lower[0] + (index % self.columns) as f64 * self.step[0],
         self.lower[1] + (index / self.columns) as f64 * self.step[1]]
    }
}

fn text_area(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

fn text_contour_vertex(a: usize, b: usize, grid: &TextGrid,
    lookup: &mut std::collections::HashMap<(usize, usize), u32>, points: &mut Vec<[f64; 2]>) -> u32
{
    let (a, b) = (a.min(b), a.max(b));
    let t = if a == b { 0.0 } else { grid.values[a] / (grid.values[a] - grid.values[b]) };
    let key = if t <= 0.0 { (a, a) } else if t >= 1.0 { (b, b) } else { (a, b) };
    *lookup.entry(key).or_insert_with(|| {
        let p = grid.point(key.0);
        let q = grid.point(key.1);
        let point = if key.0 == key.1 { p } else { [p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])] };
        points.push(point);
        (points.len() - 1) as u32
    })
}

fn clip_text_triangle(triangle: [usize; 3], grid: &TextGrid,
    lookup: &mut std::collections::HashMap<(usize, usize), u32>, points: &mut Vec<[f64; 2]>, caps: &mut Vec<u32>)
{
    let mut polygon = Vec::with_capacity(4);
    for i in 0..3 {
        let a = triangle[i];
        let b = triangle[(i + 1) % 3];
        if grid.values[a] <= 0.0 { polygon.push(text_contour_vertex(a, a, grid, lookup, points)); }
        if (grid.values[a] < 0.0 && grid.values[b] > 0.0) || (grid.values[a] > 0.0 && grid.values[b] < 0.0) {
            polygon.push(text_contour_vertex(a, b, grid, lookup, points));
        }
    }
    polygon.dedup();
    if polygon.len() > 1 && polygon.first() == polygon.last() { polygon.pop(); }
    for corner in 1..polygon.len().saturating_sub(1) {
        let ids = [polygon[0], polygon[corner], polygon[corner + 1]];
        let [a, b, c] = ids.map(|i| points[i as usize]);
        if text_area(a, b, c) > 0.0 { caps.extend_from_slice(&ids); }
    }
}

#[cfg(test)]
mod extrusion_tests {
    use super::*;

    #[test]
    fn a1_z_extrudes_to_finite_closed_text_with_an_open_a_counter() {
        for (plane, depth, pull_direction) in [(ReferencePlane::XY, 0.12, 1.0),
            (ReferencePlane::XZ, -0.12, 1.0), (ReferencePlane::YZ, 0.12, -1.0)]
        {
            let params = TextStampParams { text: String::from("A1-Z"), stroke_width: 0.16,
                center: [2.0, -1.0], rotation_deg: 17.0, plane, depth, pull_direction, ..Default::default() };
            let mesh = generate_extruded_text_mesh(&params);
            assert!(!mesh.vertices.is_empty() && !mesh.indices.is_empty());
            assert!(mesh.vertices.iter().all(|vertex| vertex.position.iter().chain(vertex.normal.iter())
                .chain(vertex.uv.iter()).all(|value| value.is_finite())));
            crate::tests::assert_watertight(&mesh);
            let [u, v, h] = text_axes(plane);
            let end = depth * pull_direction;
            assert_eq!(mesh.bounds_min[h], end.min(0.0));
            assert_eq!(mesh.bounds_max[h], end.max(0.0));
            let layout = layout_text(&params);
            let apex = layout.glyphs[0].segments[0].b;
            let (sin, cos) = f64::from(params.rotation_deg).to_radians().sin_cos();
            let hole = [apex[0] + 0.38 * sin, apex[1] - 0.38 * cos];
            assert!(text_distance(&layout, hole, 0.08) > 0.0);
            for triangle in mesh.indices.chunks_exact(3) {
                let verts = [triangle[0], triangle[1], triangle[2]].map(|i| mesh.vertices[i as usize]);
                if verts.iter().all(|vertex| vertex.position[h] == mesh.bounds_max[h]) {
                    let p = verts.map(|vertex| [f64::from(vertex.position[u]), f64::from(vertex.position[v])]);
                    let signs = [text_area(p[0], p[1], hole), text_area(p[1], p[2], hole), text_area(p[2], p[0], hole)];
                    assert!(!(signs.iter().all(|&s| s >= 0.0) || signs.iter().all(|&s| s <= 0.0)), "A counter must remain open");
                }
            }
        }
        assert!(generate_extruded_text_mesh(&TextStampParams { depth: 0.0, ..Default::default() }).indices.is_empty());
    }
}
