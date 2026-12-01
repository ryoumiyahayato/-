//! Deterministic, closed gem polyhedra with flat polygon-facet normals.
//!
//! Radius is the circumscribed radius before axis scaling. Polygon facets are
//! triangulated for Mesh storage; their internal diagonals remain visually flat.

use std::collections::HashSet;

use crate::{Mesh, Vertex};

/// Upper bound for configurable rings; generators use linear memory and work.
pub const MAX_GEM_SEGMENTS: u32 = 4096;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GemCutStyle {
    Octahedron,
    Dodecahedron,
    Icosahedron,
    /// Tetrakis hexahedron: 24 congruent triangular facets, not a Platonic solid.
    Faceted24,
    /// Regular equatorial N-gon with two tips at +/-height_ratio before scaling.
    /// This is a bipyramid, with 2*sides triangular facets.
    Pyramid { sides: u32, height_ratio: f32 },
    /// One table, facets crown trapezoids, and facets pavilion triangles.
    /// Heights and table radius are relative to the unnormalized girdle radius.
    BrilliantCut { facets: u32, table_ratio: f32, crown_height: f32, pavilion_depth: f32 },
}

impl Default for GemCutStyle {
    fn default() -> Self {
        Self::BrilliantCut { facets: 8, table_ratio: 0.55, crown_height: 0.2, pavilion_depth: 0.6 }
    }
}

impl GemCutStyle {
    pub fn validation_error(&self) -> Option<&'static str> {
        match *self {
            Self::Pyramid { sides, height_ratio } => {
                if !(3..=MAX_GEM_SEGMENTS).contains(&sides) { return Some("pyramid sides must be within [3, 4096]"); }
                if !height_ratio.is_finite() || height_ratio <= 0.0 { return Some("pyramid height ratio must be finite and positive"); }
            }
            Self::BrilliantCut { facets, table_ratio, crown_height, pavilion_depth } => {
                if !(3..=MAX_GEM_SEGMENTS).contains(&facets) { return Some("brilliant facets must be within [3, 4096]"); }
                if !table_ratio.is_finite() || table_ratio <= 0.0 || table_ratio >= 1.0 {
                    return Some("table ratio must be finite and strictly between 0 and 1");
                }
                if !crown_height.is_finite() || crown_height <= 0.0 || !pavilion_depth.is_finite() || pavilion_depth <= 0.0 {
                    return Some("crown height and pavilion depth must be finite and positive");
                }
            }
            _ => {}
        }
        None
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GemCutParams {
    pub style: GemCutStyle,
    pub center: [f32; 3],
    /// Circumscribed radius before the optional axis scale.
    pub radius: f32,
    /// Fixed-axis rotations applied X, then Y, then Z, about center.
    pub rotation_euler_deg: [f32; 3],
    /// Positive axis scales applied before rotation. Mirroring is not supported.
    pub scale: [f32; 3],
}

impl Default for GemCutParams {
    fn default() -> Self {
        Self { style: GemCutStyle::default(), center: [0.0; 3], radius: 1.0,
            rotation_euler_deg: [0.0; 3], scale: [1.0; 3] }
    }
}

impl GemCutParams {
    pub fn validation_error(&self) -> Option<&'static str> {
        if let Some(error) = self.style.validation_error() { return Some(error); }
        if !self.center.iter().all(|v| v.is_finite()) { return Some("gem center must be finite"); }
        if !self.radius.is_finite() || self.radius <= 0.0 { return Some("gem radius must be finite and positive"); }
        if !self.rotation_euler_deg.iter().all(|v| v.is_finite()) { return Some("gem rotation must be finite"); }
        if !self.scale.iter().all(|v| v.is_finite() && *v > 0.0) { return Some("gem scales must be finite and positive"); }
        None
    }

    pub fn validate(&self) {
        if let Some(error) = self.validation_error() { panic!("{error}"); }
    }
}

/// Generate a closed, outward-wound gem with a separate flat normal per facet.
///
/// Facet/triangle counts: octahedron 8/8, dodecahedron 12/36, icosahedron 20/20,
/// tetrakis hexahedron 24/24, N-sided bipyramid 2N/2N, brilliant (2N+1)/(4N-2).
/// A brilliant table is a single flat N-gon, not N separate facets.
///
/// All canonical vertices fit the unit sphere. Radius, positive axis scales,
/// fixed-axis X/Y/Z rotations and translation are then applied in that order.
/// Thus final distance from center is at most radius*max(scale), within f32
/// rounding. Vertex positions are transformed once and copied into facet splits
/// so shared geometric edges stay exactly coincident. Invalid parameters,
/// overflow or transforms that collapse geometry at f32 precision panic.
pub fn generate_gem_mesh(params: &GemCutParams) -> Mesh {
    try_generate_gem_mesh(params).unwrap_or_else(|error| panic!("{error}"))
}

pub(crate) fn try_generate_gem_mesh(params: &GemCutParams) -> Result<Mesh, &'static str> {
    if let Some(error) = params.validation_error() { return Err(error); }
    let (mut points, mut facets) = canonical_gem(params.style);
    let bound = points.iter().map(|p| length(*p)).fold(0.0_f64, f64::max);
    for point in &mut points { for value in point { *value /= bound; } }
    let rotations = params.rotation_euler_deg.map(|angle| f64::from(angle).rem_euclid(360.0).to_radians().sin_cos());
    let mut seen = HashSet::new();
    let mut transformed = Vec::with_capacity(points.len());
    for point in &points {
        let scaled = std::array::from_fn(|axis| point[axis] * f64::from(params.radius) * f64::from(params.scale[axis]));
        let rotated = rotate(scaled, rotations);
        let position: [f32; 3] = std::array::from_fn(|axis| (rotated[axis] + f64::from(params.center[axis])) as f32);
        if !position.iter().all(|p| p.is_finite()) { return Err("gem positions exceed finite f32 coordinates"); }
        let key = position.map(|value| if value == 0.0 { 0 } else { value.to_bits() });
        if !seen.insert(key) { return Err("gem transform collapses vertices at f32 precision"); }
        transformed.push(position);
    }
    let vertex_count: usize = facets.iter().map(Vec::len).sum();
    let triangle_count: usize = facets.iter().map(|face| face.len() - 2).sum();
    let mut vertices = Vec::with_capacity(vertex_count);
    let mut indices = Vec::with_capacity(triangle_count * 3);
    for face in &mut facets {
        let mut normal = cross(sub(points[face[1]], points[face[0]]), sub(points[face[2]], points[face[0]]));
        if dot(normal, points[face[0]]) < 0.0 {
            face.reverse();
            normal = normal.map(|v| -v);
        }
        let scaled_normal = std::array::from_fn(|axis| normal[axis] / f64::from(params.scale[axis]));
        let rotated_normal = rotate(scaled_normal, rotations);
        let normal_length = length(rotated_normal);
        if normal_length == 0.0 || !normal_length.is_finite() { return Err("gem contains a degenerate facet"); }
        let unit = rotated_normal.map(|v| v / normal_length);
        let start = u32::try_from(vertices.len()).map_err(|_| "too many gem vertices")?;
        for &index in face.iter() {
            vertices.push(Vertex { position: transformed[index], normal: unit.map(|v| v as f32),
                uv: [(0.5 + 0.5 * points[index][0]) as f32, (0.5 + 0.5 * points[index][1]) as f32] });
        }
        for corner in 1..face.len() - 1 {
            let a = transformed[face[0]].map(f64::from);
            let b = transformed[face[corner]].map(f64::from);
            let c = transformed[face[corner + 1]].map(f64::from);
            if dot(cross(sub(b, a), sub(c, a)), unit) <= 0.0 {
                return Err("gem transform collapses or inverts a triangle at f32 precision");
            }
            indices.extend_from_slice(&[start, start + corner as u32, start + corner as u32 + 1]);
        }
    }
    Ok(Mesh::new(vertices, indices))
}

type Polyhedron = (Vec<[f64; 3]>, Vec<Vec<usize>>);

fn canonical_gem(style: GemCutStyle) -> Polyhedron {
    match style {
        GemCutStyle::Octahedron => bipyramid(4, 1.0),
        GemCutStyle::Icosahedron => icosahedron(),
        GemCutStyle::Dodecahedron => {
            let (ico_points, ico_faces) = icosahedron();
            let points: Vec<[f64; 3]> = ico_faces.iter().map(|face| std::array::from_fn(|axis| {
                face.iter().map(|&index| ico_points[index][axis]).sum::<f64>() / 3.0
            })).collect();
            let faces = ico_points.iter().enumerate().map(|(index, &normal)| {
                let mut face: Vec<usize> = ico_faces.iter().enumerate()
                    .filter_map(|(i, face)| face.contains(&index).then_some(i)).collect();
                let center: [f64; 3] = std::array::from_fn(|axis| face.iter().map(|&i| points[i][axis]).sum::<f64>() / face.len() as f64);
                let u = sub(points[face[0]], center);
                let n = normal.map(|value| value / length(normal));
                let v = cross(n, u);
                face.sort_by(|&a, &b| {
                    let pa = sub(points[a], center);
                    let pb = sub(points[b], center);
                    dot(pa, v).atan2(dot(pa, u)).total_cmp(&dot(pb, v).atan2(dot(pb, u)))
                });
                face
            }).collect();
            (points, faces)
        }
        GemCutStyle::Faceted24 => {
            let mut points = Vec::new();
            for x in [-1.0, 1.0] { for y in [-1.0, 1.0] { for z in [-1.0, 1.0] { points.push([x, y, z]); } } }
            let mut faces = Vec::new();
            for axis in 0..3 {
                for sign in [-1.0, 1.0] {
                    let u = (axis + 1) % 3;
                    let v = (axis + 2) % 3;
                    let mut ring: Vec<usize> = (0..8).filter(|&i| points[i][axis] == sign).collect();
                    ring.sort_by(|&a, &b| f64::atan2(points[a][v], points[a][u]).total_cmp(&f64::atan2(points[b][v], points[b][u])));
                    let tip = points.len();
                    let mut point = [0.0; 3];
                    point[axis] = sign * 1.5;
                    points.push(point);
                    for i in 0..4 { faces.push(vec![tip, ring[i], ring[(i + 1) % 4]]); }
                }
            }
            (points, faces)
        }
        GemCutStyle::Pyramid { sides, height_ratio } => bipyramid(sides, f64::from(height_ratio)),
        GemCutStyle::BrilliantCut { facets, table_ratio, crown_height, pavilion_depth } => {
            let mut points = ring(facets);
            let count = facets as usize;
            for i in 0..count {
                points.push([points[i][0] * f64::from(table_ratio), points[i][1] * f64::from(table_ratio), f64::from(crown_height)]);
            }
            let tip = points.len();
            points.push([0.0, 0.0, -f64::from(pavilion_depth)]);
            let mut faces = vec![(count..2 * count).collect()];
            for i in 0..count {
                let next = (i + 1) % count;
                faces.push(vec![i, next, next + count, i + count]);
                faces.push(vec![tip, next, i]);
            }
            (points, faces)
        }
    }
}

fn ring(sides: u32) -> Vec<[f64; 3]> {
    (0..sides).map(|i| {
        let (sin, cos) = (std::f64::consts::TAU * f64::from(i) / f64::from(sides)).sin_cos();
        [cos, sin, 0.0]
    }).collect()
}

fn bipyramid(sides: u32, height: f64) -> Polyhedron {
    let mut points = ring(sides);
    let count = sides as usize;
    points.extend_from_slice(&[[0.0, 0.0, height], [0.0, 0.0, -height]]);
    let mut faces = Vec::with_capacity(2 * count);
    for i in 0..count {
        let next = (i + 1) % count;
        faces.push(vec![count, i, next]);
        faces.push(vec![count + 1, next, i]);
    }
    (points, faces)
}

fn icosahedron() -> Polyhedron {
    let p = (1.0 + 5.0_f64.sqrt()) * 0.5;
    let points = vec![[-1.0, p, 0.0], [1.0, p, 0.0], [-1.0, -p, 0.0], [1.0, -p, 0.0],
        [0.0, -1.0, p], [0.0, 1.0, p], [0.0, -1.0, -p], [0.0, 1.0, -p],
        [p, 0.0, -1.0], [p, 0.0, 1.0], [-p, 0.0, -1.0], [-p, 0.0, 1.0]];
    let faces = [[0,11,5], [0,5,1], [0,1,7], [0,7,10], [0,10,11],
        [1,5,9], [5,11,4], [11,10,2], [10,7,6], [7,1,8],
        [3,9,4], [3,4,2], [3,2,6], [3,6,8], [3,8,9],
        [4,9,5], [2,4,11], [6,2,10], [8,6,7], [9,8,1]];
    (points, faces.into_iter().map(Vec::from).collect())
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] { std::array::from_fn(|i| a[i] - b[i]) }
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn length(p: [f64; 3]) -> f64 { p[0].hypot(p[1]).hypot(p[2]) }
fn rotate(mut p: [f64; 3], rotations: [(f64, f64); 3]) -> [f64; 3] {
    let (sin, cos) = rotations[0];
    p = [p[0], cos * p[1] - sin * p[2], sin * p[1] + cos * p[2]];
    let (sin, cos) = rotations[1];
    p = [cos * p[0] + sin * p[2], p[1], -sin * p[0] + cos * p[2]];
    let (sin, cos) = rotations[2];
    [cos * p[0] - sin * p[1], sin * p[0] + cos * p[1], p[2]]
}

#[cfg(test)]
mod generation_tests {
    use super::*;

    #[test]
    fn all_gem_cuts_are_closed_flat_faceted_and_within_radius() {
        for (style, facets, triangles) in [
            (GemCutStyle::Octahedron, 8, 8), (GemCutStyle::Dodecahedron, 12, 36),
            (GemCutStyle::Icosahedron, 20, 20), (GemCutStyle::Faceted24, 24, 24),
            (GemCutStyle::Pyramid { sides: 5, height_ratio: 1.2 }, 10, 10),
            (GemCutStyle::default(), 17, 30),
        ] {
            let params = GemCutParams { style, center: [2.0, -3.0, 4.0], radius: 2.0,
                rotation_euler_deg: [17.0, -29.0, 43.0], ..Default::default() };
            let mesh = generate_gem_mesh(&params);
            assert_eq!(mesh.indices.len() / 3, triangles);
            crate::tests::assert_watertight(&mesh);
            let normals: HashSet<[u32; 3]> = mesh.vertices.iter().map(|v| v.normal.map(f32::to_bits)).collect();
            assert_eq!(normals.len(), facets);
            let mut largest = 0.0_f64;
            for vertex in &mesh.vertices {
                assert!(vertex.position.iter().chain(vertex.normal.iter()).chain(vertex.uv.iter()).all(|v| v.is_finite()));
                let offset = sub(vertex.position.map(f64::from), params.center.map(f64::from));
                largest = largest.max(length(offset));
                assert!(length(offset) <= 2.0 + 1e-6);
                assert!((length(vertex.normal.map(f64::from)) - 1.0).abs() < 1e-6);
            }
            assert!((largest - 2.0).abs() < 1e-6);
            for tri in mesh.indices.chunks_exact(3) {
                let [a, b, c] = [tri[0], tri[1], tri[2]].map(|i| mesh.vertices[i as usize]);
                assert_eq!(a.normal, b.normal);
                assert_eq!(a.normal, c.normal);
                let area = cross(sub(b.position.map(f64::from), a.position.map(f64::from)), sub(c.position.map(f64::from), a.position.map(f64::from)));
                assert!(dot(area, sub(a.position.map(f64::from), params.center.map(f64::from))) > 0.0);
                assert!(dot(area, a.normal.map(f64::from)) > 0.0);
            }
            let stretched = generate_gem_mesh(&GemCutParams { scale: [0.5, 2.0, 1.5], ..params });
            crate::tests::assert_watertight(&stretched);
            assert!(stretched.vertices.iter().all(|v| length(sub(v.position.map(f64::from), params.center.map(f64::from))) <= 4.0 + 1e-6));
        }
        assert!(try_generate_gem_mesh(&GemCutParams { radius: f32::MIN_POSITIVE, center: [f32::MAX; 3], ..Default::default() }).is_err());
    }
}

/// A spherical selection in world coordinates. Triangle centroids determine
/// membership; every corner of a selected triangle contributes to an auto fit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ReplacementTarget {
    SphereRegion { center: [f32; 3], radius: f32 },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GemReplaceParams {
    pub target: ReplacementTarget,
    pub style: GemCutStyle,
    pub auto_fit: bool,
    pub radius_scale: f32,
    pub rotation_euler_deg: [f32; 3],
}

impl Default for GemReplaceParams {
    fn default() -> Self {
        Self {
            target: ReplacementTarget::SphereRegion { center: [0.0; 3], radius: 1.0 },
            style: GemCutStyle::default(), auto_fit: true, radius_scale: 1.0,
            rotation_euler_deg: [0.0; 3],
        }
    }
}

impl GemReplaceParams {
    pub fn validation_error(&self) -> Option<&'static str> {
        let ReplacementTarget::SphereRegion { center, radius } = self.target;
        if !center.iter().all(|value| value.is_finite()) {
            return Some("replacement center must be finite");
        }
        if !radius.is_finite() || radius <= 0.0 {
            return Some("replacement radius must be finite and positive");
        }
        if !self.radius_scale.is_finite() || self.radius_scale <= 0.0 {
            return Some("radius scale must be finite and positive");
        }
        if !self.rotation_euler_deg.iter().all(|value| value.is_finite()) {
            return Some("replacement rotation must be finite");
        }
        self.style.validation_error()
    }

    pub fn validate(&self) {
        if let Some(message) = self.validation_error() { panic!("{message}"); }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GemReplaceDiagnostics {
    pub removed_triangles: usize,
    pub added_triangles: usize,
    pub fitted_center: [f32; 3],
    /// Unscaled RMS radius of unique matched positions (or the target radius
    /// when auto_fit is false). The generated radius also uses radius_scale.
    pub fitted_radius: f32,
}

/// Replace triangles whose centroids lie inside or on the target sphere.
///
/// Auto fitting uses the centroid and RMS distance of unique exact positions
/// referenced by removed triangles, so UV/normal splits do not bias the fit.
/// This is an equivalent spherical radius, not a least-squares sphere-center fit
/// or a volume estimate. Corners of selected triangles may lie outside the sphere.
/// Retained vertex attributes stay unchanged; unused vertices are compacted out.
/// A selection matching no triangles returns an exact clone, no inserted gem,
/// and the target center/radius in the diagnostics.
///
/// The inserted gem is closed. The complete result stays closed when the removed
/// triangles comprise complete closed components. Partial attached selections
/// can leave holes: this operation does not stitch boundaries or perform a union.
/// Invalid parameters, geometry, collapsed fits or unrepresentable outputs panic;
/// the batch wrapper reports these as per-job errors instead.
pub fn replace_with_gem(mesh: &Mesh, params: &GemReplaceParams) -> (Mesh, GemReplaceDiagnostics) {
    try_replace_with_gem(mesh, params).unwrap_or_else(|message| panic!("{message}"))
}

fn try_replace_with_gem(mesh: &Mesh, params: &GemReplaceParams) -> Result<(Mesh, GemReplaceDiagnostics), &'static str> {
    if let Some(message) = params.validation_error() { return Err(message); }
    if mesh.indices.len() % 3 != 0 { return Err("indices must describe triangles"); }
    if !mesh.indices.iter().all(|&index| (index as usize) < mesh.vertices.len()) {
        return Err("invalid mesh index");
    }
    if !mesh.vertices.iter().all(|vertex| vertex.position.iter().chain(vertex.normal.iter())
        .chain(vertex.uv.iter()).all(|value| value.is_finite()))
    { return Err("mesh vertex attributes must be finite"); }
    if !mesh.bounds_min.iter().chain(mesh.bounds_max.iter()).all(|value| value.is_finite()) {
        return Err("mesh bounds must be finite");
    }
    let ReplacementTarget::SphereRegion { center, radius } = params.target;
    let center64 = center.map(f64::from);
    let mut retained = Vec::with_capacity(mesh.indices.len());
    let mut matched = Vec::<[f64; 3]>::new();
    let mut seen = std::collections::HashSet::<[u32; 3]>::new();
    let mut removed_triangles = 0;
    for triangle in mesh.indices.chunks_exact(3) {
        let positions = [triangle[0], triangle[1], triangle[2]]
            .map(|index| mesh.vertices[index as usize].position.map(f64::from));
        let centroid: [f64; 3] = std::array::from_fn(|axis| {
            (positions[0][axis] + positions[1][axis] + positions[2][axis]) / 3.0
        });
        let delta: [f64; 3] = std::array::from_fn(|axis| centroid[axis] - center64[axis]);
        if delta[0].hypot(delta[1]).hypot(delta[2]) <= f64::from(radius) {
            removed_triangles += 1;
            if params.auto_fit {
                for &index in triangle {
                    let position = mesh.vertices[index as usize].position;
                    let key = position.map(|value| if value == 0.0 { 0 } else { value.to_bits() });
                    if seen.insert(key) { matched.push(position.map(f64::from)); }
                }
            }
        } else { retained.extend_from_slice(triangle); }
    }
    if removed_triangles == 0 {
        return Ok((mesh.clone(), GemReplaceDiagnostics {
            removed_triangles: 0, added_triangles: 0, fitted_center: center, fitted_radius: radius,
        }));
    }
    let (fitted_center, fitted_radius) = if params.auto_fit {
        // Accumulate relative to an actual sample to retain local precision on
        // small objects translated far from the origin.
        let anchor = matched[0];
        let mut offset = [0.0; 3];
        for position in &matched {
            for axis in 0..3 { offset[axis] += position[axis] - anchor[axis]; }
        }
        let count = matched.len() as f64;
        let centroid: [f64; 3] = std::array::from_fn(|axis| anchor[axis] + offset[axis] / count);
        let squared_radius = matched.iter().map(|position| {
            (0..3).map(|axis| (position[axis] - centroid[axis]).powi(2)).sum::<f64>()
        }).sum::<f64>() / count;
        let fitted_center = centroid.map(|value| value as f32);
        let fitted_radius = squared_radius.sqrt() as f32;
        if !fitted_center.iter().all(|value| value.is_finite())
            || !fitted_radius.is_finite() || fitted_radius <= 0.0
        { return Err("matched vertices must define a finite positive fitted radius"); }
        (fitted_center, fitted_radius)
    } else { (center, radius) };
    let generated_radius = (f64::from(fitted_radius) * f64::from(params.radius_scale)) as f32;
    if !generated_radius.is_finite() || generated_radius <= 0.0 {
        return Err("scaled gem radius must be positive and fit f32");
    }
    let gem = try_generate_gem_mesh(&GemCutParams {
        style: params.style, center: fitted_center, radius: generated_radius,
        rotation_euler_deg: params.rotation_euler_deg, scale: [1.0; 3],
    })?;
    let added_triangles = gem.indices.len() / 3;
    let mut used = vec![false; mesh.vertices.len()];
    for &index in &retained { used[index as usize] = true; }
    let retained_count = used.iter().filter(|&&used| used).count();
    let count = retained_count.checked_add(gem.vertices.len()).ok_or("too many replacement vertices")?;
    if count > u32::MAX as usize { return Err("too many replacement vertices"); }
    let mut vertices = Vec::with_capacity(count);
    let mut remap = vec![0_u32; mesh.vertices.len()];
    for (index, vertex) in mesh.vertices.iter().enumerate() {
        if used[index] {
            remap[index] = vertices.len() as u32;
            vertices.push(*vertex);
        }
    }
    for index in &mut retained { *index = remap[*index as usize]; }
    let base = vertices.len() as u32;
    retained.len().checked_add(gem.indices.len()).ok_or("too many replacement indices")?;
    retained.extend(gem.indices.into_iter().map(|index| index + base));
    vertices.extend(gem.vertices);
    Ok((Mesh::new(vertices, retained), GemReplaceDiagnostics {
        removed_triangles, added_triangles, fitted_center, fitted_radius,
    }))
}

#[derive(Clone, Debug)]
pub struct GemReplaceBatchJob {
    pub input_path: std::path::PathBuf,
    pub output_path: std::path::PathBuf,
    pub params: GemReplaceParams,
    pub output_format: crate::MeshFormat,
}

#[derive(Debug)]
pub struct GemReplaceBatchResult {
    pub input_path: std::path::PathBuf,
    pub output_path: std::path::PathBuf,
    /// Failure of one job does not prevent later jobs from running.
    pub result: std::io::Result<GemReplaceDiagnostics>,
}

/// Load, replace and export one mesh at a time, following run_batch conventions.
/// Existing outputs are replaced; parent directories must already exist.
pub fn run_gem_replace_batch(jobs: &[GemReplaceBatchJob]) -> Vec<GemReplaceBatchResult> {
    jobs.iter().map(|job| GemReplaceBatchResult {
        input_path: job.input_path.clone(), output_path: job.output_path.clone(),
        result: run_gem_replace_one(job),
    }).collect()
}

fn run_gem_replace_one(job: &GemReplaceBatchJob) -> std::io::Result<GemReplaceDiagnostics> {
    if let Some(message) = job.params.validation_error() {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, message));
    }
    let mesh = Mesh::load(&job.input_path)?;
    let (result, diagnostics) = try_replace_with_gem(&mesh, &job.params)
        .map_err(|message| std::io::Error::new(std::io::ErrorKind::InvalidData, message))?;
    result.save(&job.output_path, job.output_format)?;
    Ok(diagnostics)
}

#[cfg(test)]
mod replacement_tests {
    use super::*;

    fn spherical_blob(center: [f32; 3], radius: f32) -> Mesh {
        let mut directions = vec![[0.0_f64, 0.0, 1.0]];
        for ring in 1..4 {
            let latitude = std::f64::consts::PI * ring as f64 / 4.0;
            for sector in 0..8 {
                let angle = std::f64::consts::TAU * sector as f64 / 8.0;
                directions.push([latitude.sin() * angle.cos(), latitude.sin() * angle.sin(), latitude.cos()]);
            }
        }
        directions.push([0.0, 0.0, -1.0]);
        let vertices = directions.iter().map(|direction| crate::Vertex {
            position: std::array::from_fn(|axis| (f64::from(center[axis]) + f64::from(radius) * direction[axis]) as f32),
            normal: direction.map(|value| value as f32), uv: [0.0; 2],
        }).collect();
        let mut indices = Vec::new();
        for sector in 0..8_u32 {
            let next = (sector + 1) % 8;
            indices.extend_from_slice(&[0, 1 + sector, 1 + next]);
            for ring in 0..2 {
                let a = 1 + ring * 8 + sector;
                let b = 1 + ring * 8 + next;
                indices.extend_from_slice(&[a, a + 8, b + 8, a, b + 8, b]);
            }
            indices.extend_from_slice(&[17 + sector, 25, 17 + next]);
        }
        Mesh::new(vertices, indices)
    }

    #[test]
    fn replacement_fits_unique_blob_vertices_and_preserves_other_component() {
        let center = [3.0, -2.0, 1.0];
        let mut blob = spherical_blob(center, 0.75);
        let duplicate = blob.vertices.len() as u32;
        blob.vertices.push(crate::Vertex { uv: [0.3, 0.7], ..blob.vertices[1] });
        *blob.indices.iter_mut().find(|index| **index == 1).unwrap() = duplicate;
        let mut panel = Mesh::vertical_relief_panel(1.0, 1.0, 0.2, 1, 1);
        for vertex in &mut panel.vertices { vertex.position[0] -= 4.0; }
        let mut vertices = panel.vertices.clone();
        let base = vertices.len() as u32;
        let mut indices = panel.indices.clone();
        indices.extend(blob.indices.iter().map(|index| index + base));
        vertices.extend(blob.vertices);
        let combined = Mesh::new(vertices, indices);
        crate::tests::assert_watertight(&combined);
        let params = GemReplaceParams {
            target: ReplacementTarget::SphereRegion { center, radius: 0.9 },
            style: GemCutStyle::Icosahedron, ..Default::default()
        };
        let (replaced, diagnostics) = replace_with_gem(&combined, &params);
        assert_eq!(diagnostics.removed_triangles, blob.indices.len() / 3);
        assert_eq!(diagnostics.added_triangles, 20);
        for axis in 0..3 { assert!((diagnostics.fitted_center[axis] - center[axis]).abs() < 1e-6); }
        assert!((diagnostics.fitted_radius - 0.75).abs() < 1e-6);
        assert_eq!(&replaced.vertices[..panel.vertices.len()], &panel.vertices);
        let expected = generate_gem_mesh(&GemCutParams { style: params.style,
            center: diagnostics.fitted_center, radius: diagnostics.fitted_radius, ..Default::default() });
        assert_eq!(replaced.vertices.len(), panel.vertices.len() + expected.vertices.len());
        assert_eq!(&replaced.vertices[panel.vertices.len()..], &expected.vertices);
        assert_eq!(replaced.indices.len(), panel.indices.len() + expected.indices.len());
        crate::tests::assert_watertight(&replaced);
        let (same, none) = replace_with_gem(&combined, &GemReplaceParams {
            target: ReplacementTarget::SphereRegion { center: [100.0; 3], radius: 0.1 }, ..params
        });
        assert_eq!(same, combined);
        assert_eq!((none.removed_triangles, none.added_triangles), (0, 0));
        let (scaled, manual) = replace_with_gem(&combined, &GemReplaceParams {
            auto_fit: false, radius_scale: 0.5, ..params
        });
        assert_eq!(manual.fitted_center, center);
        assert_eq!(manual.fitted_radius, 0.9);
        for vertex in &scaled.vertices[panel.vertices.len()..] {
            let distance = (0..3).map(|axis| (vertex.position[axis] - center[axis]).powi(2)).sum::<f32>().sqrt();
            assert!((distance - 0.45).abs() < 1e-6);
        }
        crate::tests::assert_watertight(&scaled);
    }
}
