//! Expected-linear-time spatial QEM clustering, without an edge-collapse queue.
//!
//! Quadrics live in each cell's local frame. Geometry normals separate opposing
//! sheets, while exact-position welding keeps existing normal/UV seams together.

use std::collections::{HashMap, HashSet};

use crate::{Mesh, Vertex};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DecimateTarget {
    TargetTriangles(usize),
    CellSize(f32),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DecimateParams {
    pub target: DecimateTarget,
    pub preserve_boundaries: bool,
    pub crease_angle_deg: f32,
}

impl Default for DecimateParams {
    fn default() -> Self {
        Self { target: DecimateTarget::TargetTriangles(100_000),
            preserve_boundaries: true, crease_angle_deg: 35.0 }
    }
}

impl DecimateParams {
    pub fn validation_error(&self) -> Option<&'static str> {
        match self.target {
            DecimateTarget::TargetTriangles(0) => return Some("target triangle count must be positive"),
            DecimateTarget::CellSize(size) if !size.is_finite() || size <= 0.0 =>
                return Some("decimation cell size must be finite and positive"),
            _ => {}
        }
        if !self.crease_angle_deg.is_finite() || !(0.0..=180.0).contains(&self.crease_angle_deg) {
            return Some("crease angle must be within [0, 180] degrees");
        }
        None
    }

    pub fn validate(&self) {
        if let Some(message) = self.validation_error() { panic!("{message}"); }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DecimateDiagnostics {
    pub input_triangles: usize,
    pub output_triangles: usize,
    pub input_vertices: usize,
    /// Includes any copies appended by final crease-normal reconstruction.
    pub output_vertices: usize,
    /// Zero means the input was returned unchanged.
    pub used_cell_size: f32,
}

/// Cluster vertices and minimize area-weighted Garland-Heckbert plane quadrics.
///
/// Target counts are approximate: an area estimate and at most one adjusted pass
/// are evaluated against the ORIGINAL mesh; the closer nonempty reduction wins.
/// An input already at/below TargetTriangles is returned exactly unchanged.
/// Explicit cell sizes use one pass. If clustering cannot make a nonempty
/// reduction of a nondegenerate input, return an unchanged clone instead of
/// deleting the object. Unreferenced vertices are removed on a successful pass.
///
/// Signed dominant geometry-normal buckets separate nearby opposing sheets.
/// Bounds-extremum classes and small pinned extrema neighborhoods retain outer
/// dimensions without preventing broad flat faces from being clustered.
/// Boundary protection adds weighted perpendicular edge planes for geometric
/// edges with exactly one incident triangle; UV/normal splits are not borders.
/// Representatives are ridge-regularized about their cell vertex average and
/// clamped to the source points' box within that cell. UVs are averaged from one
/// representative per welded position; texture seams are not preserved.
///
/// Duplicate remapped faces are removed regardless of winding, retaining the
/// first winding. Spatial clustering does not guarantee manifoldness, component
/// separation, exact sharp-feature preservation or an exact triangle budget.
/// Hashing and input scans take expected O(vertices + triangles) work and memory;
/// boundary tracking stores compact edge metadata, never per-edge quadrics.
/// Crease normals are reconstructed only on the chosen reduced result.
pub fn decimate_mesh(mesh: &Mesh, params: &DecimateParams) -> (Mesh, DecimateDiagnostics) {
    params.validate();
    assert!(mesh.indices.len() % 3 == 0, "indices must describe triangles");
    assert!(mesh.vertices.len() <= u32::MAX as usize, "too many mesh vertices");
    assert!(mesh.indices.len() / 3 <= u32::MAX as usize, "too many mesh triangles");
    assert!(mesh.indices.iter().all(|&index| (index as usize) < mesh.vertices.len()), "invalid mesh index");
    assert!(mesh.vertices.iter().all(|v| v.position.iter().chain(v.normal.iter()).chain(v.uv.iter())
        .all(|value| value.is_finite())), "mesh vertex attributes must be finite");
    assert!(mesh.bounds_min.iter().chain(mesh.bounds_max.iter()).all(|v| v.is_finite()), "mesh bounds must be finite");
    let input_triangles = mesh.indices.len() / 3;
    let unchanged = || (mesh.clone(), DecimateDiagnostics {
        input_triangles, output_triangles: input_triangles,
        input_vertices: mesh.vertices.len(), output_vertices: mesh.vertices.len(), used_cell_size: 0.0,
    });
    if input_triangles == 0 { return unchanged(); }
    if let DecimateTarget::TargetTriangles(target) = params.target {
        if input_triangles <= target { return unchanged(); }
    }
    let source = Source::new(mesh, params.preserve_boundaries);
    let size = match params.target {
        DecimateTarget::CellSize(size) => size,
        DecimateTarget::TargetTriangles(target) => {
            let estimate = if source.area > 0.0 { (2.0 * source.area / target as f64).sqrt() }
                else { length(sub(source.high, source.low)) / (target as f64).sqrt() };
            finite_size(estimate)
        }
    };
    let mut chosen = cluster(mesh, &source, size);
    let mut chosen_size = size;
    if let DecimateTarget::TargetTriangles(target) = params.target {
        let count = chosen.indices.len() / 3;
        let correction = ((count as f64 / target as f64).sqrt()).clamp(0.5, 2.0);
        let corrected_size = finite_size(f64::from(size) * correction);
        if corrected_size != size {
            let candidate = cluster(mesh, &source, corrected_size);
            let candidate_count = candidate.indices.len() / 3;
            let acceptable = candidate_count > 0 || source.area == 0.0;
            if acceptable && (count == 0 || candidate_count.abs_diff(target) < count.abs_diff(target)) {
                chosen = candidate;
                chosen_size = corrected_size;
            }
        }
    }
    drop(source);
    if chosen.indices.len() >= mesh.indices.len()
        || (chosen.indices.is_empty() && input_triangles > 0 && has_area(mesh))
    { return unchanged(); }
    chosen.recompute_normals_with_crease(params.crease_angle_deg);
    let diagnostics = DecimateDiagnostics {
        input_triangles, output_triangles: chosen.indices.len() / 3,
        input_vertices: mesh.vertices.len(), output_vertices: chosen.vertices.len(), used_cell_size: chosen_size,
    };
    (chosen, diagnostics)
}

fn finite_size(size: f64) -> f32 {
    size.clamp(f64::from(f32::from_bits(1)), f64::from(f32::MAX)) as f32
}

struct Point {
    representative: u32,
    normal: [f64; 3],
    used: bool,
    // Bit 1: sparse bound seed; bit 2: one-ring neighbor of a seed.
    protected: u8,
}

struct Edge {
    triangle: u32,
    count: u32,
}

struct Source {
    mapping: Vec<u32>,
    points: Vec<Point>,
    borders: Option<HashMap<(u32, u32), Edge>>,
    area: f64,
    low: [f64; 3],
    high: [f64; 3],
}

impl Source {
    fn new(mesh: &Mesh, boundaries: bool) -> Self {
        let mut lookup = HashMap::<[u32; 3], u32>::new();
        let mut points = Vec::<Point>::new();
        let mapping = mesh.vertices.iter().enumerate().map(|(index, vertex)| {
            let key = vertex.position.map(|p| if p == 0.0 { 0 } else { p.to_bits() });
            *lookup.entry(key).or_insert_with(|| {
                let next = points.len() as u32;
                points.push(Point { representative: index as u32, normal: [0.0; 3], used: false, protected: 0 });
                next
            })
        }).collect::<Vec<_>>();
        drop(lookup);
        let mut borders = boundaries.then(HashMap::<(u32, u32), Edge>::new);
        let mut area = 0.0;
        for (face, triangle) in mesh.indices.chunks_exact(3).enumerate() {
            let [a, b, c] = positions(mesh, triangle);
            let normal = cross(sub(b, a), sub(c, a));
            area += length(normal) * 0.5;
            let ids = [triangle[0], triangle[1], triangle[2]].map(|index| mapping[index as usize]);
            for id in ids {
                let point = &mut points[id as usize];
                point.used = true;
                for axis in 0..3 { point.normal[axis] += normal[axis]; }
            }
            if let Some(edges) = &mut borders {
                for (a, b) in [(ids[0], ids[1]), (ids[1], ids[2]), (ids[2], ids[0])] {
                    if a == b { continue; }
                    let edge = edges.entry((a.min(b), a.max(b))).or_insert(Edge { triangle: face as u32, count: 0 });
                    edge.count = edge.count.saturating_add(1);
                }
            }
        }
        if let Some(edges) = &mut borders {
            edges.retain(|_, edge| edge.count == 1);
            edges.shrink_to_fit();
        }
        let (mut low, mut high) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for point in points.iter().filter(|point| point.used) {
            let p = mesh.vertices[point.representative as usize].position.map(f64::from);
            for axis in 0..3 { low[axis] = low[axis].min(p[axis]); high[axis] = high[axis].max(p[axis]); }
        }
        let mut extrema_counts = [0_usize; 6];
        for point in points.iter().filter(|point| point.used) {
            let p = mesh.vertices[point.representative as usize].position.map(f64::from);
            for axis in 0..3 {
                extrema_counts[2 * axis] += usize::from(p[axis] == low[axis]);
                extrema_counts[2 * axis + 1] += usize::from(p[axis] == high[axis]);
            }
        }
        let mut has_seeds = false;
        for point in points.iter_mut().filter(|point| point.used) {
            let p = mesh.vertices[point.representative as usize].position.map(f64::from);
            for axis in 0..3 {
                if (p[axis] == low[axis] && extrema_counts[2 * axis] <= 8)
                    || (p[axis] == high[axis] && extrema_counts[2 * axis + 1] <= 8)
                { point.protected = 1; has_seeds = true; }
            }
        }
        if has_seeds {
            for triangle in mesh.indices.chunks_exact(3) {
                let ids = [triangle[0], triangle[1], triangle[2]].map(|index| mapping[index as usize]);
                // Only seed bit 1 expands; neighbors do not recursively spread.
                if ids.iter().any(|&id| points[id as usize].protected & 1 != 0) {
                    for id in ids { points[id as usize].protected |= 2; }
                }
            }
        }
        Self { mapping, points, borders, area, low, high }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct CellKey {
    // Floating integer bit keys avoid saturating integer casts for arbitrarily
    // small finite CellSize values. f32 coordinate/cell ratios fit finite f64.
    grid: [u64; 3],
    normal: u8,
    extrema: u8,
    protected: u32,
}

struct Cell {
    origin: [f64; 3],
    sum: [f64; 3],
    uv: [f64; 2],
    count: usize,
    low: [f64; 3],
    high: [f64; 3],
    // Upper triangle: xx xy xz xw yy yz yw zz zw ww.
    quadric: [f64; 10],
}

impl Cell {
    fn new(position: [f64; 3]) -> Self {
        Self { origin: position, sum: [0.0; 3], uv: [0.0; 2], count: 0,
            low: [0.0; 3], high: [0.0; 3], quadric: [0.0; 10] }
    }

    fn add_point(&mut self, position: [f64; 3], uv: [f32; 2]) {
        let local = sub(position, self.origin);
        for axis in 0..3 {
            self.sum[axis] += local[axis];
            self.low[axis] = self.low[axis].min(local[axis]);
            self.high[axis] = self.high[axis].max(local[axis]);
        }
        for axis in 0..2 { self.uv[axis] += f64::from(uv[axis]); }
        self.count += 1;
    }

    fn add_plane(&mut self, normal: [f64; 3], position: [f64; 3], weight: f64) {
        let plane = [normal[0], normal[1], normal[2], dot(normal, sub(self.origin, position))];
        let mut index = 0;
        for a in 0..4 {
            for b in a..4 {
                self.quadric[index] += weight * plane[a] * plane[b];
                index += 1;
            }
        }
    }

    fn vertex(&self) -> Vertex {
        let average = self.sum.map(|value| value / self.count as f64);
        let q = self.quadric;
        let a = [[q[0], q[1], q[2]], [q[1], q[4], q[5]], [q[2], q[5], q[7]]];
        let b = [q[3], q[6], q[8]];
        let scale = a[0][0].max(a[1][1]).max(a[2][2]);
        let mut local = average;
        if scale > 0.0 && scale.is_finite() {
            let matrix: [[f64; 4]; 3] = std::array::from_fn(|row| {
                let mut values = [0.0; 4];
                for column in 0..3 { values[column] = a[row][column] / scale; }
                values[row] += 1e-8;
                values[3] = -(b[row] + dot(a[row], average)) / scale;
                values
            });
            if let Some(delta) = solve(matrix) {
                local = std::array::from_fn(|axis| average[axis] + delta[axis]);
            }
        }
        let position: [f32; 3] = std::array::from_fn(|axis| {
            let value = if local[axis].is_finite() { local[axis] } else { average[axis] };
            (self.origin[axis] + value.clamp(self.low[axis], self.high[axis])) as f32
        });
        let uv = self.uv.map(|value| (value / self.count as f64) as f32);
        assert!(position.iter().chain(uv.iter()).all(|v| v.is_finite()), "decimated attributes must fit f32");
        Vertex { position, normal: [0.0, 0.0, 1.0], uv }
    }
}

fn cluster(mesh: &Mesh, source: &Source, size: f32) -> Mesh {
    let mut lookup = HashMap::<CellKey, u32>::new();
    let mut cells = Vec::<Cell>::new();
    let mut remap = vec![0_u32; source.points.len()];
    for (index, point) in source.points.iter().enumerate().filter(|(_, point)| point.used) {
        let vertex = mesh.vertices[point.representative as usize];
        let position = vertex.position.map(f64::from);
        let mut extrema = 0;
        for axis in 0..3 {
            if position[axis] == source.low[axis] { extrema |= 1 << (2 * axis); }
            if position[axis] == source.high[axis] { extrema |= 1 << (2 * axis + 1); }
        }
        let key = CellKey {
            grid: position.map(|p| {
                let coordinate = (p / f64::from(size)).floor();
                if coordinate == 0.0 { 0 } else { coordinate.to_bits() }
            }), normal: normal_bucket(point.normal), extrema,
            protected: if point.protected != 0 { index as u32 + 1 } else { 0 },
        };
        let id = *lookup.entry(key).or_insert_with(|| {
            let id = cells.len() as u32;
            cells.push(Cell::new(position));
            id
        });
        remap[index] = id;
        cells[id as usize].add_point(position, vertex.uv);
    }
    drop(lookup);
    for triangle in mesh.indices.chunks_exact(3) {
        let [a, b, c] = positions(mesh, triangle);
        let area_normal = cross(sub(b, a), sub(c, a));
        let magnitude = length(area_normal);
        if magnitude == 0.0 { continue; }
        let normal = area_normal.map(|value| value / magnitude);
        for &index in triangle {
            let id = remap[source.mapping[index as usize] as usize];
            cells[id as usize].add_plane(normal, a, magnitude * 0.5);
        }
    }
    if let Some(edges) = &source.borders {
        for (&(left, right), edge) in edges {
            let a = mesh.vertices[source.points[left as usize].representative as usize].position.map(f64::from);
            let b = mesh.vertices[source.points[right as usize].representative as usize].position.map(f64::from);
            let base = edge.triangle as usize * 3;
            let [p, q, r] = positions(mesh, &mesh.indices[base..base + 3]);
            let Some(face_normal) = normalized(cross(sub(q, p), sub(r, p))) else { continue; };
            let Some(normal) = normalized(cross(sub(b, a), face_normal)) else { continue; };
            let weight = 10.0 * length(sub(b, a)) * f64::from(size);
            for point in [left, right] { cells[remap[point as usize] as usize].add_plane(normal, a, weight); }
        }
    }
    let provisional: Vec<Vertex> = cells.iter().map(Cell::vertex).collect();
    drop(cells);
    let mut indices = Vec::new();
    let mut seen = HashSet::<[u32; 3]>::new();
    for triangle in mesh.indices.chunks_exact(3) {
        let ids = [triangle[0], triangle[1], triangle[2]]
            .map(|index| remap[source.mapping[index as usize] as usize]);
        if ids[0] == ids[1] || ids[1] == ids[2] || ids[2] == ids[0] { continue; }
        let [a, b, c] = ids.map(|index| provisional[index as usize].position.map(f64::from));
        if length(cross(sub(b, a), sub(c, a))) == 0.0 { continue; }
        let mut key = ids;
        key.sort_unstable();
        if seen.insert(key) { indices.extend_from_slice(&ids); }
    }
    drop(seen);
    let mut used = vec![false; provisional.len()];
    for &index in &indices { used[index as usize] = true; }
    let mut compact = vec![0_u32; provisional.len()];
    let mut vertices = Vec::with_capacity(used.iter().filter(|&&used| used).count());
    for (index, vertex) in provisional.into_iter().enumerate() {
        if used[index] { compact[index] = vertices.len() as u32; vertices.push(vertex); }
    }
    for index in &mut indices { *index = compact[*index as usize]; }
    Mesh::new(vertices, indices)
}

fn solve(mut matrix: [[f64; 4]; 3]) -> Option<[f64; 3]> {
    for column in 0..3 {
        let pivot = (column..3).max_by(|&a, &b| matrix[a][column].abs().total_cmp(&matrix[b][column].abs()))?;
        matrix.swap(column, pivot);
        let divisor = matrix[column][column];
        if !divisor.is_finite() || divisor.abs() < 1e-12 { return None; }
        for entry in column..4 { matrix[column][entry] /= divisor; }
        for row in 0..3 {
            if row == column { continue; }
            let factor = matrix[row][column];
            for entry in column..4 { matrix[row][entry] -= factor * matrix[column][entry]; }
        }
    }
    let result = [matrix[0][3], matrix[1][3], matrix[2][3]];
    result.iter().all(|value| value.is_finite()).then_some(result)
}

fn normal_bucket(normal: [f64; 3]) -> u8 {
    if length(normal) == 0.0 { return 6; }
    let mut axis = 2;
    for i in 0..3 { if normal[i].abs() > normal[axis].abs() { axis = i; } }
    2 * axis as u8 + u8::from(normal[axis] < 0.0)
}

fn positions(mesh: &Mesh, indices: &[u32]) -> [[f64; 3]; 3] {
    [indices[0], indices[1], indices[2]].map(|index| mesh.vertices[index as usize].position.map(f64::from))
}
fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] { std::array::from_fn(|i| a[i] - b[i]) }
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn length(p: [f64; 3]) -> f64 { p[0].hypot(p[1]).hypot(p[2]) }
fn normalized(p: [f64; 3]) -> Option<[f64; 3]> {
    let magnitude = length(p);
    (magnitude > 0.0).then(|| p.map(|value| value / magnitude))
}
fn has_area(mesh: &Mesh) -> bool {
    mesh.indices.chunks_exact(3).any(|triangle| {
        let [a, b, c] = positions(mesh, triangle);
        length(cross(sub(b, a), sub(c, a))) > 0.0
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dense_panel_decimates_with_finite_geometry_and_retained_dimensions() {
        let panel = Mesh::vertical_relief_panel(4.0, 4.0, 0.2, 24, 24);
        let target = 400;
        let (reduced, diagnostics) = decimate_mesh(&panel, &DecimateParams {
            target: DecimateTarget::TargetTriangles(target), ..Default::default()
        });
        assert_eq!(diagnostics.input_triangles, panel.indices.len() / 3);
        assert_eq!(diagnostics.output_triangles, reduced.indices.len() / 3);
        assert_eq!(diagnostics.input_vertices, panel.vertices.len());
        assert_eq!(diagnostics.output_vertices, reduced.vertices.len());
        assert!(diagnostics.output_triangles < diagnostics.input_triangles);
        assert!(diagnostics.output_triangles >= target / 3 && diagnostics.output_triangles <= target * 2);
        assert!(diagnostics.used_cell_size > 0.0 && diagnostics.used_cell_size.is_finite());
        assert!(reduced.vertices.iter().all(|v| v.position.iter().chain(v.normal.iter()).chain(v.uv.iter()).all(|v| v.is_finite())));
        assert!(reduced.indices.iter().all(|&index| (index as usize) < reduced.vertices.len()));
        for axis in 0..3 {
            let original = panel.bounds_max[axis] - panel.bounds_min[axis];
            let actual = reduced.bounds_max[axis] - reduced.bounds_min[axis];
            assert!((actual - original).abs() <= original * 0.02 + 1e-6);
        }
        let mut grid = Mesh::grid(4.0, 4.0, 12, 12);
        for vertex in &mut grid.vertices { vertex.position[0] += 1000.0; vertex.position[2] -= 1000.0; }
        let grid = Mesh::new(grid.vertices, grid.indices);
        let (open, _) = decimate_mesh(&grid, &DecimateParams { target: DecimateTarget::CellSize(0.6), ..Default::default() });
        assert!(open.indices.len() < grid.indices.len());
        for axis in 0..3 {
            assert!((open.bounds_min[axis] - grid.bounds_min[axis]).abs() < 1e-4);
            assert!((open.bounds_max[axis] - grid.bounds_max[axis]).abs() < 1e-4);
        }
    }

    #[test]
    fn target_above_input_returns_exact_unchanged_clone() {
        let panel = Mesh::vertical_relief_panel(2.0, 2.0, 0.2, 2, 2);
        for target in [panel.indices.len() / 3, 100_000] {
            let (same, diagnostics) = decimate_mesh(&panel, &DecimateParams {
                target: DecimateTarget::TargetTriangles(target), ..Default::default()
            });
            assert_eq!(same, panel);
            assert_eq!(diagnostics.used_cell_size, 0.0);
            assert_eq!(diagnostics.input_triangles, diagnostics.output_triangles);
            assert_eq!(diagnostics.input_vertices, diagnostics.output_vertices);
        }
    }
}
