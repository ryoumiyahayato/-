//! Dependency-free triangle meshes and the geometry subset of Wavefront OBJ.

use std::collections::{HashMap, HashSet};
use std::fmt::Write;
use std::io::{self, ErrorKind};
use std::path::Path;
use crate::math::ReferencePlane;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Vertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
}

#[derive(Clone, Debug, PartialEq)]
pub struct Mesh {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
}

/// Compatibility name for callers using the original planar-mesh API.
pub type PlanarMesh = Mesh;

impl Mesh {
    /// Construct a mesh and measure its vertex bounds. Indices must describe triangles.
    /// Empty meshes have zero bounds.
    pub fn new(vertices: Vec<Vertex>, indices: Vec<u32>) -> Self {
        let (mut bounds_min, mut bounds_max) = vertices
            .first()
            .map(|v| (v.position, v.position))
            .unwrap_or(([0.0; 3], [0.0; 3]));
        for vertex in &vertices {
            for axis in 0..3 {
                bounds_min[axis] = bounds_min[axis].min(vertex.position[axis]);
                bounds_max[axis] = bounds_max[axis].max(vertex.position[axis]);
            }
        }
        Self { vertices, indices, bounds_min, bounds_max }
    }

    /// Infer the reference plane from the smallest AABB dimension.
    /// Ties prefer XY, then XZ, then YZ.
    pub fn detect_reference_plane(&self) -> ReferencePlane {
        let extent = [
            f64::from(self.bounds_max[0]) - f64::from(self.bounds_min[0]),
            f64::from(self.bounds_max[1]) - f64::from(self.bounds_min[1]),
            f64::from(self.bounds_max[2]) - f64::from(self.bounds_min[2]),
        ];
        if extent[2] <= extent[0] && extent[2] <= extent[1] {
            ReferencePlane::XY
        } else if extent[1] <= extent[0] {
            ReferencePlane::XZ
        } else {
            ReferencePlane::YZ
        }
    }

    /// Rebuild area-weighted normals, smoothing vertices with identical positions
    /// even when UV seams gave them different indices. Degenerates use +Z.
    pub fn recompute_normals(&mut self) {
        assert!(self.indices.len() % 3 == 0, "indices must describe triangles");
        let mut accumulated = HashMap::<[u32; 3], [f64; 3]>::new();
        for triangle in self.indices.chunks_exact(3) {
            let vertices = [triangle[0], triangle[1], triangle[2]].map(|index| self.vertices[index as usize]);
            let [a, b, c] = vertices.map(|v| v.position.map(f64::from));
            let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            let normal = [ab[1]*ac[2]-ab[2]*ac[1], ab[2]*ac[0]-ab[0]*ac[2], ab[0]*ac[1]-ab[1]*ac[0]];
            for vertex in vertices {
                let sum = accumulated.entry(position_key(vertex.position)).or_insert([0.0; 3]);
                for axis in 0..3 { sum[axis] += normal[axis]; }
            }
        }
        for vertex in &mut self.vertices {
            let sum = accumulated.get(&position_key(vertex.position)).copied().unwrap_or([0.0; 3]);
            let length = sum[0].hypot(sum[1]).hypot(sum[2]);
            vertex.normal = if length > 0.0 && length.is_finite() {
                sum.map(|value| (value / length) as f32)
            } else { [0.0, 0.0, 1.0] };
        }
    }

    /// Recalculate normals while splitting vertices at hard creases. Face incidences
    /// are grouped by exact geometric position, so UV seams do not introduce shading
    /// seams. Adjacent faces sharing an entire geometric edge are connected when
    /// their normals meet within the supplied angle. Each resulting local connected
    /// component receives an area-weighted normal. Surfaces touching only at one
    /// point stay separate; smooth fans do not acquire order-dependent seams.
    /// The first group using an original vertex retains its index. Further groups
    /// append copies preserving that vertex's UV. At 180 degrees a connected fan
    /// stays smooth without splitting; disconnected fans are still kept separate.
    /// The angle is clamped to [0, 180]; nonfinite angles panic.
    pub fn recompute_normals_with_crease(&mut self, crease_angle_deg: f32) {
        assert!(crease_angle_deg.is_finite(), "crease angle must be finite");
        let angle = crease_angle_deg.clamp(0.0, 180.0);
        assert!(self.indices.len()%3 == 0, "indices must describe triangles");
        let threshold = f64::from(angle).to_radians().cos();
        let mut faces = Vec::<([f64; 3], [f64; 3])>::new();
        let mut group_lookup = HashMap::<[u32; 3], usize>::new();
        let mut groups = Vec::<Vec<usize>>::new();
        for (face_index, triangle) in self.indices.chunks_exact(3).enumerate() {
            let [a, b, c] = [triangle[0], triangle[1], triangle[2]]
                .map(|index| self.vertices[index as usize].position.map(f64::from));
            let ab = [b[0]-a[0], b[1]-a[1], b[2]-a[2]];
            let ac = [c[0]-a[0], c[1]-a[1], c[2]-a[2]];
            let area = [ab[1]*ac[2]-ab[2]*ac[1], ab[2]*ac[0]-ab[0]*ac[2], ab[0]*ac[1]-ab[1]*ac[0]];
            let length = area[0].hypot(area[1]).hypot(area[2]);
            let unit = if length > 0.0 { area.map(|v| v/length) } else { [0.0, 0.0, 1.0] };
            faces.push((area, unit));
            for (corner, &index) in triangle.iter().enumerate() {
                let key = position_key(self.vertices[index as usize].position);
                let group = *group_lookup.entry(key).or_insert_with(|| { groups.push(Vec::new()); groups.len() - 1 });
                groups[group].push(face_index*3 + corner);
            }
        }
        struct Cluster { fallback: [f64; 3], sum: [f64; 3], slots: Vec<usize> }
        for vertex in &mut self.vertices { vertex.normal = [0.0, 0.0, 1.0]; }
        for group in groups {
            let mut parents: Vec<usize> = (0..group.len()).collect();
            // At this common geometric vertex an edge is identified by its other
            // endpoint. A manifold edge has two incidences, so work is local/linear.
            let mut edges = HashMap::<[u32; 3], Vec<usize>>::new();
            for (local, &slot) in group.iter().enumerate() {
                let own_key = position_key(self.vertices[self.indices[slot] as usize].position);
                let base = slot/3*3;
                let corner = slot%3;
                for offset in [1, 2] {
                    let other = self.indices[base + (corner + offset)%3];
                    let key = position_key(self.vertices[other as usize].position);
                    if key != own_key { edges.entry(key).or_default().push(local); }
                }
            }
            for incidences in edges.values() {
                for a in 0..incidences.len() {
                    for b in a + 1..incidences.len() {
                        let left = incidences[a];
                        let right = incidences[b];
                        let left_normal = faces[group[left]/3].1;
                        let right_normal = faces[group[right]/3].1;
                        let dot: f64 = (0..3).map(|axis| left_normal[axis]*right_normal[axis]).sum();
                        if dot + 1e-12 >= threshold {
                            let left_root = find_root(&mut parents, left);
                            let right_root = find_root(&mut parents, right);
                            parents[left_root.max(right_root)] = left_root.min(right_root);
                        }
                    }
                }
            }
            let mut clusters = Vec::<Cluster>::new();
            let mut component_lookup = HashMap::<usize, usize>::new();
            for (local, slot) in group.into_iter().enumerate() {
                let (area, unit) = faces[slot/3];
                let root = find_root(&mut parents, local);
                let target = *component_lookup.entry(root).or_insert_with(|| {
                    clusters.push(Cluster { fallback: unit, sum: [0.0; 3], slots: Vec::new() });
                    clusters.len() - 1
                });
                for axis in 0..3 { clusters[target].sum[axis] += area[axis]; }
                clusters[target].slots.push(slot);
            }
            let mut claimed = HashSet::<u32>::new();
            let mut remap = HashMap::<(u32, usize), u32>::new();
            for (cluster_index, cluster) in clusters.into_iter().enumerate() {
                let length = cluster.sum[0].hypot(cluster.sum[1]).hypot(cluster.sum[2]);
                let normal = if length > 0.0 { cluster.sum.map(|v| (v/length) as f32) } else { cluster.fallback.map(|v| v as f32) };
                for slot in cluster.slots {
                    let original = self.indices[slot];
                    let index = match remap.get(&(original, cluster_index)) {
                        Some(&index) => index,
                        None => {
                            let index = if claimed.insert(original) {
                                original
                            } else {
                                let index = u32::try_from(self.vertices.len()).expect("too many crease vertices");
                                self.vertices.push(self.vertices[original as usize]);
                                index
                            };
                            self.vertices[index as usize].normal = normal;
                            remap.insert((original, cluster_index), index);
                            index
                        }
                    };
                    self.indices[slot] = index;
                }
            }
        }
    }

    /// Closed, segmented XY panel facing +Z. Its front has a bounded smooth relief
    /// (up to one quarter of the thickness) that vanishes on the sealed perimeter.
    pub fn vertical_relief_panel(width: f32, height: f32, thickness: f32, seg_x: u32, seg_y: u32) -> Self {
        assert!(width.is_finite() && width > 0.0, "width must be positive and finite");
        assert!(height.is_finite() && height > 0.0, "height must be positive and finite");
        assert!(thickness.is_finite() && thickness >= 0.0, "thickness must be finite and nonnegative");
        let sx = u64::from(seg_x.max(1));
        let sy = u64::from(seg_y.max(1));
        let side = (sx + 1).checked_mul(sy + 1).expect("panel is too large");
        let count = side.checked_mul(2).expect("panel is too large");
        assert!(count <= u64::from(u32::MAX), "panel has too many vertices");
        let mut vertices = Vec::with_capacity(usize::try_from(count).expect("panel is too large"));
        let half = thickness*0.5;
        for y in 0..=sy {
            for x in 0..=sx {
                let u = x as f64/sx as f64;
                let v = y as f64/sy as f64;
                let pi = std::f64::consts::PI;
                let envelope = if x == 0 || x == sx || y == 0 || y == sy { 0.0 } else { (pi*u).sin().powi(2)*(pi*v).sin().powi(2) };
                let relief = (0.25*f64::from(thickness)*envelope*(0.5 + 0.5*(4.0*pi*u).sin()*(3.0*pi*v).cos())) as f32;
                vertices.push(Vertex {
                    position: [((u - 0.5)*f64::from(width)) as f32, ((v - 0.5)*f64::from(height)) as f32, half + relief],
                    normal: [0.0, 0.0, 1.0], uv: [u as f32, v as f32],
                });
            }
        }
        for index in 0..side as usize {
            let mut vertex = vertices[index];
            vertex.position[2] = -half;
            vertex.normal = [0.0, 0.0, -1.0];
            vertices.push(vertex);
        }
        let stride = (sx + 1) as u32;
        let side = side as u32;
        let mut indices = Vec::new();
        for y in 0..sy as u32 {
            for x in 0..sx as u32 {
                let a = y*stride + x;
                let b = a + 1;
                let c = a + stride;
                let d = c + 1;
                indices.extend_from_slice(&[a, b, d, a, d, c, a + side, d + side, b + side, a + side, c + side, d + side]);
            }
        }
        // Front perimeter in counterclockwise order; each directed edge is sealed.
        let mut perimeter = Vec::new();
        for x in 0..sx as u32 { perimeter.push(x); }
        for y in 0..sy as u32 { perimeter.push(y*stride + sx as u32); }
        for x in (1..=sx as u32).rev() { perimeter.push(sy as u32*stride + x); }
        for y in (1..=sy as u32).rev() { perimeter.push(y*stride); }
        for edge in 0..perimeter.len() {
            let a = perimeter[edge];
            let b = perimeter[(edge + 1)%perimeter.len()];
            indices.extend_from_slice(&[a, a + side, b + side, a, b + side, b]);
        }
        let mut mesh = Self::new(vertices, indices);
        mesh.recompute_normals();
        mesh
    }

    /// Closed circular plate in XY with paired top/bottom vertices at +/-thickness/2.
    /// The caps and rim share boundary indices. At least 3 sectors and 1 ring are used.
    pub fn flat_disc(radius: f32, thickness: f32, radial_segments: u32, rings: u32) -> Self {
        assert!(radius.is_finite() && radius > 0.0, "radius must be positive and finite");
        assert!(thickness.is_finite() && thickness >= 0.0, "thickness must be finite and nonnegative");
        let sectors = u64::from(radial_segments.max(3));
        let rings = u64::from(rings.max(1));
        let side = sectors.checked_mul(rings).and_then(|n| n.checked_add(1)).expect("disc is too large");
        let count = side.checked_mul(2).expect("disc is too large");
        assert!(count <= u64::from(u32::MAX), "disc has too many vertices");
        let mut vertices = Vec::with_capacity(usize::try_from(count).expect("disc is too large"));
        let h = thickness * 0.5;
        vertices.push(Vertex { position: [0.0, 0.0, h], normal: [0.0, 0.0, 1.0], uv: [0.5, 0.5] });
        for ring in 1..=rings {
            let r = f64::from(radius) * ring as f64 / rings as f64;
            for sector in 0..sectors {
                let angle = std::f64::consts::TAU * sector as f64 / sectors as f64;
                let x = (r * angle.cos()) as f32;
                let y = (r * angle.sin()) as f32;
                vertices.push(Vertex { position: [x, y, h], normal: [0.0, 0.0, 1.0], uv: [0.5 + 0.5*x/radius, 0.5 + 0.5*y/radius] });
            }
        }
        for index in 0..side as usize {
            let mut vertex = vertices[index];
            vertex.position[2] = -h;
            vertex.normal = [0.0, 0.0, -1.0];
            vertices.push(vertex);
        }
        let mut indices = Vec::new();
        let sectors = sectors as u32;
        let side = side as u32;
        for sector in 0..sectors {
            indices.extend_from_slice(&[0, 1 + sector, 1 + (sector + 1) % sectors]);
        }
        for ring in 1..rings as u32 {
            for sector in 0..sectors {
                let a = 1 + (ring - 1)*sectors + sector;
                let b = 1 + (ring - 1)*sectors + (sector + 1)%sectors;
                let c = a + sectors;
                let d = b + sectors;
                indices.extend_from_slice(&[a, c, d, a, d, b]);
            }
        }
        let cap_count = indices.len();
        for index in (0..cap_count).step_by(3) {
            indices.extend_from_slice(&[indices[index] + side, indices[index + 2] + side, indices[index + 1] + side]);
        }
        let outer = 1 + (rings as u32 - 1)*sectors;
        for sector in 0..sectors {
            let a = outer + sector;
            let b = outer + (sector + 1)%sectors;
            indices.extend_from_slice(&[a, a + side, b + side, a, b + side, b]);
        }
        let mut mesh = Self::new(vertices, indices);
        mesh.recompute_normals();
        mesh
    }

    /// Read `v`, `vt`, `vn`, and `f` records; ignore materials, groups, and other records.
    /// Faces support positive and relative negative indices and are fan-triangulated.
    /// Missing normals are area-weighted across faces sharing an OBJ position, including
    /// UV seams. Smoothing-group boundaries are not interpreted. Missing UVs are zero.
    /// A fan is appropriate for convex n-gons; triangulate concave faces in Blender first.
    pub fn from_obj_str(source: &str) -> io::Result<Self> {
        type Corner = (usize, Option<usize>, Option<usize>);
        let mut positions = Vec::<[f32; 3]>::new();
        let mut normals = Vec::<[f32; 3]>::new();
        let mut uvs = Vec::<[f32; 2]>::new();
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        let mut corners = HashMap::<Corner, u32>::new();
        let mut vertex_sources = Vec::<(usize, bool)>::new();

        for (line_index, line) in source.lines().enumerate() {
            let line_number = line_index + 1;
            let mut fields = line.split('#').next().unwrap_or("").split_whitespace();
            let Some(record) = fields.next() else { continue };
            match record {
                "v" | "vn" | "vt" => {
                    let values: Vec<f32> = fields
                        .map(|field| parse_float(field, line_number))
                        .collect::<io::Result<_>>()?;
                    let required = if record == "vt" { 1 } else { 3 };
                    if values.len() < required {
                        return Err(invalid(line_number, "not enough vertex components"));
                    }
                    match record {
                        "v" => positions.push([values[0], values[1], values[2]]),
                        "vn" => normals.push([values[0], values[1], values[2]]),
                        _ => uvs.push([values[0], values.get(1).copied().unwrap_or(0.0)]),
                    }
                }
                "f" => {
                    let mut face = Vec::new();
                    for field in fields {
                        let mut parts = field.split('/');
                        let position = parse_index(parts.next().unwrap_or(""), positions.len(), line_number)?;
                        let texture_part = parts.next();
                        let normal_part = parts.next();
                        if parts.next().is_some() {
                            return Err(invalid(line_number, "too many face index components"));
                        }
                        let texture = parse_optional_index(texture_part, uvs.len(), line_number)?;
                        let normal = parse_optional_index(normal_part, normals.len(), line_number)?;
                        if (texture_part.is_some() && normal_part.is_none() && texture.is_none())
                            || (normal_part.is_some() && normal.is_none())
                        {
                            return Err(invalid(line_number, "incomplete face index"));
                        }
                        let key = (position, texture, normal);
                        let index = match corners.get(&key) {
                            Some(&index) => index,
                            None => {
                                let index = u32::try_from(vertices.len())
                                    .map_err(|_| invalid(line_number, "too many mesh vertices"))?;
                                vertices.push(Vertex {
                                    position: positions[position],
                                    normal: normal.map(|n| normals[n]).unwrap_or([0.0; 3]),
                                    uv: texture.map(|t| uvs[t]).unwrap_or([0.0; 2]),
                                });
                                vertex_sources.push((position, normal.is_none()));
                                corners.insert(key, index);
                                index
                            }
                        };
                        face.push(index);
                    }
                    if face.len() < 3 {
                        return Err(invalid(line_number, "a face needs at least three corners"));
                    }
                    for corner in 1..face.len() - 1 {
                        indices.extend_from_slice(&[face[0], face[corner], face[corner + 1]]);
                    }
                }
                _ => {}
            }
        }

        // f64 keeps cross products finite even for large, finite f32 coordinates.
        let mut accumulated = vec![[0.0_f64; 3]; positions.len()];
        for triangle in indices.chunks_exact(3) {
            let a = vertices[triangle[0] as usize].position.map(f64::from);
            let b = vertices[triangle[1] as usize].position.map(f64::from);
            let c = vertices[triangle[2] as usize].position.map(f64::from);
            let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            let normal = [
                ab[1] * ac[2] - ab[2] * ac[1],
                ab[2] * ac[0] - ab[0] * ac[2],
                ab[0] * ac[1] - ab[1] * ac[0],
            ];
            for &index in triangle {
                let position = vertex_sources[index as usize].0;
                for axis in 0..3 {
                    accumulated[position][axis] += normal[axis];
                }
            }
        }
        for (vertex, &(position, missing_normal)) in vertices.iter_mut().zip(&vertex_sources) {
            if missing_normal {
                let sum = accumulated[position];
                let length = sum[0].hypot(sum[1]).hypot(sum[2]);
                vertex.normal = if length > 0.0 {
                    sum.map(|value| (value / length) as f32)
                } else {
                    [0.0, 0.0, 1.0]
                };
            }
        }
        Ok(Self::new(vertices, indices))
    }

    pub fn from_obj_file(path: impl AsRef<Path>) -> io::Result<Self> {
        Self::from_obj_str(&std::fs::read_to_string(path)?)
    }

    /// Export triangle geometry with one position, UV, and normal record per vertex.
    /// Materials and group metadata are not retained. Indices must be valid triangles.
    pub fn to_obj_string(&self) -> String {
        assert!(self.indices.len() % 3 == 0, "indices must describe triangles");
        assert!(self.indices.iter().all(|&i| (i as usize) < self.vertices.len()), "invalid mesh index");
        let mut out = String::from("# planar-bend triangle mesh\n");
        for vertex in &self.vertices {
            let [x, y, z] = vertex.position;
            writeln!(out, "v {x} {y} {z}").expect("writing a String cannot fail");
        }
        for vertex in &self.vertices {
            let [u, v] = vertex.uv;
            writeln!(out, "vt {u} {v}").expect("writing a String cannot fail");
        }
        for vertex in &self.vertices {
            let [x, y, z] = vertex.normal;
            writeln!(out, "vn {x} {y} {z}").expect("writing a String cannot fail");
        }
        for triangle in self.indices.chunks_exact(3) {
            let [a, b, c] = [
                u64::from(triangle[0]) + 1,
                u64::from(triangle[1]) + 1,
                u64::from(triangle[2]) + 1,
            ];
            writeln!(out, "f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}")
                .expect("writing a String cannot fail");
        }
        out
    }

    /// Make a centered XZ grid facing +Y, with UVs spanning [0, 1].
    /// Zero segment counts become one. Panics for negative/nonfinite dimensions or
    /// dimensions whose vertex/index counts cannot fit the mesh representation.
    pub fn grid(width: f32, depth: f32, seg_x: u32, seg_z: u32) -> Self {
        assert!(width.is_finite() && width >= 0.0, "width must be finite and nonnegative");
        assert!(depth.is_finite() && depth >= 0.0, "depth must be finite and nonnegative");
        let sx = u64::from(seg_x.max(1));
        let sz = u64::from(seg_z.max(1));
        let count = (sx + 1).checked_mul(sz + 1).expect("grid is too large");
        assert!(count <= u64::from(u32::MAX), "grid has too many vertices");
        let index_count = sx.checked_mul(sz).and_then(|n| n.checked_mul(6)).expect("grid is too large");
        let mut vertices = Vec::with_capacity(usize::try_from(count).expect("grid is too large"));
        let mut indices = Vec::with_capacity(usize::try_from(index_count).expect("grid is too large"));
        for z in 0..=sz {
            for x in 0..=sx {
                let u = x as f32 / sx as f32;
                let v = z as f32 / sz as f32;
                vertices.push(Vertex {
                    position: [(u - 0.5) * width, 0.0, (v - 0.5) * depth],
                    normal: [0.0, 1.0, 0.0],
                    uv: [u, v],
                });
            }
        }
        for z in 0..sz {
            for x in 0..sx {
                let a = (z * (sx + 1) + x) as u32;
                let b = a + 1;
                let c = a + (sx + 1) as u32;
                let d = c + 1;
                indices.extend_from_slice(&[a, c, b, b, c, d]);
            }
        }
        Self::new(vertices, indices)
    }
}

fn position_key(position: [f32; 3]) -> [u32; 3] {
    position.map(|value| if value == 0.0 { 0 } else { value.to_bits() })
}

fn find_root(parents: &mut [usize], mut index: usize) -> usize {
    while parents[index] != index {
        parents[index] = parents[parents[index]];
        index = parents[index];
    }
    index
}

fn invalid(line: usize, message: &str) -> io::Error {
    io::Error::new(ErrorKind::InvalidData, format!("OBJ line {line}: {message}"))
}

fn parse_float(value: &str, line: usize) -> io::Result<f32> {
    match value.parse::<f32>() {
        Ok(number) if number.is_finite() => Ok(number),
        _ => Err(invalid(line, "invalid or nonfinite vertex component")),
    }
}

fn parse_index(value: &str, count: usize, line: usize) -> io::Result<usize> {
    let index = value.parse::<i64>().map_err(|_| invalid(line, "invalid face index"))?;
    let resolved = if index > 0 { i128::from(index) - 1 } else { count as i128 + i128::from(index) };
    if index == 0 || resolved < 0 || resolved >= count as i128 {
        return Err(invalid(line, "face index is zero or out of range"));
    }
    Ok(resolved as usize)
}

fn parse_optional_index(value: Option<&str>, count: usize, line: usize) -> io::Result<Option<usize>> {
    value.filter(|part| !part.is_empty()).map(|part| parse_index(part, count, line)).transpose()
}
