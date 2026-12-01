//! OBJ/STL file dispatch. STL import welds positions within 1e-5 model units.
//! Export preserves triangle winding and recalculates facet normals; it cannot repair
//! an arbitrary non-watertight mesh, inconsistent winding, or self-intersections.

use crate::mesh::{Mesh, Vertex};
use std::collections::HashMap;
use std::fmt::Write;
use std::io::{self, ErrorKind};
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
// Future formats such as GLB should adapt to Mesh from a separate optional crate,
// keeping this core free of parser/runtime dependencies.
pub enum MeshFormat { StlBinary, StlAscii, Obj }

impl Mesh {
    /// Detect binary STL by its exact count-derived length before considering ASCII,
    /// so binary files whose header starts with `solid` are handled correctly.
    pub fn from_stl_bytes(bytes: &[u8]) -> io::Result<Self> {
        if bytes.len() >= 84 {
            let count = u32::from_le_bytes(bytes[80..84].try_into().unwrap()) as usize;
            let expected = count.checked_mul(50).and_then(|n| n.checked_add(84));
            if expected == Some(bytes.len()) {
                let mut builder = MeshBuilder::default();
                for triangle in bytes[84..].chunks_exact(50) {
                    // Validate the supplied normal even though winding determines the result.
                    for offset in (0..12).step_by(4) { read_f32(triangle, offset)?; }
                    let mut positions = [[0.0; 3]; 3];
                    for (corner, position) in positions.iter_mut().enumerate() {
                        for (axis, coordinate) in position.iter_mut().enumerate() {
                            *coordinate = read_f32(triangle, 12 + corner*12 + axis*4)?;
                        }
                    }
                    builder.add_triangle(positions)?;
                }
                return Ok(builder.finish());
            }
        }
        let source = std::str::from_utf8(bytes).map_err(|_| invalid("malformed or truncated binary STL"))?;
        parse_ascii_stl(source)
    }

    pub fn from_stl_file(path: impl AsRef<Path>) -> io::Result<Self> {
        Self::from_stl_bytes(&std::fs::read(path)?)
    }

    /// Serialize binary STL; malformed manually-built triangle meshes panic.
    pub fn to_stl_binary(&self) -> Vec<u8> {
        self.validate_stl_export();
        let count = u32::try_from(self.indices.len()/3).expect("too many STL triangles");
        let capacity = (count as usize).checked_mul(50).and_then(|n| n.checked_add(84))
            .expect("STL is too large");
        let mut bytes = Vec::with_capacity(capacity);
        bytes.resize(80, 0);
        bytes[..11].copy_from_slice(b"planar-bend");
        bytes.extend_from_slice(&count.to_le_bytes());
        for triangle in self.indices.chunks_exact(3) {
            let positions = [triangle[0], triangle[1], triangle[2]]
                .map(|index| self.vertices[index as usize].position);
            for value in facet_normal(positions) { bytes.extend_from_slice(&value.to_le_bytes()); }
            for position in positions {
                for value in position { bytes.extend_from_slice(&value.to_le_bytes()); }
            }
            bytes.extend_from_slice(&0_u16.to_le_bytes());
        }
        bytes
    }

    pub fn to_stl_binary_bytes(&self) -> Vec<u8> { self.to_stl_binary() }

    /// Serialize ASCII STL with normals calculated from triangle winding.
    pub fn to_stl_ascii(&self) -> String {
        self.validate_stl_export();
        let mut output = String::from("solid planar_bend\n");
        for triangle in self.indices.chunks_exact(3) {
            let positions = [triangle[0], triangle[1], triangle[2]]
                .map(|index| self.vertices[index as usize].position);
            let [nx, ny, nz] = facet_normal(positions);
            writeln!(output, "  facet normal {nx} {ny} {nz}\n    outer loop").unwrap();
            for [x, y, z] in positions { writeln!(output, "      vertex {x} {y} {z}").unwrap(); }
            output.push_str("    endloop\n  endfacet\n");
        }
        output.push_str("endsolid planar_bend\n");
        output
    }

    pub fn to_stl_ascii_string(&self) -> String { self.to_stl_ascii() }

    pub fn load(path: impl AsRef<Path>) -> io::Result<Self> {
        let path = path.as_ref();
        match path.extension().and_then(|s| s.to_str()).map(str::to_ascii_lowercase).as_deref() {
            Some("obj") => Self::from_obj_file(path),
            Some("stl") => Self::from_stl_file(path),
            _ => Err(invalid("unsupported mesh extension; expected .obj or .stl")),
        }
    }

    pub fn save(&self, path: impl AsRef<Path>, format: MeshFormat) -> io::Result<()> {
        match format {
            MeshFormat::StlBinary => std::fs::write(path, self.to_stl_binary()),
            MeshFormat::StlAscii => std::fs::write(path, self.to_stl_ascii()),
            MeshFormat::Obj => std::fs::write(path, self.to_obj_string()),
        }
    }

    fn validate_stl_export(&self) {
        assert!(self.indices.len()%3 == 0, "indices must describe triangles");
        assert!(self.indices.iter().all(|&i| (i as usize) < self.vertices.len()), "invalid mesh index");
        assert!(self.vertices.iter().all(|v| v.position.iter().all(|c| c.is_finite())), "nonfinite mesh position");
    }
}

fn parse_ascii_stl(source: &str) -> io::Result<Mesh> {
    let mut state = 0_u8;
    let mut positions = [[0.0; 3]; 3];
    let mut corner = 0;
    let mut builder = MeshBuilder::default();
    for (line_index, line) in source.lines().enumerate() {
        let fields: Vec<&str> = line.split_whitespace().collect();
        if fields.is_empty() { continue; }
        let error = || invalid(&format!("invalid ASCII STL at line {}", line_index + 1));
        match state {
            0 if fields[0] == "solid" => state = 1,
            1 if fields[0] == "endsolid" => state = 7,
            1 if fields.len() == 5 && fields[..2] == ["facet", "normal"] => {
                for field in &fields[2..] { parse_float(field)?; }
                state = 2;
            }
            2 if fields.as_slice() == ["outer", "loop"] => { corner = 0; state = 3; }
            3 if fields.len() == 4 && fields[0] == "vertex" => {
                for axis in 0..3 { positions[corner][axis] = parse_float(fields[axis + 1])?; }
                corner += 1;
                if corner == 3 { state = 4; }
            }
            4 if fields.as_slice() == ["endloop"] => state = 5,
            5 if fields.as_slice() == ["endfacet"] => { builder.add_triangle(positions)?; state = 1; }
            _ => return Err(error()),
        }
    }
    if state != 7 { return Err(invalid("incomplete ASCII STL")); }
    Ok(builder.finish())
}

const WELD_EPSILON: f64 = 1e-5;

#[derive(Default)]
struct MeshBuilder {
    vertices: Vec<Vertex>,
    indices: Vec<u32>,
    cells: HashMap<[u64; 3], Vec<u32>>,
}

impl MeshBuilder {
    fn add_triangle(&mut self, positions: [[f32; 3]; 3]) -> io::Result<()> {
        for position in positions {
            let index = self.weld(position)?;
            self.indices.push(index);
        }
        Ok(())
    }

    fn weld(&mut self, position: [f32; 3]) -> io::Result<u32> {
        // Floating-point cell keys avoid overflowing integer bins for huge finite f32s.
        let cell = position.map(|v| (f64::from(v)/WELD_EPSILON).floor());
        let mut matching = None::<u32>;
        for x in -1..=1 {
            for y in -1..=1 {
                for z in -1..=1 {
                    let key = cell_key([cell[0] + f64::from(x), cell[1] + f64::from(y), cell[2] + f64::from(z)]);
                    if let Some(candidates) = self.cells.get(&key) {
                        for &candidate in candidates {
                            let other = self.vertices[candidate as usize].position;
                            let distance_squared: f64 = (0..3).map(|axis| {
                                let delta = f64::from(position[axis]) - f64::from(other[axis]);
                                delta*delta
                            }).sum();
                            if distance_squared <= WELD_EPSILON*WELD_EPSILON {
                                matching = Some(matching.map_or(candidate, |old| old.min(candidate)));
                            }
                        }
                    }
                }
            }
        }
        if let Some(index) = matching { return Ok(index); }
        let index = u32::try_from(self.vertices.len()).map_err(|_| invalid("too many STL vertices"))?;
        self.vertices.push(Vertex { position, normal: [0.0; 3], uv: [0.0; 2] });
        self.cells.entry(cell_key(cell)).or_default().push(index);
        Ok(index)
    }

    fn finish(self) -> Mesh {
        let mut mesh = Mesh::new(self.vertices, self.indices);
        mesh.recompute_normals();
        mesh
    }
}

fn cell_key(cell: [f64; 3]) -> [u64; 3] {
    cell.map(|v| if v == 0.0 { 0 } else { v.to_bits() })
}

fn facet_normal(positions: [[f32; 3]; 3]) -> [f32; 3] {
    let [a, b, c] = positions.map(|p| p.map(f64::from));
    let ab = [b[0]-a[0], b[1]-a[1], b[2]-a[2]];
    let ac = [c[0]-a[0], c[1]-a[1], c[2]-a[2]];
    let n = [ab[1]*ac[2]-ab[2]*ac[1], ab[2]*ac[0]-ab[0]*ac[2], ab[0]*ac[1]-ab[1]*ac[0]];
    let length = n[0].hypot(n[1]).hypot(n[2]);
    if length > 0.0 { n.map(|v| (v/length) as f32) } else { [0.0, 0.0, 1.0] }
}

fn read_f32(bytes: &[u8], offset: usize) -> io::Result<f32> {
    let number = f32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
    if number.is_finite() { Ok(number) } else { Err(invalid("nonfinite binary STL coordinate or normal")) }
}

fn parse_float(text: &str) -> io::Result<f32> {
    match text.parse::<f32>() {
        Ok(number) if number.is_finite() => Ok(number),
        _ => Err(invalid("invalid or nonfinite ASCII STL coordinate or normal")),
    }
}

fn invalid(message: &str) -> io::Error { io::Error::new(ErrorKind::InvalidData, message) }
