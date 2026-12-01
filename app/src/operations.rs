//! Blocking geometry/file operations. The UI runs these on its worker thread.

use std::borrow::Cow;
use std::collections::HashMap;
use std::ffi::OsStr;
use std::fs::{File, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use planar_bend::{
    apply_brush_stroke, decimate_mesh, deform_mesh, erase_region, generate_extruded_text_mesh,
    replace_with_gem, stamp_text_sdf, subdivide_to_max_edge, unbend_mesh, BrushStroke,
    CurvatureParams, DecimateParams, DecimateTarget, DeformDiagnostics, EraseParams,
    GemReplaceParams, Mesh, MeshFormat, ReferencePlane, TextStampParams, UnbendParams,
    DEFAULT_MAX_ITERATIONS, DEFAULT_MAX_TRIANGLES,
};

const PREVIEW_THRESHOLD: usize = 80_000;
const PREVIEW_TARGET: usize = 35_000;
const PREVIEW_CEILING: usize = 70_000;

#[derive(Clone, Debug)]
pub enum EditOperation {
    Bend(CurvatureParams),
    Unbend { params: UnbendParams, max_edge_len: Option<f32> },
    Erase(EraseParams),
    Text { params: TextStampParams, extrude: bool, anchor_height: f32 },
    Brush(BrushStroke),
    Gem(GemReplaceParams),
    Decimate(DecimateParams),
}

/// Small meshes share the same allocation for full geometry and preview.
/// A reduced or sampled preview is never used for edits or export.
#[derive(Clone, Debug)]
pub struct PreparedMesh {
    pub full: Arc<Mesh>,
    pub preview: Arc<Mesh>,
    pub preview_note: Option<String>,
}

#[derive(Clone, Debug)]
pub enum BatchOperation {
    Bend(CurvatureParams),
    Gem(GemReplaceParams),
}

/// Turn core parameter/geometry panics into a worker result, without changing
/// the process-wide panic hook. Out-of-memory aborts cannot be recovered here.
pub fn guarded<T>(f: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(result) => result,
        Err(payload) => {
            let message = payload.downcast_ref::<String>().map(String::as_str)
                .or_else(|| payload.downcast_ref::<&str>().copied())
                .unwrap_or("geometry operation failed");
            Err(message.to_owned())
        }
    }
}

pub fn prepare_mesh(mesh: Mesh) -> Result<PreparedMesh, String> {
    guarded(|| {
        validate_mesh(&mesh)?;
        let full = Arc::new(mesh);
        let triangles = full.indices.len() / 3;
        if triangles <= PREVIEW_THRESHOLD {
            return Ok(PreparedMesh { preview: Arc::clone(&full), full, preview_note: None });
        }

        let reduced = guarded(|| {
            let (preview, _) = decimate_mesh(&full, &DecimateParams {
                target: DecimateTarget::TargetTriangles(PREVIEW_TARGET),
                ..Default::default()
            });
            validate_mesh(&preview)?;
            Ok(preview)
        });
        let (preview, note) = match reduced {
            Ok(preview) if preview.indices.len() / 3 <= PREVIEW_CEILING => {
                let note = format!("QEM preview: {} of {} triangles. Edits and export use the full mesh.",
                    preview.indices.len() / 3, triangles);
                (preview, note)
            }
            Ok(_) => (
                sample_preview(&full),
                format!("Sparse preview: {} of {} triangles; QEM could not reach the preview budget. \
                    This display-only geometry has gaps that cannot be picked; edits and export use the full mesh.", PREVIEW_CEILING, triangles),
            ),
            Err(reason) => (
                sample_preview(&full),
                format!("Sparse preview: {} of {} triangles because QEM failed ({reason}). \
                    This display-only geometry has gaps that cannot be picked; edits and export use the full mesh.", PREVIEW_CEILING, triangles),
            ),
        };
        Ok(PreparedMesh { full, preview: Arc::new(preview), preview_note: Some(note) })
    })
}

pub fn load_mesh(path: &Path) -> Result<PreparedMesh, String> {
    guarded(|| prepare_mesh(read_mesh(path)?))
}

/// U, V and height axes. Resolve AutoThinAxis against the working mesh before
/// calling when its orientation matters; its standalone default is XY.
pub fn plane_axes(plane: ReferencePlane) -> [usize; 3] {
    match plane {
        ReferencePlane::XY | ReferencePlane::AutoThinAxis => [0, 1, 2],
        ReferencePlane::XZ => [0, 2, 1],
        ReferencePlane::YZ => [1, 2, 0],
    }
}

pub fn apply_edit(
    mesh: &Mesh,
    op: &EditOperation,
) -> Result<(PreparedMesh, String, Option<DeformDiagnostics>), String> {
    guarded(|| {
        let (result, message, diagnostics) = edit_mesh(mesh, op)?;
        Ok((prepare_mesh(result)?, message, diagnostics))
    })
}

/// Stream the full mesh instead of allocating another complete STL/OBJ buffer.
/// The save dialog is responsible for the user's choice to replace a file.
pub fn save_mesh(mesh: &Mesh, path: &Path, format: MeshFormat) -> Result<(), String> {
    guarded(|| {
        validate_mesh(mesh)?;
        let file = File::create(path).map_err(|error| format!("{}: {error}", path.display()))?;
        write_mesh(mesh, file, format).map_err(|error| format!("{}: {error}", path.display()))
    })
}

/// Match the core batch helpers' sequential, independent-job behavior, but use
/// exclusive output creation so existing files and original inputs are safe.
/// No viewport preview is built for batch-only meshes.
pub fn run_batch_files(
    inputs: &[PathBuf],
    folder: &Path,
    op: &BatchOperation,
    format: MeshFormat,
) -> Vec<(PathBuf, Result<PathBuf, String>)> {
    inputs.iter().map(|input| {
        let result = guarded(|| {
            if !folder.is_dir() {
                return Err(String::from("Choose an existing output folder."));
            }
            let (edit, suffix) = match op {
                BatchOperation::Bend(params) => (EditOperation::Bend(*params), "bend"),
                BatchOperation::Gem(params) => (EditOperation::Gem(*params), "gem"),
            };
            let source = read_mesh(input)?;
            let (result, _, _) = edit_mesh(&source, &edit)?;
            drop(source);
            validate_mesh(&result)?;
            let (path, file) = reserve_output(input, folder, suffix, format)?;
            let mut pending = PendingOutput { path, complete: false };
            write_mesh(&result, file, format)
                .map_err(|error| format!("{}: {error}", pending.path.display()))?;
            pending.complete = true;
            Ok(pending.path.clone())
        });
        (input.clone(), result)
    }).collect()
}

fn read_mesh(path: &Path) -> Result<Mesh, String> {
    let mesh = Mesh::load(path).map_err(|error| format!("{}: {error}", path.display()))?;
    validate_mesh(&mesh)?;
    Ok(mesh)
}

fn validate_mesh(mesh: &Mesh) -> Result<(), String> {
    if mesh.vertices.is_empty() || mesh.indices.is_empty() {
        return Err(String::from("The mesh has no triangles."));
    }
    if mesh.indices.len() % 3 != 0 {
        return Err(String::from("Mesh indices must describe complete triangles."));
    }
    if mesh.vertices.len() > u32::MAX as usize || mesh.indices.len() / 3 > u32::MAX as usize {
        return Err(String::from("The mesh exceeds the supported vertex/triangle count."));
    }
    if mesh.indices.iter().any(|&index| index as usize >= mesh.vertices.len()) {
        return Err(String::from("The mesh contains an invalid vertex index."));
    }
    if mesh.vertices.iter().any(|vertex| vertex.position.iter()
        .chain(vertex.normal.iter()).chain(vertex.uv.iter()).any(|value| !value.is_finite()))
    {
        return Err(String::from("Mesh positions, normals and UVs must be finite."));
    }
    if (0..3).any(|axis| !mesh.bounds_min[axis].is_finite()
        || !mesh.bounds_max[axis].is_finite() || mesh.bounds_min[axis] > mesh.bounds_max[axis])
    {
        return Err(String::from("Mesh bounds must be finite and ordered."));
    }
    Ok(())
}

fn check_params(error: Option<&str>) -> Result<(), String> {
    match error { Some(message) => Err(message.to_owned()), None => Ok(()) }
}

fn edit_mesh(
    mesh: &Mesh,
    op: &EditOperation,
) -> Result<(Mesh, String, Option<DeformDiagnostics>), String> {
    validate_mesh(mesh)?;
    match op {
        EditOperation::Bend(params) => {
            check_params(params.validation_error())?;
            let source = subdivided(mesh, params.max_edge_len)?;
            let (result, diagnostics) = deform_mesh(&source, params);
            let message = deformation_message("Bend applied", diagnostics);
            Ok((result, message, Some(diagnostics)))
        }
        EditOperation::Unbend { params, max_edge_len } => {
            check_params(params.validation_error())?;
            let source = subdivided(mesh, *max_edge_len)?;
            let (result, diagnostics) = unbend_mesh(&source, params);
            let message = deformation_message("Unbend applied", diagnostics);
            Ok((result, message, Some(diagnostics)))
        }
        EditOperation::Erase(params) => {
            check_params(params.validation_error())?;
            let (result, diagnostics) = erase_region(mesh, params);
            let message = format!("Erase changed {} vertices; {} reached base height {:.4}.",
                diagnostics.affected_vertices, diagnostics.clamped_vertices, diagnostics.estimated_base_height);
            Ok((result, message, None))
        }
        EditOperation::Text { params, extrude, anchor_height } => {
            check_params(params.validation_error())?;
            if *extrude {
                if !anchor_height.is_finite() { return Err(String::from("Text anchor height must be finite.")); }
                let mut resolved = params.clone();
                if resolved.plane == ReferencePlane::AutoThinAxis {
                    resolved.plane = mesh.detect_reference_plane();
                }
                let mut lettering = generate_extruded_text_mesh(&resolved);
                if lettering.indices.is_empty() {
                    return Err(String::from("No lettering generated. Enter visible text with nonzero depth."));
                }
                let height_axis = plane_axes(resolved.plane)[2];
                for vertex in &mut lettering.vertices {
                    vertex.position[height_axis] = (f64::from(vertex.position[height_axis])
                        + f64::from(*anchor_height)) as f32;
                    if !vertex.position[height_axis].is_finite() {
                        return Err(String::from("Extruded text placement exceeds finite mesh coordinates."));
                    }
                }
                let triangles = lettering.indices.len() / 3;
                let result = append_mesh(mesh, lettering)?;
                Ok((result, format!("Added {triangles} text triangles as separate closed lettering; no Boolean union performed."), None))
            } else {
                let (result, diagnostics) = stamp_text_sdf(mesh, params);
                Ok((result, format!("Stamped {} glyphs on {} vertices; maximum displacement {:.4}.",
                    diagnostics.glyph_count, diagnostics.affected_vertices, diagnostics.max_displacement), None))
            }
        }
        EditOperation::Brush(stroke) => {
            check_params(stroke.validation_error())?;
            let (result, diagnostics) = apply_brush_stroke(mesh, stroke);
            Ok((result, format!("Brush changed {} vertices; maximum displacement {:.4}.",
                diagnostics.affected_vertices, diagnostics.max_displacement), None))
        }
        EditOperation::Gem(params) => {
            check_params(params.validation_error())?;
            let (result, diagnostics) = replace_with_gem(mesh, params);
            let message = if diagnostics.removed_triangles == 0 {
                String::from("No triangles matched the gem target; geometry is unchanged.")
            } else {
                format!("Replaced {} triangles with {}; fitted radius {:.4}. Select a complete blob to keep the surrounding mesh closed.",
                    diagnostics.removed_triangles, diagnostics.added_triangles, diagnostics.fitted_radius)
            };
            Ok((result, message, None))
        }
        EditOperation::Decimate(params) => {
            check_params(params.validation_error())?;
            let (result, diagnostics) = decimate_mesh(mesh, params);
            Ok((result, format!("QEM: {} → {} triangles, {} → {} vertices (cell {:.5}).",
                diagnostics.input_triangles, diagnostics.output_triangles,
                diagnostics.input_vertices, diagnostics.output_vertices, diagnostics.used_cell_size), None))
        }
    }
}

fn subdivided(mesh: &Mesh, max_edge_len: Option<f32>) -> Result<Cow<'_, Mesh>, String> {
    match max_edge_len {
        Some(length) if !length.is_finite() || length <= 0.0 =>
            Err(String::from("Subdivision edge length must be finite and positive.")),
        Some(length) if mesh.indices.len() / 3 < DEFAULT_MAX_TRIANGLES => Ok(Cow::Owned(
            subdivide_to_max_edge(mesh, length, DEFAULT_MAX_ITERATIONS, DEFAULT_MAX_TRIANGLES),
        )),
        _ => Ok(Cow::Borrowed(mesh)),
    }
}

fn deformation_message(label: &str, diagnostics: DeformDiagnostics) -> String {
    format!("{label}: {:.2}°, curvature {:.5}; {} triangles, {} anti-pinch clamps.",
        diagnostics.max_bend_angle_deg, diagnostics.effective_curvature,
        diagnostics.triangle_count, diagnostics.pinch_clamped_vertices)
}

fn append_mesh(mesh: &Mesh, mut addition: Mesh) -> Result<Mesh, String> {
    let total_vertices = mesh.vertices.len().checked_add(addition.vertices.len())
        .filter(|&count| count <= u32::MAX as usize)
        .ok_or_else(|| String::from("The combined mesh has too many vertices."))?;
    let offset = mesh.vertices.len() as u32;
    for index in &mut addition.indices { *index += offset; }
    let mut vertices = Vec::with_capacity(total_vertices);
    vertices.extend_from_slice(&mesh.vertices);
    vertices.append(&mut addition.vertices);
    let mut indices = Vec::with_capacity(mesh.indices.len() + addition.indices.len());
    indices.extend_from_slice(&mesh.indices);
    indices.append(&mut addition.indices);
    Ok(Mesh::new(vertices, indices))
}

/// A bounded, clearly labeled emergency visualization. Sampling retains actual
/// source triangle positions for picking, with no connection across gaps.
fn sample_preview(mesh: &Mesh) -> Mesh {
    let triangles = mesh.indices.len() / 3;
    let count = triangles.min(PREVIEW_CEILING);
    let mut remap = HashMap::<u32, u32>::with_capacity(count * 3);
    let mut vertices = Vec::with_capacity(count * 3);
    let mut indices = Vec::with_capacity(count * 3);
    for sample in 0..count {
        let triangle = ((sample as u128 * triangles as u128) / count as u128) as usize;
        for &source_index in &mesh.indices[triangle * 3..triangle * 3 + 3] {
            let index = *remap.entry(source_index).or_insert_with(|| {
                let index = vertices.len() as u32;
                vertices.push(mesh.vertices[source_index as usize]);
                index
            });
            indices.push(index);
        }
    }
    Mesh::new(vertices, indices)
}

fn reserve_output(
    input: &Path,
    folder: &Path,
    suffix: &str,
    format: MeshFormat,
) -> Result<(PathBuf, File), String> {
    let extension = match format { MeshFormat::Obj => "obj", _ => "stl" };
    let stem = input.file_stem().unwrap_or_else(|| OsStr::new("mesh"));
    for ordinal in 0..10_000_u32 {
        let mut name = stem.to_os_string();
        name.push(format!("_{suffix}"));
        if ordinal != 0 { name.push(format!("_{ordinal}")); }
        name.push(format!(".{extension}"));
        let path = folder.join(name);
        match OpenOptions::new().write(true).create_new(true).open(&path) {
            Ok(file) => return Ok((path, file)),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(format!("{}: {error}", path.display())),
        }
    }
    Err(String::from("Could not find an unused batch output filename."))
}

struct PendingOutput {
    path: PathBuf,
    complete: bool,
}

impl Drop for PendingOutput {
    fn drop(&mut self) {
        if !self.complete { let _ = std::fs::remove_file(&self.path); }
    }
}

/// The same geometry-only records as the core exporters, written incrementally.
fn write_mesh(mesh: &Mesh, file: File, format: MeshFormat) -> io::Result<()> {
    let mut output = BufWriter::new(file);
    match format {
        MeshFormat::Obj => {
            writeln!(output, "# planar-bend triangle mesh")?;
            for vertex in &mesh.vertices {
                let [x, y, z] = vertex.position;
                writeln!(output, "v {x} {y} {z}")?;
            }
            for vertex in &mesh.vertices {
                let [u, v] = vertex.uv;
                writeln!(output, "vt {u} {v}")?;
            }
            for vertex in &mesh.vertices {
                let [x, y, z] = vertex.normal;
                writeln!(output, "vn {x} {y} {z}")?;
            }
            for triangle in mesh.indices.chunks_exact(3) {
                let [a, b, c] = [triangle[0], triangle[1], triangle[2]]
                    .map(|index| u64::from(index) + 1);
                writeln!(output, "f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}")?;
            }
        }
        MeshFormat::StlBinary | MeshFormat::StlAscii => {
            let binary = format == MeshFormat::StlBinary;
            if binary {
                let mut header = [0_u8; 84];
                header[..11].copy_from_slice(b"planar-bend");
                let count = (mesh.indices.len() / 3) as u32;
                header[80..].copy_from_slice(&count.to_le_bytes());
                output.write_all(&header)?;
            } else { writeln!(output, "solid planar_bend")?; }
            for triangle in mesh.indices.chunks_exact(3) {
                let points = [triangle[0], triangle[1], triangle[2]]
                    .map(|index| mesh.vertices[index as usize].position);
                let normal = facet_normal(points);
                if binary {
                    let mut record = [0_u8; 50];
                    for (index, value) in normal.iter().chain(points.iter().flatten()).enumerate() {
                        record[index * 4..index * 4 + 4].copy_from_slice(&value.to_le_bytes());
                    }
                    output.write_all(&record)?;
                } else {
                    let [nx, ny, nz] = normal;
                    writeln!(output, "  facet normal {nx} {ny} {nz}\n    outer loop")?;
                    for [x, y, z] in points { writeln!(output, "      vertex {x} {y} {z}")?; }
                    writeln!(output, "    endloop\n  endfacet")?;
                }
            }
            if !binary { writeln!(output, "endsolid planar_bend")?; }
        }
    }
    output.flush()
}

fn facet_normal(points: [[f32; 3]; 3]) -> [f32; 3] {
    let [a, b, c] = points.map(|point| point.map(f64::from));
    let ab: [f64; 3] = std::array::from_fn(|axis| b[axis] - a[axis]);
    let ac: [f64; 3] = std::array::from_fn(|axis| c[axis] - a[axis]);
    let normal = [ab[1] * ac[2] - ab[2] * ac[1], ab[2] * ac[0] - ab[0] * ac[2],
        ab[0] * ac[1] - ab[1] * ac[0]];
    let length = normal[0].hypot(normal[1]).hypot(normal[2]);
    if length > 0.0 { normal.map(|value| (value / length) as f32) } else { [0.0; 3] }
}
