# -
主要实现如下四个内容一实现钻切内容2实现拉弯内容3实现抹平内容4实现填字内容

## planar-bend

A standalone Rust geometry library for desktop, future WASM/mobile frontends,
and headless batch processing. Pure `std`, an empty `[dependencies]` section,
and no Blender, renderer, windowing, or GPU runtime requirement.

### Embed in a UI

```rust
use planar_bend::{CurvatureComponent, Mesh, ReferencePlane};

let mesh = Mesh::vertical_relief_panel(100.0, 80.0, 2.0, 8, 8);
let mut bend = CurvatureComponent::new(mesh);
bend.set_plane(ReferencePlane::XY);
bend.set_center_normalized(0.5, 0.5);
bend.set_max_edge_len(Some(5.0));
bend.set_angle_degrees(60.0);
let (preview, diagnostics) = bend.update();
let export_bytes = preview.to_stl_binary_bytes();
assert!(diagnostics.min_inner_clearance >= 0.04999);
```

`update()` returns `(&Mesh, DeformDiagnostics)` and performs no deformation when
its state is clean. Subdivision is cached separately and rebuilt only when
`max_edge_len` changes. Every update starts from the immutable source or its
subdivision cache, avoiding accumulated slider error. `reset_flat()` resets the
control to zero; other settings, including optional subdivision, remain in place.

### Public surface

| Module | Main exports |
| --- | --- |
| `mesh` | `Vertex`, `Mesh`, `flat_disc`, `vertical_relief_panel`, `detect_reference_plane`, smooth and crease-aware normal reconstruction |
| `io` | `MeshFormat`, byte/string STL and OBJ methods, `Mesh::load` and `Mesh::save` |
| `subdivide` | `subdivide_to_max_edge`, default iteration and triangle limits |
| `math` | `CurvatureParams`, `BendControl`, `BendMode`, `ReferencePlane`, `FalloffProfile`, `deform_mesh`, `DeformDiagnostics`, `CurvatureUniform`, `CURVATURE_WGSL` |
| `component` | `CurvatureComponent`, slider setters, `set_params`, `params`, `is_dirty`, `update`, `uniform` |
| `batch` | `BatchJob`, `BatchResult`, `run_batch` |

All main types are also re-exported from the crate root. `PlanarMesh` is a
compatibility alias for `Mesh`; `Mesh::grid` supplies an optional flat XZ grid.

#### Coordinates and controls

`ReferencePlane::XY` uses X/Y as U/V and Z as height; XZ uses X/Z and height Y;
YZ uses Y/Z and height X. The default, `AutoThinAxis`, selects the smallest
source bounding-box extent as height. Set the plane explicitly for tall relief
whose height is larger than one of its planar dimensions.

`center` is expressed in the selected U/V coordinates. `neutral_plane` selects
the reference height between source bounds: 0 is minimum, 0.5 midpoint, and
1 maximum. The reference-surface center stays fixed and tangent-level. With
positive curvature and `pull_direction = 1`, surrounding points bend toward
negative height, leaving the fixed center as the dome's high point. Reversing
either the signed control or pull direction reverses the bend.

`AngleDegrees(a)` converts to `k = radians(a) / span`, where span is the largest
active distance from the center among source vertices. Cylinders use only U
or V; elliptical mode measures distance after dividing U/V by its positive
scale factors. The angle is center-to-edge, not edge-to-edge. `Curvature(k)`
accepts any finite signed value without a UI-style range clamp. A zero span
or zero effective curvature is an exact identity, including normals and indices.

Uniform arcs use stable `sinc`/`cosc` formulas with Taylor expansions below
`|theta| = 1e-4`. Smoothstep and center-focused falloffs integrate a varying
tangent angle with a fixed, small Simpson quadrature. Circular/cylindrical
neutral paths preserve radial arc length; numerical falloff integration is
approximate, and elliptical scaling is not an isometry.

Thickness is measured relative to the neutral height and offset along the
deformed unit normal. Paired planar points retain their separation unless
anti-pinch protection activates. With `preserve_thickness = false`, height
instead stays along the original height axis, remaining continuous at zero.

#### Local protection and shading

Anti-pinch protection defaults on and smoothly limits inward normal offsets
to a local clearance factor of at least 0.05. Elliptical deformation uses a
conservative curvature bound. Diagnostics contain the resolved curvature,
maximum tangent angle, minimum **post-clamp** clearance factor, clamped source
vertex count, and triangle count. Clearance is dimensionless, not a collision
distance. Counts refer to prepared vertices before crease-related duplication.

This local safeguard does not detect intersections between distant triangles
or prevent the neutral surface from wrapping at extreme angles. A clamp can
reduce inner wall thickness; preserving arbitrary thickness and preventing all
self-intersections simultaneously is not possible at arbitrary curvature.

The default crease threshold is 35 degrees. Adjacent face normals below the
threshold are area-weighted over connected smooth fans. Hard edges split
normal/UV vertices while retaining coincident positions, so the surface stays
geometrically closed even when its shading indices are split. Flat identity
preserves the original normals rather than rebuilding them.

#### Files and bounded subdivision

Byte-first methods are `Mesh::from_stl_bytes`, `to_stl_binary_bytes`,
`to_stl_ascii_string`, `from_obj_str`, and `to_obj_string`. File wrappers use
the same parsers. STL detection checks the binary count-derived length first,
including binary headers beginning with `solid`. Import welds positions within
`1e-5` model units; details smaller than that tolerance may merge. Exported
face normals follow the supplied triangle winding. Invalid geometry and holes
in the input are not repaired by export.

OBJ supports `v`, `vt`, `vn`, positive/negative face indices, missing attributes,
and convex polygon fans. Materials and smoothing-group metadata are ignored;
concave polygons should be triangulated by the exporting application. A future
GLB adapter belongs in a separate optional crate and can construct `Mesh`.

Subdivision marks overlong edges globally and shares their midpoints. A whole
conforming pass must fit its budget before it is applied, preventing new
T-junctions on a conforming input. Defaults are 4 passes and 200,000 triangles;
the absolute pass cap is 16 and triangle cap 200,000. Limits can leave overlong
edges. Inputs already over budget are returned without further subdivision.
These limits bound refinement, not input-file size. Malformed numeric input
returns an I/O error; manually constructed meshes require finite vertices,
valid triangle indices, and accurate bounds (`Mesh::new` calculates bounds).

#### Batch and optional shader integration

```rust
use planar_bend::{run_batch, BatchJob, BendControl, CurvatureParams, MeshFormat};

let results = run_batch(&[BatchJob {
    input_path: "panel.stl".into(),
    output_path: "panel-bent.obj".into(),
    params: CurvatureParams {
        control: BendControl::AngleDegrees(30.0),
        max_edge_len: Some(5.0),
        ..Default::default()
    },
    output_format: MeshFormat::Obj,
}]);
// Each result.result is io::Result<DeformDiagnostics>; failed jobs do not stop others.
```

Jobs run sequentially and replace the requested output files. Parent directories
must already exist. The byte APIs work without filesystem access; batch and path
wrappers are for hosts providing a filesystem.

`params.to_uniform(&prepared_mesh)` or `component.uniform()` resolves the mesh's
span, height, plane and angle into a 64-byte `#[repr(C, align(16))]` value.
`CURVATURE_WGSL` supplies `curvature_deform_vertex` with matching position math;
the host provides bindings and an entry point. GPU analytic normals are a
preview approximation; final triangle-based crease normals and subdivision
are CPU operations. CPU intermediates use f64, GPU math uses f32, and final
coordinates must fit f32. Shader execution is not part of the local tests.

### Fast verification

Exactly five small unit tests are defined in `src/lib.rs`:

```text
cargo check -p planar-bend
cargo test -p planar-bend --lib
```
