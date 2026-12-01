# -
主要实现如下四个内容一实现钻切内容2实现拉弯内容3实现抹平内容4实现填字内容

## planar-bend

A standalone Rust geometry library for desktop, future WASM/mobile frontends,
and headless batch processing. Pure `std`, an empty `[dependencies]` section,
and no Blender, renderer, windowing, or GPU runtime requirement.

### Windows desktop app

The optional [`app/`](app/README.md) workspace member provides a standalone
`planar-bend-app.exe`: a software Z-buffer 3D viewport with turntable orbit/pick
modes, Bend / Unbend, Erase, Text, Brush, Gem Cut, QEM preview/decimation, undo,
STL/OBJ import/export, and drag-and-drop batch processing. The root library stays
dependency-free; only the desktop member depends on `eframe` and `rfd`.

Download **planar-bend-windows-exe** from a successful **Windows executable**
GitHub Actions run, or build on Windows with
`cargo build --release -p planar-bend-app`. See the [desktop guide](app/README.md)
for controls, preview/full-mesh behavior, and batch output rules. Workspace default
members keep root `cargo check` and `cargo test --lib` focused on the core crate.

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
| `unbend` | `unbend_mesh`, `UnbendParams` |
| `erase` | `erase_region`, `EraseRegion`, `EraseDirection`, `EraseParams`, `EraseDiagnostics` |
| `sculpt` | `apply_brush_stroke`, `apply_brush_strokes`, `BrushStroke`, `BrushFalloff`, `BrushDirection`, `SculptDiagnostics` |
| `gem_cut` | `generate_gem_mesh`, `GemCutStyle`, `GemCutParams`, `ReplacementTarget`, `GemReplaceParams`, `GemReplaceDiagnostics`, `replace_with_gem`, `run_gem_replace_batch`, `GemReplaceBatchJob`, `GemReplaceBatchResult`, `MAX_GEM_SEGMENTS` |
| `text_emboss` | `stamp_text_sdf`, `generate_extruded_text_mesh`, `TextAlign`, `TextStampParams`, `TextStampDiagnostics` |
| `decimate` | `decimate_mesh`, `DecimateTarget`, `DecimateParams`, `DecimateDiagnostics` |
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

### Reverse unbending and curvature reduction

```rust
use planar_bend::{deform_mesh, unbend_mesh, BendControl, CurvatureParams,
    Mesh, ReferencePlane, UnbendParams};

let flat = Mesh::vertical_relief_panel(100.0, 80.0, 2.0, 8, 8);
let (curved, _) = deform_mesh(&flat, &CurvatureParams {
    control: BendControl::AngleDegrees(90.0), plane: ReferencePlane::XY,
    ..Default::default()
});
let (relaxed, diagnostics) = unbend_mesh(&curved, &UnbendParams {
    source_control: BendControl::AngleDegrees(90.0),
    target_control: BendControl::AngleDegrees(60.0), // 0.0 fully flattens
    plane: ReferencePlane::XY, ..Default::default()
});
```

Unbending first recovers neutral coordinates and normal relief, then calls the
existing deformation path for the target. It supports spherical, elliptical,
and both cylindrical modes. Circular source angles recover the original span
and neutral height analytically; elliptical offsets use a bounded ellipsoid
footpoint solve and a damped fit. Curvature controls fit the neutral height.
The original flat-bounds meaning of `neutral_plane` is retained: using the bent
bounding box directly would shift relief. Tiny-curvature inversion uses f64
intermediates and stable rationalized height and `sinc`/`cosc` expressions.

Use the same center, plane, mode, pull direction and neutral fraction that
describe the source. Specify the plane explicitly for strong bends, where the
thinnest bounding-box axis can change. Source deformation must be uniform and
on its regular, unwrapped normal-offset branch; source angles must lie strictly
between -180 and 180 degrees. A supplied curvature needs an identifiable
nonoverturning cap. With `preserve_thickness = false`, source angles are limited
to [-90, 90] degrees because their projected arcs cannot distinguish overhangs.
Source anti-pinch clipping has discarded information and cannot be undone.
Singular or inconsistent source fits produce a descriptive panic. Target
anti-pinch behavior and diagnostics retain their existing meaning.

### Regional erase to base

```rust
use planar_bend::{erase_region, EraseDirection, EraseParams, EraseRegion,
    Mesh, ReferencePlane};

let panel = Mesh::vertical_relief_panel(2.0, 2.0, 0.2, 4, 4);
let (erased, diagnostics) = erase_region(&panel, &EraseParams {
    region: EraseRegion::Circle { center: [0.0; 2], radius: 1.0 },
    direction: EraseDirection::InwardToBase,
    plane: ReferencePlane::XY, feather_width: 0.1,
    base_height: None, ..Default::default()
});
```

Regions also accept `Polygon { points }`, using an implicitly closed, simple
polygon of either winding. Distances and boundaries use the selected plane's
U/V coordinates. `pull_direction` identifies the outward height sign.
`InwardToBase` moves only above-base protrusions; `FlattenAll` also raises
recesses on the outward-facing surface, leaving a closed panel's backing alone.
Above-base sidewalls and undersides are erased regardless of their orientation.
Surface facing is derived from triangle winding, not saved vertex normals.

Feathering uses a C1 smoothstep entirely inside the boundary. Boundary and
outside positions stay exactly fixed. A zero feather width disables blending.
An automatic base is the median height of unique outward-facing positions in
the boundary band, including samples just outside it; zero width requires
samples on the boundary itself. Choose a quiet band around the unwanted relief.
If an occupied region has no band samples, supply `base_height` or widen the
band: the algorithm reports a descriptive panic instead of guessing from distant
geometry. `Some(height)` uses an absolute height on the selected plane.

`affected_vertices` counts moved source vertices; `clamped_vertices` counts
those reaching the base at full strength. `estimated_base_height` reports the
resolved base, including explicit values. Normals are rebuilt with the requested
crease angle. Both operations retain triangle connectivity and coincident seams.
Neither performs remeshing: erasing a true overhang can collapse or overlap faces,
and a base passing through the backing cannot preserve solid thickness.

### Local brush sculpting

```rust
use planar_bend::{apply_brush_strokes, BrushDirection, BrushFalloff, BrushStroke, Mesh};

let panel = Mesh::vertical_relief_panel(4.0, 4.0, 0.2, 8, 8);
let strokes = [
    BrushStroke { center: [0.0, 0.0, 0.125], radius: 0.8, strength: 0.1,
        falloff: BrushFalloff::Smoothstep, direction: BrushDirection::SurfaceNormal,
        ..Default::default() },
    BrushStroke { center: [0.8, 0.0, 0.125], radius: 0.5, strength: -0.04,
        ..Default::default() },
];
let (sculpted, diagnostics) = apply_brush_strokes(&panel, &strokes);
```

Brush distances are measured in the current **3D** mesh coordinates, so strokes
also work on curved surfaces. Positive strength raises along the chosen unit
direction; negative strength indents. Smoothstep is the default falloff. Gaussian
is normalized to zero at the sphere boundary, Linear uses a linear ramp, and
`FlatTop { inner_ratio }` keeps a constant center with a smooth outer ramp. Ratios
are in [0, 1]; exactly 1 intentionally selects a hard brush.

`SurfaceNormal` uses normalized vertex normals. Coincident UV/normal seam copies
share an averaged direction to keep their positions together. Zero/cancelling
normals fall back to geometric normals, then +Z. `PlaneNormal(XY/XZ/YZ)` uses
+Z/+Y/+X respectively; `Custom` normalizes its finite, nonzero direction. A 3D
brush can reach both sides of a thin panel when its radius includes both sides.

Boundary and outside positions and UVs stay fixed for each stroke. Global normal
reconstruction can update their shading normals when an adjacent triangle moves.
For a sequence, later normal strokes refresh unsplit normals after geometry
changes. Crease-aware reconstruction runs once at the end with the last stroke's
crease threshold. An empty sequence returns an exact clone. Diagnostics count
original vertices whose final positions changed and report the largest **net**
displacement, excluding vertices appended for shading. Large strokes can still
fold a surface; connectivity preservation is not collision prevention.

### Parametric gem cuts and replacement

```rust
use planar_bend::{generate_gem_mesh, replace_with_gem, GemCutParams, GemCutStyle,
    GemReplaceParams, ReplacementTarget};

let blob = generate_gem_mesh(&GemCutParams {
    style: GemCutStyle::Octahedron, center: [3.0, 0.0, 0.0], radius: 1.0,
    ..Default::default()
});
let (crisp, diagnostics) = replace_with_gem(&blob, &GemReplaceParams {
    target: ReplacementTarget::SphereRegion { center: [3.0, 0.0, 0.0], radius: 1.1 },
    style: GemCutStyle::Icosahedron, auto_fit: true, ..Default::default()
});
```

| Style | Polygon facets | Stored triangles |
| --- | ---: | ---: |
| Octahedron | 8 | 8 |
| Dodecahedron | 12 pentagons | 36 |
| Icosahedron | 20 | 20 |
| Faceted24 (tetrakis hexahedron) | 24 | 24 |
| Pyramid (N-sided bipyramid) | 2N | 2N |
| BrilliantCut (N ring segments) | 2N + 1 | 4N - 2 |

Each polygon facet has one flat normal, including its internal triangulation.
The default is an 8-segment brilliant cut with table ratio 0.55, crown height
0.2 and pavilion depth 0.6. Pyramid height ratios and brilliant dimensions are
relative to the initial girdle radius. Canonical meshes are normalized to their
circumscribed sphere, then receive `radius`, positive axis `scale`, fixed-axis
X/Y/Z rotations in that order, and translation to `center`. With unit scales,
vertices lie at or inside `radius`; general scales give a bound of
`radius * max(scale)`, subject to f32 rounding. Configurable ring counts are
limited to 3..=4096. Nonfinite, invalid, overflowing or collapsed transforms are
rejected with descriptive messages instead of producing invalid geometry.

Replacement selects triangles whose centroids lie inside or on the sphere.
Automatic fitting uses the centroid and RMS radius of unique positions referenced
by those triangles; normal/UV duplication does not bias the fit. Selected triangle
corners outside the selection sphere still participate. `fitted_radius` reports
the fit **before** `radius_scale`; with `auto_fit = false`, diagnostics report the
target center/radius. A selection with no triangles returns an unchanged clone
and zero removals/additions. Unreferenced old vertices are compacted out after a
successful replacement, while retained vertex attributes stay unchanged.

The inserted gem is watertight. Removing a complete closed blob component also
keeps the combined mesh closed. Removing part of an attached component can leave
a boundary: this routine does not stitch the gem to that boundary or perform a
boolean union. Use a region that contains the complete component for closed-blob
replacement. `run_gem_replace_batch(&[GemReplaceBatchJob { ... }])` follows
`run_batch`: sequential load/replace/save, one mesh at a time, with per-job
`io::Result<GemReplaceDiagnostics>` values. Parameter, fit, generation and I/O
errors fail that job while later jobs continue. Existing outputs are replaced;
parent directories must already exist.

### English text embossing, debossing and extrusion

```rust
use planar_bend::{stamp_text_sdf, generate_extruded_text_mesh, Mesh,
    ReferencePlane, TextAlign, TextStampParams};

let panel = Mesh::vertical_relief_panel(3.0, 2.0, 0.2, 24, 16);
let params = TextStampParams {
    text: "HI".into(), plane: ReferencePlane::XY, letter_height: 1.0,
    stroke_width: 0.2, depth: 0.025, bevel_width: 0.025,
    align: TextAlign::Center, ..Default::default()
};
let (embossed, diagnostics) = stamp_text_sdf(&panel, &params);
let (debossed, _) = stamp_text_sdf(&panel, &TextStampParams {
    depth: -0.025, ..params.clone()
});
let lettering = generate_extruded_text_mesh(&TextStampParams {
    text: "A1-Z".into(), depth: 0.12, ..params
});
```

The built-in vector alphabet supports A-Z, lowercase mapped to uppercase,
digits, space, and `- . / : _`. Unsupported characters are rejected explicitly.
Glyphs use a monospaced centerline box two-thirds as wide as `letter_height`;
round stroke caps extend half `stroke_width` beyond their endpoints. Spacing is
an additional advance relative to letter height, default 0.25. Alignment uses
the complete advance box including whitespace and end caps. `center` anchors
horizontal alignment and the vertical cap-height midpoint; `rotation_deg`
rotates the layout in-plane around that anchor. `glyph_count` excludes spaces.

Stamping evaluates analytic segment-capsule distances and combines strokes by
their minimum field value. Thus overlaps do not stack displacement; the field's
interior overlap magnitude is not a general exact union-boundary distance.
Positive depth embosses and negative depth debosses in `pull_direction` along
the selected **plane normal**, on outward-facing triangles only. This works on
planar and curved height-field surfaces, retaining the reverse-facing backing.
An inward C1 smoothstep band of `bevel_width` softens the stroke walls; zero width
uses full depth strictly inside. Boundary/outside positions and UVs stay fixed,
while crease-aware normals are rebuilt. Sufficient surface sampling is required;
stamping does not add triangles or prevent deep engraving from crossing a back wall.

Standalone extrusion joins stroke footprints using a shared clipped grid, then
adds two caps and boundary-only sidewalls. Letter counters (such as the hole in
A) remain open, and stroke intersections have no overlapping internal prism
walls. Its contour is a polygonal approximation with spacing at most
`stroke_width / 3` and `letter_height / 16`. The grid is limited to 65,536 cells;
requests exceeding that budget fail before allocation. Rotation is applied after
tessellation to avoid an oversized grid for rotated strings. Extrusion spans
height zero to `depth * pull_direction`, uses flat caps/vertical walls, and
resolves `AutoThinAxis` to XY. `bevel_width` affects stamping only. Empty text,
space-only text and zero depth yield empty extrusion geometry. Collapsed or
unrepresentable f32 contours are rejected rather than returned as broken solids.

### Spatial QEM decimation

```rust
use planar_bend::{decimate_mesh, DecimateParams, DecimateTarget, Mesh};

let dense = Mesh::vertical_relief_panel(4.0, 4.0, 0.2, 24, 24);
let (reduced, diagnostics) = decimate_mesh(&dense, &DecimateParams {
    target: DecimateTarget::TargetTriangles(400),
    preserve_boundaries: true, ..Default::default()
});
```

The decimator uses expected-linear hash clustering and input scans, without an
edge-collapse priority queue. It accumulates area-weighted symmetric 4x4 plane
quadrics **per cell**, using f64 local coordinates. Representatives solve a
ridge-regularized 3x3 system around the cell vertex average, fall back to that
average when necessary, and stay within the source points' box in their cell.
Weighted boundary-plane quadrics protect open edges. Boundary detection uses
geometric positions so UV/normal seams are not mistaken for open borders.
Signed dominant-normal buckets separate nearby opposing sheets; bounds classes
and sparse-extrema neighborhoods help retain dimensions and isolated relief peaks.

`TargetTriangles` estimates cell size from area/bounds and evaluates at most two
passes against the original mesh, selecting the closer nonempty reduction.
`CellSize` performs one pass. Target counts are approximate, and detail/feature
constraints may prevent reaching a requested budget. Inputs already at or below
the target return an exact clone; if no nonempty reduction is available, the
original is retained. `used_cell_size = 0` identifies unchanged results.

Collapsed/zero-area triangles and duplicate remapped faces are removed before
crease-aware normal reconstruction. Output vertex counts include shading splits.
UVs are averaged from one representative per welded position, so texture seams
are not preserved. The working storage is linear in input size (including edge
metadata when boundary protection is enabled). Spatial clustering is an
approximation: it does not guarantee manifoldness, component separation, or
exact preservation of every sharp feature. No million-triangle benchmark is
part of the small test suite.

### Fast verification

The five original library tests are retained. Phase 2 adds exactly four small
tests in `src/unbend.rs` and `src/erase.rs`, covering recovery and reduced bending,
tiny/zero curvature, circle/polygon automatic erasure, and inward-only behavior.
Phase 3 adds exactly four more small tests in `src/sculpt.rs` and `src/gem_cut.rs`
for raise/indent, multi-stroke seam preservation, all six generated gem styles,
and fitted replacement of a separate spherical component.
Phase 4 adds exactly four tests for HI emboss/deboss, A1-Z closed extrusion,
dense panel QEM reduction/bounds, and an exact below-target clone
(17 library tests total).

```text
cargo check
cargo test --lib
```
