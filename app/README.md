# Planar Bend desktop

A standalone Windows application for the `planar-bend` geometry core. The five
editing tools are Bend / Unbend, Erase, Text, Brush, and Gem Cut. A sixth sidebar
section contains QEM decimation and batch export.

## Get the Windows executable

1. Open the repository's **Actions** tab and select **Windows executable**.
2. Open a successful run for `main` or the feature branch.
3. Download **planar-bend-windows-exe** from that run's **Artifacts** section.
4. Extract the archive and launch `planar-bend-app.exe` on Windows.

The workflow also supports **Run workflow** and builds automatically on pull
requests and pushes to `main` or `feat/**`. The executable is produced by:

```sh
cargo build --release -p planar-bend-app
```

It lives at `target/release/planar-bend-app.exe`. A Rust installation is needed
to build the app, but not to run the resulting executable. For desktop development
with an installed Rust toolchain, use `cargo run -p planar-bend-app`.

The root package remains a pure-`std` library with an empty `[dependencies]`
section. Workspace `default-members = ["."]` keeps the existing root
`cargo check` and `cargo test --lib` commands focused on that library. The app's
only direct dependencies are the core crate, `eframe = "0.29"` with its default
features, and `rfd = "0.15"`.

## Open, inspect, and export

Use **Open STL / OBJ**, drag a single STL/OBJ onto the window, or choose
**Load Sample Disc** / **Load Sample Vertical Panel**. Loading automatically
frames the model and sets sensible tool dimensions in the model's own units.
The reference plane initially follows the model's thinnest axis and then stays
explicit, so a bend does not silently change the selected height axis.

| Control | Orbit View | Pick / Apply Tool |
| --- | --- | --- |
| Left drag | Orbit around the camera target | No edit or camera orbit |
| Left click | No edit | Pick the nearest visible preview-triangle hit |
| Right drag or Shift + left drag | Pan in the screen plane | Pan in the screen plane |
| Mouse wheel | Exponential zoom | Exponential zoom |
| Reset View | Frame the full working model | Frame the full working model |

Yaw follows the drag direction. Pitch stops at **−89° / +89°** and never rolls
or flips. In Pick mode, clicking places the selected tool's center; **Brush**
stamps immediately. The other tools require their **Apply** or **Replace**
button. Dragging in Orbit View cannot sculpt or otherwise edit geometry.

**Export Binary STL** and **Export OBJ** always save the full working mesh,
including explicit edits. **Undo** restores previous edits, and **Reset to
Original** restores the loaded input. Reset to Original is itself undoable.
History retains up to eight states within an approximate 256 MiB history budget;
one previous state is retained even if that one model exceeds the budget. Original
and unchanged snapshots share mesh allocations instead of copying buffers.

## Editing tools

| Tool | Controls and behavior |
| --- | --- |
| Bend / Unbend | Signed angle or curvature; source angle for Unbend; spherical, elliptical, cylindrical U/V modes; center, plane, outward side, neutral fraction, thickness preservation, falloff, anti-pinch, and optional bounded subdivision. Live diagnostics estimate the next operation on the preview; **Apply** processes the full mesh. |
| Erase | Circular region, radius, inward-only or flatten-all behavior, and feather width. Automatically estimates the base from the boundary ring, with a manual base-height option. |
| Text | English glyphs, alignment, height, stroke width, spacing, signed depth, bevel, rotation, and anchor. **SDF Stamp** displaces the surface. **3D Extrude** adds closed lettering solids at the picked or manually entered height. |
| Brush | Signed strength, 3D radius, Smoothstep / Gaussian / Linear / Flat Top falloff, and surface-normal or selected outward plane-normal displacement. Click in Pick mode or use **Stamp at current center**. |
| Gem Cut | Octahedron, Dodecahedron, Icosahedron, Faceted 24, Pyramid, and Brilliant Cut. Adjust the sphere center/radius, auto-fit, radius scale, XYZ rotation, and style-specific parameters before replacing. |

Plane coordinates are XY → U=X, V=Y, height=Z; XZ → U=X, V=Z, height=Y;
YZ → U=Y, V=Z, height=X. A picked surface position maps through the selected
plane. Brush and gem centers use all three world coordinates.

Use uniform source falloff, the original reference plane and neutral fraction,
and an accurate source angle when unbending. Source angle stays strictly within
±180° because wrapped arcs are ambiguous. The live diagnostics are a preview
estimate without subdivision; the expandable **Last full-mesh apply** section
shows actual `DeformDiagnostics` from the last completed operation.

Text stamping needs sufficiently dense surface geometry. Use bounded subdivision
before stamping, or choose extrusion for low-poly lettering. Extrusion appends
separate closed solids and does not Boolean-union them with the base; negative
extrusion depth creates inward solids, not a carved recess. Use SDF Stamp for
debossing. Gem replacement remains closed when its selection covers a whole
closed blob; replacing part of an attached surface can leave an open cut.

## Large meshes and the viewport

The renderer transforms and rasterizes triangles in Rust on the CPU. It includes
near-plane clipping, backface culling, a perspective-correct Z buffer, key/fill/
ambient lighting, optional wireframe, and tool markers. It uploads one cached
`egui::ColorImage` through a `TextureHandle`; there is no custom GPU shader or 3D
backend code. Eframe still uses its default native graphics backend to display
the window and texture.

The raster size is capped at approximately 800,000 pixels, and an unchanged
camera/model reuses its texture. Models over **80,000 triangles** automatically
receive a cached QEM preview with **35,000 target triangles**. Full-resolution
geometry remains separate for editing and export. If QEM cannot produce a preview
within 70,000 triangles, a clearly labeled sparse triangle preview keeps rendering
bounded; it has gaps, and a click through a gap cannot pick a triangle.

Preview generation, file parsing, edits, exports, and batches run in background
workers. During an operation, editing controls are disabled and the viewport
camera remains usable. Invalid parameters and core geometry errors appear in
the status area; failed edits leave the working mesh and undo history intact.

**Decimate Now** intentionally changes the full working mesh and therefore its
exports. QEM target counts are approximate; spatial clustering does not guarantee
manifoldness or exact preservation of every small feature. Inspect the result
and use Undo when necessary.

## Batch export

Drop multiple files to add them to **Batch Queue**, or use **Add files…**. A single
drop while another operation is running is also queued. Choose an output folder,
select Binary STL or OBJ, then use **Run Batch Bend** or **Run Batch Gem Replace**.

The batch takes a snapshot of the current Bend or Gem settings. Centers and radii
are interpreted in each file's own coordinates. Select **Auto** as the reference
plane to detect it independently for each input. Batch Bend uses the Bend settings;
it does not run Unbend. Each file is processed sequentially, without generating
a viewport preview, and a failure does not stop the remaining files.

Outputs use `_bend` or `_gem` filename suffixes. Existing paths are preserved,
with numeric suffixes for collisions, including inputs with the same basename.
Per-file success paths and errors appear in the Batch results list. Batch work
does not change the mesh currently open in the viewport.

## Windows smoke check

After downloading an Actions build:

1. Load the vertical panel, orbit horizontally and vertically, verify the pole
   stops, pan, zoom, and reset. Keep Orbit View active while dragging over relief
   and confirm the working mesh does not change.
2. Switch to Pick mode, place a bend center, apply, then Undo. Exercise erase,
   positive/negative text stamping, brush clicks, and a gem replacement.
3. Export both file formats, reload them, and verify the intended geometry.
4. Open a large mesh and confirm the status distinguishes working and preview
   triangle counts. Orbit, export the full mesh, then explicitly decimate and Undo.
5. Drop multiple files, run each batch operation into a chosen folder, and inspect
   the per-file results. Repeat once to confirm existing outputs are preserved.
