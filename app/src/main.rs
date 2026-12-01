#![forbid(unsafe_code)]
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod camera;
mod operations;
mod viewport;

use camera::Camera;
use eframe::egui;
use operations::{BatchOperation, EditOperation, PreparedMesh};
use planar_bend::{
    BendControl, BendMode, BrushDirection, BrushFalloff, BrushStroke, CurvatureParams,
    DecimateParams, DecimateTarget, DeformDiagnostics, EraseDirection, EraseParams,
    EraseRegion, FalloffProfile, GemCutStyle, GemReplaceParams, Mesh, MeshFormat,
    ReferencePlane, ReplacementTarget, TextAlign, TextStampParams, UnbendParams,
};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::time::{Duration, Instant};
use viewport::{InteractionMode, Marker, Viewport};

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1280.0, 820.0])
            .with_min_inner_size([860.0, 580.0]),
        ..Default::default()
    };
    eframe::run_native(
        "Planar Bend",
        options,
        Box::new(|cc| Ok(Box::new(PlanarBendApp::new(cc)))),
    )
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ToolTab { Bend, Erase, Text, Brush, Gem, Batch }

struct Document {
    label: String,
    current: PreparedMesh,
    original: PreparedMesh,
    undo: VecDeque<PreparedMesh>,
}

impl Document {
    fn remember(&mut self) {
        self.undo.push_back(self.current.clone());
        // Keep at least one undo even for a large model. Arc snapshots never
        // copy buffers until an algorithm actually creates edited geometry.
        let mut bytes: usize = self.undo.iter().map(mesh_bytes).sum();
        while self.undo.len() > 8 || (self.undo.len() > 1 && bytes > 256 * 1024 * 1024) {
            if let Some(old) = self.undo.pop_front() {
                bytes = bytes.saturating_sub(mesh_bytes(&old));
            }
        }
    }
}

fn mesh_bytes(prepared: &PreparedMesh) -> usize {
    fn bytes(mesh: &Mesh) -> usize {
        mesh.vertices.len().saturating_mul(std::mem::size_of::<planar_bend::Vertex>())
            .saturating_add(mesh.indices.len().saturating_mul(std::mem::size_of::<u32>()))
    }
    let extra = if std::sync::Arc::ptr_eq(&prepared.full, &prepared.preview) {
        0
    } else {
        bytes(&prepared.preview)
    };
    bytes(&prepared.full).saturating_add(extra)
}

enum Action {
    Open,
    SampleDisc,
    SamplePanel,
    Export(MeshFormat),
    Undo,
    ResetOriginal,
    ResetView,
    Apply(EditOperation),
    AddBatch,
    ChooseFolder,
    RunBatch(BatchOperation),
}

type BatchResults = Vec<(PathBuf, Result<PathBuf, String>)>;

enum JobSuccess {
    Loaded { prepared: PreparedMesh, label: String },
    Edited { prepared: PreparedMesh, message: String, diagnostics: Option<DeformDiagnostics> },
    Saved(PathBuf),
    Batch(BatchResults),
}

struct Job {
    label: String,
    receiver: Receiver<Result<JobSuccess, String>>,
}

#[derive(Clone, Copy, PartialEq)]
struct DiagnosticKey {
    revision: u64,
    params: CurvatureParams,
    unbend: bool,
    source_angle: f32,
}

struct LiveDiagnostics {
    key: DiagnosticKey,
    result: Result<DeformDiagnostics, String>,
}

struct DiagnosticJob {
    key: DiagnosticKey,
    receiver: Receiver<Result<DeformDiagnostics, String>>,
}

struct PlanarBendApp {
    document: Option<Document>,
    revision: u64,
    camera: Camera,
    viewport: Viewport,
    interaction: InteractionMode,
    tab: ToolTab,
    plane: ReferencePlane,
    pull_direction: f32,
    crease_angle: f32,
    scene_scale: f32,
    last_pick: Option<[f32; 3]>,
    bend: CurvatureParams,
    unbend: bool,
    source_angle: f32,
    erase: EraseParams,
    text: TextStampParams,
    text_extrude: bool,
    text_anchor: [f32; 3],
    brush: BrushStroke,
    brush_plane_direction: bool,
    gem: GemReplaceParams,
    target_triangles: usize,
    preserve_boundaries: bool,
    batch_queue: Vec<PathBuf>,
    output_folder: Option<PathBuf>,
    batch_format: MeshFormat,
    batch_results: BatchResults,
    job: Option<Job>,
    status: String,
    status_is_error: bool,
    last_deform: Option<DeformDiagnostics>,
    observed_diagnostics: Option<(DiagnosticKey, Instant)>,
    live_diagnostics: Option<LiveDiagnostics>,
    diagnostic_job: Option<DiagnosticJob>,
}

impl PlanarBendApp {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        cc.egui_ctx.set_visuals(egui::Visuals::dark());
        Self {
            document: None, revision: 0, camera: Camera::default(),
            viewport: Viewport::default(), interaction: InteractionMode::OrbitView,
            tab: ToolTab::Bend, plane: ReferencePlane::AutoThinAxis,
            pull_direction: 1.0, crease_angle: 35.0, scene_scale: 100.0,
            last_pick: None,
            bend: CurvatureParams { control: BendControl::AngleDegrees(60.0), ..Default::default() },
            unbend: false, source_angle: 90.0, erase: EraseParams::default(),
            text: TextStampParams::default(), text_extrude: false, text_anchor: [0.0; 3],
            brush: BrushStroke::default(), brush_plane_direction: false,
            gem: GemReplaceParams::default(), target_triangles: 35_000,
            preserve_boundaries: true, batch_queue: Vec::new(), output_folder: None,
            batch_format: MeshFormat::StlBinary, batch_results: Vec::new(), job: None,
            status: "Open or drop an STL/OBJ, or load a sample to begin.".into(),
            status_is_error: false, last_deform: None, observed_diagnostics: None,
            live_diagnostics: None, diagnostic_job: None,
        }
    }

    fn set_status(&mut self, message: impl Into<String>, error: bool) {
        self.status = message.into();
        self.status_is_error = error;
    }

    fn start_job<F>(&mut self, ctx: &egui::Context, label: &str, work: F)
    where F: FnOnce() -> Result<JobSuccess, String> + Send + 'static {
        if self.job.is_some() { return; }
        let (sender, receiver) = mpsc::channel();
        let repaint = ctx.clone();
        match std::thread::Builder::new().name("mesh-operation".into()).spawn(move || {
            let result = operations::guarded(work);
            let _ = sender.send(result);
            repaint.request_repaint();
        }) {
            Ok(_) => {
                self.job = Some(Job { label: label.into(), receiver });
                self.set_status(label, false);
            }
            Err(error) => self.set_status(format!("Could not start operation: {error}"), true),
        }
    }

    fn poll_job(&mut self) {
        let result = match self.job.as_ref().map(|job| job.receiver.try_recv()) {
            Some(Ok(result)) => result,
            Some(Err(TryRecvError::Disconnected)) => Err("The background operation stopped unexpectedly.".into()),
            _ => return,
        };
        self.job = None;
        match result {
            Err(error) => self.set_status(error, true),
            Ok(JobSuccess::Loaded { prepared, label }) => {
                self.camera.frame(&prepared.full);
                self.seed_tool_sizes(&prepared.full);
                self.document = Some(Document {
                    label: label.clone(), original: prepared.clone(), current: prepared,
                    undo: VecDeque::new(),
                });
                self.revision = self.revision.wrapping_add(1);
                self.last_pick = None;
                self.last_deform = None;
                self.set_status(format!("Loaded {label}. Orbit to inspect, or switch to Pick / Apply Tool."), false);
            }
            Ok(JobSuccess::Edited { prepared, message, diagnostics }) => {
                if let Some(document) = &mut self.document {
                    document.remember();
                    document.current = prepared;
                    self.revision = self.revision.wrapping_add(1);
                }
                self.last_deform = diagnostics;
                self.set_status(message, false);
            }
            Ok(JobSuccess::Saved(path)) => self.set_status(format!("Exported full working mesh to {}", path.display()), false),
            Ok(JobSuccess::Batch(results)) => {
                let succeeded = results.iter().filter(|(_, result)| result.is_ok()).count();
                let failed = results.len() - succeeded;
                self.batch_results = results;
                self.set_status(format!("Batch complete: {succeeded} exported, {failed} failed. Details are in Decimate & Batch."), failed > 0);
            }
        }
    }

    fn seed_tool_sizes(&mut self, mesh: &Mesh) {
        // Pick a concrete plane on load, so subsequent bends cannot silently
        // change AutoThinAxis's meaning as the model becomes more curved.
        self.plane = mesh.detect_reference_plane();
        let axes = operations::plane_axes(self.plane);
        let middle: [f32; 3] = std::array::from_fn(|axis| {
            ((f64::from(mesh.bounds_min[axis]) + f64::from(mesh.bounds_max[axis])) * 0.5) as f32
        });
        let extent = (0..3).map(|axis| {
            f64::from(mesh.bounds_max[axis]) - f64::from(mesh.bounds_min[axis])
        }).fold(0.0_f64, f64::max);
        self.scene_scale = (extent as f32).clamp(0.001, 1e12);
        let uv = [middle[axes[0]], middle[axes[1]]];
        let radius = self.scene_scale * 0.15;
        self.bend.center = uv;
        self.bend.max_edge_len = None;
        self.erase.region = EraseRegion::Circle { center: uv, radius };
        self.erase.feather_width = radius * 0.2;
        self.erase.base_height = None;
        self.text.center = uv;
        self.text.letter_height = self.scene_scale * 0.12;
        self.text.stroke_width = self.text.letter_height * 0.12;
        self.text.bevel_width = self.text.stroke_width * 0.2;
        self.text.depth = self.scene_scale * 0.01;
        self.text_anchor = middle;
        self.text_anchor[axes[2]] = if self.pull_direction > 0.0 {
            mesh.bounds_max[axes[2]]
        } else {
            mesh.bounds_min[axes[2]]
        };
        self.brush.center = self.text_anchor;
        self.brush.radius = radius;
        self.brush.strength = self.scene_scale * 0.01;
        self.gem.target = ReplacementTarget::SphereRegion { center: middle, radius };
    }

    fn resolved_plane(&self) -> ReferencePlane {
        if self.plane == ReferencePlane::AutoThinAxis {
            self.document.as_ref().map_or(ReferencePlane::XY, |doc| doc.current.full.detect_reference_plane())
        } else { self.plane }
    }

    fn bend_params(&self) -> CurvatureParams {
        CurvatureParams {
            plane: self.resolved_plane(), pull_direction: self.pull_direction,
            crease_angle_deg: self.crease_angle, ..self.bend
        }
    }

    fn unbend_params(key: DiagnosticKey) -> UnbendParams {
        UnbendParams {
            center: key.params.center, source_control: BendControl::AngleDegrees(key.source_angle),
            target_control: key.params.control, mode: key.params.mode, plane: key.params.plane,
            pull_direction: key.params.pull_direction, neutral_plane: key.params.neutral_plane,
            preserve_thickness: key.params.preserve_thickness, anti_pinch_clamp: key.params.anti_pinch_clamp,
            crease_angle_deg: key.params.crease_angle_deg,
        }
    }

    fn diagnostic_key(&self) -> DiagnosticKey {
        let mut params = self.bend_params();
        params.max_edge_len = None; // Live diagnostics use the cached preview only.
        DiagnosticKey { revision: self.revision, params, unbend: self.unbend, source_angle: self.source_angle }
    }

    fn update_live_diagnostics(&mut self, ctx: &egui::Context) {
        let finished = self.diagnostic_job.as_ref().and_then(|job| match job.receiver.try_recv() {
            Ok(result) => Some(LiveDiagnostics { key: job.key, result }),
            Err(TryRecvError::Disconnected) => Some(LiveDiagnostics {
                key: job.key, result: Err("Preview diagnostics stopped unexpectedly.".into()),
            }),
            Err(TryRecvError::Empty) => None,
        });
        if let Some(result) = finished {
            self.live_diagnostics = Some(result);
            self.diagnostic_job = None;
            // This poll follows panel drawing, so display the completed result
            // even when no further mouse input or timer event arrives.
            ctx.request_repaint();
        }
        if self.tab != ToolTab::Bend || self.document.is_none() { return; }
        let key = self.diagnostic_key();
        if self.observed_diagnostics.as_ref().map(|entry| entry.0) != Some(key) {
            self.observed_diagnostics = Some((key, Instant::now()));
        }
        let fresh = self.live_diagnostics.as_ref().is_some_and(|live| live.key == key);
        if fresh { return; }
        ctx.request_repaint_after(Duration::from_millis(50));
        let settled = self.observed_diagnostics.as_ref()
            .is_some_and(|entry| entry.1.elapsed() >= Duration::from_millis(180));
        if !settled || self.diagnostic_job.is_some() || self.job.is_some() { return; }
        let mesh = self.document.as_ref().unwrap().current.preview.clone();
        let (sender, receiver) = mpsc::channel();
        let repaint = ctx.clone();
        let spawn = std::thread::Builder::new().name("bend-diagnostics".into()).spawn(move || {
            let result = operations::guarded(|| {
                let (_, diagnostics) = if key.unbend {
                    let params = Self::unbend_params(key);
                    if let Some(error) = params.validation_error() { return Err(error.into()); }
                    planar_bend::unbend_mesh(&mesh, &params)
                } else {
                    if let Some(error) = key.params.validation_error() { return Err(error.into()); }
                    planar_bend::deform_mesh(&mesh, &key.params)
                };
                Ok(diagnostics)
            });
            let _ = sender.send(result);
            repaint.request_repaint();
        });
        match spawn {
            Ok(_) => self.diagnostic_job = Some(DiagnosticJob { key, receiver }),
            Err(error) => self.live_diagnostics = Some(LiveDiagnostics { key, result: Err(error.to_string()) }),
        }
    }

    fn load_path(&mut self, ctx: &egui::Context, path: PathBuf) {
        self.start_job(ctx, "Loading mesh and preparing viewport…", move || {
            let label = path.file_name().unwrap_or_default().to_string_lossy().into_owned();
            Ok(JobSuccess::Loaded { prepared: operations::load_mesh(&path)?, label })
        });
    }

    fn accept_drops(&mut self, ctx: &egui::Context) {
        let dropped = ctx.input(|input| input.raw.dropped_files.clone());
        if dropped.is_empty() { return; }
        let paths: Vec<PathBuf> = dropped.into_iter().filter_map(|file| file.path).collect();
        if paths.len() == 1 && self.job.is_none() {
            self.load_path(ctx, paths[0].clone());
        } else if !paths.is_empty() {
            let count = paths.len();
            self.add_to_queue(paths);
            self.tab = ToolTab::Batch;
            self.set_status(format!("Added {count} dropped file(s) to the batch queue."), false);
        } else {
            self.set_status("The dropped item has no local file path. Use Open STL / OBJ instead.", true);
        }
    }

    fn add_to_queue(&mut self, paths: Vec<PathBuf>) {
        for path in paths {
            if !self.batch_queue.contains(&path) { self.batch_queue.push(path); }
        }
    }

    fn dispatch(&mut self, ctx: &egui::Context, action: Action) {
        if self.job.is_some() && !matches!(action, Action::ResetView) { return; }
        match action {
            Action::Open => {
                if let Some(path) = mesh_dialog().pick_file() { self.load_path(ctx, path); }
            }
            Action::SampleDisc => self.start_job(ctx, "Loading sample disc…", || {
                Ok(JobSuccess::Loaded {
                    prepared: operations::prepare_mesh(Mesh::flat_disc(50.0, 3.0, 64, 16))?,
                    label: "Sample Disc".into(),
                })
            }),
            Action::SamplePanel => self.start_job(ctx, "Loading sample vertical panel…", || {
                Ok(JobSuccess::Loaded {
                    prepared: operations::prepare_mesh(Mesh::vertical_relief_panel(100.0, 80.0, 3.0, 32, 24))?,
                    label: "Sample Vertical Panel".into(),
                })
            }),
            Action::Export(format) => {
                let Some(document) = &self.document else { return; };
                let extension = if format == MeshFormat::Obj { "obj" } else { "stl" };
                let stem = Path::new(&document.label).file_stem().unwrap_or_default().to_string_lossy();
                let path = rfd::FileDialog::new().add_filter(extension.to_uppercase(), &[extension])
                    .set_file_name(format!("{stem}_edited.{extension}")).save_file();
                if let Some(path) = path {
                    // Keep the exact path approved by the native save dialog;
                    // rewriting its extension could overwrite a different file.
                    let mesh = document.current.full.clone();
                    self.start_job(ctx, "Exporting full working mesh…", move || {
                        operations::save_mesh(&mesh, &path, format)?;
                        Ok(JobSuccess::Saved(path))
                    });
                }
            }
            Action::Undo => {
                if let Some(document) = &mut self.document {
                    if let Some(previous) = document.undo.pop_back() {
                        document.current = previous;
                        self.revision = self.revision.wrapping_add(1);
                        self.last_deform = None;
                        self.set_status("Restored previous mesh edit.", false);
                    }
                }
            }
            Action::ResetOriginal => {
                if let Some(document) = &mut self.document {
                    document.remember();
                    document.current = document.original.clone();
                    self.camera.frame(&document.current.full);
                    self.revision = self.revision.wrapping_add(1);
                    self.last_deform = None;
                    self.last_pick = None;
                    self.set_status("Restored the original loaded mesh.", false);
                }
            }
            Action::ResetView => {
                if let Some(document) = &self.document { self.camera.frame(&document.current.full); }
            }
            Action::Apply(operation) => {
                let Some(document) = &self.document else { return; };
                let mesh = document.current.full.clone();
                self.start_job(ctx, "Applying tool and refreshing preview…", move || {
                    let (prepared, message, diagnostics) = operations::apply_edit(&mesh, &operation)?;
                    Ok(JobSuccess::Edited { prepared, message, diagnostics })
                });
            }
            Action::AddBatch => {
                if let Some(paths) = mesh_dialog().pick_files() { self.add_to_queue(paths); }
            }
            Action::ChooseFolder => {
                if let Some(path) = rfd::FileDialog::new().pick_folder() { self.output_folder = Some(path); }
            }
            Action::RunBatch(operation) => {
                let Some(folder) = self.output_folder.clone() else {
                    self.set_status("Choose a batch output folder first.", true);
                    return;
                };
                let inputs = self.batch_queue.clone();
                if inputs.is_empty() { return; }
                let format = self.batch_format;
                self.batch_results.clear();
                self.start_job(ctx, "Processing batch files…", move || {
                    Ok(JobSuccess::Batch(operations::run_batch_files(&inputs, &folder, &operation, format)))
                });
            }
        }
    }

    fn toolbar(&mut self, ui: &mut egui::Ui, action: &mut Option<Action>) {
        let idle = self.job.is_none();
        let loaded = self.document.is_some();
        ui.horizontal_wrapped(|ui| {
            ui.add_enabled_ui(idle, |ui| {
                if ui.button("Open STL / OBJ").clicked() { *action = Some(Action::Open); }
                if ui.button("Load Sample Disc").clicked() { *action = Some(Action::SampleDisc); }
                if ui.button("Load Sample Vertical Panel").clicked() { *action = Some(Action::SamplePanel); }
            });
            ui.separator();
            ui.add_enabled_ui(idle && loaded, |ui| {
                if ui.button("Export Binary STL").clicked() { *action = Some(Action::Export(MeshFormat::StlBinary)); }
                if ui.button("Export OBJ").clicked() { *action = Some(Action::Export(MeshFormat::Obj)); }
                let can_undo = self.document.as_ref().is_some_and(|doc| !doc.undo.is_empty());
                if ui.add_enabled(can_undo, egui::Button::new("Undo")).clicked() { *action = Some(Action::Undo); }
                if ui.button("Reset to Original").clicked() { *action = Some(Action::ResetOriginal); }
            });
        });
        ui.horizontal_wrapped(|ui| {
            ui.selectable_value(&mut self.interaction, InteractionMode::OrbitView, "Orbit View");
            ui.selectable_value(&mut self.interaction, InteractionMode::PickApply, "Pick / Apply Tool");
            if ui.add_enabled(loaded, egui::Button::new("Reset View")).clicked() { *action = Some(Action::ResetView); }
            ui.checkbox(&mut self.viewport.wireframe, "Wireframe");
            ui.separator();
            ui.small(match self.interaction {
                InteractionMode::OrbitView => "Left drag: orbit · Right / Shift-left drag: pan · Wheel: zoom",
                InteractionMode::PickApply => "Click: place tool (Brush stamps) · Right / Shift-left drag: pan · Wheel: zoom",
            });
        });
    }

    fn sidebar(&mut self, ui: &mut egui::Ui, action: &mut Option<Action>) {
        ui.heading("Tools");
        ui.horizontal_wrapped(|ui| {
            for (tab, label) in [(ToolTab::Bend, "Bend / Unbend"), (ToolTab::Erase, "Erase"),
                (ToolTab::Text, "Text"), (ToolTab::Brush, "Brush"), (ToolTab::Gem, "Gem Cut"),
                (ToolTab::Batch, "Decimate & Batch")] {
                ui.selectable_value(&mut self.tab, tab, label);
            }
        });
        ui.separator();
        egui::ScrollArea::vertical().show(ui, |ui| {
            // Settings stay visible while work is in flight but cannot change
            // underneath an operation. Orbit remains available in the viewport.
            ui.add_enabled_ui(self.job.is_none(), |ui| {
                if self.tab != ToolTab::Batch {
                    plane_picker(ui, &mut self.plane);
                    ui.horizontal(|ui| {
                        ui.label("Outward side");
                        ui.radio_value(&mut self.pull_direction, 1.0, "+");
                        ui.radio_value(&mut self.pull_direction, -1.0, "−");
                    });
                    ui.add(egui::Slider::new(&mut self.crease_angle, 0.0..=180.0).text("Crease angle °"));
                    ui.separator();
                }
                match self.tab {
                    ToolTab::Bend => self.bend_ui(ui, action),
                    ToolTab::Erase => self.erase_ui(ui, action),
                    ToolTab::Text => self.text_ui(ui, action),
                    ToolTab::Brush => self.brush_ui(ui, action),
                    ToolTab::Gem => self.gem_ui(ui, action),
                    ToolTab::Batch => self.batch_ui(ui, action),
                }
            });
        });
    }

    fn bend_ui(&mut self, ui: &mut egui::Ui, action: &mut Option<Action>) {
        ui.horizontal(|ui| {
            ui.selectable_value(&mut self.unbend, false, "Bend");
            ui.selectable_value(&mut self.unbend, true, "Unbend");
        });
        if self.unbend {
            ui.add(egui::Slider::new(&mut self.source_angle, -179.9..=179.9).text("Source angle °"));
            ui.small("Use the source's original plane, center and neutral fraction. Source falloff must be uniform.");
        }
        let mut by_angle = matches!(self.bend.control, BendControl::AngleDegrees(_));
        ui.horizontal(|ui| {
            ui.radio_value(&mut by_angle, true, "Angle");
            ui.radio_value(&mut by_angle, false, "Curvature");
        });
        if by_angle != matches!(self.bend.control, BendControl::AngleDegrees(_)) {
            self.bend.control = if by_angle { BendControl::AngleDegrees(0.0) } else { BendControl::Curvature(0.0) };
        }
        match &mut self.bend.control {
            BendControl::AngleDegrees(value) => {
                ui.add(egui::Slider::new(value, -180.0..=180.0)
                    .text(if self.unbend { "Target angle °" } else { "Angle °" }));
                ui.small("Angle is measured from the center to the furthest edge.");
            }
            BendControl::Curvature(value) => {
                let limit = 8.0 / self.scene_scale;
                ui.add(egui::Slider::new(value, -limit..=limit).text("Curvature (1 / unit)"));
            }
        }
        row2(ui, "Center", &mut self.bend.center, self.scene_scale * 0.001);
        let mut mode = match self.bend.mode {
            BendMode::Spherical => 0, BendMode::Elliptical { .. } => 1,
            BendMode::CylindricalU => 2, BendMode::CylindricalV => 3,
        };
        let old_mode = mode;
        egui::ComboBox::from_label("Bend mode")
            .selected_text(["Spherical", "Elliptical", "Cylindrical U", "Cylindrical V"][mode])
            .show_ui(ui, |ui| {
                for (i, label) in ["Spherical", "Elliptical", "Cylindrical U", "Cylindrical V"].iter().enumerate() {
                    ui.selectable_value(&mut mode, i, *label);
                }
            });
        if mode != old_mode {
            self.bend.mode = match mode { 1 => BendMode::Elliptical { scale_x: 1.4, scale_y: 1.0 },
                2 => BendMode::CylindricalU, 3 => BendMode::CylindricalV, _ => BendMode::Spherical };
        }
        if let BendMode::Elliptical { scale_x, scale_y } = &mut self.bend.mode {
            positive(ui, "U scale", scale_x, 0.01);
            positive(ui, "V scale", scale_y, 0.01);
        }
        ui.add(egui::Slider::new(&mut self.bend.neutral_plane, 0.0..=1.0).text("Neutral plane"));
        if !self.unbend {
            let mut falloff = match self.bend.falloff { FalloffProfile::Uniform => 0,
                FalloffProfile::Smoothstep => 1, FalloffProfile::CenterFocused { .. } => 2 };
            let old = falloff;
            egui::ComboBox::from_label("Falloff")
                .selected_text(["Uniform", "Smoothstep", "Center focused"][falloff])
                .show_ui(ui, |ui| {
                    for (i, label) in ["Uniform", "Smoothstep", "Center focused"].iter().enumerate() {
                        ui.selectable_value(&mut falloff, i, *label);
                    }
                });
            if falloff != old {
                self.bend.falloff = match falloff { 1 => FalloffProfile::Smoothstep,
                    2 => FalloffProfile::CenterFocused { inner_ratio: 0.5 }, _ => FalloffProfile::Uniform };
            }
            if let FalloffProfile::CenterFocused { inner_ratio } = &mut self.bend.falloff {
                ui.add(egui::Slider::new(inner_ratio, 0.01..=1.0).text("Inner ratio"));
            }
        }
        ui.checkbox(&mut self.bend.preserve_thickness, "Preserve relief thickness");
        ui.checkbox(&mut self.bend.anti_pinch_clamp, "Anti-Pinch");
        let mut subdivide = self.bend.max_edge_len.is_some();
        ui.checkbox(&mut subdivide, "Subdivide before applying");
        if subdivide {
            let mut edge = self.bend.max_edge_len.unwrap_or(self.scene_scale / 30.0);
            positive(ui, "Max edge length", &mut edge, self.scene_scale * 0.0005);
            self.bend.max_edge_len = Some(edge);
            ui.small("Bounded to the core's 200,000-triangle refinement budget.");
        } else { self.bend.max_edge_len = None; }
        if ui.add_enabled(self.document.is_some(), egui::Button::new("Apply")).clicked() {
            let operation = if self.unbend {
                EditOperation::Unbend { params: Self::unbend_params(self.diagnostic_key()), max_edge_len: self.bend.max_edge_len }
            } else { EditOperation::Bend(self.bend_params()) };
            *action = Some(Action::Apply(operation));
        }
        ui.separator();
        ui.label("Live diagnostics · preview estimate");
        let key = self.diagnostic_key();
        if let Some(live) = self.live_diagnostics.as_ref().filter(|live| live.key == key) {
            match &live.result {
                Ok(diagnostics) => diagnostics_ui(ui, *diagnostics),
                Err(error) => { ui.colored_label(egui::Color32::YELLOW, error); }
            }
        } else { ui.small("Adjust settings to update the estimate. Geometry changes only on Apply."); }
        if let Some(diagnostics) = self.last_deform {
            ui.collapsing("Last full-mesh apply", |ui| diagnostics_ui(ui, diagnostics));
        }
    }

    fn erase_ui(&mut self, ui: &mut egui::Ui, action: &mut Option<Action>) {
        ui.label("Erase a circular region");
        if let EraseRegion::Circle { center, radius } = &mut self.erase.region {
            row2(ui, "Center", center, self.scene_scale * 0.001);
            positive(ui, "Radius", radius, self.scene_scale * 0.001);
        }
        ui.radio_value(&mut self.erase.direction, EraseDirection::InwardToBase, "Inward to base · keep recesses");
        ui.radio_value(&mut self.erase.direction, EraseDirection::FlattenAll, "Flatten all facing relief");
        nonnegative(ui, "Feather width", &mut self.erase.feather_width, self.scene_scale * 0.001);
        let mut automatic = self.erase.base_height.is_none();
        ui.checkbox(&mut automatic, "Estimate base from boundary ring");
        if automatic { self.erase.base_height = None; }
        else {
            let mut height = self.erase.base_height.unwrap_or(0.0);
            ui.horizontal(|ui| { ui.label("Base height"); ui.add(egui::DragValue::new(&mut height).speed(self.scene_scale * 0.001)); });
            self.erase.base_height = Some(height);
        }
        ui.small("Pick mode places the circle. Apply erases the full-resolution mesh.");
        if ui.add_enabled(self.document.is_some(), egui::Button::new("Apply")).clicked() {
            let params = EraseParams { plane: self.resolved_plane(), pull_direction: self.pull_direction,
                crease_angle_deg: self.crease_angle, ..self.erase.clone() };
            *action = Some(Action::Apply(EditOperation::Erase(params)));
        }
    }

    fn text_ui(&mut self, ui: &mut egui::Ui, action: &mut Option<Action>) {
        ui.label("English text");
        ui.text_edit_singleline(&mut self.text.text);
        ui.small("A–Z, 0–9, space, - . / : _ · lowercase maps to uppercase");
        row2(ui, "Anchor", &mut self.text.center, self.scene_scale * 0.001);
        ui.add(egui::Slider::new(&mut self.text.depth, -self.scene_scale * 0.1..=self.scene_scale * 0.1)
            .text("Depth (+ emboss / − deboss)"));
        positive(ui, "Letter height", &mut self.text.letter_height, self.scene_scale * 0.001);
        positive(ui, "Stroke width", &mut self.text.stroke_width, self.scene_scale * 0.0005);
        nonnegative(ui, "Bevel width", &mut self.text.bevel_width, self.scene_scale * 0.0002);
        ui.add(egui::Slider::new(&mut self.text.letter_spacing, 0.0..=2.0).text("Letter spacing"));
        ui.add(egui::Slider::new(&mut self.text.rotation_deg, -180.0..=180.0).text("Rotation °"));
        ui.horizontal(|ui| {
            ui.selectable_value(&mut self.text.align, TextAlign::Left, "Left");
            ui.selectable_value(&mut self.text.align, TextAlign::Center, "Center");
            ui.selectable_value(&mut self.text.align, TextAlign::Right, "Right");
        });
        ui.horizontal(|ui| {
            ui.selectable_value(&mut self.text_extrude, false, "SDF Stamp");
            ui.selectable_value(&mut self.text_extrude, true, "3D Extrude");
        });
        if self.text_extrude {
            let axis = operations::plane_axes(self.resolved_plane())[2];
            ui.horizontal(|ui| {
                ui.label("Anchor height");
                ui.add(egui::DragValue::new(&mut self.text_anchor[axis]).speed(self.scene_scale * 0.001));
            });
            ui.small("Pick sets the lettering height. Extrude adds closed lettering solids; it does not fuse or engrave the base.");
        } else { ui.small("Stamp needs enough surface vertices to resolve the strokes. Subdivide under Bend if needed."); }
        if ui.add_enabled(self.document.is_some(), egui::Button::new("Apply")).clicked() {
            let plane = self.resolved_plane();
            let params = TextStampParams { plane, pull_direction: self.pull_direction,
                crease_angle_deg: self.crease_angle, ..self.text.clone() };
            *action = Some(Action::Apply(EditOperation::Text {
                params, extrude: self.text_extrude,
                anchor_height: self.text_anchor[operations::plane_axes(plane)[2]],
            }));
        }
    }

    fn brush_operation(&self) -> EditOperation {
        let direction = if self.brush_plane_direction {
            let mut normal = [0.0; 3];
            normal[operations::plane_axes(self.resolved_plane())[2]] = self.pull_direction;
            BrushDirection::Custom(normal)
        } else { BrushDirection::SurfaceNormal };
        EditOperation::Brush(BrushStroke { direction, crease_angle_deg: self.crease_angle, ..self.brush })
    }

    fn brush_ui(&mut self, ui: &mut egui::Ui, action: &mut Option<Action>) {
        ui.add(egui::Slider::new(&mut self.brush.strength, -self.scene_scale * 0.1..=self.scene_scale * 0.1)
            .text("Strength (+ raise / − indent)"));
        positive(ui, "Radius", &mut self.brush.radius, self.scene_scale * 0.001);
        row3(ui, "Center", &mut self.brush.center, self.scene_scale * 0.001);
        let mut falloff = match self.brush.falloff { BrushFalloff::Smoothstep => 0,
            BrushFalloff::Gaussian => 1, BrushFalloff::Linear => 2, BrushFalloff::FlatTop { .. } => 3 };
        let old = falloff;
        egui::ComboBox::from_label("Brush falloff")
            .selected_text(["Smoothstep", "Gaussian", "Linear", "Flat top"][falloff])
            .show_ui(ui, |ui| {
                for (i, label) in ["Smoothstep", "Gaussian", "Linear", "Flat top"].iter().enumerate() {
                    ui.selectable_value(&mut falloff, i, *label);
                }
            });
        if falloff != old {
            self.brush.falloff = match falloff { 1 => BrushFalloff::Gaussian, 2 => BrushFalloff::Linear,
                3 => BrushFalloff::FlatTop { inner_ratio: 0.5 }, _ => BrushFalloff::Smoothstep };
        }
        if let BrushFalloff::FlatTop { inner_ratio } = &mut self.brush.falloff {
            ui.add(egui::Slider::new(inner_ratio, 0.0..=1.0).text("Flat inner ratio"));
        }
        ui.radio_value(&mut self.brush_plane_direction, false, "Surface normal");
        ui.radio_value(&mut self.brush_plane_direction, true, "Selected outward plane normal");
        ui.small("Switch to Pick / Apply Tool, then click the model to stamp once. Orbit View never sculpts.");
        if ui.add_enabled(self.document.is_some(), egui::Button::new("Stamp at current center")).clicked() {
            *action = Some(Action::Apply(self.brush_operation()));
        }
    }

    fn gem_ui(&mut self, ui: &mut egui::Ui, action: &mut Option<Action>) {
        gem_style_ui(ui, &mut self.gem.style);
        let ReplacementTarget::SphereRegion { center, radius } = &mut self.gem.target;
        row3(ui, "Target center", center, self.scene_scale * 0.001);
        positive(ui, "Target radius", radius, self.scene_scale * 0.001);
        ui.checkbox(&mut self.gem.auto_fit, "Auto-fit center and equivalent radius");
        positive(ui, "Radius scale", &mut self.gem.radius_scale, 0.01);
        row3(ui, "XYZ rotation °", &mut self.gem.rotation_euler_deg, 0.5);
        ui.small("Pick places the selection sphere on the hit point. Adjust its center/radius to enclose the entire blob.");
        ui.small("Replacing a complete closed blob keeps it closed. A partial selection on an attached surface can leave an open cut.");
        if ui.add_enabled(self.document.is_some(), egui::Button::new("Replace")).clicked() {
            *action = Some(Action::Apply(EditOperation::Gem(self.gem)));
        }
    }

    fn batch_ui(&mut self, ui: &mut egui::Ui, action: &mut Option<Action>) {
        ui.heading("QEM decimation");
        ui.add(egui::Slider::new(&mut self.target_triangles, 100..=500_000).logarithmic(true).text("Target triangles"));
        ui.checkbox(&mut self.preserve_boundaries, "Preserve open boundaries");
        ui.small("This applies to the full working mesh and changes exports. The automatic viewport preview is separate.");
        if ui.add_enabled(self.document.is_some(), egui::Button::new("Decimate Now")).clicked() {
            *action = Some(Action::Apply(EditOperation::Decimate(DecimateParams {
                target: DecimateTarget::TargetTriangles(self.target_triangles),
                preserve_boundaries: self.preserve_boundaries, crease_angle_deg: self.crease_angle,
            })));
        }
        ui.separator();
        ui.heading(format!("Batch Queue ({})", self.batch_queue.len()));
        ui.horizontal(|ui| {
            if ui.button("Add files…").clicked() { *action = Some(Action::AddBatch); }
            if ui.button("Clear").clicked() { self.batch_queue.clear(); }
        });
        let mut remove = None;
        egui::ScrollArea::vertical().id_salt("batch-queue").max_height(160.0).show(ui, |ui| {
            for (i, path) in self.batch_queue.iter().enumerate() {
                ui.horizontal(|ui| {
                    if ui.small_button("×").clicked() { remove = Some(i); }
                    ui.label(path.file_name().unwrap_or_default().to_string_lossy()).on_hover_text(path.display().to_string());
                });
            }
        });
        if let Some(i) = remove { self.batch_queue.remove(i); }
        if ui.button("Choose output folder…").clicked() { *action = Some(Action::ChooseFolder); }
        ui.label(self.output_folder.as_ref().map_or_else(|| "No output folder selected".into(), |path| path.display().to_string()));
        ui.horizontal(|ui| {
            ui.radio_value(&mut self.batch_format, MeshFormat::StlBinary, "Binary STL");
            ui.radio_value(&mut self.batch_format, MeshFormat::Obj, "OBJ");
        });
        let ready = !self.batch_queue.is_empty() && self.output_folder.is_some();
        ui.add_enabled_ui(ready, |ui| {
            if ui.button("Run Batch Bend").clicked() {
                // Batch AutoThinAxis must resolve independently for each input.
                let mut params = self.bend_params();
                params.plane = self.plane;
                *action = Some(Action::RunBatch(BatchOperation::Bend(params)));
            }
            if ui.button("Run Batch Gem Replace").clicked() { *action = Some(Action::RunBatch(BatchOperation::Gem(self.gem))); }
        });
        ui.small("Uses the current Bend or Gem settings, in each file's own coordinates. Each file is processed independently; existing outputs are kept.");
        if !self.batch_results.is_empty() {
            ui.separator();
            ui.label("Batch results");
            for (input, result) in &self.batch_results {
                match result {
                    Ok(output) => { ui.label(format!("{} → {}", input.display(), output.display())); }
                    Err(error) => { ui.colored_label(egui::Color32::LIGHT_RED, format!("{}: {error}", input.display())); }
                }
            }
        }
    }

    fn marker(&self) -> Option<Marker> {
        self.document.as_ref()?;
        if self.tab == ToolTab::Batch { return None; }
        let plane = self.resolved_plane();
        let axes = operations::plane_axes(plane);
        let height = self.last_pick.unwrap_or(self.text_anchor)[axes[2]];
        let lift = |uv: [f32; 2]| {
            let mut point = [0.0; 3];
            point[axes[0]] = uv[0]; point[axes[1]] = uv[1]; point[axes[2]] = height;
            point
        };
        let (center, radius) = match self.tab {
            ToolTab::Bend => (lift(self.bend.center), 0.0),
            ToolTab::Erase => match &self.erase.region {
                EraseRegion::Circle { center, radius } => (lift(*center), *radius),
                _ => return None,
            },
            ToolTab::Text => {
                let mut point = lift(self.text.center);
                point[axes[2]] = self.text_anchor[axes[2]];
                (point, 0.0)
            }
            ToolTab::Brush => (self.brush.center, self.brush.radius),
            ToolTab::Gem => {
                let ReplacementTarget::SphereRegion { center, radius } = self.gem.target;
                (center, radius)
            }
            ToolTab::Batch => return None,
        };
        Some(Marker { center, radius, plane })
    }

    fn accept_pick(&mut self, point: [f32; 3]) -> Option<Action> {
        if self.job.is_some() || self.interaction != InteractionMode::PickApply { return None; }
        self.last_pick = Some(point);
        let axes = operations::plane_axes(self.resolved_plane());
        let uv = [point[axes[0]], point[axes[1]]];
        match self.tab {
            ToolTab::Bend => self.bend.center = uv,
            ToolTab::Erase => {
                if let EraseRegion::Circle { center, .. } = &mut self.erase.region { *center = uv; }
            }
            ToolTab::Text => { self.text.center = uv; self.text_anchor = point; }
            ToolTab::Brush => {
                self.brush.center = point;
                return Some(Action::Apply(self.brush_operation()));
            }
            ToolTab::Gem => {
                let ReplacementTarget::SphereRegion { center, .. } = &mut self.gem.target;
                *center = point;
            }
            ToolTab::Batch => {}
        }
        self.set_status(format!("Picked [{:.4}, {:.4}, {:.4}]. Use the tool's Apply / Replace button.", point[0], point[1], point[2]), false);
        None
    }
}

impl eframe::App for PlanarBendApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_job();
        self.accept_drops(ctx);
        let mut action = None;
        egui::TopBottomPanel::top("toolbar").show(ctx, |ui| self.toolbar(ui, &mut action));
        egui::TopBottomPanel::bottom("status").show(ctx, |ui| {
            if let Some(job) = &self.job {
                ui.horizontal(|ui| { ui.spinner(); ui.label(&job.label); });
                ctx.request_repaint_after(Duration::from_millis(50));
            }
            if let Some(doc) = &self.document {
                ui.label(format!("{} · working: {} triangles / {} vertices · viewport: {} triangles",
                    doc.label, doc.current.full.indices.len() / 3, doc.current.full.vertices.len(),
                    doc.current.preview.indices.len() / 3));
                if let Some(note) = &doc.current.preview_note { ui.small(note); }
            }
            let color = if self.status_is_error { egui::Color32::LIGHT_RED } else { ui.visuals().text_color() };
            ui.colored_label(color, &self.status);
        });
        egui::SidePanel::left("tools").default_width(320.0).min_width(290.0).resizable(true)
            .show(ctx, |ui| self.sidebar(ui, &mut action));
        let marker = self.marker();
        let mut picked = None;
        egui::CentralPanel::default().show(ctx, |ui| {
            let mesh = self.document.as_ref().map(|doc| doc.current.preview.as_ref());
            // Preview and camera are the only viewport inputs; geometry edits
            // are dispatched separately after the UI finishes borrowing state.
            picked = self.viewport.show(ui, mesh, self.revision, &mut self.camera, self.interaction, marker);
        });
        if let Some(point) = picked {
            if let Some(pick_action) = self.accept_pick(point) { action = Some(pick_action); }
        }
        if let Some(action) = action { self.dispatch(ctx, action); }
        self.update_live_diagnostics(ctx);
    }
}

fn mesh_dialog() -> rfd::FileDialog {
    rfd::FileDialog::new().add_filter("STL / OBJ mesh", &["stl", "obj"])
}

fn plane_picker(ui: &mut egui::Ui, plane: &mut ReferencePlane) {
    fn label(plane: ReferencePlane) -> &'static str {
        match plane { ReferencePlane::XY => "XY · height Z", ReferencePlane::XZ => "XZ · height Y",
            ReferencePlane::YZ => "YZ · height X", ReferencePlane::AutoThinAxis => "Auto · thinnest axis" }
    }
    egui::ComboBox::from_label("Reference plane").selected_text(label(*plane)).show_ui(ui, |ui| {
        for candidate in [ReferencePlane::XY, ReferencePlane::XZ, ReferencePlane::YZ, ReferencePlane::AutoThinAxis] {
            ui.selectable_value(plane, candidate, label(candidate));
        }
    });
}

fn positive(ui: &mut egui::Ui, label: &str, value: &mut f32, speed: f32) {
    ui.horizontal(|ui| { ui.label(label); ui.add(egui::DragValue::new(value).speed(speed).range(0.000001..=1e12)); });
}

fn nonnegative(ui: &mut egui::Ui, label: &str, value: &mut f32, speed: f32) {
    ui.horizontal(|ui| { ui.label(label); ui.add(egui::DragValue::new(value).speed(speed).range(0.0..=1e12)); });
}

fn row2(ui: &mut egui::Ui, label: &str, value: &mut [f32; 2], speed: f32) {
    ui.label(label);
    ui.horizontal(|ui| {
        ui.add(egui::DragValue::new(&mut value[0]).speed(speed).prefix("U "));
        ui.add(egui::DragValue::new(&mut value[1]).speed(speed).prefix("V "));
    });
}

fn row3(ui: &mut egui::Ui, label: &str, value: &mut [f32; 3], speed: f32) {
    ui.label(label);
    ui.horizontal_wrapped(|ui| {
        for (i, prefix) in ["X ", "Y ", "Z "].iter().enumerate() {
            ui.add(egui::DragValue::new(&mut value[i]).speed(speed).prefix(*prefix));
        }
    });
}

fn diagnostics_ui(ui: &mut egui::Ui, diagnostics: DeformDiagnostics) {
    let warning = diagnostics.pinch_clamped_vertices > 0 || diagnostics.min_inner_clearance < 0.05;
    if warning {
        ui.colored_label(egui::Color32::YELLOW,
            format!("Anti-pinch warning: {} vertices clamped", diagnostics.pinch_clamped_vertices));
    } else { ui.colored_label(egui::Color32::LIGHT_GREEN, "No local pinch detected"); }
    ui.small(format!("Curvature {:.6} · angle {:.2}° · inner clearance {:.4}",
        diagnostics.effective_curvature, diagnostics.max_bend_angle_deg, diagnostics.min_inner_clearance));
    ui.small("Local clearance does not detect distant surface intersections.");
}

fn gem_style_ui(ui: &mut egui::Ui, style: &mut GemCutStyle) {
    let mut selected = match style { GemCutStyle::Octahedron => 0, GemCutStyle::Dodecahedron => 1,
        GemCutStyle::Icosahedron => 2, GemCutStyle::Faceted24 => 3,
        GemCutStyle::Pyramid { .. } => 4, GemCutStyle::BrilliantCut { .. } => 5 };
    let old = selected;
    let names = ["Octahedron", "Dodecahedron", "Icosahedron", "Faceted 24", "Pyramid", "Brilliant cut"];
    egui::ComboBox::from_label("Gem cut").selected_text(names[selected]).show_ui(ui, |ui| {
        for (i, name) in names.iter().enumerate() { ui.selectable_value(&mut selected, i, *name); }
    });
    if selected != old {
        *style = match selected { 0 => GemCutStyle::Octahedron, 1 => GemCutStyle::Dodecahedron,
            2 => GemCutStyle::Icosahedron, 3 => GemCutStyle::Faceted24,
            4 => GemCutStyle::Pyramid { sides: 6, height_ratio: 1.0 }, _ => GemCutStyle::default() };
    }
    match style {
        GemCutStyle::Pyramid { sides, height_ratio } => {
            ui.add(egui::Slider::new(sides, 3..=64).text("Sides"));
            positive(ui, "Height ratio", height_ratio, 0.01);
        }
        GemCutStyle::BrilliantCut { facets, table_ratio, crown_height, pavilion_depth } => {
            ui.add(egui::Slider::new(facets, 3..=64).text("Ring facets"));
            ui.add(egui::Slider::new(table_ratio, 0.05..=0.95).text("Table ratio"));
            positive(ui, "Crown height", crown_height, 0.01);
            positive(ui, "Pavilion depth", pavilion_depth, 0.01);
        }
        _ => {}
    }
}
