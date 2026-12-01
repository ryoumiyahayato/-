//! Lazy controller shared by desktop interfaces and headless callers.

use crate::math::{
    deform_mesh, BendControl, BendMode, CurvatureParams, CurvatureUniform,
    DeformDiagnostics, FalloffProfile, ReferencePlane,
};
use crate::mesh::{Mesh, Vertex};
use crate::subdivide::{
    subdivide_to_max_edge, DEFAULT_MAX_ITERATIONS, DEFAULT_MAX_TRIANGLES,
};

/// Owns an immutable source and independent subdivision/deformation caches.
/// Curvature, angle, center, plane and shading changes never rebuild subdivision.
#[derive(Debug)]
pub struct CurvatureComponent {
    source: Mesh,
    subdivided: Option<Mesh>,
    params: CurvatureParams,
    deformed: Mesh,
    diagnostics: DeformDiagnostics,
    dirty: bool,
    subdivision_dirty: bool,
}

impl CurvatureComponent {
    /// Starts flat. Parameters use their documented defaults; the source is
    /// never modified, so repeated slider adjustments cannot accumulate error.
    pub fn new(mesh: Mesh) -> Self {
        let diagnostics = DeformDiagnostics {
            effective_curvature: 0.0,
            max_bend_angle_deg: 0.0,
            min_inner_clearance: 1.0,
            pinch_clamped_vertices: 0,
            triangle_count: mesh.indices.len() / 3,
        };
        Self {
            deformed: mesh.clone(),
            source: mesh,
            subdivided: None,
            params: CurvatureParams::default(),
            diagnostics,
            dirty: true,
            subdivision_dirty: false,
        }
    }

    pub fn source_mesh(&self) -> &Mesh { &self.source }

    pub fn params(&self) -> &CurvatureParams { &self.params }

    /// Indicates whether the next `update` needs to perform work.
    pub fn is_dirty(&self) -> bool { self.dirty }

    /// Panics on invalid/nonfinite parameters; batch jobs report these as errors.
    pub fn set_params(&mut self, params: CurvatureParams) {
        params.validate();
        if self.params != params {
            self.subdivision_dirty |= self.params.max_edge_len != params.max_edge_len;
            self.params = params;
            self.dirty = true;
        }
    }

    pub fn set_angle_degrees(&mut self, degrees: f32) {
        self.set_params(CurvatureParams {
            control: BendControl::AngleDegrees(degrees), ..self.params
        });
    }

    pub fn set_curvature(&mut self, curvature: f32) {
        self.set_params(CurvatureParams {
            control: BendControl::Curvature(curvature), ..self.params
        });
    }

    /// Switches angle control to its equivalent raw curvature before nudging.
    pub fn nudge_curvature(&mut self, delta: f32) {
        assert!(delta.is_finite(), "curvature delta must be finite");
        let raw_curvature = match self.params.control {
            BendControl::Curvature(k) => k,
            BendControl::AngleDegrees(_) => {
                let direction = self.params.pull_direction;
                self.update().1.effective_curvature / direction
            }
        };
        self.set_curvature(raw_curvature + delta);
    }

    pub fn set_center(&mut self, u: f32, v: f32) {
        self.set_params(CurvatureParams { center: [u, v], ..self.params });
    }

    /// Maps normalized coordinates to the source bounds of the selected plane.
    /// Finite values outside [0, 1] are clamped to its boundary.
    pub fn set_center_normalized(&mut self, u: f32, v: f32) {
        assert!(u.is_finite() && v.is_finite(), "center must be finite");
        let plane = match self.params.plane {
            ReferencePlane::AutoThinAxis => self.source.detect_reference_plane(),
            plane => plane,
        };
        let (a, b) = match plane {
            ReferencePlane::XY => (0, 1),
            ReferencePlane::XZ => (0, 2),
            ReferencePlane::YZ => (1, 2),
            ReferencePlane::AutoThinAxis => unreachable!("axis detection is concrete"),
        };
        let at = |axis: usize, t: f32| {
            let lo = self.source.bounds_min[axis] as f64;
            let hi = self.source.bounds_max[axis] as f64;
            (lo + (hi - lo) * t.clamp(0.0, 1.0) as f64) as f32
        };
        self.set_center(at(a, u), at(b, v));
    }

    pub fn set_plane(&mut self, plane: ReferencePlane) {
        self.set_params(CurvatureParams { plane, ..self.params });
    }

    pub fn set_mode(&mut self, mode: BendMode) {
        self.set_params(CurvatureParams { mode, ..self.params });
    }

    pub fn set_neutral_plane(&mut self, t: f32) {
        self.set_params(CurvatureParams { neutral_plane: t, ..self.params });
    }

    pub fn set_falloff(&mut self, falloff: FalloffProfile) {
        self.set_params(CurvatureParams { falloff, ..self.params });
    }

    pub fn set_max_edge_len(&mut self, max_edge_len: Option<f32>) {
        self.set_params(CurvatureParams { max_edge_len, ..self.params });
    }

    pub fn set_pull_direction(&mut self, pull_direction: f32) {
        self.set_params(CurvatureParams { pull_direction, ..self.params });
    }

    pub fn set_anti_pinch_clamp(&mut self, enabled: bool) {
        self.set_params(CurvatureParams { anti_pinch_clamp: enabled, ..self.params });
    }

    pub fn set_crease_angle_degrees(&mut self, degrees: f32) {
        self.set_params(CurvatureParams { crease_angle_deg: degrees, ..self.params });
    }

    pub fn set_preserve_thickness(&mut self, enabled: bool) {
        self.set_params(CurvatureParams { preserve_thickness: enabled, ..self.params });
    }

    /// Returns to exact flat geometry, keeping center and other UI settings.
    /// Enabled subdivision still applies to the flat mesh.
    pub fn reset_flat(&mut self) { self.set_curvature(0.0); }

    pub fn update(&mut self) -> (&Mesh, DeformDiagnostics) {
        if self.subdivision_dirty {
            self.subdivided = self.params.max_edge_len.map(|threshold| {
                subdivide_to_max_edge(
                    &self.source, threshold, DEFAULT_MAX_ITERATIONS,
                    DEFAULT_MAX_TRIANGLES,
                )
            });
            self.subdivision_dirty = false;
        }
        if self.dirty {
            let source = self.subdivided.as_ref().unwrap_or(&self.source);
            (self.deformed, self.diagnostics) = deform_mesh(source, &self.params);
            self.dirty = false;
        }
        (&self.deformed, self.diagnostics)
    }

    pub fn deformed_mesh(&mut self) -> &Mesh { self.update().0 }

    pub fn deformed_vertices(&mut self) -> &[Vertex] {
        &self.update().0.vertices
    }

    /// Resolves angle/span/orientation identically to the CPU deformation cache.
    pub fn uniform(&mut self) -> CurvatureUniform {
        self.update();
        self.params.to_uniform(self.subdivided.as_ref().unwrap_or(&self.source))
    }
}
