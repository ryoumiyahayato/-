//! Center-anchored mesh deformation, with no imposed curvature limit.
//!
//! Positive curvature makes a dome: the anchor is the cap's fixed high point.
//! Uniform circular arcs are evaluated analytically. Nonuniform falloff uses
//! sixteen-panel Simpson integration of the tangent angle, preserving neutral
//! radial arc length up to quadrature error. An elliptical scale is an affine
//! transformation and does not preserve distances in every planar direction.

use crate::mesh::{Mesh, Vertex};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ReferencePlane {
    XY,
    XZ,
    YZ,
    /// Select the axis with the smallest source-bounds extent as height.
    #[default]
    AutoThinAxis,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BendControl {
    /// Angle at the furthest active planar distance from the anchor.
    AngleDegrees(f32),
    /// Signed inverse radius, in inverse source-coordinate units.
    Curvature(f32),
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum BendMode {
    #[default]
    Spherical,
    Elliptical { scale_x: f32, scale_y: f32 },
    /// Bend along the reference plane's first coordinate.
    CylindricalU,
    /// Bend along the reference plane's second coordinate.
    CylindricalV,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum FalloffProfile {
    #[default]
    Uniform,
    /// Tangent angle follows t*t*(3-2*t), where t is normalized radius.
    Smoothstep,
    /// Reach the final tangent angle within this fraction of the source span.
    CenterFocused { inner_ratio: f32 },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CurvatureParams {
    pub center: [f32; 2],
    pub control: BendControl,
    pub mode: BendMode,
    pub plane: ReferencePlane,
    /// Must be +1 or -1; multiplied by the signed control value.
    pub pull_direction: f32,
    /// Height fraction within source bounds, from 0 to 1.
    pub neutral_plane: f32,
    pub falloff: FalloffProfile,
    /// Clamp local thickness compression to at least 5% clearance.
    /// This is not a global self-intersection or collision guarantee.
    pub anti_pinch_clamp: bool,
    pub crease_angle_deg: f32,
    pub max_edge_len: Option<f32>,
    pub preserve_thickness: bool,
}

impl Default for CurvatureParams {
    fn default() -> Self {
        Self {
            center: [0.0; 2], control: BendControl::AngleDegrees(0.0),
            mode: BendMode::Spherical, plane: ReferencePlane::AutoThinAxis,
            pull_direction: 1.0, neutral_plane: 0.5,
            falloff: FalloffProfile::Uniform, anti_pinch_clamp: true,
            crease_angle_deg: 35.0, max_edge_len: None, preserve_thickness: true,
        }
    }
}

/// Local deformation measurements. Clearance is the minimum local offset
/// factor AFTER any clamp, not a distance or a global collision measurement.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeformDiagnostics {
    pub effective_curvature: f32,
    pub max_bend_angle_deg: f32,
    pub min_inner_clearance: f32,
    pub pinch_clamped_vertices: usize,
    pub triangle_count: usize,
}

/// 64-byte CPU/GPU layout; all padding is explicit and initialized.
/// Mode: sphere=0, ellipse=1, cylindrical U=2, cylindrical V=3.
/// Plane: XY=0, XZ=1, YZ=2. Falloff: uniform=0, smoothstep=1, focused=2.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug)]
pub struct CurvatureUniform {
    pub center: [f32; 2],
    pub curvature: f32,
    pub span: f32,
    pub scales: [f32; 2],
    pub neutral_height: f32,
    pub falloff_inner_ratio: f32,
    pub mode: u32,
    pub plane: u32,
    pub falloff: u32,
    pub preserve_thickness: u32,
    pub anti_pinch_clamp: u32,
    pub padding: [u32; 3],
}

impl CurvatureParams {
    pub fn validation_error(&self) -> Option<&'static str> {
        if !self.center.iter().all(|v| v.is_finite()) {
            return Some("center coordinates must be finite");
        }
        let control = match self.control {
            BendControl::AngleDegrees(v) | BendControl::Curvature(v) => v,
        };
        if !control.is_finite() { return Some("bend control must be finite"); }
        if self.pull_direction != 1.0 && self.pull_direction != -1.0 {
            return Some("pull direction must be +1 or -1");
        }
        if !self.neutral_plane.is_finite() || !(0.0..=1.0).contains(&self.neutral_plane) {
            return Some("neutral plane must be within [0, 1]");
        }
        if !self.crease_angle_deg.is_finite() || !(0.0..=180.0).contains(&self.crease_angle_deg) {
            return Some("crease angle must be within [0, 180] degrees");
        }
        if let BendMode::Elliptical { scale_x, scale_y } = self.mode {
            if !scale_x.is_finite() || scale_x <= 0.0 || !scale_y.is_finite() || scale_y <= 0.0 {
                return Some("ellipse scales must be finite and positive");
            }
        }
        if let FalloffProfile::CenterFocused { inner_ratio } = self.falloff {
            if !inner_ratio.is_finite() || inner_ratio <= 0.0 || inner_ratio > 1.0 {
                return Some("focused falloff ratio must be within (0, 1]");
            }
        }
        if let Some(limit) = self.max_edge_len {
            if !limit.is_finite() || limit <= 0.0 {
                return Some("maximum edge length must be finite and positive");
            }
        }
        None
    }

    /// Panics with a parameter-specific message for invalid input.
    pub fn validate(&self) {
        if let Some(message) = self.validation_error() { panic!("{message}"); }
    }

    /// Resolve angle, span, neutral height and automatic plane for this mesh.
    /// The GPU bridge requires all resulting values/intermediates to fit f32.
    /// Subdivision and triangle-normal recomputation remain CPU mesh operations.
    pub fn to_uniform(&self, mesh: &Mesh) -> CurvatureUniform {
        let resolved = Resolved::new(mesh, self);
        CurvatureUniform {
            center: self.center, curvature: resolved.k as f32, span: resolved.span as f32,
            scales: resolved.scales.map(|v| v as f32),
            neutral_height: resolved.neutral as f32,
            falloff_inner_ratio: match self.falloff {
                FalloffProfile::CenterFocused { inner_ratio } => inner_ratio,
                _ => 1.0,
            },
            mode: match self.mode {
                BendMode::Spherical => 0, BendMode::Elliptical { .. } => 1,
                BendMode::CylindricalU => 2, BendMode::CylindricalV => 3,
            },
            plane: match resolved.plane {
                ReferencePlane::XY => 0, ReferencePlane::XZ => 1,
                ReferencePlane::YZ => 2, ReferencePlane::AutoThinAxis => unreachable!(),
            },
            falloff: match self.falloff {
                FalloffProfile::Uniform => 0, FalloffProfile::Smoothstep => 1,
                FalloffProfile::CenterFocused { .. } => 2,
            },
            preserve_thickness: u32::from(self.preserve_thickness),
            anti_pinch_clamp: u32::from(self.anti_pinch_clamp), padding: [0; 3],
        }
    }
}

/// Matching position/analytic-normal shader helpers with no bind group or
/// entry point imposed on the host application. Shader math uses f32 while
/// CPU intermediates use f64. Neither path guarantees global nonintersection.
pub const CURVATURE_WGSL: &str = include_str!("curvature.wgsl");

struct Resolved {
    plane: ReferencePlane, scales: [f64; 2], span: f64, k: f64, neutral: f64,
}

impl Resolved {
    fn new(mesh: &Mesh, params: &CurvatureParams) -> Self {
        params.validate();
        let plane = match params.plane {
            ReferencePlane::AutoThinAxis => mesh.detect_reference_plane(),
            plane => plane,
        };
        let scales = match params.mode {
            BendMode::Elliptical { scale_x, scale_y } => [f64::from(scale_x), f64::from(scale_y)],
            _ => [1.0; 2],
        };
        let mut result = Self { plane, scales, span: 0.0, k: 0.0, neutral: 0.0 };
        for vertex in &mesh.vertices {
            let p = canonical(vertex.position, plane);
            let a = active([p[0] - f64::from(params.center[0]),
                            p[2] - f64::from(params.center[1])], params.mode);
            result.span = result.span.max((a[0] / scales[0]).hypot(a[1] / scales[1]));
        }
        result.k = f64::from(params.pull_direction) * match params.control {
            BendControl::Curvature(k) => f64::from(k),
            BendControl::AngleDegrees(angle) if result.span > 0.0 =>
                f64::from(angle).to_radians() / result.span,
            BendControl::AngleDegrees(_) => 0.0,
        };
        let low = canonical(mesh.bounds_min, plane)[1];
        let high = canonical(mesh.bounds_max, plane)[1];
        result.neutral = low + f64::from(params.neutral_plane) * (high - low);
        result
    }
}

/// Bend a prepared mesh, then recompute triangle-based normals with crease
/// splitting. Zero effective curvature returns an exact clone, including its
/// original normals and topology. Subdivision is performed by the component.
///
/// Finite parameters/vertices and valid triangle indices are required. Results
/// must fit f32. Local clamping limits thickness-offset compression; neutral
/// surface folds, intersections and very-high-angle quadrature error remain.
pub fn deform_mesh(mesh: &Mesh, params: &CurvatureParams) -> (Mesh, DeformDiagnostics) {
    let resolved = Resolved::new(mesh, params);
    let mut diagnostics = DeformDiagnostics {
        effective_curvature: resolved.k as f32,
        max_bend_angle_deg: (resolved.k.abs() * resolved.span).to_degrees() as f32,
        min_inner_clearance: 1.0, pinch_clamped_vertices: 0,
        triangle_count: mesh.indices.len() / 3,
    };
    if resolved.k == 0.0 || resolved.span == 0.0 { return (mesh.clone(), diagnostics); }
    let mut min_clearance = f64::INFINITY;
    let vertices = mesh.vertices.iter().map(|vertex| {
        let (bent, clearance, clamped) = bend_vertex(vertex, params, &resolved);
        min_clearance = min_clearance.min(clearance);
        diagnostics.pinch_clamped_vertices += usize::from(clamped);
        bent
    }).collect();
    if min_clearance.is_finite() { diagnostics.min_inner_clearance = min_clearance as f32; }
    let mut result = Mesh::new(vertices, mesh.indices.clone());
    result.recompute_normals_with_crease(params.crease_angle_deg);
    (result, diagnostics)
}

pub(crate) fn active(delta: [f64; 2], mode: BendMode) -> [f64; 2] {
    match mode {
        BendMode::CylindricalU => [delta[0], 0.0],
        BendMode::CylindricalV => [0.0, delta[1]],
        _ => delta,
    }
}

fn bend_vertex(vertex: &Vertex, params: &CurvatureParams, r: &Resolved) -> (Vertex, f64, bool) {
    let p = canonical(vertex.position, r.plane);
    let delta = [p[0] - f64::from(params.center[0]), p[2] - f64::from(params.center[1])];
    let a = active(delta, params.mode);
    let q = [a[0] / r.scales[0], a[1] / r.scales[1]];
    let radius = q[0].hypot(q[1]);
    let direction = if radius > 0.0 { [q[0] / radius, q[1] / radius] } else { [1.0, 0.0] };
    let (radial, vertical, angle, meridional) = arc(radius, r, params.falloff);
    let (sin, cos) = angle.sin_cos();
    let raw_normal = [sin * direction[0] / r.scales[0], cos, sin * direction[1] / r.scales[1]];
    let length = raw_normal[0].hypot(raw_normal[1]).hypot(raw_normal[2]);
    let normal = raw_normal.map(|value| value / length);
    let azimuthal = match params.mode {
        BendMode::CylindricalU | BendMode::CylindricalV => 0.0,
        _ if params.falloff == FalloffProfile::Uniform => r.k,
        _ if radius == 0.0 => meridional,
        _ if radial != 0.0 => sin / radial,
        _ => meridional,
    };
    let (mut lower, mut upper) = (meridional.min(azimuthal), meridional.max(azimuthal));
    if matches!(params.mode, BendMode::Elliptical { .. }) {
        // Under positive affine scaling, principal-curvature magnitude is
        // bounded by max_scale / min_scale^2 times the original maximum.
        let min_scale = r.scales[0].min(r.scales[1]).min(1.0);
        let max_scale = r.scales[0].max(r.scales[1]).max(1.0);
        let bound = lower.abs().max(upper.abs()) * max_scale / (min_scale * min_scale);
        lower = if lower < 0.0 { -bound } else { 0.0 };
        upper = if upper > 0.0 { bound } else { 0.0 };
    }
    let source_height = p[1] - r.neutral;
    let mut height = source_height;
    if params.preserve_thickness && params.anti_pinch_clamp {
        if upper > 0.0 { height = smooth_max(height, -0.95 / upper, 0.05 / upper); }
        if lower < 0.0 { height = -smooth_max(-height, 0.95 / lower, -0.05 / lower); }
    }
    let clearance = if params.preserve_thickness {
        (1.0 + height * lower).min(1.0 + height * upper)
    } else { 1.0 };
    let factor = if radius > 0.0 { radial / radius } else { 1.0 };
    let mut position = [
        f64::from(params.center[0]) + delta[0] - a[0] + a[0] * factor,
        r.neutral + vertical,
        f64::from(params.center[1]) + delta[1] - a[1] + a[1] * factor,
    ];
    if params.preserve_thickness {
        for i in 0..3 { position[i] += height * normal[i]; }
    } else { position[1] += height; }
    let bent_normal = rotate_from_up(canonical(vertex.normal, r.plane), normal, direction);
    (Vertex { position: from_canonical(position, r.plane),
              normal: from_canonical(bent_normal, r.plane), uv: vertex.uv },
     clearance, height != source_height)
}

fn profile(t: f64, falloff: FalloffProfile) -> (f64, f64) {
    if falloff == FalloffProfile::Uniform { return (t, 1.0); }
    let ratio = match falloff {
        FalloffProfile::CenterFocused { inner_ratio } => f64::from(inner_ratio), _ => 1.0,
    };
    let x = (t / ratio).clamp(0.0, 1.0);
    (x * x * (3.0 - 2.0 * x), 6.0 * x * (1.0 - x) / ratio)
}

// C1 transition into the local clearance floor; fully safe offsets stay exact.
fn smooth_max(value: f64, floor: f64, width: f64) -> f64 {
    if value >= floor + width { return value; }
    if value <= floor - width { return floor; }
    let delta = value - (floor - width);
    floor + delta * delta / (4.0 * width)
}

fn arc(radius: f64, r: &Resolved, falloff: FalloffProfile) -> (f64, f64, f64, f64) {
    if falloff == FalloffProfile::Uniform {
        let angle = radius * r.k;
        let (sinc, cosc) = sinc_cosc(angle);
        return (radius * sinc, -radius * cosc, angle, r.k);
    }
    let (f, derivative) = profile(radius / r.span, falloff);
    let angle = r.k * r.span * f;
    // Focused falloff becomes a straight segment after its inner region.
    // Integrate that region directly so tiny ratios cannot fall between samples.
    let integration_radius = match falloff {
        FalloffProfile::CenterFocused { inner_ratio } =>
            radius.min(r.span * f64::from(inner_ratio)),
        _ => radius,
    };
    let step = integration_radius / 16.0;
    let (mut radial, mut vertical) = (0.0, 0.0);
    for i in 0..=16 {
        let phi = r.k * r.span * profile((i as f64 * step) / r.span, falloff).0;
        let weight = if i == 0 || i == 16 { 1.0 } else if i % 2 == 0 { 2.0 } else { 4.0 };
        radial += weight * phi.cos();
        vertical -= weight * phi.sin();
    }
    let remainder = radius - integration_radius;
    (radial * step / 3.0 + remainder * angle.cos(),
     vertical * step / 3.0 - remainder * angle.sin(), angle, r.k * derivative)
}

fn rotate_from_up(normal: [f64; 3], target: [f64; 3], fallback: [f64; 2]) -> [f64; 3] {
    let sine = target[0].hypot(target[2]);
    let cosine = target[1];
    let direction = if sine > 0.0 { [target[0] / sine, target[2] / sine] }
        else if cosine >= 0.0 { return normal; } else { fallback };
    let radial = normal[0] * direction[0] + normal[2] * direction[1];
    let c1 = if cosine > 0.0 { -sine * sine / (1.0 + cosine) } else { cosine - 1.0 };
    let change = c1 * radial + sine * normal[1];
    [normal[0] + direction[0] * change, -sine * radial + cosine * normal[1],
     normal[2] + direction[1] * change]
}

pub(crate) fn canonical(value: [f32; 3], plane: ReferencePlane) -> [f64; 3] {
    let [x, y, z] = value.map(f64::from);
    match plane {
        ReferencePlane::XY => [x, z, y], ReferencePlane::XZ => [x, y, z],
        ReferencePlane::YZ => [y, x, z], ReferencePlane::AutoThinAxis => unreachable!(),
    }
}

pub(crate) fn from_canonical(value: [f64; 3], plane: ReferencePlane) -> [f32; 3] {
    let [a, h, b] = value.map(|v| v as f32);
    match plane {
        ReferencePlane::XY => [a, b, h], ReferencePlane::XZ => [a, h, b],
        ReferencePlane::YZ => [h, a, b], ReferencePlane::AutoThinAxis => unreachable!(),
    }
}

pub(crate) fn sinc_cosc(theta: f64) -> (f64, f64) {
    if theta.abs() < 1e-4 {
        let squared = theta * theta;
        (1.0 - squared / 6.0, theta / 2.0 - theta * squared / 24.0)
    } else {
        let half_sin = (theta / 2.0).sin();
        (theta.sin() / theta, 2.0 * half_sin * half_sin / theta)
    }
}
