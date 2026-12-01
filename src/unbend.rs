//! Recover a uniform neutral surface, unroll it, then bend to a new control.
//!
//! Relief is measured along the source unit normal, not the world height axis.
//! Source angles refer to the original flat span, just as in `deform_mesh`.

use crate::math::{active, canonical, from_canonical, sinc_cosc};
use crate::{deform_mesh, BendControl, BendMode, CurvatureParams, DeformDiagnostics, Mesh, ReferencePlane};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UnbendParams {
    pub center: [f32; 2],
    pub source_control: BendControl,
    pub target_control: BendControl,
    pub mode: BendMode,
    pub plane: ReferencePlane,
    pub pull_direction: f32,
    /// Fraction within the ORIGINAL flat height bounds, as in CurvatureParams.
    pub neutral_plane: f32,
    pub preserve_thickness: bool,
    /// Applied to the target bend. Already clipped source relief is not recoverable.
    pub anti_pinch_clamp: bool,
    pub crease_angle_deg: f32,
}

impl Default for UnbendParams {
    fn default() -> Self {
        let bend = CurvatureParams::default();
        Self {
            center: bend.center, source_control: bend.control, target_control: bend.control,
            mode: bend.mode, plane: bend.plane, pull_direction: bend.pull_direction,
            neutral_plane: bend.neutral_plane, preserve_thickness: bend.preserve_thickness,
            anti_pinch_clamp: bend.anti_pinch_clamp, crease_angle_deg: bend.crease_angle_deg,
        }
    }
}

impl UnbendParams {
    fn bend_params(&self, control: BendControl) -> CurvatureParams {
        CurvatureParams {
            center: self.center, control, mode: self.mode, plane: self.plane,
            pull_direction: self.pull_direction, neutral_plane: self.neutral_plane,
            preserve_thickness: self.preserve_thickness, anti_pinch_clamp: self.anti_pinch_clamp,
            crease_angle_deg: self.crease_angle_deg, ..Default::default()
        }
    }

    pub fn validation_error(&self) -> Option<&'static str> {
        if let Some(error) = self.bend_params(self.source_control).validation_error() { return Some(error); }
        if let Some(error) = self.bend_params(self.target_control).validation_error() { return Some(error); }
        if let BendControl::AngleDegrees(angle) = self.source_control {
            if angle.abs() >= 180.0 {
                return Some("source angle must be strictly between -180 and 180 degrees; wrapped arcs are ambiguous");
            }
            if !self.preserve_thickness && angle.abs() > 90.0 {
                return Some("axis-offset source angles must be within [-90, 90] degrees");
            }
        }
        None
    }

    pub fn validate(&self) {
        if let Some(error) = self.validation_error() { panic!("{error}"); }
    }
}

#[derive(Clone, Copy)]
struct Source {
    plane: ReferencePlane,
    scales: [f64; 2],
    k: f64,
    neutral: f64,
}

/// Unroll a uniform bend and apply the desired target control.
///
/// The source must use the supplied anchor, plane, mode and neutral-height
/// fraction. Set the plane explicitly when a strongly bent mesh is no longer
/// thin on its original height axis. Circular angle controls recover curvature
/// and neutral height analytically; ellipses and curvature controls use a bounded
/// fit to the recovered flat bounds. No external packages or subdivision are used.
///
/// This inverts the regular normal-offset branch of a uniform bend: no wrapping,
/// offsets through a curvature center, or nonuniform source falloff. A supplied
/// curvature needs an identifiable nonoverturning source cap. Already clamped
/// offsets have lost information and cannot restore their pre-clamp thickness.
/// Inconsistent or singular source fits panic instead of silently returning an
/// incorrect flattening. As with deform_mesh, finite valid triangles are required.
///
/// Coincident positions follow identical arithmetic, retaining geometric seams.
/// Normals are rebuilt after the target bend (including a flat target). Returned
/// diagnostics describe that target bend; anti-pinch protection can limit its
/// inward offsets and is not a global intersection guarantee.
pub fn unbend_mesh(mesh: &Mesh, params: &UnbendParams) -> (Mesh, DeformDiagnostics) {
    params.validate();
    assert!(mesh.indices.len() % 3 == 0, "indices must describe triangles");
    assert!(mesh.indices.iter().all(|&i| (i as usize) < mesh.vertices.len()), "invalid mesh index");
    assert!(mesh.vertices.iter().all(|v| v.position.iter().all(|p| p.is_finite())), "mesh positions must be finite");
    let plane = match params.plane {
        ReferencePlane::AutoThinAxis => mesh.detect_reference_plane(),
        plane => plane,
    };
    let scales = match params.mode {
        BendMode::Elliptical { scale_x, scale_y } => [f64::from(scale_x), f64::from(scale_y)],
        _ => [1.0; 2],
    };
    let low = canonical(mesh.bounds_min, plane)[1];
    let high = canonical(mesh.bounds_max, plane)[1];
    let mut source = Source { plane, scales, k: 0.0,
        neutral: low + f64::from(params.neutral_plane) * (high - low) };
    let span = mesh.vertices.iter().map(|vertex| {
        let p = canonical(vertex.position, plane);
        let a = active([p[0] - f64::from(params.center[0]), p[2] - f64::from(params.center[1])], params.mode);
        (a[0] / scales[0]).hypot(a[1] / scales[1])
    }).fold(0.0_f64, f64::max);
    let control = match params.source_control {
        BendControl::AngleDegrees(angle) => f64::from(angle).to_radians(),
        BendControl::Curvature(k) => f64::from(k),
    } * f64::from(params.pull_direction);
    let mut flat = mesh.clone();
    if control != 0.0 && span > 0.0 {
        match params.source_control {
            BendControl::AngleDegrees(_) if !params.preserve_thickness => source.k = control.sin() / span,
            BendControl::AngleDegrees(_) => fit_angle_seed(mesh, params, &mut source, control),
            BendControl::Curvature(_) => source.k = control,
        }
        if params.preserve_thickness {
            let target_angle = match params.source_control {
                BendControl::AngleDegrees(_) => Some(control.abs()),
                BendControl::Curvature(_) => None,
            };
            if target_angle.is_none() || scales != [1.0; 2] {
                let scale = span.max(high - low);
                fit_source(mesh, params, &mut source, target_angle, scale);
            }
        }
        let vertices = mesh.vertices.iter().map(|vertex| {
            let (position, _, _) = inverse_position(vertex.position, params, source)
                .expect("source does not have a regular uniform-bend inverse");
            let position = from_canonical(position, plane);
            assert!(position.iter().all(|p| p.is_finite()), "unbent positions must fit f32");
            crate::Vertex { position, ..*vertex }
        }).collect();
        flat = Mesh::new(vertices, mesh.indices.clone());
    }
    // Resolve AutoThinAxis once: the source and target use the same frame.
    let target = CurvatureParams { plane, ..params.bend_params(params.target_control) };
    let (mut result, diagnostics) = deform_mesh(&flat, &target);
    // deform_mesh already rebuilds normals for a nonzero target.
    if diagnostics.effective_curvature == 0.0 || diagnostics.max_bend_angle_deg == 0.0 {
        result.recompute_normals_with_crease(params.crease_angle_deg);
    }
    (result, diagnostics)
}

// Exact circular fit, also a close initial estimate for the elliptical fit.
// Work in sin(angle)-scaled coordinates so tiny angles never form a huge 1/k.
fn fit_angle_seed(mesh: &Mesh, params: &UnbendParams, source: &mut Source, angle: f64) {
    let sign = angle.signum();
    let (sin, cos) = angle.abs().sin_cos();
    let origin = source.neutral;
    let polar = |position| {
        let p = canonical(position, source.plane);
        let a = active([p[0] - f64::from(params.center[0]), p[2] - f64::from(params.center[1])], params.mode);
        ((a[0] / source.scales[0]).hypot(a[1] / source.scales[1]), p[1] - origin)
    };
    let anchor = mesh.vertices.iter().map(|v| {
        let (rho, height) = polar(v.position);
        cos * rho - sign * sin * height
    }).fold(f64::NEG_INFINITY, f64::max);
    let (mut lower, mut upper) = (f64::INFINITY, f64::NEG_INFINITY);
    for vertex in &mesh.vertices {
        let (rho, height) = polar(vertex.position);
        let distance = (sin * rho).hypot(anchor + sign * sin * height);
        let offset = if anchor >= 0.0 && distance + anchor > 0.0 {
            (sin * (rho * rho + height * height) + 2.0 * anchor * sign * height) / (distance + anchor)
        } else { (distance - anchor) / sin };
        lower = lower.min(sign * offset);
        upper = upper.max(sign * offset);
    }
    let offset = lower + f64::from(params.neutral_plane) * (upper - lower);
    let denominator = anchor + sin * sign * offset;
    assert!(denominator > 0.0, "source angle has no positive-radius inverse");
    source.k = sign * sin / denominator;
    source.neutral = origin + offset;
}

// Returns (flat canonical position, source normal offset, absolute arc angle).
fn inverse_position(position: [f32; 3], params: &UnbendParams, source: Source) -> Option<([f64; 3], f64, f64)> {
    let p = canonical(position, source.plane);
    let delta = [p[0] - f64::from(params.center[0]), p[2] - f64::from(params.center[1])];
    let a = active(delta, params.mode);
    let q = [a[0] / source.scales[0], a[1] / source.scales[1]];
    let rho = q[0].hypot(q[1]);
    let e = p[1] - source.neutral;
    let k = source.k;
    if k == 0.0 { return Some((p, e, 0.0)); }
    let mut direction = if rho > 0.0 { [q[0] / rho, q[1] / rho] } else { [1.0, 0.0] };
    let (phi, height) = if !params.preserve_thickness {
        let sine = k * rho;
        if sine.abs() > 1.0 + 4.0 * f64::from(f32::EPSILON) { return None; }
        let phi = sine.clamp(-1.0, 1.0).asin();
        (phi, e + (phi / k) * sinc_cosc(phi).1)
    } else if source.scales == [1.0; 2] {
        let vertical = 1.0 + k * e;
        let distance = (k * rho).hypot(vertical);
        if distance == 0.0 || (rho == 0.0 && vertical <= 0.0) { return None; }
        // (distance - 1)/k, rationalized to retain relief as k approaches zero.
        let height = (2.0 * e + k * (rho * rho + e * e)) / (distance + 1.0);
        ((k * rho).atan2(vertical), height)
    } else {
        // A unit-normal offset of an affine sphere is NOT an affine radial offset.
        let axes = [source.scales[0], source.scales[1], 1.0];
        let t = [k * a[0], k * a[1], 1.0 + k * e];
        let lambda = ellipsoid_multiplier(t, axes)?;
        let foot = [q[0] / (1.0 + lambda / axes[0].powi(2)),
                    q[1] / (1.0 + lambda / axes[1].powi(2))];
        let radial = foot[0].hypot(foot[1]);
        let vertical = t[2] / (1.0 + lambda);
        if radial == 0.0 && vertical <= 0.0 { return None; }
        if radial > 0.0 { direction = [foot[0] / radial, foot[1] / radial]; }
        let phi = (k * radial).atan2(vertical);
        let radius = phi / k;
        let (sinc, cosc) = sinc_cosc(phi);
        let (sin, cos) = phi.sin_cos();
        let raw = [sin * direction[0] / axes[0], cos, sin * direction[1] / axes[1]];
        let length = raw[0].hypot(raw[1]).hypot(raw[2]);
        let normal = raw.map(|v| v / length);
        let height = (a[0] - axes[0] * direction[0] * radius * sinc) * normal[0]
            + (e + radius * cosc) * normal[1]
            + (a[1] - axes[1] * direction[1] * radius * sinc) * normal[2];
        (phi, height)
    };
    let radius = phi / k;
    let flat = [
        f64::from(params.center[0]) + delta[0] - a[0] + source.scales[0] * direction[0] * radius,
        source.neutral + height,
        f64::from(params.center[1]) + delta[1] - a[1] + source.scales[1] * direction[1] * radius,
    ];
    if flat.iter().all(|value| value.is_finite()) { Some((flat, height, phi.abs())) } else { None }
}

// Nearest regular ellipsoid footpoint. The equation is strictly decreasing on
// lambda > -min(axis^2). Safeguarded Newton has a fixed iteration bound.
fn ellipsoid_multiplier(point: [f64; 3], axes: [f64; 3]) -> Option<f64> {
    let squared = axes.map(|a| a * a);
    let equation = |lambda: f64| {
        let (mut value, mut derivative) = (-1.0, 0.0);
        for i in 0..3 {
            let denominator = squared[i] + lambda;
            let term = (point[i] * axes[i] / denominator).powi(2);
            value += term;
            derivative -= 2.0 * term / denominator;
        }
        (value, derivative)
    };
    let initial = equation(0.0).0;
    if initial.abs() < 2e-14 { return Some(0.0); }
    let (mut low, mut high) = if initial > 0.0 {
        (0.0, (point[0] * axes[0]).hypot(point[1] * axes[1]).hypot(point[2] * axes[2]))
    } else {
        let low = -squared[0].min(squared[1]).min(squared[2]) * (1.0 - 1e-12);
        if equation(low).0 <= 0.0 { return None; }
        (low, 0.0)
    };
    let mut lambda = 0.0;
    for _ in 0..48 {
        let (value, derivative) = equation(lambda);
        if value.abs() < 2e-14 { return Some(lambda); }
        if value > 0.0 { low = lambda; } else { high = lambda; }
        let next = lambda - value / derivative;
        lambda = if next.is_finite() && next > low && next < high { next } else { (low + high) * 0.5 };
    }
    if equation(lambda).0.abs() < 1e-11 { Some(lambda) } else { None }
}

fn fit_residual(mesh: &Mesh, params: &UnbendParams, source: Source, angle: Option<f64>, scale: f64) -> Option<[f64; 2]> {
    let (mut low, mut high, mut max_angle) = (f64::INFINITY, f64::NEG_INFINITY, 0.0_f64);
    for vertex in &mesh.vertices {
        let (_, height, phi) = inverse_position(vertex.position, params, source)?;
        low = low.min(height);
        high = high.max(height);
        max_angle = max_angle.max(phi);
    }
    Some([(low + f64::from(params.neutral_plane) * (high - low)) / scale,
        angle.map(|target| max_angle / target - 1.0).unwrap_or(0.0)])
}

// The neutral fraction constrains the recovered height extrema, and an angle
// control constrains the furthest recovered arc. Damping keeps fits on the
// regular branch; source k=0 never enters this solver.
fn fit_source(mesh: &Mesh, params: &UnbendParams, source: &mut Source, angle: Option<f64>, scale: f64) {
    let score = |f: [f64; 2]| f[0].abs().max(f[1].abs());
    for _ in 0..32 {
        let residual = fit_residual(mesh, params, *source, angle, scale)
            .expect("source offsets are outside the regular uniform-bend branch");
        if score(residual) < 2e-9 { return; }
        let step = (scale * 1e-5).max(source.neutral.abs() * f64::EPSILON * 32.0);
        let shifted = Source { neutral: source.neutral + step, ..*source };
        let Some(n) = fit_residual(mesh, params, shifted, angle, scale) else { break; };
        let a = (n[0] - residual[0]) / (step / scale);
        let c = (n[1] - residual[1]) / (step / scale);
        let (mut dn, mut dk) = if angle.is_some() {
            let shifted = Source { k: source.k * 1.00001, ..*source };
            let Some(k) = fit_residual(mesh, params, shifted, angle, scale) else { break; };
            let b = (k[0] - residual[0]) / 1e-5;
            let d = (k[1] - residual[1]) / 1e-5;
            let determinant = a * d - b * c;
            if determinant == 0.0 || !determinant.is_finite() { break; }
            ((b * residual[1] - d * residual[0]) / determinant,
             (c * residual[0] - a * residual[1]) / determinant)
        } else {
            if a == 0.0 || !a.is_finite() { break; }
            (-residual[0] / a, 0.0)
        };
        dn = dn.clamp(-1.0, 1.0);
        dk = dk.clamp(-0.5, 0.5);
        let mut accepted = false;
        for attempt in 0..10 {
            let damping = 0.5_f64.powi(attempt);
            let candidate = Source {
                neutral: source.neutral + damping * dn * scale,
                k: source.k * (damping * dk).exp(), ..*source
            };
            if let Some(next) = fit_residual(mesh, params, candidate, angle, scale) {
                if score(next) < score(residual) {
                    *source = candidate;
                    accepted = true;
                    break;
                }
            }
        }
        if !accepted { break; }
    }
    assert!(fit_residual(mesh, params, *source, angle, scale).is_some_and(|f| score(f) < 2e-7),
        "source control and neutral plane do not identify a regular uniform-bend inverse");
}

#[cfg(test)]
mod tests {
    use super::*;

    fn same_positions(actual: &Mesh, expected: &Mesh, count: usize) {
        for i in 0..count {
            for axis in 0..3 {
                assert!((actual.vertices[i].position[axis] - expected.vertices[i].position[axis]).abs() < 3e-5,
                    "vertex {i}, axis {axis}: {:?} != {:?}", actual.vertices[i].position, expected.vertices[i].position);
            }
        }
    }

    #[test]
    fn unbend_recovers_relief_and_matches_direct_reduced_bend() {
        let modes = [BendMode::Spherical, BendMode::Elliptical { scale_x: 1.4, scale_y: 0.8 },
            BendMode::CylindricalU, BendMode::CylindricalV];
        for (index, mode) in modes.into_iter().enumerate() {
            let plane = [ReferencePlane::XY, ReferencePlane::XZ, ReferencePlane::YZ][index % 3];
            let panel = Mesh::vertical_relief_panel(4.0, 3.0, 0.16, 4, 4);
            let vertices = panel.vertices.iter().map(|vertex| {
                let p = vertex.position;
                crate::Vertex { position: from_canonical([f64::from(p[0]) + 0.25, f64::from(p[2]) + 0.8,
                    f64::from(p[1]) - 0.4], plane), ..*vertex }
            }).collect();
            let flat = Mesh::new(vertices, panel.indices);
            for pull_direction in [-1.0, 1.0] {
                let bend = CurvatureParams { center: [0.25, -0.4], mode, plane, pull_direction,
                    neutral_plane: 0.35, crease_angle_deg: 180.0,
                    control: BendControl::AngleDegrees(90.0), ..Default::default() };
                let (curved, source_diagnostics) = deform_mesh(&flat, &bend);
                assert_eq!(source_diagnostics.pinch_clamped_vertices, 0);
                for source_control in [bend.control, BendControl::Curvature(source_diagnostics.effective_curvature / pull_direction)] {
                    for angle in [0.0, 60.0] {
                        let params = UnbendParams { center: bend.center, source_control,
                            target_control: BendControl::AngleDegrees(angle), mode, plane, pull_direction,
                            neutral_plane: bend.neutral_plane, crease_angle_deg: 180.0, ..Default::default() };
                        let (actual, diagnostic) = unbend_mesh(&curved, &params);
                        let (expected, _) = deform_mesh(&flat, &CurvatureParams { control: params.target_control, ..bend });
                        same_positions(&actual, &expected, flat.vertices.len());
                        crate::tests::assert_watertight(&actual);
                        assert_eq!(diagnostic.pinch_clamped_vertices, 0);
                        assert_eq!(diagnostic.triangle_count, flat.indices.len() / 3);
                    }
                }
            }
        }
    }

    #[test]
    fn zero_and_tiny_sources_are_finite_and_continuous() {
        let flat = Mesh::vertical_relief_panel(2.0, 2.0, 0.2, 2, 2);
        for mode in [BendMode::Spherical, BendMode::Elliptical { scale_x: 1.3, scale_y: 0.9 }] {
            for preserve_thickness in [false, true] {
                for source_control in [BendControl::AngleDegrees(0.0), BendControl::Curvature(0.0),
                    BendControl::Curvature(1e-7), BendControl::Curvature(-1e-7),
                    BendControl::AngleDegrees(1e-7), BendControl::AngleDegrees(-1e-7)] {
                    let bend = CurvatureParams { control: source_control, mode, preserve_thickness,
                        plane: ReferencePlane::XY, crease_angle_deg: 180.0, ..Default::default() };
                    let (curved, _) = deform_mesh(&flat, &bend);
                    let params = UnbendParams { source_control, mode, preserve_thickness,
                        plane: bend.plane, crease_angle_deg: 180.0, ..Default::default() };
                    let (unbent, _) = unbend_mesh(&curved, &params);
                    same_positions(&unbent, &flat, flat.vertices.len());
                    assert!(unbent.vertices.iter().all(|v| v.position.iter().chain(v.normal.iter()).all(|p| p.is_finite())));
                    crate::tests::assert_watertight(&unbent);
                }
            }
        }
        let params = UnbendParams { source_control: BendControl::AngleDegrees(0.0),
            target_control: BendControl::AngleDegrees(60.0), plane: ReferencePlane::XY, ..Default::default() };
        let (actual, _) = unbend_mesh(&flat, &params);
        let (expected, _) = deform_mesh(&flat, &params.bend_params(params.target_control));
        same_positions(&actual, &expected, flat.vertices.len());
    }
}
