//! A conventional Y-up turntable camera. All geometry calculations use f64.

use planar_bend::Mesh;

pub(crate) type Vec3 = [f64; 3];

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    target: Vec3,
    yaw_deg: f64,
    pitch_deg: f64,
    distance: f64,
    scene_radius: f64,
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            target: [0.0; 3],
            yaw_deg: 20.0,
            pitch_deg: 12.0,
            distance: 3.0,
            scene_radius: 1.0,
        }
    }
}

impl Camera {
    /// Reset the orbit and fit a bounding sphere, including on narrow viewports.
    pub fn frame(&mut self, mesh: &Mesh) {
        let min = mesh.bounds_min.map(f64::from);
        let max = mesh.bounds_max.map(f64::from);
        if !min.iter().chain(max.iter()).all(|value| value.is_finite()) {
            *self = Self::default();
            return;
        }
        self.target = scale(add(min, max), 0.5);
        self.scene_radius = (length(sub(max, min)) * 0.5).max(1.0e-12);
        self.distance = self.scene_radius / Self::half_fov().sin() * 1.12;
        self.yaw_deg = 20.0;
        self.pitch_deg = 12.0;
    }

    /// Cursor-right rotates the model's front toward screen-right.
    pub(crate) fn orbit(&mut self, delta: [f32; 2]) {
        if delta.iter().all(|value| value.is_finite()) {
            self.yaw_deg = (self.yaw_deg - f64::from(delta[0]) * 0.35).rem_euclid(360.0);
            self.pitch_deg = (self.pitch_deg + f64::from(delta[1]) * 0.35).clamp(-89.0, 89.0);
        }
    }

    /// Move the target in the screen plane so the model follows the cursor.
    pub(crate) fn pan(&mut self, delta: [f32; 2], viewport: [f32; 2]) {
        if !delta.iter().chain(viewport.iter()).all(|value| value.is_finite()) {
            return;
        }
        let view = self.view();
        let units_per_point = 2.0 * self.distance * Self::half_fov().tan()
            / f64::from(viewport[0].min(viewport[1]).max(1.0));
        let offset = add(
            scale(view.right, -f64::from(delta[0]) * units_per_point),
            scale(view.up, f64::from(delta[1]) * units_per_point),
        );
        self.target = add(self.target, offset);
    }

    pub(crate) fn zoom(&mut self, scroll: f32) {
        if scroll.is_finite() {
            let factor = (-f64::from(scroll) * 0.0025).clamp(-2.0, 2.0).exp();
            self.distance = (self.distance * factor)
                .clamp(self.scene_radius * 0.02, self.scene_radius * 1.0e6);
        }
    }

    pub(crate) fn target(&self) -> Vec3 {
        self.target
    }

    fn half_fov() -> f64 {
        22.5_f64.to_radians()
    }

    pub(crate) fn view(&self) -> CameraView {
        let (sin_yaw, cos_yaw) = self.yaw_deg.to_radians().sin_cos();
        let (sin_pitch, cos_pitch) = self.pitch_deg.to_radians().sin_cos();
        let offset = [sin_yaw * cos_pitch, sin_pitch, cos_yaw * cos_pitch];
        let eye = add(self.target, scale(offset, self.distance));
        let forward = scale(offset, -1.0);
        let right = normalize(cross(forward, [0.0, 1.0, 0.0]));
        let up = cross(right, forward);
        CameraView {
            eye,
            forward,
            right,
            up,
            near: (self.distance * 1.0e-4).max(self.scene_radius * 1.0e-5),
            tan_half_fov: Self::half_fov().tan(),
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct CameraView {
    pub eye: Vec3,
    pub forward: Vec3,
    pub right: Vec3,
    pub up: Vec3,
    pub near: f64,
    tan_half_fov: f64,
}

impl CameraView {
    pub fn camera_point(self, point: Vec3) -> Vec3 {
        let relative = sub(point, self.eye);
        [dot(relative, self.right), dot(relative, self.up), dot(relative, self.forward)]
    }

    /// The smaller viewport dimension has a 45-degree field of view.
    pub fn focal_length(self, size: [f64; 2]) -> f64 {
        size[0].min(size[1]) * 0.5 / self.tan_half_fov
    }

    pub fn project(self, world: Vec3, size: [f64; 2]) -> Option<[f64; 2]> {
        let point = self.camera_point(world);
        if point[2] < self.near || !point.iter().all(|value| value.is_finite()) {
            return None;
        }
        let focal = self.focal_length(size);
        Some([size[0] * 0.5 + point[0] * focal / point[2],
              size[1] * 0.5 - point[1] * focal / point[2]])
    }

    pub fn ray(self, point: [f64; 2], size: [f64; 2]) -> Vec3 {
        let focal = self.focal_length(size);
        normalize(add(self.forward, add(
            scale(self.right, (point[0] - size[0] * 0.5) / focal),
            scale(self.up, (size[1] * 0.5 - point[1]) / focal),
        )))
    }
}

pub(crate) fn add(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

pub(crate) fn sub(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub(crate) fn scale(a: Vec3, factor: f64) -> Vec3 {
    [a[0] * factor, a[1] * factor, a[2] * factor]
}

pub(crate) fn dot(a: Vec3, b: Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub(crate) fn cross(a: Vec3, b: Vec3) -> Vec3 {
    [a[1] * b[2] - a[2] * b[1],
     a[2] * b[0] - a[0] * b[2],
     a[0] * b[1] - a[1] * b[0]]
}

pub(crate) fn length(a: Vec3) -> f64 {
    a[0].hypot(a[1]).hypot(a[2])
}

pub(crate) fn normalize(a: Vec3) -> Vec3 {
    let magnitude = length(a);
    if magnitude > 0.0 && magnitude.is_finite() {
        scale(a, magnitude.recip())
    } else {
        [0.0; 3]
    }
}
