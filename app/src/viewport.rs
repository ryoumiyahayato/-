//! Software triangle rasterization and picking; egui only displays the image.

use eframe::egui::{self, Color32, ColorImage, Pos2, Rect, Stroke, TextureHandle, TextureOptions};
use planar_bend::{Mesh, ReferencePlane};

use crate::camera::{add, cross, dot, length, normalize, scale, sub, Camera, CameraView, Vec3};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum InteractionMode {
    #[default]
    OrbitView,
    PickApply,
}

#[derive(Clone, Copy, Debug)]
pub struct Marker {
    pub center: [f32; 3],
    pub radius: f32,
    pub plane: ReferencePlane,
}

#[derive(Default)]
pub struct Viewport {
    pub wireframe: bool,
    texture: Option<TextureHandle>,
    cache_key: Option<RenderKey>,
}

#[derive(Clone, Copy, PartialEq)]
struct RenderKey {
    revision: u64,
    camera: Camera,
    size: [usize; 2],
    wireframe: bool,
    has_mesh: bool,
}

impl Viewport {
    /// Camera input never changes mesh geometry. Only a deliberate left click in
    /// PickApply returns a hit; the caller decides which tool to apply there.
    pub fn show(
        &mut self,
        ui: &mut egui::Ui,
        mesh: Option<&Mesh>,
        revision: u64,
        camera: &mut Camera,
        mode: InteractionMode,
        marker: Option<Marker>,
    ) -> Option<[f32; 3]> {
        let size = ui.available_size().max(egui::vec2(1.0, 1.0));
        let (rect, response) = ui.allocate_exact_size(size, egui::Sense::click_and_drag());
        let (delta, shift, scroll) = ui.input(|input| (
            input.pointer.delta(),
            input.modifiers.shift,
            input.smooth_scroll_delta.y,
        ));
        let primary_drag = response.dragged_by(egui::PointerButton::Primary);
        let secondary_drag = response.dragged_by(egui::PointerButton::Secondary);
        if secondary_drag || (primary_drag && shift) {
            camera.pan([delta.x, delta.y], [size.x, size.y]);
        } else if mode == InteractionMode::OrbitView && primary_drag {
            camera.orbit([delta.x, delta.y]);
        }
        if response.hovered() && scroll != 0.0 {
            camera.zoom(scroll);
        }

        // Limit CPU work independently of window size and display DPI.
        let resolution = raster_size(size);
        let key = RenderKey {
            revision,
            camera: *camera,
            size: resolution,
            wireframe: self.wireframe,
            has_mesh: mesh.is_some(),
        };
        if self.cache_key != Some(key) {
            let image = render(mesh, camera.view(), resolution, self.wireframe);
            match self.texture.as_mut() {
                Some(texture) => texture.set(image, TextureOptions::LINEAR),
                None => self.texture = Some(ui.ctx().load_texture(
                    "planar-bend-software-viewport", image, TextureOptions::LINEAR,
                )),
            }
            self.cache_key = Some(key);
        }
        if let Some(texture) = &self.texture {
            ui.painter().image(
                texture.id(), rect,
                Rect::from_min_max(Pos2::ZERO, egui::pos2(1.0, 1.0)), Color32::WHITE,
            );
        }
        let painter = ui.painter().with_clip_rect(rect);
        if mesh.is_some() {
            draw_markers(&painter, rect, camera, marker, mesh);
        } else {
            painter.text(rect.center(), egui::Align2::CENTER_CENTER,
                "Open an STL / OBJ or load a sample", egui::FontId::proportional(18.0),
                Color32::from_gray(165));
        }
        let hint = match mode {
            InteractionMode::OrbitView => "Orbit: left drag   Pan: right / Shift + left drag   Zoom: wheel",
            InteractionMode::PickApply => "Pick: left click   Pan: right / Shift + left drag   Zoom: wheel",
        };
        painter.text(rect.left_bottom() + egui::vec2(12.0, -12.0),
            egui::Align2::LEFT_BOTTOM, hint, egui::FontId::proportional(12.0),
            Color32::from_gray(180));

        if mode == InteractionMode::PickApply && !shift
            && response.clicked_by(egui::PointerButton::Primary)
        {
            if let (Some(mesh), Some(pointer)) = (mesh, response.interact_pointer_pos()) {
                let local = pointer - rect.min;
                return pick(mesh, camera.view(), [f64::from(local.x), f64::from(local.y)],
                    [f64::from(size.x), f64::from(size.y)]);
            }
        }
        None
    }
}

fn raster_size(size: egui::Vec2) -> [usize; 2] {
    let width = f64::from(size.x.max(1.0));
    let height = f64::from(size.y.max(1.0));
    let factor = (800_000.0 / (width * height)).sqrt().min(1.0)
        .min(1_280.0 / width).min(1_024.0 / height);
    [(width * factor).round().max(1.0) as usize,
     (height * factor).round().max(1.0) as usize]
}

#[derive(Clone, Copy, Default)]
struct CameraVertex {
    position: Vec3,
    light: f64,
}

#[derive(Clone, Copy)]
struct ScreenVertex {
    x: f64,
    y: f64,
    inv_z: f64,
    light_over_z: f64,
}

fn render(mesh: Option<&Mesh>, view: CameraView, size: [usize; 2], wireframe: bool) -> ColorImage {
    let mut image = ColorImage::new(size, Color32::from_rgb(24, 29, 37));
    let Some(mesh) = mesh else { return image };
    let mut depth = vec![0.0_f64; size[0] * size[1]];
    let key_light = normalize(add(scale(view.right, -0.45),
        add(scale(view.up, 0.75), scale(view.forward, -0.9))));
    let fill_light = normalize(add(scale(view.right, 0.8),
        add(scale(view.up, 0.15), scale(view.forward, -0.4))));
    let vertices: Vec<_> = mesh.vertices.iter().map(|vertex| {
        let normal = normalize(vertex.normal.map(f64::from));
        CameraVertex {
            position: view.camera_point(vertex.position.map(f64::from)),
            light: (0.24 + 0.60 * dot(normal, key_light).max(0.0)
                + 0.22 * dot(normal, fill_light).max(0.0)).min(1.0),
        }
    }).collect();
    let size_f64 = [size[0] as f64, size[1] as f64];
    let focal = view.focal_length(size_f64);
    for indices in mesh.indices.chunks_exact(3) {
        let (Some(&a), Some(&b), Some(&c)) = (
            vertices.get(indices[0] as usize), vertices.get(indices[1] as usize),
            vertices.get(indices[2] as usize),
        ) else { continue };
        if ![a, b, c].iter().all(|v| v.position.iter().all(|value| value.is_finite())) {
            continue;
        }
        // Camera coordinates have +Z forward, so this sign is the reverse of
        // the usual world-space dot(normal, eye - a) front-face test.
        let normal = cross(sub(b.position, a.position), sub(c.position, a.position));
        if dot(normal, a.position) <= 0.0 {
            continue;
        }
        let (clipped, count) = clip_near([a, b, c], view.near);
        for index in 1..count.saturating_sub(1) {
            let triangle = [clipped[0], clipped[index], clipped[index + 1]].map(|vertex| {
                let inv_z = vertex.position[2].recip();
                ScreenVertex {
                    x: size_f64[0] * 0.5 + vertex.position[0] * focal * inv_z,
                    y: size_f64[1] * 0.5 - vertex.position[1] * focal * inv_z,
                    inv_z,
                    light_over_z: vertex.light * inv_z,
                }
            });
            raster_triangle(triangle, size, &mut image.pixels, &mut depth, wireframe);
        }
    }
    image
}

/// Sutherland-Hodgman against the near plane: at most four output vertices.
fn clip_near(triangle: [CameraVertex; 3], near: f64) -> ([CameraVertex; 4], usize) {
    let mut output = [CameraVertex::default(); 4];
    let mut count = 0;
    let mut previous = triangle[2];
    for current in triangle {
        let previous_inside = previous.position[2] >= near;
        let current_inside = current.position[2] >= near;
        if previous_inside != current_inside {
            let t = (near - previous.position[2]) / (current.position[2] - previous.position[2]);
            let mut position = add(previous.position, scale(sub(current.position, previous.position), t));
            position[2] = near;
            output[count] = CameraVertex {
                position,
                light: previous.light + t * (current.light - previous.light),
            };
            count += 1;
        }
        if current_inside {
            output[count] = current;
            count += 1;
        }
        previous = current;
    }
    (output, count)
}

fn edge(a: ScreenVertex, b: ScreenVertex, x: f64, y: f64) -> f64 {
    (b.x - a.x) * (y - a.y) - (b.y - a.y) * (x - a.x)
}

fn raster_triangle(
    triangle: [ScreenVertex; 3],
    size: [usize; 2],
    pixels: &mut [Color32],
    depth: &mut [f64],
    wireframe: bool,
) {
    let [a, b, c] = triangle;
    let area = edge(a, b, c.x, c.y);
    if !area.is_finite() || area.abs() < 1.0e-10 {
        return;
    }
    let min_x = a.x.min(b.x).min(c.x).floor().max(0.0) as usize;
    let min_y = a.y.min(b.y).min(c.y).floor().max(0.0) as usize;
    let max_x = a.x.max(b.x).max(c.x).ceil().max(0.0).min(size[0] as f64) as usize;
    let max_y = a.y.max(b.y).max(c.y).ceil().max(0.0).min(size[1] as f64) as usize;
    if min_x >= max_x || min_y >= max_y {
        return;
    }
    let inverse_area = area.recip();
    // Distances from each opposite edge, expressed as barycentric weights.
    let wire_threshold = if wireframe {
        [((b.x - c.x).hypot(b.y - c.y)) * inverse_area.abs() * 0.65,
         ((c.x - a.x).hypot(c.y - a.y)) * inverse_area.abs() * 0.65,
         ((a.x - b.x).hypot(a.y - b.y)) * inverse_area.abs() * 0.65]
    } else { [0.0; 3] };
    let step_x = [(b.y - c.y) * inverse_area, (c.y - a.y) * inverse_area];
    for y in min_y..max_y {
        let sample_y = y as f64 + 0.5;
        let mut wa = edge(b, c, min_x as f64 + 0.5, sample_y) * inverse_area;
        let mut wb = edge(c, a, min_x as f64 + 0.5, sample_y) * inverse_area;
        for x in min_x..max_x {
            let wc = 1.0 - wa - wb;
            if wa >= -1.0e-9 && wb >= -1.0e-9 && wc >= -1.0e-9 {
                let inv_z = wa * a.inv_z + wb * b.inv_z + wc * c.inv_z;
                let index = y * size[0] + x;
                // Larger reciprocal depth is closer. Interpolating 1/z gives
                // correct occlusion for perspective triangles.
                if inv_z > depth[index] {
                    depth[index] = inv_z;
                    let light = ((wa * a.light_over_z + wb * b.light_over_z
                        + wc * c.light_over_z) / inv_z).clamp(0.0, 1.0);
                    let wire = wireframe && (wa < wire_threshold[0]
                        || wb < wire_threshold[1] || wc < wire_threshold[2]);
                    pixels[index] = if wire {
                        Color32::from_rgb(45, 71, 83)
                    } else {
                        Color32::from_rgb((166.0 * light) as u8,
                            (202.0 * light) as u8, (218.0 * light) as u8)
                    };
                }
            }
            wa += step_x[0];
            wb += step_x[1];
        }
    }
}

fn pick(mesh: &Mesh, view: CameraView, point: [f64; 2], size: [f64; 2]) -> Option<[f32; 3]> {
    let direction = view.ray(point, size);
    let mut nearest = f64::INFINITY;
    let mut hit = None;
    for indices in mesh.indices.chunks_exact(3) {
        let (Some(a), Some(b), Some(c)) = (
            mesh.vertices.get(indices[0] as usize), mesh.vertices.get(indices[1] as usize),
            mesh.vertices.get(indices[2] as usize),
        ) else { continue };
        let a = a.position.map(f64::from);
        let ab = sub(b.position.map(f64::from), a);
        let ac = sub(c.position.map(f64::from), a);
        let p = cross(direction, ac);
        let determinant = dot(ab, p);
        // Match backface culling in the viewport; use a relative epsilon so
        // both millimetre-scale and very large models remain pickable.
        if determinant <= length(ab) * length(ac) * 1.0e-12 {
            continue;
        }
        let inverse = determinant.recip();
        let relative = sub(view.eye, a);
        let u = dot(relative, p) * inverse;
        if !(0.0..=1.0).contains(&u) { continue; }
        let q = cross(relative, ab);
        let v = dot(direction, q) * inverse;
        if v < 0.0 || u + v > 1.0 { continue; }
        let distance = dot(ac, q) * inverse;
        if distance > 0.0 && distance < nearest {
            let position = add(a, add(scale(ab, u), scale(ac, v)));
            if view.camera_point(position)[2] >= view.near
                && position.iter().all(|value| value.is_finite() && value.abs() <= f64::from(f32::MAX))
            {
                nearest = distance;
                hit = Some(position.map(|value| value as f32));
            }
        }
    }
    hit
}

fn draw_markers(
    painter: &egui::Painter,
    rect: Rect,
    camera: &Camera,
    marker: Option<Marker>,
    mesh: Option<&Mesh>,
) {
    let view = camera.view();
    let size = [f64::from(rect.width()), f64::from(rect.height())];
    let project = |point: Vec3| -> Option<Pos2> {
        view.project(point, size).and_then(|point| {
            if point.iter().all(|value| value.is_finite() && value.abs() <= 1.0e7) {
                Some(rect.min + egui::vec2(point[0] as f32, point[1] as f32))
            } else { None }
        })
    };
    let center = marker.map(|marker| marker.center.map(f64::from)).unwrap_or(camera.target());
    let color = Color32::from_rgb(244, 187, 100);
    if let Some(screen) = project(center) {
        let stroke = Stroke::new(1.5, color);
        painter.line_segment([screen - egui::vec2(6.0, 0.0), screen + egui::vec2(6.0, 0.0)], stroke);
        painter.line_segment([screen - egui::vec2(0.0, 6.0), screen + egui::vec2(0.0, 6.0)], stroke);
    }
    let Some(marker) = marker else { return };
    if !marker.radius.is_finite() || marker.radius <= 0.0 { return; }
    let plane = match marker.plane {
        ReferencePlane::AutoThinAxis => mesh.map(Mesh::detect_reference_plane).unwrap_or(ReferencePlane::XY),
        plane => plane,
    };
    let (u, v) = match plane {
        ReferencePlane::XY | ReferencePlane::AutoThinAxis => (0, 1),
        ReferencePlane::XZ => (0, 2),
        ReferencePlane::YZ => (1, 2),
    };
    let point_at = |angle: f64| {
        let mut point = center;
        let (sin, cos) = angle.sin_cos();
        point[u] += f64::from(marker.radius) * cos;
        point[v] += f64::from(marker.radius) * sin;
        project(point)
    };
    let mut previous = point_at(0.0);
    for index in 1..=64 {
        let current = point_at(std::f64::consts::TAU * f64::from(index) / 64.0);
        if let (Some(a), Some(b)) = (previous, current) {
            painter.line_segment([a, b], Stroke::new(1.0, color));
        }
        previous = current;
    }
}
