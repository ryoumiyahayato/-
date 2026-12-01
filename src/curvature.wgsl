// 64-byte layout matching the Rust CurvatureUniform. The host supplies its
// binding and vertex entry point. Requires finite, representable f32 inputs
// and intermediates. CPU crease normals and subdivision are separate steps.
struct CurvatureUniform {
    center: vec2<f32>,
    curvature: f32,
    span: f32,
    scales: vec2<f32>,
    neutral_height: f32,
    falloff_inner_ratio: f32,
    mode: u32,
    plane: u32,
    falloff: u32,
    preserve_thickness: u32,
    anti_pinch_clamp: u32,
    padding0: u32,
    padding1: u32,
    padding2: u32,
}

struct CurvatureVertex {
    position: vec3<f32>,
    normal: vec3<f32>,
}

fn curvature_hypot(value: vec2<f32>) -> f32 {
    let scale = max(abs(value.x), abs(value.y));
    if scale == 0.0 { return 0.0; }
    return scale * length(value / scale);
}

fn curvature_canonical(value: vec3<f32>, plane: u32) -> vec3<f32> {
    if plane == 0u { return value.xzy; }
    if plane == 2u { return value.yxz; }
    return value;
}

fn curvature_sinc_cosc(theta: f32) -> vec2<f32> {
    if abs(theta) < 1e-4 {
        let squared = theta * theta;
        return vec2<f32>(1.0 - squared / 6.0,
                         theta / 2.0 - theta * squared / 24.0);
    }
    let half_sine = sin(theta / 2.0);
    return vec2<f32>(sin(theta) / theta, 2.0 * half_sine * half_sine / theta);
}

fn curvature_profile(t: f32, params: CurvatureUniform) -> vec2<f32> {
    if params.falloff == 0u { return vec2<f32>(t, 1.0); }
    var ratio = 1.0;
    if params.falloff == 2u { ratio = params.falloff_inner_ratio; }
    let x = clamp(t / ratio, 0.0, 1.0);
    return vec2<f32>(x * x * (3.0 - 2.0 * x), 6.0 * x * (1.0 - x) / ratio);
}

// Radial position, vertical position, tangent angle, meridional curvature.
fn curvature_arc(radius: f32, params: CurvatureUniform) -> vec4<f32> {
    if params.falloff == 0u {
        let angle = radius * params.curvature;
        let values = curvature_sinc_cosc(angle);
        return vec4<f32>(radius * values.x, -radius * values.y, angle, params.curvature);
    }
    let profile = curvature_profile(radius / params.span, params);
    let angle = params.curvature * params.span * profile.x;
    var integration_radius = radius;
    if params.falloff == 2u {
        integration_radius = min(radius, params.span * params.falloff_inner_ratio);
    }
    let step = integration_radius / 16.0;
    var position = vec2<f32>(0.0);
    for (var i = 0u; i <= 16u; i += 1u) {
        let phi = params.curvature * params.span *
            curvature_profile(f32(i) * step / params.span, params).x;
        var weight = 4.0;
        if i == 0u || i == 16u { weight = 1.0; }
        else if i % 2u == 0u { weight = 2.0; }
        position += weight * vec2<f32>(cos(phi), -sin(phi));
    }
    position *= step / 3.0;
    position += (radius - integration_radius) * vec2<f32>(cos(angle), -sin(angle));
    return vec4<f32>(position, angle, params.curvature * profile.y);
}

fn curvature_smooth_max(value: f32, floor: f32, width: f32) -> f32 {
    if value >= floor + width { return value; }
    if value <= floor - width { return floor; }
    let delta = value - (floor - width);
    return floor + delta * delta / (4.0 * width);
}

fn curvature_rotate_from_up(
    normal: vec3<f32>, surface_target: vec3<f32>, fallback: vec2<f32>,
) -> vec3<f32> {
    let sine = curvature_hypot(surface_target.xz);
    let cosine = surface_target.y;
    var direction = fallback;
    if sine > 0.0 { direction = surface_target.xz / sine; }
    else if cosine >= 0.0 { return normal; }
    let radial = dot(normal.xz, direction);
    var cos_minus_one = cosine - 1.0;
    if cosine > 0.0 { cos_minus_one = -sine * sine / (1.0 + cosine); }
    let planar = normal.xz + direction * (cos_minus_one * radial + sine * normal.y);
    return vec3<f32>(planar.x, -sine * radial + cosine * normal.y, planar.y);
}

fn curvature_deform_vertex(
    source_position: vec3<f32>, source_normal: vec3<f32>, params: CurvatureUniform,
) -> CurvatureVertex {
    if params.curvature == 0.0 || params.span == 0.0 {
        return CurvatureVertex(source_position, source_normal);
    }
    let position = curvature_canonical(source_position, params.plane);
    let normal = curvature_canonical(source_normal, params.plane);
    let delta = position.xz - params.center;
    var active_delta = delta;
    if params.mode == 2u { active_delta.y = 0.0; }
    else if params.mode == 3u { active_delta.x = 0.0; }
    let q = active_delta / params.scales;
    let radius = curvature_hypot(q);
    var direction = vec2<f32>(1.0, 0.0);
    if radius > 0.0 { direction = q / radius; }
    let arc = curvature_arc(radius, params);
    let sine = sin(arc.z);
    let cosine = cos(arc.z);
    let normal_planar = sine * direction / params.scales;
    let raw_normal = vec3<f32>(normal_planar.x, cosine, normal_planar.y);
    let normal_scale = max(max(abs(raw_normal.x), abs(raw_normal.y)), abs(raw_normal.z));
    let surface_normal = normalize(raw_normal / normal_scale);
    var azimuthal = arc.w;
    if params.mode == 2u || params.mode == 3u { azimuthal = 0.0; }
    else if params.falloff == 0u { azimuthal = params.curvature; }
    else if radius > 0.0 && arc.x != 0.0 { azimuthal = sine / arc.x; }
    var lower = min(arc.w, azimuthal);
    var upper = max(arc.w, azimuthal);
    if params.mode == 1u {
        let min_scale = min(min(params.scales.x, params.scales.y), 1.0);
        let max_scale = max(max(params.scales.x, params.scales.y), 1.0);
        let bound = max(abs(lower), abs(upper)) * max_scale / (min_scale * min_scale);
        lower = select(0.0, -bound, lower < 0.0);
        upper = select(0.0, bound, upper > 0.0);
    }
    var height = position.y - params.neutral_height;
    if params.preserve_thickness != 0u && params.anti_pinch_clamp != 0u {
        if upper > 0.0 {
            height = curvature_smooth_max(height, -0.95 / upper, 0.05 / upper);
        }
        if lower < 0.0 {
            height = -curvature_smooth_max(-height, 0.95 / lower, -0.05 / lower);
        }
    }
    var factor = 1.0;
    if radius > 0.0 { factor = arc.x / radius; }
    let planar = params.center + delta - active_delta + active_delta * factor;
    var bent_position = vec3<f32>(planar.x, params.neutral_height + arc.y, planar.y);
    if params.preserve_thickness != 0u { bent_position += height * surface_normal; }
    else { bent_position.y += height; }
    let bent_normal = curvature_rotate_from_up(normal, surface_normal, direction);
    return CurvatureVertex(curvature_canonical(bent_position, params.plane),
                           curvature_canonical(bent_normal, params.plane));
}
