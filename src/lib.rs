//! A zero-dependency geometry core for STL/OBJ bending, UI previews and batch export.
//! See the README for coordinate conventions and the limits of local anti-pinch protection.
#![forbid(unsafe_code)]

pub mod batch;
pub mod component;
pub mod decimate;
pub mod erase;
pub mod gem_cut;
pub mod io;
pub mod math;
pub mod mesh;
pub mod sculpt;
pub mod subdivide;
pub mod text_emboss;
pub mod unbend;

pub use batch::{run_batch, BatchJob, BatchResult};
pub use component::CurvatureComponent;
pub use decimate::{decimate_mesh, DecimateDiagnostics, DecimateParams, DecimateTarget};
pub use erase::{erase_region, EraseDiagnostics, EraseDirection, EraseParams, EraseRegion};
pub use gem_cut::{
    generate_gem_mesh, replace_with_gem, run_gem_replace_batch, GemCutParams, GemCutStyle,
    GemReplaceBatchJob, GemReplaceBatchResult, GemReplaceDiagnostics, GemReplaceParams,
    ReplacementTarget, MAX_GEM_SEGMENTS,
};
pub use io::MeshFormat;
pub use math::{
    deform_mesh, BendControl, BendMode, CurvatureParams, CurvatureUniform,
    DeformDiagnostics, FalloffProfile, ReferencePlane, CURVATURE_WGSL,
};
pub use mesh::{Mesh, PlanarMesh, Vertex};
pub use sculpt::{apply_brush_stroke, apply_brush_strokes, BrushDirection, BrushFalloff,
    BrushStroke, SculptDiagnostics};
pub use subdivide::{subdivide_to_max_edge, DEFAULT_MAX_ITERATIONS, DEFAULT_MAX_TRIANGLES};
pub use text_emboss::{generate_extruded_text_mesh, stamp_text_sdf, TextAlign,
    TextStampDiagnostics, TextStampParams};
pub use unbend::{unbend_mesh, UnbendParams};

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn near(a: f32, b: f32, tolerance: f32) {
        assert!((a - b).abs() <= tolerance, "{a} differs from {b}");
    }

    fn assert_finite(mesh: &Mesh) {
        assert!(mesh.vertices.iter().all(|v| {
            v.position.iter().chain(v.normal.iter()).chain(v.uv.iter())
                .all(|value| value.is_finite())
        }));
    }

    // Crease and UV splits may duplicate indices without opening the surface.
    // Check paired, oppositely wound geometric edges after exact position welding.
    pub(crate) fn assert_watertight(mesh: &Mesh) {
        assert_eq!(mesh.indices.len() % 3, 0);
        let mut positions = HashMap::<[u32; 3], usize>::new();
        let canonical: Vec<usize> = mesh.vertices.iter().map(|v| {
            let key = v.position.map(|p| if p == 0.0 { 0 } else { p.to_bits() });
            let next = positions.len();
            *positions.entry(key).or_insert(next)
        }).collect();
        let mut edges = HashMap::<(usize, usize), (usize, i32)>::new();
        for triangle in mesh.indices.chunks_exact(3) {
            assert!(triangle.iter().all(|&i| (i as usize) < mesh.vertices.len()));
            let [a, b, c] = [triangle[0], triangle[1], triangle[2]]
                .map(|i| canonical[i as usize]);
            assert!(a != b && b != c && c != a, "collapsed triangle");
            for (from, to) in [(a, b), (b, c), (c, a)] {
                let value = edges.entry((from.min(to), from.max(to))).or_default();
                value.0 += 1;
                value.1 += if from < to { 1 } else { -1 };
            }
        }
        assert!(!edges.is_empty());
        assert!(edges.values().all(|&(count, winding)| count == 2 && winding == 0));
    }

    #[test]
    fn flat_controls_are_identity_and_tiny_curvature_is_smooth() {
        let mesh = Mesh::vertical_relief_panel(2.0, 2.0, 0.2, 2, 2);
        for control in [BendControl::AngleDegrees(0.0), BendControl::Curvature(0.0)] {
            let params = CurvatureParams { control, plane: ReferencePlane::XY, ..Default::default() };
            let (flat, diagnostics) = deform_mesh(&mesh, &params);
            assert_eq!(flat, mesh);
            assert_eq!(diagnostics.effective_curvature, 0.0);
        }
        for k in [-1e-6, 1e-6] {
            let params = CurvatureParams {
                control: BendControl::Curvature(k), plane: ReferencePlane::XY,
                ..Default::default()
            };
            let (bent, diagnostics) = deform_mesh(&mesh, &params);
            assert_finite(&bent);
            near(diagnostics.effective_curvature, k, 1e-10);
            for (before, after) in mesh.vertices.iter().zip(&bent.vertices) {
                for axis in 0..3 { near(before.position[axis], after.position[axis], 1e-4); }
            }
        }
        assert_eq!(std::mem::align_of::<CurvatureUniform>(), 16);
        assert_eq!(std::mem::size_of::<CurvatureUniform>() % 16, 0);
    }

    #[test]
    fn vertical_angle_bend_anchors_center_and_preserves_thickness() {
        let mesh = Mesh::vertical_relief_panel(4.0, 4.0, 0.2, 2, 2);
        assert_eq!(mesh.detect_reference_plane(), ReferencePlane::XY);
        let params = CurvatureParams {
            control: BendControl::AngleDegrees(60.0), plane: ReferencePlane::XY,
            ..Default::default()
        };
        let (bent, diagnostics) = deform_mesh(&mesh, &params);
        assert_finite(&bent);
        near(diagnostics.max_bend_angle_deg, 60.0, 1e-3);
        assert_eq!(diagnostics.pinch_clamped_vertices, 0);
        let side = mesh.vertices.len() / 2;
        let mut anchors = 0;
        for i in 0..side {
            let before = mesh.vertices[i].position;
            let after = bent.vertices[i].position;
            let bottom = bent.vertices[i + side].position;
            let thickness = mesh.vertices[i].position[2] - mesh.vertices[i + side].position[2];
            let actual = (0..3).map(|axis| (after[axis] - bottom[axis]).powi(2)).sum::<f32>().sqrt();
            near(actual, thickness, 2e-5);
            if before[0] == 0.0 && before[1] == 0.0 {
                anchors += 1;
                for axis in 0..3 { near(after[axis], before[axis], 1e-6); }
            } else {
                assert!(after[2] < before[2], "positive dome leaves anchored center above the edges");
            }
        }
        assert!(anchors > 0);
        for mode in [BendMode::Elliptical { scale_x: 1.6, scale_y: 0.8 }, BendMode::CylindricalU, BendMode::CylindricalV] {
            let (curved, _) = deform_mesh(&mesh, &CurvatureParams { mode, ..params });
            assert_finite(&curved);
            for i in 0..side {
                let top = curved.vertices[i].position;
                let bottom = curved.vertices[i + side].position;
                let distance = (0..3).map(|axis| (top[axis] - bottom[axis]).powi(2)).sum::<f32>().sqrt();
                near(distance, mesh.vertices[i].position[2] - mesh.vertices[i + side].position[2], 2e-5);
            }
        }
    }

    #[test]
    fn anti_pinch_prevents_local_inner_inversion_and_reports_it() {
        let mesh = Mesh::flat_disc(0.1, 1.0, 8, 1);
        let params = CurvatureParams {
            control: BendControl::Curvature(4.0), plane: ReferencePlane::XY,
            anti_pinch_clamp: true, ..Default::default()
        };
        let (bent, diagnostics) = deform_mesh(&mesh, &params);
        assert_finite(&bent);
        assert_eq!(diagnostics.pinch_clamped_vertices, mesh.vertices.len() / 2);
        assert_eq!(diagnostics.triangle_count, bent.indices.len() / 3);
        assert!(diagnostics.min_inner_clearance >= 0.05 - 1e-5);
        near(diagnostics.effective_curvature, 4.0, 1e-6);
        let mut measured = f32::INFINITY;
        for (source, vertex) in mesh.vertices.iter().zip(&bent.vertices) {
            let [x, y, z] = vertex.position;
            measured = measured.min((x*x + y*y + (z + 0.25).powi(2)).sqrt() * 4.0);
            assert!(x*source.position[0] + y*source.position[1] >= 0.0);
        }
        near(diagnostics.min_inner_clearance, measured, 1e-5);
        let (_, unclamped) = deform_mesh(&mesh, &CurvatureParams { anti_pinch_clamp: false, ..params });
        assert!(unclamped.min_inner_clearance < 0.0);
        assert_eq!(unclamped.pinch_clamped_vertices, 0);
    }

    #[test]
    fn subdivision_and_stl_obj_round_trips_remain_watertight() {
        let mesh = Mesh::flat_disc(1.0, 0.2, 8, 1);
        assert_watertight(&mesh);
        let refined = subdivide_to_max_edge(&mesh, 0.4, 4, 8_000);
        assert!(refined.indices.len() > mesh.indices.len());
        assert_watertight(&refined);
        for triangle in refined.indices.chunks_exact(3) {
            for (a, b) in [(triangle[0], triangle[1]), (triangle[1], triangle[2]), (triangle[2], triangle[0])] {
                let p = refined.vertices[a as usize].position;
                let q = refined.vertices[b as usize].position;
                let distance = (0..3).map(|axis| (p[axis] - q[axis]).powi(2)).sum::<f32>().sqrt();
                assert!(distance <= 0.40001);
            }
        }
        let capped = subdivide_to_max_edge(&mesh, 0.01, 4, mesh.indices.len() / 3);
        assert_eq!(capped.indices, mesh.indices);
        let mut binary = refined.to_stl_binary_bytes();
        binary[..5].copy_from_slice(b"solid");
        let binary_mesh = Mesh::from_stl_bytes(&binary).unwrap();
        let ascii_mesh = Mesh::from_stl_bytes(refined.to_stl_ascii_string().as_bytes()).unwrap();
        let obj_mesh = Mesh::from_obj_str(&refined.to_obj_string()).unwrap();
        for parsed in [binary_mesh, ascii_mesh, obj_mesh] {
            assert_watertight(&parsed);
            let (bent, _) = deform_mesh(&parsed, &CurvatureParams {
                control: BendControl::Curvature(0.3), plane: ReferencePlane::XY,
                ..Default::default()
            });
            assert_watertight(&bent);
            assert_watertight(&Mesh::from_stl_bytes(&bent.to_stl_binary_bytes()).unwrap());
            assert_watertight(&Mesh::from_obj_str(&bent.to_obj_string()).unwrap());
        }
        let quad = Mesh::from_obj_str("v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nvt 0 0\nf -4/1 -3/1 -2/1 -1/1\n").unwrap();
        assert_eq!(quad.indices.len(), 6);
        assert_finite(&quad);
        assert!(Mesh::from_obj_str("v 0 0 0\nf 1 2 3\n").is_err());
        assert!(Mesh::from_stl_bytes(&binary[..binary.len() - 1]).is_err());
    }

    #[test]
    fn lazy_component_and_batch_work_end_to_end() {
        let source = Mesh::vertical_relief_panel(2.0, 2.0, 0.2, 2, 2);
        let mut component = CurvatureComponent::new(source.clone());
        component.set_plane(ReferencePlane::XY);
        component.set_center_normalized(0.5, 0.5);
        component.set_max_edge_len(Some(0.6));
        component.set_angle_degrees(30.0);
        assert!(component.is_dirty());
        let (first, diagnostic) = component.update();
        let cached_vertices = first.vertices.as_ptr();
        assert!(!component.is_dirty());
        assert_eq!(component.update().0.vertices.as_ptr(), cached_vertices);
        component.set_angle_degrees(30.0);
        assert!(!component.is_dirty());
        component.nudge_curvature(0.05);
        near(component.update().1.effective_curvature, diagnostic.effective_curvature + 0.05, 1e-5);
        component.set_falloff(FalloffProfile::Smoothstep);
        assert_finite(component.update().0);
        component.set_falloff(FalloffProfile::CenterFocused { inner_ratio: 0.5 });
        assert_finite(component.update().0);
        component.reset_flat();
        component.set_max_edge_len(None);
        assert_eq!(component.update().0, &source);

        struct Temporary(std::path::PathBuf);
        impl Drop for Temporary {
            fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); }
        }
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let temp = Temporary(std::env::temp_dir().join(format!("planar-bend-{}-{nonce}", std::process::id())));
        std::fs::create_dir(&temp.0).unwrap();
        let input = temp.0.join("input.stl");
        let output = temp.0.join("output.obj");
        source.save(&input, MeshFormat::StlBinary).unwrap();
        let good = BatchJob {
            input_path: input, output_path: output.clone(),
            params: CurvatureParams {
                control: BendControl::AngleDegrees(30.0), plane: ReferencePlane::XY,
                max_edge_len: Some(0.6), ..Default::default()
            },
            output_format: MeshFormat::Obj,
        };
        let bad = BatchJob { input_path: temp.0.join("missing.stl"), ..good.clone() };
        let results = run_batch(&[bad, good]);
        assert!(results[0].result.is_err());
        let diagnostics = results[1].result.as_ref().unwrap();
        let exported = Mesh::load(output).unwrap();
        assert_finite(&exported);
        assert_watertight(&exported);
        assert_eq!(diagnostics.triangle_count, exported.indices.len() / 3);
    }
}
