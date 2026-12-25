//! Film-pipeline interchange tests: OpenUSD (`.usda`) and multi-channel 32-bit float OpenEXR
//! (`.exr`) round-trip properties.

use gauge_color::Gamut;
use gauge_geom::geo::{AttrColumn, AttrValue, GeoTable};
use gauge_geom::sop;
use gauge_interchange::exr::{read_exr, write_exr, ExrChromaticities, ExrImage};
use gauge_interchange::usd::{
    read_usda_meshes, write_usda, SubdivisionScheme, UsdCamera, UsdCurves, UsdMaterial, UsdMesh,
    UsdPrim, UsdStage, UsdTransform, UsdVolume, UsdXform,
};

#[test]
fn usda_round_trip_preserves_ngons_primvars_and_geom_subsets() {
    // Build a procedural quad box, fracture it (producing mixed quads + convex n-gon cut faces and
    // `inside`/`outside` prim_groups + `piece` prim attr), and attach all 4 attribute classes.
    let box_geo = sop::seed_box([2.0, 2.0, 2.0], [1, 1, 1]).unwrap();
    let sites = [
        [-0.4, -0.3, -0.2],
        [0.5, 0.2, 0.1],
        [0.0, 0.6, -0.4],
        [-0.2, -0.1, 0.5],
    ];
    let mut fractured = sop::voronoi_fracture(&box_geo, &sites, "inside")
        .unwrap()
        .geo;

    // Add point (Cd, curvature), vertex (uv), prim (piece already present), and detail attributes.
    let n_pts = fractured.point_count();
    let n_verts = fractured.vertex_count();
    let cd: Vec<[f64; 3]> = (0..n_pts)
        .map(|i| [i as f64 / n_pts as f64, 0.5, 1.0 - i as f64 / n_pts as f64])
        .collect();
    let curv: Vec<f64> = (0..n_pts).map(|i| (i as f64 * 0.1).sin()).collect();
    let uvs: Vec<[f64; 2]> = (0..n_verts)
        .map(|i| [(i % 7) as f64 / 6.0, (i % 5) as f64 / 4.0])
        .collect();
    fractured
        .set_point_attr("Cd", AttrColumn::Vec3(cd.clone()))
        .unwrap();
    fractured
        .set_point_attr("curvature", AttrColumn::Float(curv.clone()))
        .unwrap();
    fractured
        .set_vertex_attr("uv", AttrColumn::Vec2(uvs.clone()))
        .unwrap();
    fractured
        .set_detail_attr("sim_scale", AttrValue::Float(0.01))
        .unwrap();

    // Confirm we truly have non-triangular faces (quads / n-gons) so the test proves no forced triangulation.
    let orig_valences: Vec<usize> = (0..fractured.prim_count())
        .map(|p| (fractured.prim_offsets[p + 1] - fractured.prim_offsets[p]) as usize)
        .collect();
    assert!(
        orig_valences.iter().any(|&v| v >= 4),
        "expected quads or n-gons in Voronoi fracture output"
    );

    let mut stage = UsdStage::new("World");
    stage.materials.push(UsdMaterial {
        name: "Concrete".to_owned(),
        diffuse_color: [0.45, 0.44, 0.42],
        roughness: 0.78,
        metallic: 0.0,
        ..UsdMaterial::default()
    });
    let mat_path = stage.material_path("Concrete");
    let mut mesh = UsdMesh::from_geo("FracturedBlock", fractured.clone());
    mesh.subdivision_scheme = SubdivisionScheme::None;
    mesh.material_binding = Some(mat_path.clone());
    mesh.subset_material_bindings
        .insert("inside".to_owned(), mat_path);
    stage.children.push(UsdPrim::Mesh(mesh));

    let usda = write_usda(&stage);
    assert!(usda.starts_with("#usda 1.0"));
    assert!(usda.contains("def GeomSubset \"inside\""));
    assert!(usda.contains("def GeomSubset \"outside\""));
    assert!(usda.contains("UsdPreviewSurface"));

    let parsed = read_usda_meshes(&usda).unwrap();
    assert_eq!(parsed.len(), 1);
    let (name, round_trip) = &parsed[0];
    assert_eq!(name, "FracturedBlock");
    assert_eq!(round_trip.point_count(), fractured.point_count());
    assert_eq!(round_trip.prim_count(), fractured.prim_count());
    assert_eq!(round_trip.prim_offsets, fractured.prim_offsets);
    assert_eq!(round_trip.vertices, fractured.vertices);

    for (a, b) in round_trip.positions.iter().zip(&fractured.positions) {
        for k in 0..3 {
            assert!((a[k] - b[k]).abs() < 1e-12);
        }
    }

    // 4-class attributes survived with exact interpolation classes.
    assert_eq!(
        round_trip.point_attrs.get("Cd"),
        Some(&AttrColumn::Vec3(cd))
    );
    assert_eq!(
        round_trip.point_attrs.get("curvature"),
        Some(&AttrColumn::Float(curv))
    );
    assert_eq!(
        round_trip.vertex_attrs.get("uv"),
        Some(&AttrColumn::Vec2(uvs))
    );
    assert_eq!(
        round_trip.prim_attrs.get("piece"),
        fractured.prim_attrs.get("piece")
    );
    assert_eq!(
        round_trip.detail_attrs.get("sim_scale"),
        Some(&AttrValue::Float(0.01))
    );

    // `UsdGeomSubset`s reconstructed exact `prim_groups` masks.
    assert_eq!(
        round_trip.prim_groups.get("inside"),
        fractured.prim_groups.get("inside")
    );
    assert_eq!(
        round_trip.prim_groups.get("outside"),
        fractured.prim_groups.get("outside")
    );
}

#[test]
fn usda_stage_emits_time_sampled_se3_curves_camera_and_volume() {
    let mut stage = UsdStage::new("Shot010");
    stage.fps = 24.0;
    stage.start_frame = Some(1.0);
    stage.end_frame = Some(5.0);

    // Animated rigid-body shard transform over 5 frames via SE(3) quaternion -> row-vector matrix4d.
    let mut samples = Vec::new();
    for frame in 1..=5 {
        let t = (frame - 1) as f64 / 24.0;
        let angle = 0.4 * t;
        let quat = [0.0, (angle * 0.5).sin(), 0.0, (angle * 0.5).cos()];
        let pos = [0.0, 2.0 - 4.9 * t * t, t * 1.5];
        let m = UsdTransform::matrix_from_se3(pos, quat);
        // Row-vector translation sits in row 3; upper 3x3 is orthogonal.
        assert!((m[3][1] - pos[1]).abs() < 1e-12);
        assert!((m[3][3] - 1.0).abs() < 1e-12);
        let det_row0 = m[0][0] * m[0][0] + m[0][1] * m[0][1] + m[0][2] * m[0][2];
        assert!((det_row0 - 1.0).abs() < 1e-12);
        samples.push((frame as f64, m));
    }

    let mut shard_xf = UsdXform::new("Shard_0");
    shard_xf.transform = UsdTransform::TimeSampledMatrices(samples);
    let shard_geo: GeoTable = sop::seed_box([0.4, 0.4, 0.4], [1, 1, 1]).unwrap();
    shard_xf
        .children
        .push(UsdPrim::Mesh(UsdMesh::from_geo("Geo", shard_geo)));
    stage.children.push(UsdPrim::Xform(shard_xf));

    let line = sop::seed_line([0.0, 0.0, 0.0], [0.0, 3.0, 0.0], 6, false, None).unwrap();
    stage
        .children
        .push(UsdPrim::Curves(UsdCurves::from_geo("GuideStrand", line)));

    stage.children.push(UsdPrim::Camera(UsdCamera {
        name: "MainCam".to_owned(),
        focal_length_mm: 50.0,
        transform: UsdTransform::Trs {
            translate: [0.0, 1.5, 6.0],
            rotate_xyz_deg: [-8.0, 0.0, 0.0],
            scale: [1.0, 1.0, 1.0],
        },
        ..UsdCamera::default()
    }));

    stage.children.push(UsdPrim::Volume(UsdVolume {
        name: "DustVdb".to_owned(),
        file_path: "sim/dust.0001.vdb".to_owned(),
        file_path_time_samples: Vec::new(),
        grid_name: "density".to_owned(),
        voxel_size: 0.05,
        extent: [[-2.0, 0.0, -2.0], [2.0, 4.0, 2.0]],
        transform: UsdTransform::Identity,
    }));

    let usda = write_usda(&stage);
    assert!(usda.contains("startTimeCode = 1.0"));
    assert!(usda.contains("endTimeCode = 5.0"));
    assert!(usda.contains("matrix4d xformOp:transform.timeSamples = {"));
    assert!(usda.contains("def BasisCurves \"GuideStrand\""));
    assert!(usda.contains("def Camera \"MainCam\""));
    assert!(usda.contains("def Volume \"DustVdb\""));
    assert!(usda.contains("def OpenVDBAsset \"field\""));
    assert!(usda.contains("asset filePath = @sim/dust.0001.vdb@"));

    // Verify animated reader recovers FPS, 5 SE(3) timeSamples, and exact position/rotation.
    let anim = gauge_interchange::usd::read_usda_animated(&usda).unwrap();
    assert!((anim.fps - 24.0).abs() < 1e-9);
    assert_eq!(anim.meshes.len(), 1);
    assert_eq!(anim.meshes[0].time_samples.len(), 5);
    let (f5, m5) = anim.meshes[0].time_samples[4];
    assert!((f5 - 5.0).abs() < 1e-9);
    let (t5, q5, s5) = UsdTransform::decompose_matrix4d(&m5);
    let t_exp = 4.0 / 24.0;
    assert!((t5[1] - (2.0 - 4.9 * t_exp * t_exp)).abs() < 1e-9);
    assert!((t5[2] - (t_exp * 1.5)).abs() < 1e-9);
    let ang_exp = 0.4 * t_exp;
    let q_exp = [0.0, (ang_exp * 0.5).sin(), 0.0, (ang_exp * 0.5).cos()];
    let dot_q = (q5[0] * q_exp[0] + q5[1] * q_exp[1] + q5[2] * q_exp[2] + q5[3] * q_exp[3]).abs();
    assert!((dot_q - 1.0).abs() < 1e-9, "quaternion dot={dot_q}");
    assert!((s5[0] - 1.0).abs() < 1e-9 && (s5[1] - 1.0).abs() < 1e-9 && (s5[2] - 1.0).abs() < 1e-9);
}

#[test]
fn exr_multichannel_acescg_round_trips_bit_for_bit() {
    let w = 7u32;
    let h = 5u32;
    let n = (w * h) as usize;
    let mut img = ExrImage::new(w, h, Some(Gamut::AcesCg));
    img.string_attrs
        .insert("software".to_owned(), "Gauge".to_owned());

    // Include HDR specular > 1.0, negative wide-gamut values, depth, normals, and cryptomatte-style
    // long channel name (> 31 chars to also exercise FLAG_LONG_NAMES).
    let rgba: Vec<[f32; 4]> = (0..n)
        .map(|i| {
            let f = i as f32;
            [f * 0.5 - 0.0125, f * 0.25, 18.75 + f * 0.125, 1.0]
        })
        .collect();
    img.insert_rgba(&rgba).unwrap();
    img.insert_channel("depth.Z", (0..n).map(|i| 1.5 + i as f32 * 0.1).collect())
        .unwrap();
    img.insert_channel("normal.X", (0..n).map(|i| (i as f32 * 0.3).sin()).collect())
        .unwrap();
    img.insert_channel("normal.Y", (0..n).map(|i| (i as f32 * 0.3).cos()).collect())
        .unwrap();
    img.insert_channel("normal.Z", vec![0.5; n]).unwrap();
    let long_aov = "aov_cryptomatte_object_layer_00_channel.R";
    assert!(long_aov.len() > 31);
    img.insert_channel(long_aov, (0..n).map(|i| (i as f32) * 1e-3).collect())
        .unwrap();

    let encoded = write_exr(&img).unwrap();
    // Verify magic + version 2 + FLAG_LONG_NAMES (0x400).
    assert_eq!(&encoded[0..4], &[0x76, 0x2f, 0x31, 0x01]);
    let ver_flags = u32::from_le_bytes([encoded[4], encoded[5], encoded[6], encoded[7]]);
    assert_eq!(ver_flags & 0xff, 2);
    assert_ne!(ver_flags & 0x400, 0);

    let decoded = read_exr(&encoded).unwrap();
    assert_eq!(decoded.width, w);
    assert_eq!(decoded.height, h);
    assert_eq!(
        decoded.chromaticities,
        Some(ExrChromaticities::from_gamut(Gamut::AcesCg))
    );
    assert_eq!(
        decoded.string_attrs.get("colorSpace").map(String::as_str),
        Some("ACEScg")
    );
    assert_eq!(
        decoded.string_attrs.get("software").map(String::as_str),
        Some("Gauge")
    );
    assert_eq!(decoded.channels.len(), img.channels.len());
    for (name, orig_vals) in &img.channels {
        let rt_vals = decoded.channels.get(name).expect("channel present");
        assert_eq!(rt_vals.len(), orig_vals.len());
        for (a, b) in rt_vals.iter().zip(orig_vals) {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "channel `{name}` float bit mismatch"
            );
        }
    }
}

#[test]
fn gvdb_sparse_volume_archive_round_trips_losslessly_and_prunes_empty_blocks() {
    use gauge_geom::vdb::SparseVolume;
    use gauge_interchange::gvdb::{read_gvdb, write_gvdb, GvdbArchive};

    let dims = [16, 16, 16];
    let mut dense = vec![0.0f32; 16 * 16 * 16];
    dense[2 + 16 * (3 + 16 * 4)] = 1.75;
    dense[5 + 16 * (1 + 16 * 2)] = 0.42;

    let vol = SparseVolume::from_dense(dims, 0.1, [-0.8, 0.0, -0.8], &dense, 0.0, 1e-4);
    assert_eq!(vol.active_block_count(), 1);
    assert_eq!(vol.total_block_count(), 8);

    let mut archive = GvdbArchive::new();
    archive.insert("density", vol.clone());
    let bytes = write_gvdb(&archive).unwrap();
    assert!(
        bytes.len() < 2300,
        "sparse gvdb should prune empty blocks: {} B",
        bytes.len()
    );

    let decoded = read_gvdb(&bytes).unwrap();
    assert_eq!(decoded.get("density"), Some(&vol));
}
