use gauge_geom::geo::{AttrClass, AttrColumn, GeoTable};
use gauge_geom::graph::GeoGraphSpec;
use gauge_geom::sop::{
    self, attrib_promote, copy_to_points, dec_smooth, delete_by_group, extrude, group_by_bounds,
    merge, scatter, seed_box, seed_grid, seed_line, seed_sphere, seed_tube,
    subdivide_catmull_clark, sweep, transform, voronoi_fracture, PromoteMode,
};
use gauge_geom::vdb::{BooleanOp, SparseSdf};

fn signed_volume(geo: &GeoTable) -> f64 {
    let tris = geo.triangulate_point_indices();
    let mut vol6 = 0.0;
    for [i0, i1, i2] in tris {
        let a = geo.positions[i0 as usize];
        let b = geo.positions[i1 as usize];
        let c = geo.positions[i2 as usize];
        let cross = [
            b[1] * c[2] - b[2] * c[1],
            b[2] * c[0] - b[0] * c[2],
            b[0] * c[1] - b[1] * c[0],
        ];
        vol6 += a[0] * cross[0] + a[1] * cross[1] + a[2] * cross[2];
    }
    vol6 / 6.0
}

#[test]
fn atomic_seeds_are_watertight_genus_zero_manifolds() {
    let box_geo = seed_box([2.0, 3.0, 4.0], [2, 2, 2]).unwrap();
    let r_box = box_geo.manifold_report();
    assert!(r_box.watertight, "box report: {r_box:?}");
    assert_eq!(r_box.euler_characteristic, 2);
    assert!((signed_volume(&box_geo) - 24.0).abs() < 1e-6);
    assert!(box_geo.vertex_attrs.contains_key("uv"));
    assert!(box_geo.vertex_attrs.contains_key("N"));

    let sphere = seed_sphere(1.5, 2).unwrap();
    let r_sph = sphere.manifold_report();
    assert!(r_sph.watertight, "sphere report: {r_sph:?}");
    assert_eq!(r_sph.euler_characteristic, 2);
    assert!(signed_volume(&sphere) > 0.0);

    let tube = seed_tube(0.6, 0.4, 2.0, 20, 3, true).unwrap();
    let r_tube = tube.manifold_report();
    assert!(r_tube.watertight, "tube report: {r_tube:?}");
    assert_eq!(r_tube.euler_characteristic, 2);
    assert!(signed_volume(&tube) > 0.0);
    assert!(tube.vertex_attrs.contains_key("uv"));
    assert!(tube.vertex_attrs.contains_key("N"));

    // Verify 4-class Geometry Spreadsheet and canonical GeoGraphSpec hashing.
    let sheet = tube.spreadsheet(4);
    assert!(sheet.manifold.watertight);
    assert!(sheet.vertex_attrs.iter().any(|c| c.name == "uv"));
    assert!(sheet.point_attrs.iter().any(|c| c.name == "P"));

    let g1 = GeoGraphSpec::parse_json(
        r#"{"nodes":[{"id":"t","op":"seed_tube","height":2.0,"cols":12}],"output":"t"}"#,
    )
    .unwrap();
    let g2 = GeoGraphSpec::parse_json(
        r#"{ "output": "t", "nodes": [ { "cols": 12, "op": "seed_tube", "id": "t", "height": 2.0 } ] }"#,
    )
    .unwrap();
    g1.validate().unwrap();
    assert_eq!(g1.canonical_hash(), g2.canonical_hash());
}

#[test]
fn reflection_transform_preserves_outward_winding_and_volume() {
    let box_geo = seed_box([2.0, 2.0, 2.0], [1, 1, 1]).unwrap();
    let reflected = transform(
        &box_geo,
        [1.0, 0.0, 0.0],
        [15.0, 30.0, 0.0],
        [-1.0, 1.0, 1.0],
    )
    .unwrap();
    let rep = reflected.manifold_report();
    assert!(rep.watertight);
    assert!((signed_volume(&reflected) - 8.0).abs() < 1e-6);
}

#[test]
fn catmull_clark_preserves_euler_characteristic_and_produces_pure_quads() {
    let cube = seed_box([2.0, 2.0, 2.0], [1, 1, 1]).unwrap();
    let sub = subdivide_catmull_clark(&cube, 2).unwrap();
    let rep = sub.manifold_report();
    assert!(rep.watertight, "subdiv report: {rep:?}");
    assert_eq!(rep.euler_characteristic, 2);
    // 6 faces * 4^2 = 96 quads.
    assert_eq!(sub.polygon_count(), 96);
    for pi in 0..sub.prim_count() {
        assert_eq!(sub.prim_points(pi).unwrap().len(), 4);
    }
    // Limit surface shrinks strictly inside the original cube corners (radius sqrt(3) ~ 1.732).
    let max_r = sub
        .positions
        .iter()
        .map(|p| (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt())
        .fold(0.0f64, f64::max);
    assert!(
        max_r < 1.5,
        "expected smooth corner shrinkage, got max_r={max_r}"
    );
}

#[test]
fn rmf_sweep_produces_watertight_curved_tube_without_twist_flip() {
    let mut backbone = seed_line([0.0, 0.0, 0.0], [0.0, 3.0, 0.0], 16, false, None).unwrap();
    // Bend into an S-curve with an inflection point where Frenet frames would flip 180 deg.
    for (i, p) in backbone.positions.iter_mut().enumerate() {
        let t = i as f64 / 15.0;
        p[0] = 0.6 * (t * std::f64::consts::TAU).sin();
        p[2] = 0.3 * (t * std::f64::consts::PI).sin();
    }
    let profile = seed_line([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 12, true, Some(0.2)).unwrap();
    let swept = sweep(&backbone, &profile, 0.5, 1.0, 0.6, true).unwrap();
    let rep = swept.manifold_report();
    assert!(rep.watertight, "sweep report: {rep:?}");
    assert_eq!(rep.euler_characteristic, 2);
    assert!(signed_volume(&swept) > 0.0, "sweep must be outward-wound");
}

#[test]
fn scatter_and_copy_to_points_stamps_oriented_instances_deterministically() {
    let grid = seed_grid(4.0, 4.0, 4, 4).unwrap();
    let pts_a = scatter(&grid, 25, 1234, 2).unwrap();
    let pts_b = scatter(&grid, 25, 1234, 2).unwrap();
    assert_eq!(pts_a.content_hash(), pts_b.content_hash());
    assert_eq!(pts_a.point_count(), 25);

    let pebble = seed_sphere(0.1, 1).unwrap();
    let copied = copy_to_points(&pebble, &pts_a).unwrap();
    assert_eq!(copied.polygon_count(), pebble.polygon_count() * 25);
    assert!(copied.prim_attrs.contains_key("copy_id"));
}

#[test]
fn extrude_and_group_ops_tag_faces_and_keep_closed_manifold() {
    let cube = seed_box([2.0, 2.0, 2.0], [1, 1, 1]).unwrap();
    let grouped = group_by_bounds(&cube, "top", [-2.0, 0.5, -2.0], [2.0, 2.0, 2.0]).unwrap();
    let extruded = extrude(&grouped, 0.8, 0.2, Some("top")).unwrap();
    assert!(extruded.prim_groups.contains_key("extrude_front"));
    assert!(extruded.prim_groups.contains_key("extrude_side"));
    let rep = extruded.manifold_report();
    assert!(rep.watertight, "extruded report: {rep:?}");
    assert_eq!(rep.euler_characteristic, 2);

    let only_front = delete_by_group(&extruded, "extrude_front", true).unwrap();
    assert_eq!(only_front.polygon_count(), 1);
}

#[test]
fn dec_curvature_and_heat_smoothing_satisfy_geometric_invariants() {
    let mut sph = seed_sphere(2.0, 2).unwrap();
    sph.compute_dec_curvature().unwrap();
    let AttrColumn::Float(curv) = sph.point_attrs.get("curvature").unwrap() else {
        panic!("expected float curvature");
    };
    let mean_h = curv.iter().sum::<f64>() / curv.len() as f64;
    // Sphere of radius R = 2 has mean curvature H = 1/R = 0.5.
    assert!(
        (mean_h - 0.5).abs() < 0.08,
        "mean H={mean_h}, expected ~0.5"
    );

    // Promote point curvature -> detail mean.
    let promoted = attrib_promote(
        &sph,
        "curvature",
        AttrClass::Point,
        AttrClass::Detail,
        PromoteMode::Mean,
    )
    .unwrap();
    assert!(promoted.detail_attrs.contains_key("curvature"));

    // Perturb vertices radially and verify DEC heat smoothing shrinks radial variance.
    let mut bumpy = sph.clone();
    for (i, p) in bumpy.positions.iter_mut().enumerate() {
        let s = 1.0 + if i % 2 == 0 { 0.12 } else { -0.12 };
        p[0] *= s;
        p[1] *= s;
        p[2] *= s;
    }
    let smoothed = dec_smooth(&bumpy, 0.05, 4).unwrap();
    let rad_var = |g: &GeoTable| {
        let rs: Vec<f64> = g
            .positions
            .iter()
            .map(|p| (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt())
            .collect();
        let m = rs.iter().sum::<f64>() / rs.len() as f64;
        rs.iter().map(|r| (r - m) * (r - m)).sum::<f64>() / rs.len() as f64
    };
    assert!(
        rad_var(&smoothed) < rad_var(&bumpy) * 0.5,
        "DEC heat flow must damp high-frequency perturbations"
    );
}

#[test]
fn voronoi_fracture_conserves_volume_watertight_shards_and_emits_constraints() {
    let cube = seed_box([2.0, 2.0, 2.0], [1, 1, 1]).unwrap();
    let sites = vec![
        [-0.5, -0.4, -0.3],
        [0.6, -0.5, -0.2],
        [-0.4, 0.5, -0.4],
        [0.5, 0.6, 0.1],
        [-0.3, -0.2, 0.6],
        [0.4, 0.3, 0.5],
    ];
    let res = voronoi_fracture(&cube, &sites, "inside").unwrap();
    assert_eq!(res.piece_count, sites.len());
    assert!(
        !res.constraints.is_empty(),
        "adjacent shards must emit glue constraints"
    );

    let pieces = res.geo.split_by_prim_int_attr("piece").unwrap();
    assert_eq!(pieces.len(), sites.len());

    let mut total_vol = 0.0;
    for (pid, shard) in &pieces {
        let rep = shard.manifold_report();
        assert!(rep.watertight, "shard {pid} must be watertight: {rep:?}");
        assert_eq!(
            rep.euler_characteristic, 2,
            "convex shard {pid} must have chi=2"
        );
        let v = signed_volume(shard);
        assert!(v > 0.0, "shard {pid} must have positive volume, got {v}");
        total_vol += v;
    }
    assert!(
        (total_vol - 8.0).abs() < 1e-4,
        "Voronoi fracture must conserve volume: got {total_vol}, expected 8.0"
    );

    for c in &res.constraints {
        assert!(c.contact_area > 0.0);
        assert_ne!(c.piece_a, c.piece_b);
    }
}

#[test]
fn sparse_sdf_boolean_carves_genus_one_tunnel_and_extracts_watertight_quads() {
    // Carve a cylinder through a box -> genus-1 solid (chi = 2 - 2g = 0)!
    let block = seed_box([2.0, 2.0, 2.0], [1, 1, 1]).unwrap();
    let drill = seed_tube(0.45, 0.45, 3.0, 24, 1, true).unwrap();

    let sdf_block = SparseSdf::from_geo(&block, 0.14, 3.0).unwrap();
    let sdf_drill = SparseSdf::from_geo(&drill, 0.14, 3.0).unwrap();
    let carved = sdf_block
        .boolean(&sdf_drill, BooleanOp::Subtract, 0.0)
        .unwrap();
    let smoothed = carved.smooth(1, 0.4).unwrap();
    let mesh = smoothed.to_geo_surface_nets().unwrap();

    let rep = mesh.manifold_report();
    assert!(
        rep.watertight,
        "Surface Nets output must be watertight: {rep:?}"
    );
    assert_eq!(
        rep.euler_characteristic, 0,
        "box minus through-cylinder must have genus 1 (chi=0), got {rep:?}"
    );
    assert!(signed_volume(&mesh) > 4.0 && signed_volume(&mesh) < 8.0);

    // Also test merge of two geometries harmonizes attributes cleanly.
    let combined = merge(&[&block, &mesh]).unwrap();
    assert_eq!(
        combined.polygon_count(),
        block.polygon_count() + mesh.polygon_count()
    );
    let idx = combined.to_indexed_triangles().unwrap();
    assert!(!idx.indices.is_empty());
    let _ = sop::seed_box([1.0; 3], [1; 3]).unwrap();
}
