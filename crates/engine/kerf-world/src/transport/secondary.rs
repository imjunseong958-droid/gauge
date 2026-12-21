//! 1–2 bounce deterministic glossy specular reflection, Fresnel/Snell transmission, and 3D Mesh
//! Screened-Poisson Subsurface Scattering (SSS) helpers for [`super::render_scene_transport_aovs`].

use super::{
    add3, dot3, env_brdf_approx, eval_shadow_visibility, eval_sky_env, ground_albedo_at, mul3,
    normalize_or, shade_direct_pbr_only, sub3, GiIrradianceLookup, GiSceneRef, SceneTransportInput,
    SurfaceMaterial,
};
use kerf_sim::accel::{solve_mesh_sss, MeshSssConfig};
use std::collections::HashMap;

#[derive(Clone, Copy)]
pub(super) struct SurfaceHitRay {
    pub p: [f64; 3],
    pub n: [f64; 3],
    pub in_dir: [f64; 3],
    pub mat: SurfaceMaterial,
    pub ignore_tri: Option<u32>,
}

/// 1–2 bounce deterministic glossy reflection and Fresnel/Snell transmission tracer.
#[inline]
pub(super) fn trace_indirect_specular_and_transmission(
    scene: &GiSceneRef<'_>,
    gi: Option<&dyn GiIrradianceLookup>,
    hit: SurfaceHitRay,
    bounces_left: u8,
) -> [f32; 3] {
    if bounces_left == 0 {
        return [0.0; 3];
    }
    let (p, n, in_dir, mat, ignore_tri) = (hit.p, hit.n, hit.in_dir, &hit.mat, hit.ignore_tri);
    let view = [-in_dir[0], -in_dir[1], -in_dir[2]];
    let n_dot_v = (dot3(n, view) as f32).max(1e-4);
    let rough = mat.roughness.clamp(0.04, 1.0);
    let metallic = mat.metallic.clamp(0.0, 1.0);
    let trans = mat.transmission.clamp(0.0, 1.0);
    let f0_d = mat.dielectric_f0();
    let f0 = [0, 1, 2].map(|c| f0_d * (1.0 - metallic) + mat.albedo[c] * metallic);
    let brdf = env_brdf_approx(rough, n_dot_v);
    let om = 1.0 - n_dot_v;
    let f_pow = om * om * om * om * om;
    let fresnel = [0, 1, 2].map(|c| (f0[c] + (1.0 - f0[c]) * f_pow).clamp(0.0, 1.0));
    let spec_weight = [0, 1, 2].map(|c| (f0[c] * brdf[0] + brdf[1]).clamp(0.0, 1.0));

    let mut out = [0.0f32; 3];

    // Glossy / mirror reflection lobe: use RCPG GGX product integration over the 32 Split RC
    // octahedral bins for rough/glossy lobes, smoothly blended with sharp mirror tracing when smooth.
    if metallic > 0.02 || rough < 0.85 || trans > 0.01 {
        let refl_dir = normalize_or(sub3(in_dir, mul3(n, 2.0 * dot3(in_dir, n))), n);
        let glossy_rc = gi.map(|gi_c| gi_c.lookup_glossy_ggx(p, n, view, rough, &scene.light_env));
        let mirror_weight = if trans > 0.01 {
            (1.0 - rough).clamp(0.0, 1.0)
        } else if rough < 0.45 {
            ((0.45 - rough) / 0.27).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let env_blend = if mirror_weight > 1e-4 || glossy_rc.is_none() {
            let refl_rad = if rough < 0.65 || trans > 0.01 {
                trace_specular_ray(
                    scene,
                    gi,
                    add3(p, mul3(n, 2e-4)),
                    refl_dir,
                    ignore_tri,
                    bounces_left - 1,
                )
            } else {
                eval_sky_env(refl_dir, &scene.light_env)
            };
            if let Some(rc_g) = glossy_rc {
                [0, 1, 2].map(|c| refl_rad[c] * mirror_weight + rc_g[c] * (1.0 - mirror_weight))
            } else {
                refl_rad
            }
        } else {
            glossy_rc.unwrap_or_else(|| eval_sky_env(refl_dir, &scene.light_env))
        };
        for c in 0..3 {
            out[c] += spec_weight[c] * env_blend[c];
        }
    }

    // Dielectric Fresnel/Snell refraction + transmission.
    if trans > 0.01 {
        let ior = f64::from(mat.ior.clamp(1.0, 3.0));
        let eta = 1.0 / ior;
        let refr_dir = refract_snell(in_dir, n, eta)
            .unwrap_or_else(|| normalize_or(sub3(in_dir, mul3(n, 2.0 * dot3(in_dir, n))), n));
        let refr_orig = sub3(p, mul3(n, 2e-4));
        let refr_rad =
            trace_specular_ray(scene, gi, refr_orig, refr_dir, ignore_tri, bounces_left - 1);
        for c in 0..3 {
            out[c] += trans * (1.0 - fresnel[c]).max(0.0) * mat.albedo[c] * refr_rad[c];
        }
    }
    out
}

fn trace_specular_ray(
    scene: &GiSceneRef<'_>,
    gi: Option<&dyn GiIrradianceLookup>,
    orig: [f64; 3],
    dir: [f64; 3],
    ignore_tri: Option<u32>,
    bounces_left: u8,
) -> [f32; 3] {
    let mut best_t = f64::INFINITY;
    let mut hit_n = [0.0, 1.0, 0.0];
    let mut hit_mat = SurfaceMaterial::default();
    let mut hit_tri: Option<u32> = None;
    let mut hit_any = false;
    let mut entered_backface = false;

    if let Some(hit) = scene.bvh.first_hit(orig, dir, 1e-4, 1e5)
        && Some(hit.tri_index) != ignore_tri
    {
        best_t = hit.t;
        let ti = hit.tri_index as usize;
        let mut nw = scene.tri_normals[ti];
        if dot3(nw, dir) > 0.0 {
            nw = [-nw[0], -nw[1], -nw[2]];
            entered_backface = true;
        }
        hit_n = nw;
        hit_mat = scene.tri_materials[ti];
        hit_tri = Some(hit.tri_index);
        hit_any = true;
    }

    if dir[1].abs() > 1e-9 {
        let t_g = (scene.ground_y - orig[1]) / dir[1];
        if t_g > 1e-4 && t_g < best_t {
            best_t = t_g;
            let pg = add3(orig, mul3(dir, t_g));
            hit_n = if dir[1] < 0.0 {
                [0.0, 1.0, 0.0]
            } else {
                [0.0, -1.0, 0.0]
            };
            hit_mat = SurfaceMaterial::from_albedo(ground_albedo_at(pg));
            hit_mat.roughness = 0.78;
            hit_tri = None;
            hit_any = true;
            entered_backface = false;
        }
    }

    if !hit_any {
        return eval_sky_env(dir, &scene.light_env);
    }

    let p_hit = add3(orig, mul3(dir, best_t));
    // Exiting the back face of a transmissive dielectric: refract out into air.
    if entered_backface && hit_mat.transmission > 0.01 && bounces_left > 0 {
        let eta_exit = f64::from(hit_mat.ior.clamp(1.0, 3.0));
        let exit_dir = refract_snell(dir, hit_n, eta_exit)
            .unwrap_or_else(|| normalize_or(sub3(dir, mul3(hit_n, 2.0 * dot3(dir, hit_n))), hit_n));
        return trace_specular_ray(
            scene,
            gi,
            sub3(p_hit, mul3(hit_n, 2e-4)),
            exit_dir,
            hit_tri,
            bounces_left - 1,
        );
    }

    let view = [-dir[0], -dir[1], -dir[2]];
    let shadow = if scene.enable_shadows && scene.light_env.light_dir[1] >= 0.0 {
        scene.bvh.cone_visibility_ignoring(
            p_hit,
            hit_n,
            hit_n,
            scene.light_env.light_dir,
            0.0,
            1,
            1e-4,
            hit_tri,
        ) as f32
    } else if !scene.enable_shadows {
        1.0
    } else {
        0.0
    };
    let mut rad = shade_direct_pbr_only(
        hit_n,
        view,
        &hit_mat,
        scene.light_env.light_dir,
        scene.light_env.light_radiance,
        shadow,
    );
    let diff_w = (1.0 - hit_mat.metallic) * (1.0 - hit_mat.transmission);
    if let Some(gi_c) = gi {
        let irrad = gi_c.lookup_irradiance(p_hit, hit_n, &scene.light_env);
        for c in 0..3 {
            rad[c] += diff_w * hit_mat.albedo[c] * irrad[c];
        }
    } else {
        let up = (0.5 * hit_n[1] + 0.5).clamp(0.0, 1.0) as f32;
        for c in 0..3 {
            let amb = scene.light_env.ground_ambient[c] * (1.0 - up)
                + scene.light_env.sky_ambient[c] * up;
            rad[c] += diff_w * hit_mat.albedo[c] * amb;
        }
    }
    if bounces_left > 0
        && (hit_mat.metallic > 0.1 || hit_mat.roughness < 0.35 || hit_mat.transmission > 0.05)
    {
        let next = trace_indirect_specular_and_transmission(
            scene,
            gi,
            SurfaceHitRay {
                p: p_hit,
                n: hit_n,
                in_dir: dir,
                mat: hit_mat,
                ignore_tri: hit_tri,
            },
            bounces_left,
        );
        for c in 0..3 {
            rad[c] += next[c];
        }
    }
    rad
}

/// Solve 3D Mesh Screened-Poisson SSS per translucent entity (`sss_mfp > 0`) via `kerf_sim::accel`.
pub(super) fn compute_scene_mesh_sss(
    input: &SceneTransportInput<'_>,
    gi: Option<&dyn GiIrradianceLookup>,
) -> HashMap<u32, [f32; 3]> {
    let mut by_entity: HashMap<u32, (SurfaceMaterial, Vec<usize>)> = HashMap::new();
    for (ti, &mat) in input.tri_materials.iter().enumerate() {
        if mat.has_sss() {
            let eid = input.tri_entity_ids[ti];
            by_entity
                .entry(eid)
                .or_insert_with(|| (mat, Vec::new()))
                .1
                .push(ti);
        }
    }
    let mut out = HashMap::new();
    for (_, (mat, tri_indices)) in by_entity {
        let mut local_map: HashMap<u32, u32> = HashMap::new();
        let mut global_ids: Vec<u32> = Vec::new();
        let mut verts: Vec<[f32; 3]> = Vec::new();
        let mut v_normals: Vec<[f64; 3]> = Vec::new();
        let mut sub_tris: Vec<[u32; 3]> = Vec::with_capacity(tri_indices.len());

        for &ti in &tri_indices {
            let tri = input.triangles[ti];
            let tn = input.tri_normals[ti];
            let mut local_tri = [0u32; 3];
            for k in 0..3 {
                let gv = tri[k];
                let lv = *local_map.entry(gv).or_insert_with(|| {
                    let id = verts.len() as u32;
                    let p = input.positions[gv as usize];
                    global_ids.push(gv);
                    verts.push([p[0] as f32, p[1] as f32, p[2] as f32]);
                    v_normals.push([0.0; 3]);
                    id
                });
                v_normals[lv as usize] = add3(v_normals[lv as usize], tn);
                local_tri[k] = lv;
            }
            sub_tris.push(local_tri);
        }

        let diff_w = (1.0 - mat.metallic) * (1.0 - mat.transmission);
        let incident_rgb: Vec<[f32; 3]> = (0..verts.len())
            .map(|lv| {
                let gv = global_ids[lv] as usize;
                let p = input.positions[gv];
                let n = normalize_or(v_normals[lv], [0.0, 1.0, 0.0]);
                let ndl = dot3(n, input.light_env.light_dir).max(0.0) as f32;
                let shadow = if ndl > 1e-4 {
                    eval_shadow_visibility(
                        input.bvh,
                        p,
                        n,
                        input.light_env.light_dir,
                        None,
                        &input.config,
                    )
                } else {
                    0.0
                };
                let irrad = if let Some(gi_c) = gi {
                    gi_c.lookup_irradiance(p, n, &input.light_env)
                } else {
                    let up = (0.5 * n[1] + 0.5).clamp(0.0, 1.0) as f32;
                    [0, 1, 2].map(|c| {
                        input.light_env.ground_ambient[c] * (1.0 - up)
                            + input.light_env.sky_ambient[c] * up
                    })
                };
                [0, 1, 2].map(|c| {
                    diff_w
                        * mat.albedo[c]
                        * (input.light_env.light_radiance[c] * ndl * shadow + irrad[c])
                })
            })
            .collect();

        let sss_cfg = MeshSssConfig {
            mfp_rgb: mat.sss_mfp,
            tol: 1e-4,
            max_iters: 80,
        };
        let solved = solve_mesh_sss(&verts, &sub_tris, &incident_rgb, None, &sss_cfg, None);
        for (lv, rgb) in solved.radiance_rgb.into_iter().enumerate() {
            out.insert(global_ids[lv], rgb);
        }
    }
    out
}

#[inline]
pub(super) fn sample_sss_triangle(
    map: &HashMap<u32, [f32; 3]>,
    tri: [u32; 3],
    bary: [f64; 3],
) -> Option<[f32; 3]> {
    let r0 = *map.get(&tri[0])?;
    let r1 = *map.get(&tri[1])?;
    let r2 = *map.get(&tri[2])?;
    let (b0, b1, b2) = (bary[0] as f32, bary[1] as f32, bary[2] as f32);
    Some([
        b0 * r0[0] + b1 * r1[0] + b2 * r2[0],
        b0 * r0[1] + b1 * r1[1] + b2 * r2[1],
        b0 * r0[2] + b1 * r1[2] + b2 * r2[2],
    ])
}

#[inline]
fn refract_snell(in_dir: [f64; 3], n: [f64; 3], eta: f64) -> Option<[f64; 3]> {
    let cos_i = (-dot3(in_dir, n)).clamp(0.0, 1.0);
    let sin2_t = eta * eta * (1.0 - cos_i * cos_i);
    if sin2_t >= 1.0 {
        return None;
    }
    let cos_t = (1.0 - sin2_t).sqrt();
    Some(normalize_or(
        add3(mul3(in_dir, eta), mul3(n, eta * cos_i - cos_t)),
        [-n[0], -n[1], -n[2]],
    ))
}
