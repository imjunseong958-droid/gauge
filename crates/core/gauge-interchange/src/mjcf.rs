//! Pure-Rust MuJoCo MJCF XML loader into Gauge's unified $SE(3)$ [`Skeleton`], [`GeoTable`],
//! actuators, and spatial tendons (`<mujoco>`, `<worldbody>`, recursive `<body>`, `<freejoint/>`,
//! `<joint>`, `<geom>`, `<inertial>`, `<site>`, `<actuator>`, `<tendon>`).

use std::collections::BTreeMap;
use std::path::Path;

use gauge_geom::geo::{AttrColumn, GeoTable};
use gauge_geom::lie::{Quat, Se3};
use gauge_geom::skel::{
    JointLimits, JointSpec, JointType, LinkCollider, LinkInertia, LinkShape, Skeleton,
};
use gauge_geom::sop::{merge, seed_box, seed_sphere, seed_tube};

use crate::urdf::{err_invalid, parse_f64_attr, parse_vec3_attr};
use crate::{InterchangeCode, InterchangeError};

/// Static ground/wall plane parsed from `<geom type="plane"/>` under `<worldbody>`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MjcfPlane {
    pub pos: [f64; 3],
    pub normal: [f64; 3],
    pub friction: f64,
}

/// Actuator kind parsed from MJCF `<actuator>` elements.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MjcfActuatorKind {
    Motor,
    Position,
    Velocity,
    Muscle,
    General,
}

/// Actuator definition parsed from MJCF `<actuator>`.
#[derive(Clone, Debug, PartialEq)]
pub struct MjcfActuator {
    pub name: String,
    pub kind: MjcfActuatorKind,
    pub joint: Option<String>,
    pub tendon: Option<String>,
    pub gear: f64,
    pub kp: f64,
    pub kv: f64,
    pub ctrl_range: Option<[f64; 2]>,
    pub force_range: Option<[f64; 2]>,
    pub peak_force: f64,
}

/// Spatial tendon routed through named MJCF `<site>`s resolved to `(link_index, local_pos)`.
#[derive(Clone, Debug, PartialEq)]
pub struct MjcfSpatialTendon {
    pub name: String,
    pub sites: Vec<String>,
    pub waypoints: Vec<(usize, [f64; 3])>,
    pub stiffness: f64,
    pub damping: f64,
    pub spring_length: f64,
}

/// Complete parsed MuJoCo MJCF model ready for `gauge-sim` Featherstone ABA and bio-actuation.
#[derive(Clone, Debug, PartialEq)]
pub struct MjcfModel {
    pub name: String,
    pub gravity: [f64; 3],
    pub skeleton: Skeleton,
    pub visual_geo: GeoTable,
    pub world_planes: Vec<MjcfPlane>,
    pub actuators: Vec<MjcfActuator>,
    pub tendons: Vec<MjcfSpatialTendon>,
    /// Per-joint reflected rotor armature (`joint_name -> armature`) from MJCF `<joint armature=...>`.
    pub joint_armatures: BTreeMap<String, f64>,
}

fn parse_f64_list(raw: Option<&str>) -> Result<Vec<f64>, InterchangeError> {
    let Some(text) = raw else {
        return Ok(Vec::new());
    };
    text.split_whitespace()
        .map(|tok| {
            tok.parse::<f64>()
                .map_err(|e| err_invalid(format!("invalid float `{tok}` in MJCF list: {e}")))
        })
        .collect()
}

fn parse_mjcf_pose(node: roxmltree::Node<'_, '_>, degrees: bool) -> Result<Se3, InterchangeError> {
    let pos = parse_vec3_attr(node.attribute("pos"), [0.0; 3])?;
    let rot = if let Some(q_raw) = node.attribute("quat") {
        let q = parse_f64_list(Some(q_raw))?;
        if q.len() != 4 {
            return Err(err_invalid(format!(
                "MJCF quat expects 4 floats (w x y z), got `{q_raw}`"
            )));
        }
        Quat::new(q[0], q[1], q[2], q[3]).normalized()
    } else if let Some(e_raw) = node.attribute("euler") {
        let e = parse_vec3_attr(Some(e_raw), [0.0; 3])?;
        let s = if degrees {
            1.0
        } else {
            180.0 / std::f64::consts::PI
        };
        Quat::from_euler_zyx_deg(e[0] * s, e[1] * s, e[2] * s)
    } else {
        Quat::IDENTITY
    };
    Ok(Se3::new(rot, pos))
}

type ParsedMjcfGeom = (
    Option<LinkCollider>,
    Option<(GeoTable, Se3, Option<[f64; 3]>)>,
);

fn parse_geom_collider_and_geo(
    node: roxmltree::Node<'_, '_>,
    degrees: bool,
) -> Result<ParsedMjcfGeom, InterchangeError> {
    let gtype = node.attribute("type").unwrap_or("sphere");
    if gtype == "plane" {
        return Ok((None, None));
    }
    let sizes = parse_f64_list(node.attribute("size"))?;
    let friction = parse_f64_list(node.attribute("friction"))?
        .first()
        .copied()
        .unwrap_or(0.6)
        .max(0.0);
    let rgba = parse_f64_list(node.attribute("rgba"))?;
    let color = (rgba.len() >= 3).then(|| [rgba[0], rgba[1], rgba[2]]);

    // Handle `fromto="x1 y1 z1 x2 y2 z2"` for capsule/cylinder/box.
    let (local_pose, fromto_len) = if let Some(ft_raw) = node.attribute("fromto") {
        let ft = parse_f64_list(Some(ft_raw))?;
        if ft.len() == 6 {
            let p0 = [ft[0], ft[1], ft[2]];
            let p1 = [ft[3], ft[4], ft[5]];
            let mid = [
                0.5 * (p0[0] + p1[0]),
                0.5 * (p0[1] + p1[1]),
                0.5 * (p0[2] + p1[2]),
            ];
            let d = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
            let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(1e-4);
            let dir = [d[0] / len, d[1] / len, d[2] / len];
            // Align local +Z with `dir`.
            let dot = dir[2].clamp(-1.0, 1.0);
            let rot = if dot > 1.0 - 1e-9 {
                Quat::IDENTITY
            } else if dot < -1.0 + 1e-9 {
                Quat::from_axis_angle([1.0, 0.0, 0.0], std::f64::consts::PI)
            } else {
                let axis = [-dir[1], dir[0], 0.0];
                Quat::from_axis_angle(axis, dot.acos())
            };
            (Se3::new(rot, mid), Some(len))
        } else {
            (parse_mjcf_pose(node, degrees)?, None)
        }
    } else {
        (parse_mjcf_pose(node, degrees)?, None)
    };

    let (shape, geo) = match gtype {
        "sphere" => {
            let r = sizes.first().copied().unwrap_or(0.05).max(1e-4);
            let g = seed_sphere(r, 2).map_err(|e| err_invalid(format!("MJCF sphere: {e}")))?;
            (LinkShape::Sphere { radius: r }, g)
        }
        "box" => {
            let hx = sizes.first().copied().unwrap_or(0.05).max(1e-4);
            let hy = sizes.get(1).copied().unwrap_or(hx).max(1e-4);
            let hz = sizes.get(2).copied().unwrap_or(hy).max(1e-4);
            let g = seed_box([2.0 * hx, 2.0 * hy, 2.0 * hz], [1, 1, 1])
                .map_err(|e| err_invalid(format!("MJCF box: {e}")))?;
            (
                LinkShape::Box {
                    half_extents: [hx, hy, hz],
                },
                g,
            )
        }
        "capsule" | "cylinder" => {
            let r = sizes.first().copied().unwrap_or(0.04).max(1e-4);
            let len =
                fromto_len.unwrap_or_else(|| 2.0 * sizes.get(1).copied().unwrap_or(0.1).max(1e-4));
            let mut tube = seed_tube(r, r, len, 14, 1, true)
                .map_err(|e| err_invalid(format!("MJCF capsule/cylinder: {e}")))?;
            let qx = Quat::from_axis_angle([1.0, 0.0, 0.0], std::f64::consts::FRAC_PI_2);
            for p in &mut tube.positions {
                *p = qx.rotate_vec(*p);
            }
            tube.compute_normals()
                .map_err(|e| err_invalid(format!("MJCF normals: {e}")))?;
            (
                LinkShape::Capsule {
                    radius: r,
                    length: len,
                },
                tube,
            )
        }
        _ => {
            let r = sizes.first().copied().unwrap_or(0.05).max(1e-4);
            let g = seed_box([2.0 * r, 2.0 * r, 2.0 * r], [1, 1, 1])
                .map_err(|e| err_invalid(format!("MJCF mesh proxy: {e}")))?;
            (
                LinkShape::Box {
                    half_extents: [r, r, r],
                },
                g,
            )
        }
    };

    Ok((
        Some(LinkCollider {
            shape,
            local_pose,
            friction,
            restitution: 0.15,
        }),
        Some((geo, local_pose, color)),
    ))
}

struct MjcfParseCtx {
    degrees: bool,
    skel: Skeleton,
    sites: BTreeMap<String, (usize, [f64; 3])>,
    armatures: BTreeMap<String, f64>,
    visuals: Vec<(usize, GeoTable, Se3, Option<[f64; 3]>)>,
}

fn parse_body_recursive(
    body: roxmltree::Node<'_, '_>,
    parent_idx: Option<usize>,
    ctx: &mut MjcfParseCtx,
) -> Result<(), InterchangeError> {
    let body_name = body
        .attribute("name")
        .map(str::to_owned)
        .unwrap_or_else(|| format!("body_{}", ctx.skel.joints.len()));
    let body_pose = parse_mjcf_pose(body, ctx.degrees)?;

    let mut inertia = LinkInertia::default();
    let mut colliders = Vec::new();
    let mut body_visuals = Vec::new();
    let mut raw_joints: Vec<(String, JointType, Option<JointLimits>, f64)> = Vec::new();
    let mut body_sites: Vec<(String, [f64; 3])> = Vec::new();

    for ch in body.children().filter(|c| c.is_element()) {
        match ch.tag_name().name() {
            "inertial" => {
                let com = parse_vec3_attr(ch.attribute("pos"), [0.0; 3])?;
                let mass = parse_f64_attr(ch.attribute("mass"), 1.0)?.max(1e-6);
                let diag = parse_f64_list(ch.attribute("diaginertia"))?;
                let full = parse_f64_list(ch.attribute("fullinertia"))?;
                let mat = if full.len() == 6 {
                    [
                        [full[0], full[3], full[4]],
                        [full[3], full[1], full[5]],
                        [full[4], full[5], full[2]],
                    ]
                } else if diag.len() == 3 {
                    [
                        [diag[0], 0.0, 0.0],
                        [0.0, diag[1], 0.0],
                        [0.0, 0.0, diag[2]],
                    ]
                } else {
                    LinkInertia::from_sphere(mass, 0.1).inertia
                };
                inertia = LinkInertia {
                    mass,
                    com,
                    inertia: mat,
                };
            }
            "freejoint" => {
                let jn = ch
                    .attribute("name")
                    .map(str::to_owned)
                    .unwrap_or_else(|| format!("{body_name}_free"));
                raw_joints.push((jn, JointType::Free, None, 0.0));
            }
            "joint" => {
                let jn = ch
                    .attribute("name")
                    .map(str::to_owned)
                    .unwrap_or_else(|| format!("{body_name}_j{}", raw_joints.len()));
                let jtype_s = ch.attribute("type").unwrap_or("hinge");
                let axis = parse_vec3_attr(ch.attribute("axis"), [0.0, 0.0, 1.0])?;
                let jt = match jtype_s {
                    "free" => JointType::Free,
                    "ball" => JointType::Spherical,
                    "slide" => JointType::Prismatic { axis },
                    "hinge" => {
                        let limited = ch.attribute("limited").is_some_and(|v| v == "true")
                            || ch.attribute("range").is_some();
                        if limited {
                            JointType::Revolute { axis }
                        } else {
                            JointType::Continuous { axis }
                        }
                    }
                    other => {
                        return Err(err_invalid(format!(
                            "unsupported MJCF joint type `{other}` on `{jn}`"
                        )));
                    }
                };
                let range = parse_f64_list(ch.attribute("range"))?;
                let damping = parse_f64_attr(ch.attribute("damping"), 0.0)?;
                let friction = parse_f64_attr(ch.attribute("frictionloss"), 0.0)?;
                let armature = parse_f64_attr(ch.attribute("armature"), 0.0)?;
                let ang_scale = if ctx.degrees && !matches!(jt, JointType::Prismatic { .. }) {
                    std::f64::consts::PI / 180.0
                } else {
                    1.0
                };
                let limits = if range.len() == 2 {
                    Some(JointLimits {
                        lower: range[0] * ang_scale,
                        upper: range[1] * ang_scale,
                        effort: 0.0,
                        velocity: 0.0,
                        damping,
                        friction,
                    })
                } else if damping > 0.0 || friction > 0.0 {
                    Some(JointLimits {
                        lower: -std::f64::consts::PI,
                        upper: std::f64::consts::PI,
                        effort: 0.0,
                        velocity: 0.0,
                        damping,
                        friction,
                    })
                } else {
                    None
                };
                raw_joints.push((jn, jt, limits, armature));
            }
            "geom" => {
                let (col, vis) = parse_geom_collider_and_geo(ch, ctx.degrees)?;
                if let Some(c) = col {
                    colliders.push(c);
                }
                if let Some(v) = vis {
                    body_visuals.push(v);
                }
            }
            "site" => {
                if let Some(sn) = ch.attribute("name") {
                    let pos = parse_vec3_attr(ch.attribute("pos"), [0.0; 3])?;
                    body_sites.push((sn.to_owned(), pos));
                }
            }
            _ => {}
        }
    }

    // Multiple MJCF joints inside one `<body>` chain sequentially as massless intermediate frames
    // ending on the final body joint carrying the inertia and colliders.
    let mut cur_parent = parent_idx;
    if raw_joints.is_empty() {
        raw_joints.push((body_name.clone(), JointType::Fixed, None, 0.0));
    }
    let last_k = raw_joints.len() - 1;
    let mut final_link_idx = 0usize;
    for (k, (jname, jtype, limits, armature)) in raw_joints.into_iter().enumerate() {
        if armature > 0.0 {
            ctx.armatures.insert(jname.clone(), armature);
        }
        let is_last = k == last_k;
        let first_col = if is_last {
            colliders.first().copied()
        } else {
            None
        };
        let extra_cols = if is_last && colliders.len() > 1 {
            colliders[1..].to_vec()
        } else {
            Vec::new()
        };
        let idx = ctx
            .skel
            .add_joint(JointSpec {
                name: jname,
                parent: cur_parent,
                rest_local: if k == 0 { body_pose } else { Se3::IDENTITY },
                joint_type: jtype,
                limits,
                inertia: if is_last {
                    inertia
                } else {
                    LinkInertia::from_sphere(1e-4, 0.01)
                },
                collider: first_col,
                extra_colliders: extra_cols,
            })
            .map_err(|e| err_invalid(format!("MJCF skeleton add_joint failed: {e}")))?;
        cur_parent = Some(idx);
        final_link_idx = idx;
    }

    for (sn, pos) in body_sites {
        ctx.sites.insert(sn, (final_link_idx, pos));
    }
    for (g, pose, color) in body_visuals {
        ctx.visuals.push((final_link_idx, g, pose, color));
    }

    for child_body in body.children().filter(|c| c.has_tag_name("body")) {
        parse_body_recursive(child_body, Some(final_link_idx), ctx)?;
    }
    Ok(())
}

/// Parse a MuJoCo MJCF XML string into a unified [`MjcfModel`].
pub fn read_mjcf(xml: &str) -> Result<MjcfModel, InterchangeError> {
    let doc = roxmltree::Document::parse(xml)
        .map_err(|e| err_invalid(format!("malformed MJCF XML: {e}")))?;
    let root = doc.root_element();
    if root.tag_name().name() != "mujoco" {
        return Err(err_invalid(format!(
            "expected `<mujoco>` root element, found `<{}>`",
            root.tag_name().name()
        )));
    }
    let model_name = root.attribute("model").unwrap_or("mjcf_model").to_owned();
    let degrees = root
        .children()
        .find(|c| c.has_tag_name("compiler"))
        .and_then(|c| c.attribute("angle"))
        .is_none_or(|a| a.eq_ignore_ascii_case("degree"));
    let gravity = root
        .children()
        .find(|c| c.has_tag_name("option"))
        .map(|o| parse_vec3_attr(o.attribute("gravity"), [0.0, 0.0, -9.81]))
        .transpose()?
        .unwrap_or([0.0, 0.0, -9.81]);

    let mut world_planes = Vec::new();
    let mut ctx = MjcfParseCtx {
        degrees,
        skel: Skeleton::new(&model_name),
        sites: BTreeMap::new(),
        armatures: BTreeMap::new(),
        visuals: Vec::new(),
    };

    if let Some(wb) = root.children().find(|c| c.has_tag_name("worldbody")) {
        for ch in wb.children().filter(|c| c.is_element()) {
            match ch.tag_name().name() {
                "geom" if ch.attribute("type") == Some("plane") => {
                    let pose = parse_mjcf_pose(ch, degrees)?;
                    let friction = parse_f64_list(ch.attribute("friction"))?
                        .first()
                        .copied()
                        .unwrap_or(0.6);
                    world_planes.push(MjcfPlane {
                        pos: pose.trans,
                        normal: pose.rot.rotate_vec([0.0, 0.0, 1.0]),
                        friction,
                    });
                }
                "body" => parse_body_recursive(ch, None, &mut ctx)?,
                _ => {}
            }
        }
    }

    let mut actuators = Vec::new();
    if let Some(act_root) = root.children().find(|c| c.has_tag_name("actuator")) {
        for ch in act_root.children().filter(|c| c.is_element()) {
            let kind = match ch.tag_name().name() {
                "motor" => MjcfActuatorKind::Motor,
                "position" => MjcfActuatorKind::Position,
                "velocity" => MjcfActuatorKind::Velocity,
                "muscle" => MjcfActuatorKind::Muscle,
                _ => MjcfActuatorKind::General,
            };
            let gear_list = parse_f64_list(ch.attribute("gear"))?;
            let ctrl = parse_f64_list(ch.attribute("ctrlrange"))?;
            let force = parse_f64_list(ch.attribute("forcerange"))?;
            actuators.push(MjcfActuator {
                name: ch
                    .attribute("name")
                    .map(str::to_owned)
                    .unwrap_or_else(|| format!("act_{}", actuators.len())),
                kind,
                joint: ch.attribute("joint").map(str::to_owned),
                tendon: ch.attribute("tendon").map(str::to_owned),
                gear: gear_list.first().copied().unwrap_or(1.0),
                kp: parse_f64_attr(ch.attribute("kp"), 0.0)?,
                kv: parse_f64_attr(ch.attribute("kv"), 0.0)?,
                ctrl_range: (ctrl.len() == 2).then(|| [ctrl[0], ctrl[1]]),
                force_range: (force.len() == 2).then(|| [force[0], force[1]]),
                peak_force: parse_f64_attr(ch.attribute("force"), 0.0)?,
            });
        }
    }

    let mut tendons = Vec::new();
    if let Some(t_root) = root.children().find(|c| c.has_tag_name("tendon")) {
        for ch in t_root.children().filter(|c| c.has_tag_name("spatial")) {
            let mut sites = Vec::new();
            let mut waypoints = Vec::new();
            for s in ch.children().filter(|c| c.has_tag_name("site")) {
                if let Some(sname) = s.attribute("site") {
                    sites.push(sname.to_owned());
                    if let Some(&wp) = ctx.sites.get(sname) {
                        waypoints.push(wp);
                    }
                }
            }
            tendons.push(MjcfSpatialTendon {
                name: ch
                    .attribute("name")
                    .map(str::to_owned)
                    .unwrap_or_else(|| format!("tendon_{}", tendons.len())),
                sites,
                waypoints,
                stiffness: parse_f64_attr(ch.attribute("stiffness"), 0.0)?,
                damping: parse_f64_attr(ch.attribute("damping"), 0.0)?,
                spring_length: parse_f64_attr(ch.attribute("springlength"), 0.0)?,
            });
        }
    }

    let rest_poses = ctx.skel.rest_world_poses();
    let mut pieces = Vec::with_capacity(ctx.visuals.len());
    for (idx, mut g, local_pose, color) in ctx.visuals {
        let wp = rest_poses[idx].compose(&local_pose);
        for p in &mut g.positions {
            *p = wp.apply_point(*p);
        }
        let _ = g.compute_normals();
        let n_pts = g.point_count();
        let n_prims = g.prim_count();
        let _ = g.set_point_attr("joint_index", AttrColumn::Int(vec![idx as i64; n_pts]));
        let _ = g.set_prim_attr("link_index", AttrColumn::Int(vec![idx as i64; n_prims]));
        if let Some(rgb) = color {
            let _ = g.set_point_attr("Cd", AttrColumn::Vec3(vec![rgb; n_pts]));
        }
        pieces.push(g);
    }
    let visual_geo = if pieces.is_empty() {
        GeoTable::new()
    } else {
        let refs: Vec<&GeoTable> = pieces.iter().collect();
        merge(&refs).map_err(|e| err_invalid(format!("MJCF merge visuals: {e}")))?
    };

    Ok(MjcfModel {
        name: model_name,
        gravity,
        skeleton: ctx.skel,
        visual_geo,
        world_planes,
        actuators,
        tendons,
        joint_armatures: ctx.armatures,
    })
}

/// Load a MuJoCo MJCF `.xml` file from disk into a [`MjcfModel`].
pub fn read_mjcf_file(path: &Path) -> Result<MjcfModel, InterchangeError> {
    crate::validate_path(path, "mjcfPath")?;
    let text = std::fs::read_to_string(path).map_err(|e| {
        InterchangeError::new(
            InterchangeCode::IoFailed,
            format!("could not read MJCF {}: {e}", path.display()),
        )
    })?;
    read_mjcf(&text)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_MJCF: &str = r#"<mujoco model="quad_leg">
  <compiler angle="degree"/>
  <option gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="floor" type="plane" pos="0 0 0" friction="0.8"/>
    <body name="torso" pos="0 0 0.6">
      <freejoint name="root"/>
      <inertial pos="0 0 0" mass="4.5" diaginertia="0.1 0.12 0.15"/>
      <geom type="box" size="0.2 0.12 0.08" rgba="0.3 0.5 0.7 1"/>
      <geom type="sphere" pos="0.2 0 0" size="0.06"/>
      <site name="hip_anchor" pos="0.15 0 0.05"/>
      <body name="thigh" pos="0.15 0 -0.1">
        <joint name="hip_pitch" type="hinge" axis="0 1 0" range="-60 60" damping="0.5" armature="0.02"/>
        <inertial pos="0 0 -0.15" mass="1.2" diaginertia="0.02 0.02 0.01"/>
        <geom type="capsule" fromto="0 0 0 0 0 -0.3" size="0.04"/>
        <site name="knee_insert" pos="0 0 -0.25"/>
      </body>
    </body>
  </worldbody>
  <tendon>
    <spatial name="hip_flexor" stiffness="120" damping="1.5" springlength="0.25">
      <site site="hip_anchor"/>
      <site site="knee_insert"/>
    </spatial>
  </tendon>
  <actuator>
    <position name="hip_servo" joint="hip_pitch" kp="80" kv="4" gear="2.0" ctrlrange="-1 1"/>
    <muscle name="hip_muscle" tendon="hip_flexor" force="200"/>
  </actuator>
</mujoco>"#;

    #[test]
    fn mjcf_parses_floating_base_multicollider_tendon_and_actuators() {
        let m = read_mjcf(SAMPLE_MJCF).unwrap();
        assert_eq!(m.name, "quad_leg");
        assert_eq!(m.world_planes.len(), 1);
        assert_eq!(m.skeleton.joints.len(), 2);
        assert_eq!(m.skeleton.joints[0].joint_type, JointType::Free);
        assert_eq!(m.skeleton.joints[0].extra_colliders.len(), 1);
        assert_eq!(m.skeleton.dof_count(), 7);
        assert!((m.joint_armatures["hip_pitch"] - 0.02).abs() < 1e-12);
        assert_eq!(m.tendons.len(), 1);
        assert_eq!(m.tendons[0].waypoints.len(), 2);
        assert_eq!(m.tendons[0].waypoints[0].0, 0);
        assert_eq!(m.tendons[0].waypoints[1].0, 1);
        assert_eq!(m.actuators.len(), 2);
        assert_eq!(m.actuators[0].kind, MjcfActuatorKind::Position);
        assert_eq!(m.actuators[1].kind, MjcfActuatorKind::Muscle);
        assert!(m.visual_geo.point_count() > 16);
    }
}
