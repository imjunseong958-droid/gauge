//! Pure-Rust OpenUSD `UsdPhysics` schema writer & round-trip parser for `.usda` stages:
//! `PhysicsScene`, `PhysicsRigidBodyAPI`, `PhysicsCollisionAPI`, `PhysicsMassAPI`,
//! `PhysicsArticulationRootAPI`, and `PhysicsRevoluteJoint` / `PhysicsPrismaticJoint` /
//! `PhysicsSphericalJoint` / `PhysicsFixedJoint`.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use gauge_geom::lie::Se3;
use gauge_geom::skel::{JointLimits, JointSpec, JointType, LinkInertia, Skeleton};

use crate::urdf::err_invalid;
use crate::InterchangeError;

/// `PhysicsRigidBodyAPI` + `PhysicsCollisionAPI` + `PhysicsMassAPI` prim descriptor.
#[derive(Clone, Debug, PartialEq)]
pub struct UsdPhysicsBody {
    pub path: String,
    pub rigid_body_enabled: bool,
    pub kinematic_enabled: bool,
    pub collision_enabled: bool,
    pub articulation_root: bool,
    pub mass: f64,
    pub center_of_mass: [f64; 3],
    pub diagonal_inertia: [f64; 3],
    pub velocity: [f64; 3],
    pub angular_velocity: [f64; 3],
    pub local_translation: [f64; 3],
}

impl Default for UsdPhysicsBody {
    fn default() -> Self {
        Self {
            path: String::new(),
            rigid_body_enabled: true,
            kinematic_enabled: false,
            collision_enabled: true,
            articulation_root: false,
            mass: 1.0,
            center_of_mass: [0.0; 3],
            diagonal_inertia: [0.01, 0.01, 0.01],
            velocity: [0.0; 3],
            angular_velocity: [0.0; 3],
            local_translation: [0.0; 3],
        }
    }
}

/// Kind of `UsdPhysicsJoint` prim.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UsdPhysicsJointKind {
    Fixed,
    Revolute,
    Prismatic,
    Spherical,
}

/// `PhysicsRevoluteJoint` / `PrismaticJoint` / `SphericalJoint` / `FixedJoint` prim descriptor.
#[derive(Clone, Debug, PartialEq)]
pub struct UsdPhysicsJoint {
    pub path: String,
    pub kind: UsdPhysicsJointKind,
    pub body0: String,
    pub body1: String,
    /// USD axis token (`"X"`, `"Y"`, or `"Z"`).
    pub axis: char,
    pub local_pos0: [f64; 3],
    pub local_pos1: [f64; 3],
    /// Lower limit (degrees for revolute, meters for prismatic).
    pub lower_limit: Option<f64>,
    /// Upper limit (degrees for revolute, meters for prismatic).
    pub upper_limit: Option<f64>,
}

/// Complete `UsdPhysics` stage payload combining `PhysicsScene`, bodies, and joints.
#[derive(Clone, Debug, PartialEq)]
pub struct UsdPhysicsScene {
    pub root_name: String,
    pub gravity_direction: [f64; 3],
    pub gravity_magnitude: f64,
    pub bodies: Vec<UsdPhysicsBody>,
    pub joints: Vec<UsdPhysicsJoint>,
}

fn axis_to_char(axis: [f64; 3]) -> char {
    let (ax, ay, az) = (axis[0].abs(), axis[1].abs(), axis[2].abs());
    if ax >= ay && ax >= az {
        'X'
    } else if ay >= az {
        'Y'
    } else {
        'Z'
    }
}

fn char_to_axis(c: char) -> [f64; 3] {
    match c.to_ascii_uppercase() {
        'X' => [1.0, 0.0, 0.0],
        'Y' => [0.0, 1.0, 0.0],
        _ => [0.0, 0.0, 1.0],
    }
}

fn sanitize_prim(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for (i, ch) in name.chars().enumerate() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            if i == 0 && ch.is_ascii_digit() {
                out.push('_');
            }
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() {
        "Prim".to_owned()
    } else {
        out
    }
}

/// Convert a Gauge [`Skeleton`] and world gravity into a [`UsdPhysicsScene`].
pub fn skeleton_to_usd_physics(skel: &Skeleton, gravity: [f64; 3]) -> UsdPhysicsScene {
    let g_mag =
        (gravity[0] * gravity[0] + gravity[1] * gravity[1] + gravity[2] * gravity[2]).sqrt();
    let g_dir = if g_mag > 1e-12 {
        [gravity[0] / g_mag, gravity[1] / g_mag, gravity[2] / g_mag]
    } else {
        [0.0, -1.0, 0.0]
    };
    let root_name = sanitize_prim(&skel.name);
    let mut bodies = Vec::with_capacity(skel.joints.len());
    let mut joints = Vec::new();
    let mut body_paths = Vec::with_capacity(skel.joints.len());

    for (idx, j) in skel.joints.iter().enumerate() {
        let bname = sanitize_prim(&j.name);
        let bpath = format!("/{root_name}/{bname}");
        let is_root = j.parent.is_none();
        body_paths.push(bpath.clone());
        bodies.push(UsdPhysicsBody {
            path: bpath.clone(),
            rigid_body_enabled: true,
            kinematic_enabled: is_root && matches!(j.joint_type, JointType::Fixed),
            collision_enabled: j.collider.is_some(),
            articulation_root: is_root,
            mass: j.inertia.mass.max(1e-6),
            center_of_mass: j.inertia.com,
            diagonal_inertia: [
                j.inertia.inertia[0][0],
                j.inertia.inertia[1][1],
                j.inertia.inertia[2][2],
            ],
            velocity: [0.0; 3],
            angular_velocity: [0.0; 3],
            local_translation: j.rest_local.trans,
        });
        if let Some(p) = j.parent {
            let (kind, axis, is_ang) = match j.joint_type {
                JointType::Revolute { axis } | JointType::Continuous { axis } => {
                    (UsdPhysicsJointKind::Revolute, axis_to_char(axis), true)
                }
                JointType::Prismatic { axis } => {
                    (UsdPhysicsJointKind::Prismatic, axis_to_char(axis), false)
                }
                JointType::Spherical => (UsdPhysicsJointKind::Spherical, 'Z', true),
                JointType::Fixed | JointType::Planar { .. } | JointType::Free => {
                    (UsdPhysicsJointKind::Fixed, 'Z', false)
                }
            };
            let (lower_limit, upper_limit) = if let Some(lim) = j.limits {
                let s = if is_ang {
                    180.0 / std::f64::consts::PI
                } else {
                    1.0
                };
                (Some(lim.lower * s), Some(lim.upper * s))
            } else {
                (None, None)
            };
            joints.push(UsdPhysicsJoint {
                path: format!("/{root_name}/Joint_{idx}_{bname}"),
                kind,
                body0: body_paths[p].clone(),
                body1: bpath,
                axis,
                local_pos0: j.rest_local.trans,
                local_pos1: [0.0; 3],
                lower_limit,
                upper_limit,
            });
        }
    }

    UsdPhysicsScene {
        root_name,
        gravity_direction: g_dir,
        gravity_magnitude: g_mag,
        bodies,
        joints,
    }
}

/// Serialize a [`UsdPhysicsScene`] to OpenUSD ASCII (`.usda`) using standard `UsdPhysics` schemas.
pub fn write_usd_physics_stage(scene: &UsdPhysicsScene) -> String {
    let mut s = String::with_capacity(2048);
    let root = sanitize_prim(&scene.root_name);
    let _ = writeln!(s, "#usda 1.0");
    let _ = writeln!(s, "(");
    let _ = writeln!(s, "    defaultPrim = \"{root}\"");
    let _ = writeln!(s, "    metersPerUnit = 1");
    let _ = writeln!(s, "    upAxis = \"Y\"");
    let _ = writeln!(s, ")\n");
    let _ = writeln!(s, "def PhysicsScene \"PhysicsScene\" {{");
    let _ = writeln!(
        s,
        "    vector3f physics:gravityDirection = ({:.6}, {:.6}, {:.6})",
        scene.gravity_direction[0], scene.gravity_direction[1], scene.gravity_direction[2]
    );
    let _ = writeln!(
        s,
        "    float physics:gravityMagnitude = {:.6}",
        scene.gravity_magnitude
    );
    let _ = writeln!(s, "}}\n");
    let _ = writeln!(s, "def Xform \"{root}\" {{");

    for b in &scene.bodies {
        let name = b.path.rsplit('/').next().unwrap_or("Body");
        let mut apis = Vec::new();
        if b.rigid_body_enabled {
            apis.push("\"PhysicsRigidBodyAPI\"");
        }
        if b.collision_enabled {
            apis.push("\"PhysicsCollisionAPI\"");
        }
        apis.push("\"PhysicsMassAPI\"");
        if b.articulation_root {
            apis.push("\"PhysicsArticulationRootAPI\"");
        }
        let _ = writeln!(s, "    def Xform \"{name}\" (");
        let _ = writeln!(s, "        prepend apiSchemas = [{}]", apis.join(", "));
        let _ = writeln!(s, "    ) {{");
        let _ = writeln!(
            s,
            "        bool physics:rigidBodyEnabled = {}",
            b.rigid_body_enabled
        );
        let _ = writeln!(
            s,
            "        bool physics:kinematicEnabled = {}",
            b.kinematic_enabled
        );
        let _ = writeln!(
            s,
            "        bool physics:collisionEnabled = {}",
            b.collision_enabled
        );
        let _ = writeln!(s, "        float physics:mass = {:.6}", b.mass);
        let _ = writeln!(
            s,
            "        point3f physics:centerOfMass = ({:.6}, {:.6}, {:.6})",
            b.center_of_mass[0], b.center_of_mass[1], b.center_of_mass[2]
        );
        let _ = writeln!(
            s,
            "        float3 physics:diagonalInertia = ({:.6}, {:.6}, {:.6})",
            b.diagonal_inertia[0], b.diagonal_inertia[1], b.diagonal_inertia[2]
        );
        let _ = writeln!(
            s,
            "        vector3f physics:velocity = ({:.6}, {:.6}, {:.6})",
            b.velocity[0], b.velocity[1], b.velocity[2]
        );
        let _ = writeln!(
            s,
            "        vector3f physics:angularVelocity = ({:.6}, {:.6}, {:.6})",
            b.angular_velocity[0], b.angular_velocity[1], b.angular_velocity[2]
        );
        let _ = writeln!(
            s,
            "        double3 xformOp:translate = ({:.6}, {:.6}, {:.6})",
            b.local_translation[0], b.local_translation[1], b.local_translation[2]
        );
        let _ = writeln!(s, "    }}");
    }

    for j in &scene.joints {
        let name = j.path.rsplit('/').next().unwrap_or("Joint");
        let schema = match j.kind {
            UsdPhysicsJointKind::Fixed => "PhysicsFixedJoint",
            UsdPhysicsJointKind::Revolute => "PhysicsRevoluteJoint",
            UsdPhysicsJointKind::Prismatic => "PhysicsPrismaticJoint",
            UsdPhysicsJointKind::Spherical => "PhysicsSphericalJoint",
        };
        let _ = writeln!(s, "    def {schema} \"{name}\" {{");
        let _ = writeln!(s, "        rel physics:body0 = <{}>", j.body0);
        let _ = writeln!(s, "        rel physics:body1 = <{}>", j.body1);
        let _ = writeln!(s, "        uniform token physics:axis = \"{}\"", j.axis);
        let _ = writeln!(
            s,
            "        point3f physics:localPos0 = ({:.6}, {:.6}, {:.6})",
            j.local_pos0[0], j.local_pos0[1], j.local_pos0[2]
        );
        let _ = writeln!(
            s,
            "        point3f physics:localPos1 = ({:.6}, {:.6}, {:.6})",
            j.local_pos1[0], j.local_pos1[1], j.local_pos1[2]
        );
        if let Some(lo) = j.lower_limit {
            let _ = writeln!(s, "        float physics:lowerLimit = {:.6}", lo);
        }
        if let Some(hi) = j.upper_limit {
            let _ = writeln!(s, "        float physics:upperLimit = {:.6}", hi);
        }
        let _ = writeln!(s, "    }}");
    }

    let _ = writeln!(s, "}}");
    s
}

fn parse_tuple3(rhs: &str) -> Option<[f64; 3]> {
    let trimmed = rhs.trim().trim_start_matches('(').trim_end_matches(')');
    let vals: Vec<f64> = trimmed
        .split(',')
        .filter_map(|p| p.trim().parse::<f64>().ok())
        .collect();
    (vals.len() == 3).then_some([vals[0], vals[1], vals[2]])
}

fn parse_quoted(s: &str) -> Option<String> {
    let start = s.find('"')? + 1;
    let end = start + s[start..].find('"')?;
    Some(s[start..end].to_owned())
}

fn parse_rel_path(rhs: &str) -> Option<String> {
    let start = rhs.find('<')? + 1;
    let end = start + rhs[start..].find('>')?;
    Some(rhs[start..end].to_owned())
}

/// Parse OpenUSD ASCII (`.usda`) `UsdPhysics` prims back into a [`UsdPhysicsScene`].
pub fn read_usd_physics_stage(usda: &str) -> Result<UsdPhysicsScene, InterchangeError> {
    let mut scene = UsdPhysicsScene {
        root_name: "World".to_owned(),
        gravity_direction: [0.0, -1.0, 0.0],
        gravity_magnitude: 9.81,
        bodies: Vec::new(),
        joints: Vec::new(),
    };
    let mut cur_body: Option<UsdPhysicsBody> = None;
    let mut cur_joint: Option<UsdPhysicsJoint> = None;
    let mut in_physics_scene = false;
    let mut root_set = false;

    for raw_line in usda.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(rest) = line.strip_prefix("defaultPrim")
            && let Some(name) = parse_quoted(rest)
        {
            scene.root_name = name;
            root_set = true;
            continue;
        }
        if line.starts_with("def PhysicsScene ") {
            in_physics_scene = true;
            continue;
        }
        if line.starts_with("def Xform ") {
            let name = parse_quoted(line).unwrap_or_else(|| "Body".to_owned());
            if !root_set {
                scene.root_name = name;
                root_set = true;
                continue;
            }
            if name == scene.root_name && cur_body.is_none() && scene.bodies.is_empty() {
                continue;
            }
            cur_body = Some(UsdPhysicsBody {
                path: format!("/{}/{}", scene.root_name, name),
                ..Default::default()
            });
            continue;
        }
        for (prefix, kind) in [
            ("def PhysicsRevoluteJoint ", UsdPhysicsJointKind::Revolute),
            ("def PhysicsPrismaticJoint ", UsdPhysicsJointKind::Prismatic),
            ("def PhysicsSphericalJoint ", UsdPhysicsJointKind::Spherical),
            ("def PhysicsFixedJoint ", UsdPhysicsJointKind::Fixed),
        ] {
            if line.starts_with(prefix) {
                let name = parse_quoted(line).unwrap_or_else(|| "Joint".to_owned());
                cur_joint = Some(UsdPhysicsJoint {
                    path: format!("/{}/{}", scene.root_name, name),
                    kind,
                    body0: String::new(),
                    body1: String::new(),
                    axis: 'Z',
                    local_pos0: [0.0; 3],
                    local_pos1: [0.0; 3],
                    lower_limit: None,
                    upper_limit: None,
                });
                break;
            }
        }
        if line == "}" {
            if in_physics_scene {
                in_physics_scene = false;
            } else if let Some(b) = cur_body.take() {
                scene.bodies.push(b);
            } else if let Some(j) = cur_joint.take() {
                scene.joints.push(j);
            }
            continue;
        }
        if let Some(b) = cur_body.as_mut() {
            if line.contains("PhysicsArticulationRootAPI") {
                b.articulation_root = true;
            }
            if let Some((lhs, rhs)) = line.split_once('=') {
                let (k, v) = (lhs.trim(), rhs.trim());
                if k.ends_with("physics:rigidBodyEnabled") {
                    b.rigid_body_enabled = v == "true";
                } else if k.ends_with("physics:kinematicEnabled") {
                    b.kinematic_enabled = v == "true";
                } else if k.ends_with("physics:collisionEnabled") {
                    b.collision_enabled = v == "true";
                } else if k.ends_with("physics:mass") {
                    b.mass = v.parse().unwrap_or(b.mass);
                } else if k.ends_with("physics:centerOfMass") {
                    if let Some(t) = parse_tuple3(v) {
                        b.center_of_mass = t;
                    }
                } else if k.ends_with("physics:diagonalInertia") {
                    if let Some(t) = parse_tuple3(v) {
                        b.diagonal_inertia = t;
                    }
                } else if k.ends_with("physics:velocity") {
                    if let Some(t) = parse_tuple3(v) {
                        b.velocity = t;
                    }
                } else if k.ends_with("physics:angularVelocity") {
                    if let Some(t) = parse_tuple3(v) {
                        b.angular_velocity = t;
                    }
                } else if k.ends_with("xformOp:translate")
                    && let Some(t) = parse_tuple3(v)
                {
                    b.local_translation = t;
                }
            }
        } else if let Some(j) = cur_joint.as_mut() {
            if let Some((lhs, rhs)) = line.split_once('=') {
                let (k, v) = (lhs.trim(), rhs.trim());
                if k.ends_with("physics:body0") {
                    if let Some(p) = parse_rel_path(v) {
                        j.body0 = p;
                    }
                } else if k.ends_with("physics:body1") {
                    if let Some(p) = parse_rel_path(v) {
                        j.body1 = p;
                    }
                } else if k.ends_with("physics:axis") {
                    if let Some(tok) = parse_quoted(v)
                        && let Some(c) = tok.chars().next()
                    {
                        j.axis = c;
                    }
                } else if k.ends_with("physics:localPos0") {
                    if let Some(t) = parse_tuple3(v) {
                        j.local_pos0 = t;
                    }
                } else if k.ends_with("physics:localPos1") {
                    if let Some(t) = parse_tuple3(v) {
                        j.local_pos1 = t;
                    }
                } else if k.ends_with("physics:lowerLimit") {
                    j.lower_limit = v.parse().ok();
                } else if k.ends_with("physics:upperLimit") {
                    j.upper_limit = v.parse().ok();
                }
            }
        } else if in_physics_scene && let Some((lhs, rhs)) = line.split_once('=') {
            let (k, v) = (lhs.trim(), rhs.trim());
            if k.ends_with("physics:gravityDirection") {
                if let Some(t) = parse_tuple3(v) {
                    scene.gravity_direction = t;
                }
            } else if k.ends_with("physics:gravityMagnitude") {
                scene.gravity_magnitude = v.parse().unwrap_or(scene.gravity_magnitude);
            }
        }
    }
    Ok(scene)
}

/// Reconstruct a [`Skeleton`] from a parsed [`UsdPhysicsScene`].
pub fn usd_physics_to_skeleton(scene: &UsdPhysicsScene) -> Result<Skeleton, InterchangeError> {
    let mut skel = Skeleton::new(&scene.root_name);
    let mut path_to_idx: BTreeMap<&str, usize> = BTreeMap::new();
    let mut incoming: BTreeMap<&str, &UsdPhysicsJoint> = BTreeMap::new();
    for j in &scene.joints {
        incoming.insert(j.body1.as_str(), j);
    }

    for b in &scene.bodies {
        let bname = b.path.rsplit('/').next().unwrap_or("link").to_owned();
        let (parent, rest_local, joint_type, limits) =
            if let Some(&uj) = incoming.get(b.path.as_str()) {
                let p_idx = path_to_idx.get(uj.body0.as_str()).copied();
                let axis = char_to_axis(uj.axis);
                let (jt, is_ang) = match uj.kind {
                    UsdPhysicsJointKind::Fixed => (JointType::Fixed, false),
                    UsdPhysicsJointKind::Revolute => (JointType::Revolute { axis }, true),
                    UsdPhysicsJointKind::Prismatic => (JointType::Prismatic { axis }, false),
                    UsdPhysicsJointKind::Spherical => (JointType::Spherical, true),
                };
                let lim = match (uj.lower_limit, uj.upper_limit) {
                    (Some(lo), Some(hi)) => {
                        let s = if is_ang {
                            std::f64::consts::PI / 180.0
                        } else {
                            1.0
                        };
                        Some(JointLimits {
                            lower: lo * s,
                            upper: hi * s,
                            ..Default::default()
                        })
                    }
                    _ => None,
                };
                (p_idx, Se3::from_translation(uj.local_pos0), jt, lim)
            } else {
                let jt = if b.kinematic_enabled {
                    JointType::Fixed
                } else {
                    JointType::Free
                };
                (None, Se3::from_translation(b.local_translation), jt, None)
            };

        let d = b.diagonal_inertia;
        let idx = skel
            .add_joint(JointSpec {
                name: bname,
                parent,
                rest_local,
                joint_type,
                limits,
                inertia: LinkInertia {
                    mass: b.mass.max(1e-6),
                    com: b.center_of_mass,
                    inertia: [[d[0], 0.0, 0.0], [0.0, d[1], 0.0], [0.0, 0.0, d[2]]],
                },
                collider: None,
                extra_colliders: Vec::new(),
            })
            .map_err(|e| err_invalid(format!("UsdPhysics skeleton build error: {e}")))?;
        path_to_idx.insert(b.path.as_str(), idx);
    }
    Ok(skel)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn usd_physics_stage_roundtrips_articulation_and_joint_limits() {
        let mut skel = Skeleton::new("RobotArm");
        skel.add_joint(JointSpec {
            name: "base".into(),
            joint_type: JointType::Fixed,
            inertia: LinkInertia::from_box(5.0, [0.4, 0.4, 0.4], [0.0; 3]),
            ..Default::default()
        })
        .unwrap();
        skel.add_joint(JointSpec {
            name: "shoulder".into(),
            parent: Some(0),
            rest_local: Se3::from_translation([0.0, 0.5, 0.0]),
            joint_type: JointType::Revolute {
                axis: [0.0, 0.0, 1.0],
            },
            limits: Some(JointLimits {
                lower: -1.5,
                upper: 1.5,
                ..Default::default()
            }),
            inertia: LinkInertia::from_box(1.5, [0.1, 0.6, 0.1], [0.0, 0.3, 0.0]),
            ..Default::default()
        })
        .unwrap();
        let scene = skeleton_to_usd_physics(&skel, [0.0, -9.81, 0.0]);
        let usda = write_usd_physics_stage(&scene);
        assert!(usda.contains("PhysicsArticulationRootAPI"));
        assert!(usda.contains("PhysicsRevoluteJoint"));
        let parsed = read_usd_physics_stage(&usda).unwrap();
        assert_eq!(parsed.bodies.len(), 2);
        assert!(parsed.bodies[0].articulation_root);
        assert_eq!(parsed.joints.len(), 1);
        assert_eq!(parsed.joints[0].axis, 'Z');
        let rt_skel = usd_physics_to_skeleton(&parsed).unwrap();
        assert_eq!(rt_skel.joints.len(), 2);
        assert_eq!(
            rt_skel.joints[1].joint_type,
            JointType::Revolute {
                axis: [0.0, 0.0, 1.0]
            }
        );
        let lim = rt_skel.joints[1].limits.unwrap();
        assert!((lim.upper - 1.5).abs() < 1e-4);
    }
}
