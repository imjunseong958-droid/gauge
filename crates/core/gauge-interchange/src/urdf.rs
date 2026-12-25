//! Pure-Rust URDF (Unified Robot Description Format) XML loader into Gauge's unified $SE(3)$
//! [`Skeleton`] and 4-class attribute [`GeoTable`].
//!
//! Parses standard ROS/URDF robot descriptions (`<robot>`, `<link>`, `<inertial>`, `<visual>`,
//! `<collision>`, `<joint>` of types `revolute`, `continuous`, `prismatic`, `fixed`, `spherical`)
//! without any external C++ or FFI dependency, topologically sorts the kinematic tree into
//! pre-order (`parent < child`), generates watertight visual meshes via [`gauge_geom::sop`] tagged
//! with `"joint_index"` for immediate PGA Dual-Quaternion Skinning, and attaches collision proxies
//! ([`LinkCollider`]) ready for Featherstone ABA contact dynamics.

use std::collections::{BTreeMap, VecDeque};
use std::path::Path;

use gauge_geom::geo::{AttrColumn, GeoTable};
use gauge_geom::lie::{Quat, Se3};
use gauge_geom::skel::{
    JointLimits, JointSpec, JointType, LinkCollider, LinkInertia, LinkShape, Skeleton,
};
use gauge_geom::sop::{merge, seed_box, seed_sphere, seed_tube};

use crate::{InterchangeCode, InterchangeError};

/// Mesh asset reference parsed from URDF `<mesh filename="..." scale="..."/>`.
#[derive(Clone, Debug, PartialEq)]
pub struct UrdfMeshRef {
    pub link_name: String,
    pub is_collision: bool,
    pub filename: String,
    pub scale: [f64; 3],
    pub origin: Se3,
}

/// Mimic joint coupling (`q_child = multiplier * q_target + offset`) parsed from `<mimic>`.
#[derive(Clone, Debug, PartialEq)]
pub struct UrdfMimicSpec {
    pub joint_name: String,
    pub target_joint: String,
    pub multiplier: f64,
    pub offset: f64,
}

/// Actuator transmission metadata parsed from `<transmission>` (`gear_ratio` = mechanicalReduction).
#[derive(Clone, Debug, PartialEq)]
pub struct UrdfTransmission {
    pub name: String,
    pub joint_name: String,
    pub gear_ratio: f64,
    pub armature: f64,
}

/// Parsed URDF robot combining its unified [`Skeleton`] (kinematics + inertia + colliders) and
/// assembled rest-pose visual [`GeoTable`] bound via `"joint_index"`.
#[derive(Clone, Debug, PartialEq)]
pub struct UrdfRobot {
    pub name: String,
    pub skeleton: Skeleton,
    /// Rest-pose visual geometry of all links merged into one [`GeoTable`], carrying point
    /// attribute `"joint_index"` (`Int`) and primitive attribute `"link_index"` (`Int`).
    pub visual_geo: GeoTable,
    /// External `<mesh>` references preserved from visual/collision elements.
    pub mesh_refs: Vec<UrdfMeshRef>,
    /// Coupled `<mimic>` joint relationships.
    pub mimic_joints: Vec<UrdfMimicSpec>,
    /// Actuator `<transmission>` gear ratios and reflected armature.
    pub transmissions: Vec<UrdfTransmission>,
}

#[derive(Clone, Debug)]
struct RawVisual {
    origin: Se3,
    shape: RawShape,
    color: Option<[f64; 3]>,
}

#[derive(Clone, Debug)]
enum RawShape {
    Box([f64; 3]),
    Cylinder { radius: f64, length: f64 },
    Sphere { radius: f64 },
    Mesh { filename: String, scale: [f64; 3] },
}

#[derive(Clone, Debug)]
struct RawLink {
    name: String,
    inertia: LinkInertia,
    visuals: Vec<RawVisual>,
    colliders: Vec<LinkCollider>,
}

#[derive(Clone, Debug)]
struct RawJoint {
    name: String,
    parent_link: String,
    child_link: String,
    origin: Se3,
    joint_type: JointType,
    limits: Option<JointLimits>,
}

pub(crate) fn err_invalid(msg: impl Into<String>) -> InterchangeError {
    InterchangeError::new(InterchangeCode::InputInvalid, msg)
}

pub(crate) fn parse_vec3_attr(
    raw: Option<&str>,
    default: [f64; 3],
) -> Result<[f64; 3], InterchangeError> {
    let Some(text) = raw else {
        return Ok(default);
    };
    let parts: Vec<f64> = text
        .split_whitespace()
        .map(|tok| {
            tok.parse::<f64>()
                .map_err(|e| err_invalid(format!("invalid float `{tok}` in XML vector: {e}")))
        })
        .collect::<Result<Vec<_>, _>>()?;
    if parts.len() != 3 {
        return Err(err_invalid(format!(
            "expected 3 floats in XML vector `{text}`, got {}",
            parts.len()
        )));
    }
    Ok([parts[0], parts[1], parts[2]])
}

pub(crate) fn parse_f64_attr(raw: Option<&str>, default: f64) -> Result<f64, InterchangeError> {
    let Some(text) = raw else {
        return Ok(default);
    };
    text.trim()
        .parse::<f64>()
        .map_err(|e| err_invalid(format!("invalid float `{text}` in XML attribute: {e}")))
}

/// Convert URDF `<origin xyz="..." rpy="...">` into [`Se3`].
///
/// URDF uses extrinsic XYZ (equivalently intrinsic ZYX: `R = R_z(yaw) * R_y(pitch) * R_x(roll)`),
/// matching [`Quat::from_euler_zyx_deg`].
fn parse_origin(node: Option<roxmltree::Node<'_, '_>>) -> Result<Se3, InterchangeError> {
    let Some(el) = node else {
        return Ok(Se3::IDENTITY);
    };
    let xyz = parse_vec3_attr(el.attribute("xyz"), [0.0; 3])?;
    let rpy = parse_vec3_attr(el.attribute("rpy"), [0.0; 3])?;
    let rot = Quat::from_euler_zyx_deg(
        rpy[0].to_degrees(),
        rpy[1].to_degrees(),
        rpy[2].to_degrees(),
    );
    Ok(Se3::new(rot, xyz))
}

fn parse_geometry(node: roxmltree::Node<'_, '_>) -> Result<Option<RawShape>, InterchangeError> {
    for child in node.children().filter(|c| c.is_element()) {
        match child.tag_name().name() {
            "box" => {
                let size = parse_vec3_attr(child.attribute("size"), [0.1, 0.1, 0.1])?;
                return Ok(Some(RawShape::Box(size)));
            }
            "cylinder" => {
                let radius = parse_f64_attr(child.attribute("radius"), 0.05)?;
                let length = parse_f64_attr(child.attribute("length"), 0.2)?;
                return Ok(Some(RawShape::Cylinder { radius, length }));
            }
            "sphere" => {
                let radius = parse_f64_attr(child.attribute("radius"), 0.05)?;
                return Ok(Some(RawShape::Sphere { radius }));
            }
            "mesh" => {
                let filename = child.attribute("filename").unwrap_or("").to_owned();
                let scale = parse_vec3_attr(child.attribute("scale"), [1.0, 1.0, 1.0])?;
                return Ok(Some(RawShape::Mesh { filename, scale }));
            }
            _ => {}
        }
    }
    Ok(None)
}

fn parse_inertial(node: roxmltree::Node<'_, '_>) -> Result<LinkInertia, InterchangeError> {
    let origin = parse_origin(node.children().find(|c| c.has_tag_name("origin")))?;
    let mass = node
        .children()
        .find(|c| c.has_tag_name("mass"))
        .map(|m| parse_f64_attr(m.attribute("value"), 1.0))
        .transpose()?
        .unwrap_or(1.0);
    let mut i_local = [[0.01, 0.0, 0.0], [0.0, 0.01, 0.0], [0.0, 0.0, 0.01]];
    if let Some(in_node) = node.children().find(|c| c.has_tag_name("inertia")) {
        let ixx = parse_f64_attr(in_node.attribute("ixx"), 0.01)?;
        let ixy = parse_f64_attr(in_node.attribute("ixy"), 0.0)?;
        let ixz = parse_f64_attr(in_node.attribute("ixz"), 0.0)?;
        let iyy = parse_f64_attr(in_node.attribute("iyy"), 0.01)?;
        let iyz = parse_f64_attr(in_node.attribute("iyz"), 0.0)?;
        let izz = parse_f64_attr(in_node.attribute("izz"), 0.01)?;
        i_local = [[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]];
    }
    // Rotate inertia tensor from inertial frame into link frame: I_link = R * I_local * R^T.
    let basis = origin.rot.to_basis();
    let r = [
        [basis[0][0], basis[1][0], basis[2][0]],
        [basis[0][1], basis[1][1], basis[2][1]],
        [basis[0][2], basis[1][2], basis[2][2]],
    ];
    let mut tmp = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            tmp[i][j] = r[i][0] * i_local[0][j] + r[i][1] * i_local[1][j] + r[i][2] * i_local[2][j];
        }
    }
    let mut rotated = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            rotated[i][j] = tmp[i][0] * r[j][0] + tmp[i][1] * r[j][1] + tmp[i][2] * r[j][2];
        }
    }
    Ok(LinkInertia {
        mass: mass.max(0.0),
        com: origin.trans,
        inertia: rotated,
    })
}

fn shape_to_geo(shape: &RawShape) -> Result<GeoTable, InterchangeError> {
    let geo = match shape {
        RawShape::Box(size) => seed_box(
            [size[0].max(1e-4), size[1].max(1e-4), size[2].max(1e-4)],
            [1, 1, 1],
        ),
        RawShape::Cylinder { radius, length } => {
            // URDF cylinders align with local Z; `seed_tube` aligns with Y, so rotate +90 deg X.
            let mut tube = seed_tube(
                radius.max(1e-4),
                radius.max(1e-4),
                length.max(1e-4),
                16,
                1,
                true,
            )
            .map_err(|e| err_invalid(format!("URDF cylinder geometry error: {e}")))?;
            let qx = Quat::from_axis_angle([1.0, 0.0, 0.0], std::f64::consts::FRAC_PI_2);
            for p in &mut tube.positions {
                *p = qx.rotate_vec(*p);
            }
            tube.compute_normals()
                .map_err(|e| err_invalid(format!("URDF cylinder normals error: {e}")))?;
            return Ok(tube);
        }
        RawShape::Sphere { radius } => seed_sphere(radius.max(1e-4), 2),
        RawShape::Mesh { scale, .. } => seed_box(
            [
                (0.1 * scale[0].abs()).max(1e-4),
                (0.1 * scale[1].abs()).max(1e-4),
                (0.1 * scale[2].abs()).max(1e-4),
            ],
            [1, 1, 1],
        ),
    };
    geo.map_err(|e| err_invalid(format!("URDF primitive geometry error: {e}")))
}

fn shape_to_collider(shape: &RawShape, origin: Se3) -> LinkCollider {
    let link_shape = match shape {
        RawShape::Box(size) => LinkShape::Box {
            half_extents: [
                0.5 * size[0].max(1e-4),
                0.5 * size[1].max(1e-4),
                0.5 * size[2].max(1e-4),
            ],
        },
        RawShape::Cylinder { radius, length } => LinkShape::Capsule {
            radius: radius.max(1e-4),
            length: length.max(1e-4),
        },
        RawShape::Sphere { radius } => LinkShape::Sphere {
            radius: radius.max(1e-4),
        },
        RawShape::Mesh { scale, .. } => LinkShape::Box {
            half_extents: [
                (0.05 * scale[0].abs()).max(1e-4),
                (0.05 * scale[1].abs()).max(1e-4),
                (0.05 * scale[2].abs()).max(1e-4),
            ],
        },
    };
    LinkCollider {
        shape: link_shape,
        local_pose: origin,
        friction: 0.5,
        restitution: 0.15,
    }
}

/// Parse a URDF XML string into a unified [`UrdfRobot`] (`Skeleton` + bound `GeoTable`).
pub fn read_urdf(xml: &str) -> Result<UrdfRobot, InterchangeError> {
    let doc = roxmltree::Document::parse(xml)
        .map_err(|e| err_invalid(format!("malformed URDF XML: {e}")))?;
    let root = doc.root_element();
    if root.tag_name().name() != "robot" {
        return Err(err_invalid(format!(
            "expected `<robot>` root element in URDF, found `<{}>`",
            root.tag_name().name()
        )));
    }
    let robot_name = root.attribute("name").unwrap_or("robot").to_owned();

    let mut links: BTreeMap<String, RawLink> = BTreeMap::new();
    let mut link_order: Vec<String> = Vec::new();
    let mut joints: Vec<RawJoint> = Vec::new();
    let mut mesh_refs: Vec<UrdfMeshRef> = Vec::new();
    let mut mimic_joints: Vec<UrdfMimicSpec> = Vec::new();
    let mut transmissions: Vec<UrdfTransmission> = Vec::new();

    for child in root.children().filter(|c| c.is_element()) {
        match child.tag_name().name() {
            "link" => {
                let name = child
                    .attribute("name")
                    .ok_or_else(|| err_invalid("URDF `<link>` missing `name` attribute"))?
                    .to_owned();
                let mut inertia = LinkInertia::default();
                let mut visuals = Vec::new();
                let mut colliders = Vec::new();

                for sub in child.children().filter(|c| c.is_element()) {
                    match sub.tag_name().name() {
                        "inertial" => {
                            inertia = parse_inertial(sub)?;
                        }
                        "visual" => {
                            let origin =
                                parse_origin(sub.children().find(|c| c.has_tag_name("origin")))?;
                            let color = sub
                                .children()
                                .find(|c| c.has_tag_name("material"))
                                .and_then(|m| m.children().find(|c| c.has_tag_name("color")))
                                .and_then(|c| c.attribute("rgba"))
                                .and_then(|rgba| {
                                    let vals: Vec<f64> = rgba
                                        .split_whitespace()
                                        .filter_map(|t| t.parse::<f64>().ok())
                                        .collect();
                                    (vals.len() >= 3).then_some([vals[0], vals[1], vals[2]])
                                });
                            if let Some(geom_node) =
                                sub.children().find(|c| c.has_tag_name("geometry"))
                                && let Some(shape) = parse_geometry(geom_node)?
                            {
                                if let RawShape::Mesh { filename, scale } = &shape {
                                    mesh_refs.push(UrdfMeshRef {
                                        link_name: name.clone(),
                                        is_collision: false,
                                        filename: filename.clone(),
                                        scale: *scale,
                                        origin,
                                    });
                                }
                                visuals.push(RawVisual {
                                    origin,
                                    shape,
                                    color,
                                });
                            }
                        }
                        "collision" => {
                            let origin =
                                parse_origin(sub.children().find(|c| c.has_tag_name("origin")))?;
                            if let Some(geom_node) =
                                sub.children().find(|c| c.has_tag_name("geometry"))
                                && let Some(shape) = parse_geometry(geom_node)?
                            {
                                if let RawShape::Mesh { filename, scale } = &shape {
                                    mesh_refs.push(UrdfMeshRef {
                                        link_name: name.clone(),
                                        is_collision: true,
                                        filename: filename.clone(),
                                        scale: *scale,
                                        origin,
                                    });
                                }
                                colliders.push(shape_to_collider(&shape, origin));
                            }
                        }
                        _ => {}
                    }
                }

                // Fallback: derive collider from first visual if no `<collision>` tag is given.
                if colliders.is_empty()
                    && let Some(first_vis) = visuals.first()
                {
                    colliders.push(shape_to_collider(&first_vis.shape, first_vis.origin));
                }

                link_order.push(name.clone());
                links.insert(
                    name.clone(),
                    RawLink {
                        name,
                        inertia,
                        visuals,
                        colliders,
                    },
                );
            }
            "joint" => {
                let name = child
                    .attribute("name")
                    .ok_or_else(|| err_invalid("URDF `<joint>` missing `name` attribute"))?
                    .to_owned();
                let kind_str = child.attribute("type").unwrap_or("fixed");
                let parent_link = child
                    .children()
                    .find(|c| c.has_tag_name("parent"))
                    .and_then(|n| n.attribute("link"))
                    .ok_or_else(|| {
                        err_invalid(format!("URDF joint `{name}` missing `<parent link=...>`"))
                    })?
                    .to_owned();
                let child_link = child
                    .children()
                    .find(|c| c.has_tag_name("child"))
                    .and_then(|n| n.attribute("link"))
                    .ok_or_else(|| {
                        err_invalid(format!("URDF joint `{name}` missing `<child link=...>`"))
                    })?
                    .to_owned();
                let origin = parse_origin(child.children().find(|c| c.has_tag_name("origin")))?;
                let axis = child
                    .children()
                    .find(|c| c.has_tag_name("axis"))
                    .map(|n| parse_vec3_attr(n.attribute("xyz"), [1.0, 0.0, 0.0]))
                    .transpose()?
                    .unwrap_or([1.0, 0.0, 0.0]);
                let joint_type = match kind_str {
                    "fixed" => JointType::Fixed,
                    "revolute" => JointType::Revolute { axis },
                    "continuous" => JointType::Continuous { axis },
                    "prismatic" => JointType::Prismatic { axis },
                    "spherical" | "ball" => JointType::Spherical,
                    "planar" => JointType::Planar { normal: axis },
                    "floating" | "free" => JointType::Free,
                    other => {
                        return Err(err_invalid(format!(
                            "unsupported URDF joint type `{other}` on joint `{name}`"
                        )));
                    }
                };
                let mut limits = child
                    .children()
                    .find(|c| c.has_tag_name("limit"))
                    .map(|lim| -> Result<JointLimits, InterchangeError> {
                        Ok(JointLimits {
                            lower: parse_f64_attr(lim.attribute("lower"), -std::f64::consts::PI)?,
                            upper: parse_f64_attr(lim.attribute("upper"), std::f64::consts::PI)?,
                            effort: parse_f64_attr(lim.attribute("effort"), 100.0)?,
                            velocity: parse_f64_attr(lim.attribute("velocity"), 10.0)?,
                            damping: 0.0,
                            friction: 0.0,
                        })
                    })
                    .transpose()?;
                if let Some(dyn_node) = child.children().find(|c| c.has_tag_name("dynamics")) {
                    let damping = parse_f64_attr(dyn_node.attribute("damping"), 0.0)?;
                    let friction = parse_f64_attr(dyn_node.attribute("friction"), 0.0)?;
                    let entry = limits.get_or_insert_with(JointLimits::default);
                    entry.damping = damping;
                    entry.friction = friction;
                }
                if let Some(mimic_node) = child.children().find(|c| c.has_tag_name("mimic"))
                    && let Some(target_joint) = mimic_node.attribute("joint")
                {
                    mimic_joints.push(UrdfMimicSpec {
                        joint_name: name.clone(),
                        target_joint: target_joint.to_owned(),
                        multiplier: parse_f64_attr(mimic_node.attribute("multiplier"), 1.0)?,
                        offset: parse_f64_attr(mimic_node.attribute("offset"), 0.0)?,
                    });
                }
                joints.push(RawJoint {
                    name,
                    parent_link,
                    child_link,
                    origin,
                    joint_type,
                    limits,
                });
            }
            "transmission" => {
                let tx_name = child.attribute("name").unwrap_or("transmission").to_owned();
                let joint_name = child
                    .children()
                    .find(|c| c.has_tag_name("joint"))
                    .and_then(|j| j.attribute("name"))
                    .unwrap_or("")
                    .to_owned();
                let act = child.children().find(|c| c.has_tag_name("actuator"));
                let gear_ratio = act
                    .and_then(|a| a.children().find(|c| c.has_tag_name("mechanicalReduction")))
                    .and_then(|n| n.text())
                    .map(|t| parse_f64_attr(Some(t), 1.0))
                    .transpose()?
                    .unwrap_or(1.0);
                let armature = act
                    .and_then(|a| a.children().find(|c| c.has_tag_name("armature")))
                    .and_then(|n| n.text())
                    .map(|t| parse_f64_attr(Some(t), 0.0))
                    .transpose()?
                    .unwrap_or(0.0);
                if !joint_name.is_empty() {
                    transmissions.push(UrdfTransmission {
                        name: tx_name,
                        joint_name,
                        gear_ratio,
                        armature,
                    });
                }
            }
            _ => {}
        }
    }

    if links.is_empty() {
        return Err(err_invalid("URDF `<robot>` contains no `<link>` elements"));
    }

    // Build parent -> children adjacency and identify root links (those never named as child_link).
    let mut incoming: BTreeMap<String, usize> = BTreeMap::new();
    let mut children_of: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (ji, j) in joints.iter().enumerate() {
        if !links.contains_key(&j.parent_link) {
            return Err(err_invalid(format!(
                "URDF joint `{}` references unknown parent link `{}`",
                j.name, j.parent_link
            )));
        }
        if !links.contains_key(&j.child_link) {
            return Err(err_invalid(format!(
                "URDF joint `{}` references unknown child link `{}`",
                j.name, j.child_link
            )));
        }
        if incoming.insert(j.child_link.clone(), ji).is_some() {
            return Err(err_invalid(format!(
                "URDF link `{}` has multiple parent joints (closed loop not supported as tree)",
                j.child_link
            )));
        }
        children_of
            .entry(j.parent_link.clone())
            .or_default()
            .push(ji);
    }

    // BFS topological ordering so every parent strictly precedes its children.
    let mut queue: VecDeque<String> = VecDeque::new();
    for name in &link_order {
        if !incoming.contains_key(name) {
            queue.push_back(name.clone());
        }
    }
    if queue.is_empty() {
        return Err(err_invalid(
            "URDF kinematic graph contains a cycle and has no root link",
        ));
    }

    let mut skel = Skeleton::new(&robot_name);
    let mut link_to_joint_idx: BTreeMap<String, usize> = BTreeMap::new();
    let mut ordered_links: Vec<String> = Vec::with_capacity(links.len());

    while let Some(link_name) = queue.pop_front() {
        let Some(raw_link) = links.get(&link_name) else {
            continue;
        };
        let (joint_name, parent_idx, rest_local, joint_type, limits) =
            if let Some(&ji) = incoming.get(&link_name) {
                let rj = &joints[ji];
                let p_idx = link_to_joint_idx.get(&rj.parent_link).copied();
                (rj.name.clone(), p_idx, rj.origin, rj.joint_type, rj.limits)
            } else {
                (
                    raw_link.name.clone(),
                    None,
                    Se3::IDENTITY,
                    JointType::Fixed,
                    None,
                )
            };

        let first_col = raw_link.colliders.first().copied();
        let extra_colliders = if raw_link.colliders.len() > 1 {
            raw_link.colliders[1..].to_vec()
        } else {
            Vec::new()
        };

        let idx = skel
            .add_joint(JointSpec {
                name: joint_name,
                parent: parent_idx,
                rest_local,
                joint_type,
                limits,
                inertia: raw_link.inertia,
                collider: first_col,
                extra_colliders,
            })
            .map_err(|e| err_invalid(format!("failed to build URDF skeleton: {e}")))?;

        link_to_joint_idx.insert(link_name.clone(), idx);
        ordered_links.push(link_name.clone());

        if let Some(child_joints) = children_of.get(&link_name) {
            for &cji in child_joints {
                queue.push_back(joints[cji].child_link.clone());
            }
        }
    }

    if ordered_links.len() != links.len() {
        return Err(err_invalid(
            "URDF kinematic graph contains unreachable cycle(s)",
        ));
    }

    // Build merged rest-pose visual GeoTable bound via `"joint_index"`.
    let rest_poses = skel.rest_world_poses();
    let mut pieces: Vec<GeoTable> = Vec::new();
    for (idx, link_name) in ordered_links.iter().enumerate() {
        let Some(raw_link) = links.get(link_name) else {
            continue;
        };
        let link_pose = rest_poses[idx];
        for vis in &raw_link.visuals {
            let mut g = shape_to_geo(&vis.shape)?;
            let world_pose = link_pose.compose(&vis.origin);
            for p in &mut g.positions {
                *p = world_pose.apply_point(*p);
            }
            g.compute_normals()
                .map_err(|e| err_invalid(format!("URDF visual normals error: {e}")))?;
            let n_pts = g.point_count();
            let n_prims = g.prim_count();
            g.set_point_attr("joint_index", AttrColumn::Int(vec![idx as i64; n_pts]))
                .map_err(|e| err_invalid(format!("URDF joint_index attr error: {e}")))?;
            g.set_prim_attr("link_index", AttrColumn::Int(vec![idx as i64; n_prims]))
                .map_err(|e| err_invalid(format!("URDF link_index attr error: {e}")))?;
            if let Some(rgb) = vis.color {
                g.set_point_attr("Cd", AttrColumn::Vec3(vec![rgb; n_pts]))
                    .map_err(|e| err_invalid(format!("URDF color attr error: {e}")))?;
            }
            pieces.push(g);
        }
    }

    let visual_geo = if pieces.is_empty() {
        GeoTable::new()
    } else {
        let refs: Vec<&GeoTable> = pieces.iter().collect();
        merge(&refs).map_err(|e| err_invalid(format!("failed merging URDF visuals: {e}")))?
    };

    Ok(UrdfRobot {
        name: robot_name,
        skeleton: skel,
        visual_geo,
        mesh_refs,
        mimic_joints,
        transmissions,
    })
}

/// Load a URDF XML file from disk into a [`UrdfRobot`].
pub fn read_urdf_file(path: &Path) -> Result<UrdfRobot, InterchangeError> {
    crate::validate_path(path, "urdfPath")?;
    let text = std::fs::read_to_string(path).map_err(|e| {
        InterchangeError::new(
            InterchangeCode::IoFailed,
            format!("could not read URDF {}: {e}", path.display()),
        )
    })?;
    read_urdf(&text)
}

#[cfg(test)]
mod tests {
    use super::*;

    const TWO_LINK_URDF: &str = r#"<?xml version="1.0"?>
<robot name="two_link_arm">
  <link name="base_link">
    <inertial>
      <mass value="5.0"/>
      <inertia ixx="0.1" ixy="0" ixz="0" iyy="0.1" iyz="0" izz="0.1"/>
    </inertial>
    <visual>
      <geometry><box size="0.3 0.3 0.1"/></geometry>
      <material name="grey"><color rgba="0.5 0.5 0.5 1.0"/></material>
    </visual>
  </link>
  <link name="upper_arm">
    <inertial>
      <origin xyz="0.5 0 0" rpy="0 0 0"/>
      <mass value="2.0"/>
      <inertia ixx="0.02" ixy="0" ixz="0" iyy="0.15" iyz="0" izz="0.15"/>
    </inertial>
    <visual>
      <origin xyz="0.5 0 0" rpy="0 0 0"/>
      <geometry><box size="1.0 0.08 0.08"/></geometry>
      <material name="blue"><color rgba="0.1 0.4 0.8 1.0"/></material>
    </visual>
  </link>
  <link name="forearm">
    <inertial>
      <origin xyz="0.4 0 0" rpy="0 0 0"/>
      <mass value="1.2"/>
      <inertia ixx="0.01" ixy="0" ixz="0" iyy="0.08" iyz="0" izz="0.08"/>
    </inertial>
    <visual>
      <origin xyz="0.4 0 0" rpy="0 0 0"/>
      <geometry><cylinder radius="0.04" length="0.8"/></geometry>
    </visual>
    <collision>
      <origin xyz="0.4 0 0" rpy="0 0 0"/>
      <geometry><sphere radius="0.06"/></geometry>
    </collision>
  </link>
  <joint name="shoulder" type="revolute">
    <parent link="base_link"/>
    <child link="upper_arm"/>
    <origin xyz="0 0 0.1" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="-3.14159" upper="3.14159" effort="50" velocity="4"/>
    <dynamics damping="0.2" friction="0.05"/>
  </joint>
  <joint name="elbow" type="revolute">
    <parent link="upper_arm"/>
    <child link="forearm"/>
    <origin xyz="1.0 0 0" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="-2.5" upper="2.5" effort="30" velocity="5"/>
  </joint>
</robot>
"#;

    #[test]
    fn urdf_parses_skeleton_inertia_colliders_and_bound_geo() {
        let robot = read_urdf(TWO_LINK_URDF).unwrap();
        assert_eq!(robot.name, "two_link_arm");
        assert_eq!(robot.skeleton.joints.len(), 3);
        assert_eq!(robot.skeleton.dof_count(), 2);
        assert_eq!(robot.skeleton.joints[0].name, "base_link");
        assert_eq!(robot.skeleton.joints[1].name, "shoulder");
        assert_eq!(robot.skeleton.joints[2].name, "elbow");
        assert_eq!(robot.skeleton.joints[1].parent, Some(0));
        assert_eq!(robot.skeleton.joints[2].parent, Some(1));
        assert!((robot.skeleton.joints[1].inertia.mass - 2.0).abs() < 1e-12);
        assert!(matches!(
            robot.skeleton.joints[2].collider.map(|c| c.shape),
            Some(LinkShape::Sphere { radius }) if (radius - 0.06).abs() < 1e-9
        ));
        assert!(robot.visual_geo.point_count() > 20);

        // Articulating shoulder by +90 deg around Z moves forearm vertices into +Y.
        let posed = robot
            .skeleton
            .skin_geo_dqs(&robot.visual_geo, &[std::f64::consts::FRAC_PI_2, 0.0])
            .unwrap();
        let max_y = posed
            .positions
            .iter()
            .map(|p| p[1])
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(max_y > 1.3, "expected arm rotated to +Y, got max_y={max_y}");
    }

    #[test]
    fn urdf_supports_floating_planar_multicollision_mesh_mimic_transmission() {
        let xml = r#"<robot name="mobile_manip">
  <link name="world"/>
  <link name="chassis">
    <collision><geometry><box size="0.5 0.3 0.2"/></geometry></collision>
    <collision><origin xyz="0.25 0 0"/><geometry><sphere radius="0.08"/></geometry></collision>
    <visual><geometry><mesh filename="package://bot/chassis.obj" scale="1 1 1"/></geometry></visual>
  </link>
  <link name="slider"/>
  <link name="finger_l"/>
  <link name="finger_r"/>
  <joint name="base_free" type="floating"><parent link="world"/><child link="chassis"/></joint>
  <joint name="tray" type="planar"><parent link="chassis"/><child link="slider"/><axis xyz="0 1 0"/></joint>
  <joint name="grip_l" type="prismatic"><parent link="slider"/><child link="finger_l"/><axis xyz="1 0 0"/></joint>
  <joint name="grip_r" type="prismatic">
    <parent link="slider"/><child link="finger_r"/><axis xyz="1 0 0"/>
    <mimic joint="grip_l" multiplier="-1.0" offset="0.0"/>
  </joint>
  <transmission name="grip_tx">
    <joint name="grip_l"/>
    <actuator name="grip_motor"><mechanicalReduction>12.5</mechanicalReduction><armature>0.03</armature></actuator>
  </transmission>
</robot>"#;
        let r = read_urdf(xml).unwrap();
        assert_eq!(r.skeleton.dof_count(), 6 + 3 + 1 + 1);
        assert_eq!(r.skeleton.joints[1].joint_type, JointType::Free);
        assert_eq!(r.skeleton.joints[1].extra_colliders.len(), 1);
        assert!(matches!(
            r.skeleton.joints[2].joint_type,
            JointType::Planar { .. }
        ));
        assert_eq!(r.mesh_refs.len(), 1);
        assert_eq!(r.mesh_refs[0].filename, "package://bot/chassis.obj");
        assert_eq!(r.mimic_joints.len(), 1);
        assert!((r.mimic_joints[0].multiplier + 1.0).abs() < 1e-12);
        assert_eq!(r.transmissions.len(), 1);
        assert!((r.transmissions[0].gear_ratio - 12.5).abs() < 1e-12);
        assert!((r.transmissions[0].armature - 0.03).abs() < 1e-12);
    }
}
