//! Unified $SE(3)$ articulated skeleton, kinematics (FK / FABRIK / DLS-FBIK), motion retargeting,
//! and PGA Dual-Quaternion Skinning (DQS) shared by film rigging (KineFX / `UsdSkel` / Active
//! Ragdoll) and robotics (URDF / Featherstone ABA).
//!
//! A [`Skeleton`] is a rooted forest of rigid links in topological pre-order (`parent < index`)
//! whose configuration space is $Q = \prod_i G_i$, where each joint $i$ lives on a Lie subgroup
//! $G_i \subset SE(3)$:
//! - [`JointType::Fixed`]: 0 DOF (identity).
//! - [`JointType::Revolute`] / [`JointType::Continuous`]: 1 DOF on $SO(2) \subset SO(3)$ about a
//!   unit axis $a \in \mathbb{R}^3$.
//! - [`JointType::Prismatic`]: 1 DOF on $\mathbb{R} \subset \mathbb{R}^3$ along a unit axis $a$.
//! - [`JointType::Spherical`]: 3 DOF on $SO(3)$ parameterized by exponential coordinates
//!   $\omega \in \mathfrak{so}(3)$ via [`Quat::exp`].
//!
//! Skinning reuses [`Motor`] (the even subalgebra $\mathbb{R}_{3,0,1}^+$ of 3D PGA) directly so
//! blended vertex transforms stay exact $SE(3)$ isometries without candy-wrapper collapse.

use serde::{Deserialize, Serialize};

use crate::geo::{AttrColumn, GeoError, GeoTable};
use crate::lie::{Motor, Quat, Se3};

/// Local geometric collider proxy attached to a skeleton link (shared with URDF & ABA contact).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "shape", rename_all = "snake_case")]
pub enum LinkShape {
    Sphere { radius: f64 },
    Box { half_extents: [f64; 3] },
    Capsule { radius: f64, length: f64 },
}

/// Link collider proxy placed in the link's local frame.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LinkCollider {
    pub shape: LinkShape,
    #[serde(default)]
    pub local_pose: Se3,
    #[serde(default = "default_friction")]
    pub friction: f64,
    #[serde(default = "default_restitution")]
    pub restitution: f64,
}

fn default_friction() -> f64 {
    0.5
}

fn default_restitution() -> f64 {
    0.15
}

/// Rigid-body mass and rotational inertia tensor about the link's center of mass in link frame.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LinkInertia {
    /// Link mass in kg (`<= 0` denotes a massless kinematic link).
    pub mass: f64,
    /// Center of mass position in the link's local frame.
    #[serde(default)]
    pub com: [f64; 3],
    /// Symmetric 3×3 rotational inertia matrix about `com`, expressed in the link's local frame.
    pub inertia: [[f64; 3]; 3],
}

impl Default for LinkInertia {
    fn default() -> Self {
        Self::from_sphere(1.0, 0.1)
    }
}

impl LinkInertia {
    /// Uniform solid sphere of `mass` and `radius` centered at the origin.
    pub fn from_sphere(mass: f64, radius: f64) -> Self {
        let m = mass.max(1e-6);
        let r = radius.max(1e-4);
        let i = 0.4 * m * r * r;
        Self {
            mass: m,
            com: [0.0; 3],
            inertia: [[i, 0.0, 0.0], [0.0, i, 0.0], [0.0, 0.0, i]],
        }
    }

    /// Uniform solid box of `mass` and full dimensions `[sx, sy, sz]` centered at `com`.
    pub fn from_box(mass: f64, size: [f64; 3], com: [f64; 3]) -> Self {
        let m = mass.max(1e-6);
        let sx = size[0].max(1e-4);
        let sy = size[1].max(1e-4);
        let sz = size[2].max(1e-4);
        let ix = m * (sy * sy + sz * sz) / 12.0;
        let iy = m * (sx * sx + sz * sz) / 12.0;
        let iz = m * (sx * sx + sy * sy) / 12.0;
        Self {
            mass: m,
            com,
            inertia: [[ix, 0.0, 0.0], [0.0, iy, 0.0], [0.0, 0.0, iz]],
        }
    }

    /// Uniform solid cylinder aligned along the local Z axis (URDF convention) of `mass`,
    /// `radius`, and `length`, centered at `com`.
    pub fn from_cylinder_z(mass: f64, radius: f64, length: f64, com: [f64; 3]) -> Self {
        let m = mass.max(1e-6);
        let r = radius.max(1e-4);
        let l = length.max(1e-4);
        let i_xy = m * (3.0 * r * r + l * l) / 12.0;
        let i_z = 0.5 * m * r * r;
        Self {
            mass: m,
            com,
            inertia: [[i_xy, 0.0, 0.0], [0.0, i_xy, 0.0], [0.0, 0.0, i_z]],
        }
    }

    /// Uniform solid rod/capsule aligned along the local Y axis (common character-bone convention).
    pub fn from_capsule_y(mass: f64, radius: f64, length: f64, com: [f64; 3]) -> Self {
        let m = mass.max(1e-6);
        let r = radius.max(1e-4);
        let l = length.max(1e-4);
        let i_xz = m * (3.0 * r * r + l * l) / 12.0;
        let i_y = 0.5 * m * r * r;
        Self {
            mass: m,
            com,
            inertia: [[i_xz, 0.0, 0.0], [0.0, i_y, 0.0], [0.0, 0.0, i_xz]],
        }
    }
}

/// Kinematic degree-of-freedom type for a joint in a [`Skeleton`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum JointType {
    /// 0-DOF rigid attachment.
    #[default]
    Fixed,
    /// 1-DOF hinge rotation about `axis` (with optional finite limits).
    Revolute { axis: [f64; 3] },
    /// 1-DOF unlimited rotation about `axis`.
    Continuous { axis: [f64; 3] },
    /// 1-DOF linear slider along `axis`.
    Prismatic { axis: [f64; 3] },
    /// 3-DOF ball-and-socket rotation in $SO(3)$ (exponential coordinates `[wx, wy, wz]`).
    Spherical,
    /// 3-DOF planar motion in the plane orthogonal to `normal`: `[theta, tx, ty]` in the
    /// right-handed basis `(n, e1, e2) = JointType::planar_basis(normal)`.
    Planar { normal: [f64; 3] },
    /// 6-DOF floating base in $SE(3)$: `[wx, wy, wz, px, py, pz]` (rotation `exp(w)`, translation `p`).
    Free,
}

impl JointType {
    /// Right-handed orthonormal basis `(normal, e1, e2)` for a [`Self::Planar`] joint.
    #[inline]
    pub fn planar_basis(normal: [f64; 3]) -> ([f64; 3], [f64; 3], [f64; 3]) {
        let (e1, e2, n) = crate::bvh::orthonormal_basis_duff(normal);
        (n, e1, e2)
    }

    /// Number of generalized coordinates $n_i$ owned by this joint.
    #[inline]
    pub const fn dof_count(self) -> usize {
        match self {
            Self::Fixed => 0,
            Self::Revolute { .. } | Self::Continuous { .. } | Self::Prismatic { .. } => 1,
            Self::Spherical | Self::Planar { .. } => 3,
            Self::Free => 6,
        }
    }

    /// Unit axis for 1-DOF joints (returns `[0, 0, 1]` for degenerate/zero axes).
    #[inline]
    pub fn unit_axis(self) -> Option<[f64; 3]> {
        let raw = match self {
            Self::Revolute { axis } | Self::Continuous { axis } | Self::Prismatic { axis } => axis,
            Self::Fixed | Self::Spherical | Self::Planar { .. } | Self::Free => return None,
        };
        Some(normalize_or(raw, [0.0, 0.0, 1.0]))
    }

    /// Local joint motion transform $X_J(q_i) \in SE(3)$ for generalized coordinate slice `q_slice`.
    pub fn local_motion(self, q_slice: &[f64]) -> Se3 {
        let q = |i: usize| q_slice.get(i).copied().unwrap_or(0.0);
        match self {
            Self::Fixed => Se3::IDENTITY,
            Self::Revolute { axis } | Self::Continuous { axis } => {
                let u = normalize_or(axis, [0.0, 0.0, 1.0]);
                Se3::new(Quat::from_axis_angle(u, q(0)), [0.0; 3])
            }
            Self::Prismatic { axis } => {
                let u = normalize_or(axis, [0.0, 0.0, 1.0]);
                Se3::from_translation(mul3(u, q(0)))
            }
            Self::Spherical => Se3::new(Quat::exp([q(0), q(1), q(2)]), [0.0; 3]),
            Self::Planar { normal } => {
                let (n, e1, e2) = Self::planar_basis(normal);
                Se3::new(
                    Quat::from_axis_angle(n, q(0)),
                    add3(mul3(e1, q(1)), mul3(e2, q(2))),
                )
            }
            Self::Free => Se3::new(Quat::exp([q(0), q(1), q(2)]), [q(3), q(4), q(5)]),
        }
    }
}

/// Joint motion limits, effort cap, and passive friction/damping parameters.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct JointLimits {
    /// Lower position bound (radians for revolute/spherical cone radius, meters for prismatic).
    pub lower: f64,
    /// Upper position bound.
    pub upper: f64,
    /// Maximum actuator torque/force magnitude (`<= 0` = unbounded).
    #[serde(default)]
    pub effort: f64,
    /// Maximum joint speed magnitude (`<= 0` = unbounded).
    #[serde(default)]
    pub velocity: f64,
    /// Passive viscous joint damping ($N\cdot m\cdot s/\text{rad}$ or $N\cdot s/m$).
    #[serde(default)]
    pub damping: f64,
    /// Passive dry Coulomb joint friction torque/force.
    #[serde(default)]
    pub friction: f64,
}

impl Default for JointLimits {
    fn default() -> Self {
        Self {
            lower: -std::f64::consts::PI,
            upper: std::f64::consts::PI,
            effort: 100.0,
            velocity: 10.0,
            damping: 0.05,
            friction: 0.0,
        }
    }
}

/// One joint/link node in a unified [`Skeleton`] tree.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct JointSpec {
    pub name: String,
    /// Parent joint index (`None` for root links). Must satisfy `parent < self_index`.
    pub parent: Option<usize>,
    /// Static parent-to-joint rest transform $X_{T,i} \in SE(3)$.
    #[serde(default)]
    pub rest_local: Se3,
    pub joint_type: JointType,
    #[serde(default)]
    pub limits: Option<JointLimits>,
    #[serde(default)]
    pub inertia: LinkInertia,
    #[serde(default)]
    pub collider: Option<LinkCollider>,
    /// Additional compound link colliders (e.g. multi-`<collision>` URDF or multi-`<geom>` MJCF links).
    #[serde(default)]
    pub extra_colliders: Vec<LinkCollider>,
}

impl JointSpec {
    /// Iterate over every collider attached to this link (`collider` followed by `extra_colliders`).
    #[inline]
    pub fn all_colliders(&self) -> impl Iterator<Item = LinkCollider> + '_ {
        self.collider
            .into_iter()
            .chain(self.extra_colliders.iter().copied())
    }
}

/// Unified $SE(3)$ kinematic & dynamic tree shared by KineFX/`UsdSkel` rigging and URDF/ABA robotics.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Skeleton {
    pub name: String,
    pub joints: Vec<JointSpec>,
}

/// One end-effector pose/position objective for Full-Body IK ([`Skeleton::solve_ik_dls`]).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct IkTarget {
    pub joint: usize,
    pub target_pose: Se3,
    /// Weight on 3D position error (meters).
    pub position_weight: f64,
    /// Weight on 3D orientation error (radians; `0.0` for position-only target).
    pub rotation_weight: f64,
}

/// Convergence summary returned by [`Skeleton::solve_ik_fabrik`] and [`Skeleton::solve_ik_dls`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct IkReport {
    pub iterations: usize,
    pub position_error: f64,
    pub orientation_error: f64,
    pub converged: bool,
}

/// Joint correspondence entry for cross-skeleton motion retargeting ([`retarget_pose`]).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetargetPair {
    pub source_joint: String,
    pub target_joint: String,
}

impl Skeleton {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            joints: Vec::new(),
        }
    }

    /// Append a joint to the skeleton, returning its index.
    pub fn add_joint(&mut self, joint: JointSpec) -> Result<usize, GeoError> {
        let idx = self.joints.len();
        if let Some(parent) = joint.parent
            && parent >= idx
        {
            return Err(GeoError::InvalidParameter {
                op: "Skeleton::add_joint",
                reason: format!(
                    "joint `{}` parent index {parent} must precede joint index {idx}",
                    joint.name
                ),
            });
        }
        self.joints.push(joint);
        Ok(idx)
    }

    /// Validate topological pre-order (`parent < index`), finite transforms, and valid limits.
    pub fn validate(&self) -> Result<(), GeoError> {
        for (i, j) in self.joints.iter().enumerate() {
            if let Some(p) = j.parent
                && p >= i
            {
                return Err(GeoError::InvalidParameter {
                    op: "Skeleton::validate",
                    reason: format!("joint {i} (`{}`) has non-preceding parent {p}", j.name),
                });
            }
            if let Some(lim) = j.limits
                && lim.lower > lim.upper
            {
                return Err(GeoError::InvalidParameter {
                    op: "Skeleton::validate",
                    reason: format!(
                        "joint `{}` has lower limit {} > upper limit {}",
                        j.name, lim.lower, lim.upper
                    ),
                });
            }
            if !j.inertia.mass.is_finite() || j.inertia.mass < 0.0 {
                return Err(GeoError::InvalidParameter {
                    op: "Skeleton::validate",
                    reason: format!("joint `{}` has invalid mass {}", j.name, j.inertia.mass),
                });
            }
        }
        Ok(())
    }

    /// Total number of generalized coordinates across all joints.
    pub fn dof_count(&self) -> usize {
        self.joints.iter().map(|j| j.joint_type.dof_count()).sum()
    }

    /// Starting index of joint `joint_idx`'s coordinates in the flat `q` vector.
    pub fn dof_offset(&self, joint_idx: usize) -> usize {
        self.joints
            .iter()
            .take(joint_idx)
            .map(|j| j.joint_type.dof_count())
            .sum()
    }

    /// Look up a joint index by name.
    pub fn find_joint(&self, name: &str) -> Option<usize> {
        self.joints.iter().position(|j| j.name == name)
    }

    /// Return a zero-initialized generalized coordinate vector of length [`Self::dof_count`].
    pub fn zero_q(&self) -> Vec<f64> {
        vec![0.0; self.dof_count()]
    }

    /// Clamp a generalized coordinate vector in-place to each joint's declared [`JointLimits`].
    pub fn clamp_q(&self, q: &mut [f64]) {
        let mut off = 0usize;
        for j in &self.joints {
            let n = j.joint_type.dof_count();
            if off + n > q.len() {
                break;
            }
            if let Some(lim) = j.limits {
                match j.joint_type {
                    JointType::Revolute { .. } | JointType::Prismatic { .. } => {
                        q[off] = q[off].clamp(lim.lower, lim.upper);
                    }
                    JointType::Spherical => {
                        // Interpret `upper > 0` as maximum swing/twist rotation angle (rad).
                        let max_ang = lim.upper.max(0.0);
                        if max_ang > 0.0 {
                            let w = [q[off], q[off + 1], q[off + 2]];
                            let norm = (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]).sqrt();
                            if norm > max_ang && norm > 1e-12 {
                                let s = max_ang / norm;
                                q[off] *= s;
                                q[off + 1] *= s;
                                q[off + 2] *= s;
                            }
                        }
                    }
                    JointType::Fixed
                    | JointType::Continuous { .. }
                    | JointType::Planar { .. }
                    | JointType::Free => {}
                }
            }
            off += n;
        }
    }

    /// Compute world-space rest poses (`q = 0`) for every joint.
    pub fn rest_world_poses(&self) -> Vec<Se3> {
        let mut out = vec![Se3::IDENTITY; self.joints.len()];
        self.forward_kinematics_into(&[], &mut out);
        out
    }

    /// Compute world-space joint poses $X_i(q) \in SE(3)$ via Forward Kinematics.
    pub fn forward_kinematics(&self, q: &[f64]) -> Vec<Se3> {
        let mut out = vec![Se3::IDENTITY; self.joints.len()];
        self.forward_kinematics_into(q, &mut out);
        out
    }

    /// Allocation-free Forward Kinematics into caller-provided `world_out` buffer.
    pub fn forward_kinematics_into(&self, q: &[f64], world_out: &mut [Se3]) {
        let mut off = 0usize;
        for (i, j) in self.joints.iter().enumerate() {
            let n = j.joint_type.dof_count();
            let q_slice = if off + n <= q.len() {
                &q[off..off + n]
            } else {
                &[]
            };
            off += n;
            let x_j = j.joint_type.local_motion(q_slice);
            let local = j.rest_local.compose(&x_j);
            let world = match j.parent.and_then(|p| world_out.get(p).copied()) {
                Some(parent_pose) => parent_pose.compose(&local),
                None => local,
            };
            if let Some(slot) = world_out.get_mut(i) {
                *slot = world;
            }
        }
    }

    /// Compute per-joint skinning delta PGA [`Motor`]s $M_j = \mathrm{Motor}(X_j(q) X_{j,\mathrm{rest}}^{-1})$.
    pub fn skinning_motors(&self, q: &[f64]) -> Vec<Motor> {
        let rest = self.rest_world_poses();
        let posed = self.forward_kinematics(q);
        posed
            .iter()
            .zip(rest.iter())
            .map(|(cur, bind)| Motor::from_se3(&cur.compose(&bind.inverse())))
            .collect()
    }

    /// Deform a bound [`GeoTable`] via Plücker-renormalized PGA Dual-Quaternion Skinning (DQS).
    ///
    /// Supports two binding conventions:
    /// 1. Smooth multi-bone skinning via point attributes `"bone_indices"` (`Vec4`, 4 bone indices)
    ///    and `"bone_weights"` (`Vec4`, 4 weights).
    /// 2. Rigid per-link binding via point attribute `"joint_index"` (`Int`, used by URDF link
    ///    geometries).
    pub fn skin_geo_dqs(&self, rest_geo: &GeoTable, q: &[f64]) -> Result<GeoTable, GeoError> {
        let motors = self.skinning_motors(q);
        let mut out = rest_geo.clone();
        if motors.is_empty() || out.point_count() == 0 {
            return Ok(out);
        }

        let bone_indices = match rest_geo.point_attrs.get("bone_indices") {
            Some(AttrColumn::Vec4(v)) => Some(v),
            _ => None,
        };
        let bone_weights = match rest_geo.point_attrs.get("bone_weights") {
            Some(AttrColumn::Vec4(v)) => Some(v),
            _ => None,
        };
        let rigid_joint = match rest_geo.point_attrs.get("joint_index") {
            Some(AttrColumn::Int(v)) => Some(v),
            _ => None,
        };
        let has_point_normals = matches!(out.point_attrs.get("N"), Some(AttrColumn::Vec3(_)));
        let mut new_normals = if has_point_normals {
            if let Some(AttrColumn::Vec3(n)) = rest_geo.point_attrs.get("N") {
                n.clone()
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };

        for pt in 0..out.point_count() {
            let p = rest_geo.positions[pt];
            let n = if has_point_normals {
                new_normals[pt]
            } else {
                [0.0, 1.0, 0.0]
            };

            let blended = if let (Some(idxs), Some(wgts)) = (bone_indices, bone_weights) {
                let mut weighted = [(Motor::IDENTITY, 0.0f64); 4];
                let mut count = 0usize;
                for k in 0..4 {
                    let w = wgts[pt][k];
                    let ji = idxs[pt][k].round() as isize;
                    if w > 0.0 && ji >= 0 && (ji as usize) < motors.len() {
                        weighted[count] = (motors[ji as usize], w);
                        count += 1;
                    }
                }
                if count > 0 {
                    Motor::blend_normalized(&weighted[..count])
                } else {
                    Motor::IDENTITY
                }
            } else if let Some(j_col) = rigid_joint {
                let ji = j_col[pt];
                if ji >= 0 && (ji as usize) < motors.len() {
                    motors[ji as usize]
                } else {
                    Motor::IDENTITY
                }
            } else {
                Motor::IDENTITY
            };

            if let Some((p_new, n_new)) = blended.blend_apply(p, n) {
                out.positions[pt] = p_new;
                if has_point_normals {
                    new_normals[pt] = normalize_or(n_new, n);
                }
            }
        }

        if has_point_normals {
            out.set_point_attr("N", AttrColumn::Vec3(new_normals))?;
        }
        Ok(out)
    }

    /// Automatically compute smooth inverse-distance skinning weights (`"bone_indices"` and
    /// `"bone_weights"` `Vec4` point attributes) from rest-pose bone segments.
    pub fn bind_geo_proximity(&self, geo: &mut GeoTable, falloff: f64) -> Result<(), GeoError> {
        if self.joints.is_empty() {
            return Err(GeoError::InvalidParameter {
                op: "Skeleton::bind_geo_proximity",
                reason: "skeleton has no joints".to_owned(),
            });
        }
        let rest = self.rest_world_poses();
        let eps = falloff.max(1e-4);

        // Build one representative segment (parent -> child) or point for every joint.
        let mut segments: Vec<([f64; 3], [f64; 3])> = Vec::with_capacity(self.joints.len());
        for (i, j) in self.joints.iter().enumerate() {
            let p_i = rest[i].trans;
            let seg = if let Some(parent) = j.parent {
                (rest[parent].trans, p_i)
            } else {
                (p_i, p_i)
            };
            segments.push(seg);
        }

        let n_pts = geo.point_count();
        let mut idx_col = vec![[0.0; 4]; n_pts];
        let mut wgt_col = vec![[0.0; 4]; n_pts];

        for (pt, &pos) in geo.positions.iter().enumerate() {
            let mut ranked: Vec<(usize, f64)> = segments
                .iter()
                .enumerate()
                .map(|(j, &(a, b))| {
                    let d = point_segment_dist(pos, a, b);
                    let w = 1.0 / (d * d + eps * eps);
                    (j, w)
                })
                .collect();
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

            let top = ranked.len().min(4);
            let mut sum = 0.0;
            for &(j, w) in &ranked[..top] {
                let _ = j;
                sum += w;
            }
            let inv_sum = if sum > 1e-15 { 1.0 / sum } else { 1.0 };
            for k in 0..top {
                idx_col[pt][k] = ranked[k].0 as f64;
                wgt_col[pt][k] = ranked[k].1 * inv_sum;
            }
        }

        geo.set_point_attr("bone_indices", AttrColumn::Vec4(idx_col))?;
        geo.set_point_attr("bone_weights", AttrColumn::Vec4(wgt_col))?;
        Ok(())
    }

    /// Solve single-chain positional IK via FABRIK (Aristidou & Lasenby 2011) projected onto
    /// joint axes and limits.
    ///
    /// `chain` must be an ordered ancestor-to-descendant list of joint indices (`chain.len() >= 2`).
    pub fn solve_ik_fabrik(
        &self,
        chain: &[usize],
        target_pos: [f64; 3],
        q: &mut [f64],
        max_iters: usize,
        tol: f64,
    ) -> Result<IkReport, GeoError> {
        if chain.len() < 2 {
            return Err(GeoError::InvalidParameter {
                op: "Skeleton::solve_ik_fabrik",
                reason: "FABRIK chain requires at least 2 joints".to_owned(),
            });
        }
        for &j in chain {
            if j >= self.joints.len() {
                return Err(GeoError::OutOfBounds {
                    what: "FABRIK joint index",
                    index: j,
                    len: self.joints.len(),
                });
            }
        }
        let m = chain.len();
        let initial_poses = self.forward_kinematics(q);
        let mut pts: Vec<[f64; 3]> = chain.iter().map(|&j| initial_poses[j].trans).collect();
        let mut lengths: Vec<f64> = Vec::with_capacity(m - 1);
        for k in 0..(m - 1) {
            lengths.push(dist3(pts[k], pts[k + 1]));
        }
        let root_origin = pts[0];
        let total_len: f64 = lengths.iter().sum();

        let mut iters = 0usize;
        let max_iters = max_iters.max(1);
        let tol = tol.max(1e-9);

        if dist3(root_origin, target_pos) >= total_len {
            // Unreachable: stretch directly toward target.
            let dir = normalize_or(sub3(target_pos, root_origin), [1.0, 0.0, 0.0]);
            for k in 0..(m - 1) {
                pts[k + 1] = add3(pts[k], mul3(dir, lengths[k]));
            }
            iters = 1;
        } else {
            for iter in 0..max_iters {
                iters = iter + 1;
                if dist3(pts[m - 1], target_pos) <= tol {
                    break;
                }
                // Backward reaching (end-effector -> root).
                pts[m - 1] = target_pos;
                for k in (0..(m - 1)).rev() {
                    let dir = normalize_or(sub3(pts[k], pts[k + 1]), [0.0, 1.0, 0.0]);
                    pts[k] = add3(pts[k + 1], mul3(dir, lengths[k]));
                }
                // Forward reaching (root -> end-effector).
                pts[0] = root_origin;
                for k in 0..(m - 1) {
                    let dir = normalize_or(sub3(pts[k + 1], pts[k]), [0.0, 1.0, 0.0]);
                    pts[k + 1] = add3(pts[k], mul3(dir, lengths[k]));
                }
            }
        }

        // Project FABRIK target joint positions back into generalized joint coordinates `q`.
        let mut poses = self.forward_kinematics(q);
        for k in 0..(m - 1) {
            let j_idx = chain[k];
            let child_idx = chain[k + 1];
            let joint = &self.joints[j_idx];
            let off = self.dof_offset(j_idx);
            let n = joint.joint_type.dof_count();
            if n == 0 || off + n > q.len() {
                continue;
            }
            let cur_dir_w = sub3(poses[child_idx].trans, poses[j_idx].trans);
            let dst_dir_w = sub3(pts[k + 1], poses[j_idx].trans);
            if len3(cur_dir_w) < 1e-10 || len3(dst_dir_w) < 1e-10 {
                continue;
            }
            let cur_u = normalize_or(cur_dir_w, [1.0, 0.0, 0.0]);
            let dst_u = normalize_or(dst_dir_w, [1.0, 0.0, 0.0]);
            let dq_world = quat_between_unit_vecs(cur_u, dst_u);

            match joint.joint_type {
                JointType::Revolute { axis } | JointType::Continuous { axis } => {
                    let u_local = normalize_or(axis, [0.0, 0.0, 1.0]);
                    let axis_world = poses[j_idx].rot.rotate_vec(u_local);
                    // Project cur_u and dst_u onto the plane perpendicular to axis_world.
                    let c_perp = sub3(cur_u, mul3(axis_world, dot3(cur_u, axis_world)));
                    let d_perp = sub3(dst_u, mul3(axis_world, dot3(dst_u, axis_world)));
                    if len3(c_perp) > 1e-8 && len3(d_perp) > 1e-8 {
                        let cu = normalize_or(c_perp, [1.0, 0.0, 0.0]);
                        let du = normalize_or(d_perp, [1.0, 0.0, 0.0]);
                        let sin_a = dot3(cross3(cu, du), axis_world);
                        let cos_a = dot3(cu, du).clamp(-1.0, 1.0);
                        q[off] += sin_a.atan2(cos_a);
                    }
                }
                JointType::Spherical => {
                    let parent_rot = joint.parent.map(|p| poses[p].rot).unwrap_or(Quat::IDENTITY);
                    let base_rot = parent_rot * joint.rest_local.rot;
                    let cur_local_rot = Quat::exp([q[off], q[off + 1], q[off + 2]]);
                    let new_world_rot = dq_world * poses[j_idx].rot;
                    let new_local_rot = (base_rot.inverse() * new_world_rot).normalized();
                    // Keep continuity near current rotation.
                    let _ = cur_local_rot;
                    let w = new_local_rot.log();
                    q[off] = w[0];
                    q[off + 1] = w[1];
                    q[off + 2] = w[2];
                }
                JointType::Prismatic { axis } => {
                    let u_local = normalize_or(axis, [0.0, 0.0, 1.0]);
                    let axis_world = poses[j_idx].rot.rotate_vec(u_local);
                    let delta = dot3(sub3(pts[k + 1], poses[child_idx].trans), axis_world);
                    q[off] += delta;
                }
                JointType::Planar { normal } => {
                    let (n_loc, e1, e2) = JointType::planar_basis(normal);
                    let parent_rot = joint.parent.map(|p| poses[p].rot).unwrap_or(Quat::IDENTITY);
                    let base_rot = parent_rot * joint.rest_local.rot;
                    let n_w = base_rot.rotate_vec(n_loc);
                    let c_perp = sub3(cur_u, mul3(n_w, dot3(cur_u, n_w)));
                    let d_perp = sub3(dst_u, mul3(n_w, dot3(dst_u, n_w)));
                    if len3(c_perp) > 1e-8 && len3(d_perp) > 1e-8 {
                        let (cu, du) = (normalize_or(c_perp, e1), normalize_or(d_perp, e1));
                        q[off] += dot3(cross3(cu, du), n_w).atan2(dot3(cu, du).clamp(-1.0, 1.0));
                    }
                    let dp = base_rot
                        .inverse()
                        .rotate_vec(sub3(pts[k + 1], poses[child_idx].trans));
                    q[off + 1] += dot3(dp, e1);
                    q[off + 2] += dot3(dp, e2);
                }
                JointType::Free => {
                    let parent_rot = joint.parent.map(|p| poses[p].rot).unwrap_or(Quat::IDENTITY);
                    let base_rot = parent_rot * joint.rest_local.rot;
                    let w = (base_rot.inverse() * (dq_world * poses[j_idx].rot))
                        .normalized()
                        .log();
                    let dp = base_rot
                        .inverse()
                        .rotate_vec(sub3(pts[k + 1], poses[child_idx].trans));
                    q[off..off + 3].copy_from_slice(&w);
                    for a in 0..3 {
                        q[off + 3 + a] += dp[a];
                    }
                }
                JointType::Fixed => {}
            }
            self.clamp_q(q);
            self.forward_kinematics_into(q, &mut poses);
        }

        let end_idx = chain[m - 1];
        let pos_err = dist3(poses[end_idx].trans, target_pos);
        Ok(IkReport {
            iterations: iters,
            position_error: pos_err,
            orientation_error: 0.0,
            converged: pos_err <= tol,
        })
    }

    /// Multi-end-effector Damped-Least-Squares (Levenberg-Marquardt) Full-Body IK solver on $SE(3)$.
    ///
    /// Computes the exact geometric Jacobian $J \in \mathbb{R}^{6K \times N}$ for all targets,
    /// solves $(J^\top W J + \lambda^2 I) \Delta q = J^\top W e$ via Cholesky factorization with
    /// backtracking line search and joint-limit projection.
    pub fn solve_ik_dls(
        &self,
        targets: &[IkTarget],
        q: &mut [f64],
        max_iters: usize,
        damping: f64,
        tol: f64,
    ) -> Result<IkReport, GeoError> {
        let n_dof = self.dof_count();
        if q.len() != n_dof {
            return Err(GeoError::InvalidParameter {
                op: "Skeleton::solve_ik_dls",
                reason: format!("expected q length {n_dof}, got {}", q.len()),
            });
        }
        for t in targets {
            if t.joint >= self.joints.len() {
                return Err(GeoError::OutOfBounds {
                    what: "IK target joint index",
                    index: t.joint,
                    len: self.joints.len(),
                });
            }
        }
        if targets.is_empty() || n_dof == 0 {
            return Ok(IkReport {
                iterations: 0,
                position_error: 0.0,
                orientation_error: 0.0,
                converged: true,
            });
        }

        let mut poses = vec![Se3::IDENTITY; self.joints.len()];
        let mut offsets = Vec::with_capacity(self.joints.len());
        let mut acc = 0usize;
        for j in &self.joints {
            offsets.push(acc);
            acc += j.joint_type.dof_count();
        }

        // Precompute ancestor chains for each target joint.
        let ancestors: Vec<Vec<usize>> = targets
            .iter()
            .map(|t| {
                let mut chain = Vec::new();
                let mut cur = Some(t.joint);
                while let Some(idx) = cur {
                    chain.push(idx);
                    cur = self.joints[idx].parent;
                }
                chain
            })
            .collect();

        let mut lambda = damping.max(1e-5);
        let max_iters = max_iters.max(1);
        let tol = tol.max(1e-9);
        let mut jt_w_j = vec![0.0f64; n_dof * n_dof];
        let mut jt_w_e = vec![0.0f64; n_dof];
        let mut trial_q = vec![0.0f64; n_dof];
        let mut trial_poses = vec![Se3::IDENTITY; self.joints.len()];

        self.clamp_q(q);
        self.forward_kinematics_into(q, &mut poses);

        let eval_error = |cur_poses: &[Se3]| -> (f64, f64, f64) {
            let mut cost = 0.0;
            let mut max_pos = 0.0f64;
            let mut max_rot = 0.0f64;
            for t in targets {
                let cur = cur_poses[t.joint];
                let ep = sub3(t.target_pose.trans, cur.trans);
                let p_err = len3(ep);
                max_pos = max_pos.max(p_err);
                cost += 0.5 * t.position_weight * t.position_weight * dot3(ep, ep);
                if t.rotation_weight > 0.0 {
                    let er = (t.target_pose.rot * cur.rot.inverse()).log();
                    let r_err = len3(er);
                    max_rot = max_rot.max(r_err);
                    cost += 0.5 * t.rotation_weight * t.rotation_weight * dot3(er, er);
                }
            }
            (cost, max_pos, max_rot)
        };

        let mut iters = 0usize;
        let (mut cur_cost, mut max_pos, mut max_rot) = eval_error(&poses);

        for iter in 0..max_iters {
            if max_pos <= tol && max_rot <= tol {
                break;
            }
            iters = iter + 1;
            jt_w_j.fill(0.0);
            jt_w_e.fill(0.0);

            for (ti, t) in targets.iter().enumerate() {
                let ee = poses[t.joint];
                let ep = sub3(t.target_pose.trans, ee.trans);
                let er = if t.rotation_weight > 0.0 {
                    (t.target_pose.rot * ee.rot.inverse()).log()
                } else {
                    [0.0; 3]
                };
                let wp = t.position_weight;
                let wr = t.rotation_weight;

                // Collect active columns (dof_col, linear_jac, angular_jac) for this target.
                let mut cols: Vec<(usize, [f64; 3], [f64; 3])> = Vec::new();
                for &anc in &ancestors[ti] {
                    let j = &self.joints[anc];
                    let off = offsets[anc];
                    let j_pose = poses[anc];
                    let r_vec = sub3(ee.trans, j_pose.trans);
                    match j.joint_type {
                        JointType::Fixed => {}
                        JointType::Revolute { axis } | JointType::Continuous { axis } => {
                            let w_axis = j_pose.rot.rotate_vec(normalize_or(axis, [0.0, 0.0, 1.0]));
                            let lin = cross3(w_axis, r_vec);
                            cols.push((off, lin, w_axis));
                        }
                        JointType::Prismatic { axis } => {
                            let w_axis = j_pose.rot.rotate_vec(normalize_or(axis, [0.0, 0.0, 1.0]));
                            cols.push((off, w_axis, [0.0; 3]));
                        }
                        JointType::Spherical => {
                            let basis = j_pose.rot.to_basis();
                            for (k, w_axis) in basis.into_iter().enumerate() {
                                cols.push((off + k, cross3(w_axis, r_vec), w_axis));
                            }
                        }
                        JointType::Planar { normal } => {
                            let (n_loc, e1, e2) = JointType::planar_basis(normal);
                            let base_rot = j.parent.map(|p| poses[p].rot).unwrap_or(Quat::IDENTITY)
                                * j.rest_local.rot;
                            let w_n = base_rot.rotate_vec(n_loc);
                            cols.push((off, cross3(w_n, r_vec), w_n));
                            cols.push((off + 1, base_rot.rotate_vec(e1), [0.0; 3]));
                            cols.push((off + 2, base_rot.rotate_vec(e2), [0.0; 3]));
                        }
                        JointType::Free => {
                            let rot_basis = j_pose.rot.to_basis();
                            let base_rot = j.parent.map(|p| poses[p].rot).unwrap_or(Quat::IDENTITY)
                                * j.rest_local.rot;
                            let tr_basis = base_rot.to_basis();
                            for (k, w_axis) in rot_basis.into_iter().enumerate() {
                                cols.push((off + k, cross3(w_axis, r_vec), w_axis));
                            }
                            for (k, t_axis) in tr_basis.into_iter().enumerate() {
                                cols.push((off + 3 + k, t_axis, [0.0; 3]));
                            }
                        }
                    }
                }

                let wp2 = wp * wp;
                let wr2 = wr * wr;
                for &(ci, lp_i, la_i) in &cols {
                    jt_w_e[ci] += wp2 * dot3(lp_i, ep) + wr2 * dot3(la_i, er);
                    for &(cj, lp_j, la_j) in &cols {
                        jt_w_j[ci * n_dof + cj] += wp2 * dot3(lp_i, lp_j) + wr2 * dot3(la_i, la_j);
                    }
                }
            }

            // Levenberg-Marquardt damping on diagonal.
            let lam2 = lambda * lambda;
            for i in 0..n_dof {
                jt_w_j[i * n_dof + i] += lam2;
            }

            let Some(dq) = solve_spd_cholesky(&jt_w_j, &jt_w_e, n_dof) else {
                lambda *= 4.0;
                continue;
            };

            // Backtracking line search for guaranteed monotonic cost decrease.
            let mut accepted = false;
            let mut alpha = 1.0;
            for _ in 0..6 {
                for i in 0..n_dof {
                    trial_q[i] = q[i] + alpha * dq[i];
                }
                self.clamp_q(&mut trial_q);
                self.forward_kinematics_into(&trial_q, &mut trial_poses);
                let (trial_cost, tp, tr) = eval_error(&trial_poses);
                if trial_cost < cur_cost {
                    q.copy_from_slice(&trial_q);
                    poses.copy_from_slice(&trial_poses);
                    cur_cost = trial_cost;
                    max_pos = tp;
                    max_rot = tr;
                    lambda = (lambda * 0.7).max(1e-5);
                    accepted = true;
                    break;
                }
                alpha *= 0.5;
            }
            if !accepted {
                lambda = (lambda * 2.5).min(1e3);
            }
        }

        Ok(IkReport {
            iterations: iters,
            position_error: max_pos,
            orientation_error: max_rot,
            converged: max_pos <= tol && max_rot <= tol,
        })
    }
}

/// Retarget a generalized pose `src_q` from `src` onto `dst` using rest-frame conjugation
/// $R_{\mathrm{dst}}^\Delta = R_{\mathrm{map}} R_{\mathrm{src}}^\Delta R_{\mathrm{map}}^\top$
/// so differing character/robot rest poses map cleanly without gimbal distortion.
pub fn retarget_pose(
    src: &Skeleton,
    src_q: &[f64],
    dst: &Skeleton,
    mapping: &[RetargetPair],
    translation_scale: f64,
) -> Result<Vec<f64>, GeoError> {
    let src_rest = src.rest_world_poses();
    let src_posed = src.forward_kinematics(src_q);
    let dst_rest = dst.rest_world_poses();
    let mut dst_q = dst.zero_q();

    for pair in mapping {
        let Some(si) = src.find_joint(&pair.source_joint) else {
            return Err(GeoError::InvalidParameter {
                op: "retarget_pose",
                reason: format!("source joint `{}` not found", pair.source_joint),
            });
        };
        let Some(di) = dst.find_joint(&pair.target_joint) else {
            return Err(GeoError::InvalidParameter {
                op: "retarget_pose",
                reason: format!("target joint `{}` not found", pair.target_joint),
            });
        };

        let src_j = &src.joints[si];
        let dst_j = &dst.joints[di];
        let s_off = src.dof_offset(si);
        let d_off = dst.dof_offset(di);

        // Extract source local motion transform X_J_src.
        let s_n = src_j.joint_type.dof_count();
        let s_slice = if s_off + s_n <= src_q.len() {
            &src_q[s_off..s_off + s_n]
        } else {
            &[]
        };
        let x_src_motion = src_j.joint_type.local_motion(s_slice);

        // Conjugate local rotation from source rest world frame into target rest world frame:
        // R_world_delta = R_src_rest * R_motion * R_src_rest^{-1}
        // R_dst_motion  = R_dst_rest^{-1} * R_world_delta * R_dst_rest
        let r_world_delta = src_rest[si].rot * x_src_motion.rot * src_rest[si].rot.inverse();
        let r_dst_motion =
            (dst_rest[di].rot.inverse() * r_world_delta * dst_rest[di].rot).normalized();
        let _ = &src_posed;

        match dst_j.joint_type {
            JointType::Fixed => {}
            JointType::Revolute { axis } | JointType::Continuous { axis } => {
                let u = normalize_or(axis, [0.0, 0.0, 1.0]);
                // Extract twist angle about `u` from the conjugated rotation.
                let w = r_dst_motion.log();
                dst_q[d_off] = dot3(w, u);
            }
            JointType::Spherical => {
                let w = r_dst_motion.log();
                dst_q[d_off] = w[0];
                dst_q[d_off + 1] = w[1];
                dst_q[d_off + 2] = w[2];
            }
            JointType::Prismatic { axis } => {
                let u = normalize_or(axis, [0.0, 0.0, 1.0]);
                let world_t = src_rest[si].rot.rotate_vec(x_src_motion.trans);
                let dst_local_t = dst_rest[di].rot.inverse().rotate_vec(world_t);
                dst_q[d_off] = dot3(dst_local_t, u) * translation_scale;
            }
            JointType::Planar { normal } => {
                let (n_loc, e1, e2) = JointType::planar_basis(normal);
                let w = r_dst_motion.log();
                let world_t = src_rest[si].rot.rotate_vec(x_src_motion.trans);
                let dst_local_t = dst_rest[di].rot.inverse().rotate_vec(world_t);
                dst_q[d_off] = dot3(w, n_loc);
                dst_q[d_off + 1] = dot3(dst_local_t, e1) * translation_scale;
                dst_q[d_off + 2] = dot3(dst_local_t, e2) * translation_scale;
            }
            JointType::Free => {
                let w = r_dst_motion.log();
                let world_t = src_rest[si].rot.rotate_vec(x_src_motion.trans);
                let dst_local_t = dst_rest[di].rot.inverse().rotate_vec(world_t);
                dst_q[d_off..d_off + 3].copy_from_slice(&w);
                for a in 0..3 {
                    dst_q[d_off + 3 + a] = dst_local_t[a] * translation_scale;
                }
            }
        }
    }

    dst.clamp_q(&mut dst_q);
    Ok(dst_q)
}

use crate::bvh::{
    add3, cross3, dist3, dot3, len3, mul3, point_segment_dist, solve_spd_cholesky, sub3, try_unit3,
};

#[inline]
fn normalize_or(v: [f64; 3], fallback: [f64; 3]) -> [f64; 3] {
    try_unit3(v).unwrap_or(fallback)
}

/// Shortest-arc unit quaternion rotating unit vector `a` onto unit vector `b`.
fn quat_between_unit_vecs(a: [f64; 3], b: [f64; 3]) -> Quat {
    let c = dot3(a, b).clamp(-1.0, 1.0);
    if c > 1.0 - 1e-12 {
        return Quat::IDENTITY;
    }
    if c < -1.0 + 1e-12 {
        let ortho = cross3(
            a,
            if a[0].abs() < 0.9 {
                [1.0, 0.0, 0.0]
            } else {
                [0.0, 1.0, 0.0]
            },
        );
        return Quat::from_axis_angle(ortho, std::f64::consts::PI);
    }
    let v = cross3(a, b);
    Quat::new(1.0 + c, v[0], v[1], v[2]).normalized()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sop::seed_tube;
    use std::f64::consts::FRAC_PI_2;

    fn make_3link_planar_arm() -> Skeleton {
        let mut skel = Skeleton::new("arm3");
        skel.add_joint(JointSpec {
            name: "shoulder".into(),
            parent: None,
            rest_local: Se3::IDENTITY,
            joint_type: JointType::Revolute {
                axis: [0.0, 0.0, 1.0],
            },
            limits: Some(JointLimits {
                lower: -std::f64::consts::PI,
                upper: std::f64::consts::PI,
                ..Default::default()
            }),
            inertia: LinkInertia::from_box(1.0, [1.0, 0.1, 0.1], [0.5, 0.0, 0.0]),
            collider: None,
            extra_colliders: Vec::new(),
        })
        .unwrap();
        skel.add_joint(JointSpec {
            name: "elbow".into(),
            parent: Some(0),
            rest_local: Se3::from_translation([1.0, 0.0, 0.0]),
            joint_type: JointType::Revolute {
                axis: [0.0, 0.0, 1.0],
            },
            limits: Some(JointLimits {
                lower: -std::f64::consts::PI,
                upper: std::f64::consts::PI,
                ..Default::default()
            }),
            inertia: LinkInertia::from_box(0.8, [1.0, 0.1, 0.1], [0.5, 0.0, 0.0]),
            collider: None,
            extra_colliders: Vec::new(),
        })
        .unwrap();
        skel.add_joint(JointSpec {
            name: "wrist".into(),
            parent: Some(1),
            rest_local: Se3::from_translation([1.0, 0.0, 0.0]),
            joint_type: JointType::Revolute {
                axis: [0.0, 0.0, 1.0],
            },
            limits: Some(JointLimits {
                lower: -std::f64::consts::PI,
                upper: std::f64::consts::PI,
                ..Default::default()
            }),
            inertia: LinkInertia::from_box(0.4, [0.5, 0.08, 0.08], [0.25, 0.0, 0.0]),
            collider: None,
            extra_colliders: Vec::new(),
        })
        .unwrap();
        skel.add_joint(JointSpec {
            name: "tip".into(),
            parent: Some(2),
            rest_local: Se3::from_translation([0.5, 0.0, 0.0]),
            joint_type: JointType::Fixed,
            limits: None,
            inertia: LinkInertia::from_sphere(0.05, 0.03),
            collider: None,
            extra_colliders: Vec::new(),
        })
        .unwrap();
        skel
    }

    #[test]
    fn fk_and_dls_fbik_reach_exact_pose() {
        let skel = make_3link_planar_arm();
        assert_eq!(skel.dof_count(), 3);
        let q_target = [0.6, -0.7, 0.35];
        let poses_target = skel.forward_kinematics(&q_target);
        let target_pose = poses_target[3];

        let mut q = skel.zero_q();
        let report = skel
            .solve_ik_dls(
                &[IkTarget {
                    joint: 3,
                    target_pose,
                    position_weight: 1.0,
                    rotation_weight: 0.5,
                }],
                &mut q,
                80,
                0.05,
                1e-6,
            )
            .unwrap();
        assert!(report.converged, "DLS IK failed to converge: {report:?}");
        assert!(report.position_error < 1e-5);
        assert!(report.orientation_error < 1e-5);
    }

    #[test]
    fn fabrik_reaches_3d_target_with_spherical_joints() {
        let mut skel = Skeleton::new("tentacle");
        for i in 0..4 {
            skel.add_joint(JointSpec {
                name: format!("j{i}"),
                parent: if i == 0 { None } else { Some(i - 1) },
                rest_local: if i == 0 {
                    Se3::IDENTITY
                } else {
                    Se3::from_translation([0.0, 1.0, 0.0])
                },
                joint_type: if i < 3 {
                    JointType::Spherical
                } else {
                    JointType::Fixed
                },
                limits: None,
                inertia: LinkInertia::default(),
                collider: None,
                extra_colliders: Vec::new(),
            })
            .unwrap();
        }
        let mut q = skel.zero_q();
        let target = [1.4, 1.5, 0.8];
        let rep = skel
            .solve_ik_fabrik(&[0, 1, 2, 3], target, &mut q, 32, 1e-4)
            .unwrap();
        assert!(rep.converged, "FABRIK failed: {rep:?}");
        let end = skel.forward_kinematics(&q)[3].trans;
        assert!(dist3(end, target) < 1e-3);
    }

    #[test]
    fn dqs_preserves_volume_under_180_degree_twist() {
        let mut skel = Skeleton::new("twist_arm");
        skel.add_joint(JointSpec {
            name: "root".into(),
            parent: None,
            rest_local: Se3::from_translation([0.0, -0.5, 0.0]),
            joint_type: JointType::Fixed,
            limits: None,
            inertia: LinkInertia::default(),
            collider: None,
            extra_colliders: Vec::new(),
        })
        .unwrap();
        skel.add_joint(JointSpec {
            name: "twist".into(),
            parent: Some(0),
            rest_local: Se3::from_translation([0.0, 1.0, 0.0]),
            joint_type: JointType::Revolute {
                axis: [0.0, 1.0, 0.0],
            },
            limits: None,
            inertia: LinkInertia::default(),
            collider: None,
            extra_colliders: Vec::new(),
        })
        .unwrap();

        let mut tube = seed_tube(0.25, 0.25, 1.0, 16, 4, true).unwrap();
        skel.bind_geo_proximity(&mut tube, 0.15).unwrap();
        // Twist by 180 degrees: LBS would collapse the waist to radius 0; DQS preserves radius!
        let deformed = skel.skin_geo_dqs(&tube, &[std::f64::consts::PI]).unwrap();
        let mid_radii: Vec<f64> = deformed
            .positions
            .iter()
            .filter(|p| p[1].abs() < 0.05)
            .map(|p| (p[0] * p[0] + p[2] * p[2]).sqrt())
            .collect();
        assert!(!mid_radii.is_empty());
        let min_r = mid_radii.iter().copied().fold(f64::INFINITY, f64::min);
        assert!(
            min_r > 0.24,
            "DQS should avoid candy-wrapper collapse (min_r = {min_r})"
        );
    }

    #[test]
    fn retarget_maps_rest_pose_deltas_across_different_axes() {
        let mut src = Skeleton::new("src");
        src.add_joint(JointSpec {
            name: "arm".into(),
            parent: None,
            rest_local: Se3::IDENTITY,
            joint_type: JointType::Revolute {
                axis: [0.0, 0.0, 1.0],
            },
            limits: None,
            inertia: LinkInertia::default(),
            collider: None,
            extra_colliders: Vec::new(),
        })
        .unwrap();

        // Target joint rest frame is rotated +90 deg around X, so local +Y aligns with world +Z.
        let mut dst = Skeleton::new("dst");
        dst.add_joint(JointSpec {
            name: "arm_dst".into(),
            parent: None,
            rest_local: Se3::new(Quat::from_axis_angle([1.0, 0.0, 0.0], FRAC_PI_2), [0.0; 3]),
            joint_type: JointType::Revolute {
                axis: [0.0, 1.0, 0.0],
            },
            limits: None,
            inertia: LinkInertia::default(),
            collider: None,
            extra_colliders: Vec::new(),
        })
        .unwrap();

        let q_dst = retarget_pose(
            &src,
            &[0.75],
            &dst,
            &[RetargetPair {
                source_joint: "arm".into(),
                target_joint: "arm_dst".into(),
            }],
            1.0,
        )
        .unwrap();
        assert!((q_dst[0] - 0.75).abs() < 1e-9, "got {}", q_dst[0]);
    }

    #[test]
    fn free_and_planar_joints_fk_ik_and_retarget() {
        let mut skel = Skeleton::new("floating_bot");
        skel.add_joint(JointSpec {
            name: "base".into(),
            joint_type: JointType::Free,
            ..Default::default()
        })
        .unwrap();
        skel.add_joint(JointSpec {
            name: "carriage".into(),
            parent: Some(0),
            rest_local: Se3::from_translation([0.0, 0.5, 0.0]),
            joint_type: JointType::Planar {
                normal: [0.0, 1.0, 0.0],
            },
            ..Default::default()
        })
        .unwrap();
        assert_eq!(skel.dof_count(), 9);
        let target_pose = Se3::new(
            Quat::from_axis_angle([0.0, 1.0, 0.0], 0.4),
            [1.2, 0.8, -0.5],
        );
        let mut q = skel.zero_q();
        let rep = skel
            .solve_ik_dls(
                &[IkTarget {
                    joint: 1,
                    target_pose,
                    position_weight: 1.0,
                    rotation_weight: 1.0,
                }],
                &mut q,
                40,
                0.05,
                1e-5,
            )
            .unwrap();
        assert!(
            rep.converged,
            "DLS IK should converge on Free+Planar: {rep:?}"
        );
        let poses = skel.forward_kinematics(&q);
        assert!(dist3(poses[1].trans, target_pose.trans) < 1e-4);
        let ret = retarget_pose(
            &skel,
            &q,
            &skel,
            &[
                RetargetPair {
                    source_joint: "base".into(),
                    target_joint: "base".into(),
                },
                RetargetPair {
                    source_joint: "carriage".into(),
                    target_joint: "carriage".into(),
                },
            ],
            1.0,
        )
        .unwrap();
        let ret_poses = skel.forward_kinematics(&ret);
        assert!(dist3(ret_poses[1].trans, poses[1].trans) < 1e-6);
    }
}
