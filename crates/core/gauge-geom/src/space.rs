//! Zero-cost phantom-typed 3D coordinate spaces and the canonical glTF ↔ Gauge World involution.
//!
//! Gauge's world frame is right-handed with `+X` right, `+Y` down, `+Z` away from the viewer.
//! glTF 2.0 is right-handed with `+X` right, `+Y` up, `+Z` toward the viewer.
//! The change-of-basis between the two is the proper 180° rotation about `+X`:
//!
//! $$C = \operatorname{diag}(1, -1, -1) \in SO(3), \qquad C^2 = I.$$
//!
//! Because $C \in SO(3)$ is an involution, points/vectors flip $(x, y, z) \mapsto (x, -y, -z)$
//! and unit quaternions conjugate by $C$: $(w, x, y, z) \mapsto (w, x, -y, -z)$.

use crate::lie::{Quat, Se3};
use crate::place::{Camera, Lens};
use serde::{Deserialize, Serialize};
use std::marker::PhantomData;

/// Gauge legacy world coordinates: `+X` right, `+Y` down, `+Z` away from viewer (in frame heights / pixels).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct World;

/// Canonical Layer-1 metric 4D world coordinates: Right-Handed `+X` right, `+Y` up, `-Z` forward,
/// in SI meters ($SE(3)$).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct MetricWorld;

/// Document-normalized coordinates (fractions of canvas width/height, `+Y` down, `+Z` away).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Doc;

/// glTF 2.0 coordinates: `+X` right, `+Y` up, `+Z` toward viewer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Gltf;

/// Screen pixel coordinates: `(u, v, depth)` with origin at top-left, `+u` right, `+v` down.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Pixel;

/// A camera's own coordinates: origin at the eye, `+X` right, `+Y` down, `+Z` forward along the
/// optical axis (the `[right, down, forward]` basis of [`Camera`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct CameraLocal;

/// A 3D point tagged with its coordinate frame `Space`. Zero runtime overhead.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Point3<Space> {
    raw: [f64; 3],
    #[serde(skip)]
    _space: PhantomData<Space>,
}

impl<Space> Default for Point3<Space> {
    fn default() -> Self {
        Self::ORIGIN
    }
}

impl<Space> Point3<Space> {
    pub const ORIGIN: Self = Self::new(0.0, 0.0, 0.0);

    #[inline]
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self {
            raw: [x, y, z],
            _space: PhantomData,
        }
    }

    #[inline]
    pub const fn from_array(raw: [f64; 3]) -> Self {
        Self {
            raw,
            _space: PhantomData,
        }
    }

    #[inline]
    pub const fn to_array(self) -> [f64; 3] {
        self.raw
    }

    #[inline]
    pub const fn x(self) -> f64 {
        self.raw[0]
    }

    #[inline]
    pub const fn y(self) -> f64 {
        self.raw[1]
    }

    #[inline]
    pub const fn z(self) -> f64 {
        self.raw[2]
    }
}

/// A 3D direction/displacement vector tagged with its coordinate frame `Space`. Zero runtime overhead.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Vec3<Space> {
    raw: [f64; 3],
    #[serde(skip)]
    _space: PhantomData<Space>,
}

impl<Space> Default for Vec3<Space> {
    fn default() -> Self {
        Self::ZERO
    }
}

impl<Space> Vec3<Space> {
    pub const ZERO: Self = Self::new(0.0, 0.0, 0.0);

    #[inline]
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self {
            raw: [x, y, z],
            _space: PhantomData,
        }
    }

    #[inline]
    pub const fn from_array(raw: [f64; 3]) -> Self {
        Self {
            raw,
            _space: PhantomData,
        }
    }

    #[inline]
    pub const fn to_array(self) -> [f64; 3] {
        self.raw
    }
}

pub type WorldPt = Point3<World>;
pub type DocPt = Point3<Doc>;
pub type GltfPt = Point3<Gltf>;
pub type PixelPt = Point3<Pixel>;
pub type WorldVec = Vec3<World>;
pub type GltfVec = Vec3<Gltf>;
pub type CameraPt = Point3<CameraLocal>;

/// Where a camera stands: the map from its own coordinates into the world. Applying it the wrong
/// way round (to a world point) or composing it in the wrong order does not compile.
///
/// ```compile_fail,E0308
/// use gauge_geom::space::{CameraPose, WorldPt};
/// let pose = CameraPose::new(gauge_geom::lie::Se3::IDENTITY);
/// // A world point is not in the camera's own coordinates: use `untransform_point`.
/// let _ = pose.transform_point(WorldPt::ORIGIN);
/// ```
///
/// ```compile_fail,E0308
/// use gauge_geom::space::CameraPose;
/// let pose = CameraPose::new(gauge_geom::lie::Se3::IDENTITY);
/// // Camera -> World cannot be followed by another Camera -> World.
/// let _ = pose.then(pose);
/// ```
///
/// ```
/// use gauge_geom::space::{CameraPose, CameraPt, WorldPt};
/// let pose = CameraPose::new(gauge_geom::lie::Se3::IDENTITY);
/// let seen: CameraPt = pose.untransform_point(WorldPt::new(0.0, 0.0, 2.0));
/// let back: WorldPt = pose.transform_point(seen);
/// assert_eq!(back, WorldPt::new(0.0, 0.0, 2.0));
/// let _round_trip = pose.then(pose.inverse());
/// ```
pub type CameraPose = TypedSe3<CameraLocal, World>;

/// A rigid transform in $SE(3)$ mapping coordinates from frame `From` into frame `To`.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct TypedSe3<From, To> {
    raw: Se3,
    #[serde(skip)]
    _frames: PhantomData<fn(From) -> To>,
}

impl<From, To> TypedSe3<From, To> {
    #[inline]
    pub const fn new(raw: Se3) -> Self {
        Self {
            raw,
            _frames: PhantomData,
        }
    }

    #[inline]
    pub const fn raw(self) -> Se3 {
        self.raw
    }

    #[inline]
    pub fn transform_point(self, p: Point3<From>) -> Point3<To> {
        Point3::from_array(self.raw.apply_point(p.to_array()))
    }

    #[inline]
    pub fn transform_vec(self, v: Vec3<From>) -> Vec3<To> {
        Vec3::from_array(self.raw.rot.rotate_vec(v.to_array()))
    }

    #[inline]
    pub fn inverse(self) -> TypedSe3<To, From> {
        TypedSe3::new(self.raw.inverse())
    }

    /// Carry a point of `To` back into `From`: $R^T (p - t)$, rounded as written here (not as
    /// `inverse().transform_point`, which rotates the translation separately).
    #[inline]
    pub fn untransform_point(self, p: Point3<To>) -> Point3<From> {
        let [x, y, z] = p.to_array();
        let [tx, ty, tz] = self.raw.trans;
        Point3::from_array(self.raw.rot.inverse().rotate_vec([x - tx, y - ty, z - tz]))
    }

    /// Compose `self` (From -> To) followed by `next` (To -> Next), producing `From -> Next`.
    #[inline]
    pub fn then<Next>(self, next: TypedSe3<To, Next>) -> TypedSe3<From, Next> {
        TypedSe3::new(next.raw.compose(&self.raw))
    }

    /// Left-invariant geodesic between two transforms of the same frames ([`Se3::interpolate`]).
    #[inline]
    pub fn interpolate(&self, other: &Self, t: f64) -> Self {
        Self::new(self.raw.interpolate(&other.raw, t))
    }
}

impl TypedSe3<CameraLocal, World> {
    /// The pose of a [`Camera`] ([`Se3::from_camera`]).
    #[inline]
    pub fn of_camera(camera: &Camera) -> Self {
        Self::new(Se3::from_camera(camera))
    }

    /// The pose of a [`Lens`] on a frame of `(width, height)` ([`Se3::from_lens`]).
    #[inline]
    pub fn of_lens(lens: &Lens, frame: (f64, f64)) -> Self {
        Self::new(Se3::from_lens(lens, frame))
    }
}

/// Apply the $C = \operatorname{diag}(1, -1, -1)$ involution to a raw 3-vector.
#[inline]
pub const fn flip_yz(v: [f64; 3]) -> [f64; 3] {
    [v[0], -v[1], -v[2]]
}

/// Convert a glTF point (`+Y` up, `+Z` toward viewer) into Gauge World (`+Y` down, `+Z` away).
#[inline]
pub const fn gltf_to_world_pt(p: GltfPt) -> WorldPt {
    WorldPt::from_array(flip_yz(p.to_array()))
}

/// Convert a Gauge World point (`+Y` down, `+Z` away) into glTF (`+Y` up, `+Z` toward viewer).
#[inline]
pub const fn world_to_gltf_pt(p: WorldPt) -> GltfPt {
    GltfPt::from_array(flip_yz(p.to_array()))
}

/// Convert a glTF direction vector into Gauge World.
#[inline]
pub const fn gltf_to_world_vec(v: GltfVec) -> WorldVec {
    WorldVec::from_array(flip_yz(v.to_array()))
}

/// Convert a Gauge World direction vector into glTF.
#[inline]
pub const fn world_to_gltf_vec(v: WorldVec) -> GltfVec {
    GltfVec::from_array(flip_yz(v.to_array()))
}

/// Conjugate a unit quaternion by $C = \operatorname{diag}(1, -1, -1)$ (glTF ↔ Gauge World).
///
/// Since $C$ is a 180° rotation about `+X` (quaternion $q_C = (0, 1, 0, 0)$),
/// $q_C q q_C^{-1} = (w, x, -y, -z)$. This map is its own inverse.
#[inline]
pub const fn conjugate_gltf_world_quat(q: Quat) -> Quat {
    Quat::new(q.w, q.x, -q.y, -q.z)
}

/// Conjugate an $SE(3)$ rigid transform by $C = \operatorname{diag}(1, -1, -1)$ (glTF ↔ Gauge World).
#[inline]
pub const fn conjugate_gltf_world_se3(t: Se3) -> Se3 {
    Se3::new(conjugate_gltf_world_quat(t.rot), flip_yz(t.trans))
}

pub type MetricWorldPt = Point3<MetricWorld>;
pub type MetricWorldVec = Vec3<MetricWorld>;
pub type MetricCameraPose = TypedSe3<CameraLocal, MetricWorld>;

/// Lift a legacy Y-down frame-height point into canonical Right-Handed Y-up SI meters via
/// $p_{\text{metric}} = m \cdot C\,p_{\text{legacy}}$ where $C = \operatorname{diag}(1, -1, -1)$
/// and $m = \text{metres\_per\_frame\_height}$.
#[inline]
pub fn legacy_world_to_metric_pt(p: WorldPt, metres_per_frame_height: f64) -> MetricWorldPt {
    let m = if metres_per_frame_height.is_finite() && metres_per_frame_height > 0.0 {
        metres_per_frame_height
    } else {
        1.0
    };
    let [x, y, z] = flip_yz(p.to_array());
    MetricWorldPt::new(x * m, y * m, z * m)
}

/// Project a canonical Right-Handed Y-up SI meter point back into legacy Y-down frame heights:
/// the exact inverse of [`legacy_world_to_metric_pt`].
#[inline]
pub fn metric_to_legacy_world_pt(p: MetricWorldPt, metres_per_frame_height: f64) -> WorldPt {
    let inv_m = if metres_per_frame_height.is_finite() && metres_per_frame_height > 0.0 {
        1.0 / metres_per_frame_height
    } else {
        1.0
    };
    let [x, y, z] = flip_yz(p.to_array());
    WorldPt::new(x * inv_m, y * inv_m, z * inv_m)
}

/// Lift a legacy Y-down frame-height $SE(3)$ pose into canonical Right-Handed Y-up SI meters.
#[inline]
pub fn legacy_world_to_metric_se3(t: Se3, metres_per_frame_height: f64) -> Se3 {
    let m = if metres_per_frame_height.is_finite() && metres_per_frame_height > 0.0 {
        metres_per_frame_height
    } else {
        1.0
    };
    let [x, y, z] = flip_yz(t.trans);
    Se3::new(conjugate_gltf_world_quat(t.rot), [x * m, y * m, z * m])
}

/// Project a canonical Right-Handed Y-up SI meter $SE(3)$ pose back into legacy Y-down frame heights.
#[inline]
pub fn metric_to_legacy_world_se3(t: Se3, metres_per_frame_height: f64) -> Se3 {
    let inv_m = if metres_per_frame_height.is_finite() && metres_per_frame_height > 0.0 {
        1.0 / metres_per_frame_height
    } else {
        1.0
    };
    let [x, y, z] = flip_yz(t.trans);
    Se3::new(
        conjugate_gltf_world_quat(t.rot),
        [x * inv_m, y * inv_m, z * inv_m],
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    proptest::proptest! {
        #[test]
        fn gltf_world_conjugation_is_an_exact_group_homomorphism_and_involution(
            rx in -3.0f64..3.0,
            ry in -3.0f64..3.0,
            rz in -3.0f64..3.0,
            tx in -10.0f64..10.0,
            ty in -10.0f64..10.0,
            tz in -10.0f64..10.0,
            px in -10.0f64..10.0,
            py in -10.0f64..10.0,
            pz in -10.0f64..10.0,
        ) {
            let t_gltf = Se3::new(Quat::exp([rx, ry, rz]), [tx, ty, tz]);
            let t_world = conjugate_gltf_world_se3(t_gltf);
            // Involution: C(C(T)) == T
            let back = conjugate_gltf_world_se3(t_world);
            proptest::prop_assert_eq!(back, t_gltf);

            // Equivariance: C(T_gltf(p)) == T_world(C(p))
            let p_gltf = GltfPt::new(px, py, pz);
            let lhs = gltf_to_world_pt(GltfPt::from_array(t_gltf.apply_point(p_gltf.to_array())));
            let rhs = WorldPt::from_array(t_world.apply_point(gltf_to_world_pt(p_gltf).to_array()));
            for k in 0..3 {
                proptest::prop_assert!(
                    (lhs.to_array()[k] - rhs.to_array()[k]).abs() < 1e-11,
                    "k={k}: lhs={lhs:?} rhs={rhs:?}"
                );
            }
        }

        #[test]
        fn a_camera_pose_carries_points_back_into_the_camera_as_its_inverse_does(
            rx in -3.0f64..3.0,
            ry in -3.0f64..3.0,
            rz in -3.0f64..3.0,
            tx in -10.0f64..10.0,
            ty in -10.0f64..10.0,
            tz in -10.0f64..10.0,
            px in -10.0f64..10.0,
            py in -10.0f64..10.0,
            pz in -10.0f64..10.0,
        ) {
            let pose = CameraPose::new(Se3::new(Quat::exp([rx, ry, rz]), [tx, ty, tz]));
            let world = WorldPt::new(px, py, pz);
            let seen: CameraPt = pose.untransform_point(world);
            let by_inverse: CameraPt = pose.inverse().transform_point(world);
            let back: WorldPt = pose.transform_point(seen);
            for k in 0..3 {
                proptest::prop_assert!((seen.to_array()[k] - by_inverse.to_array()[k]).abs() < 1e-11);
                proptest::prop_assert!((back.to_array()[k] - world.to_array()[k]).abs() < 1e-11);
            }
        }
    }
}
