//! Real colliding body 5-Atom DEC modal synthesis & WAV export (`kerf-sim::acoustics::foley_bodies`).

use std::f64::consts::TAU;

use kerf_geom::acoustics::{AcousticEmitter, AcousticListener, AcousticScene};
use kerf_geom::lie::Se3;

use super::atoms::Port;
use super::compiler::AtomicNetwork;
use super::dec::{
    build_rectangular_plate_mesh, compile_dec_mesh_to_modal, DecCompileSpec, DecModalData,
};
use super::foley::{
    synthesize_foley_spatial, ColliderAcousticBody, FoleyEvent, FoleyListener, ModalMaterial,
};
use super::modal::ModalField;
use super::multirate::{MultirateClock, MultirateDiracPort};
use super::radiation_spr::{BidirectionalRadiationModel, BidirectionalRadiationSpec};
use super::room::HybridRoomAcoustics;
use super::spatial_transfer::{AcousticTransferNode, SpatialTransferConfig};
use super::{AUDIO_CHANNELS as CHANNELS, AUDIO_RATE as RATE};

struct FallbackPlate {
    positions: Vec<[f64; 3]>,
    triangles: Vec<[u32; 3]>,
    pinned: Vec<bool>,
    mass_kg: f64,
}

/// Derive parametric fallback plate geometry `(lx, ly, mass_kg)` directly from event material,
/// impact impulse, and pitch scale when no explicit colliding body mesh is supplied.
fn parametric_fallback_plate(
    material: ModalMaterial,
    impulse: f64,
    pitch_scale: f64,
) -> FallbackPlate {
    let (aspect, density_kg_m3, thickness_m): (f64, f64, f64) = match material {
        ModalMaterial::Metal => (1.28, 7_800.0, 0.003),
        ModalMaterial::Glass => (1.12, 2_500.0, 0.004),
        ModalMaterial::Ceramic => (1.18, 2_400.0, 0.005),
        ModalMaterial::Wood => (1.65, 650.0, 0.012),
        ModalMaterial::Concrete => (1.42, 2_300.0, 0.015),
    };
    let ps = pitch_scale.clamp(0.25, 4.0);
    let imp_scale = (impulse.abs().clamp(0.1, 80.0) / 8.0).powf(0.18);
    let char_len = (0.22 * imp_scale / ps.sqrt()).clamp(0.06, 0.90);
    let lx = char_len * aspect.sqrt();
    let ly = char_len / aspect.sqrt();
    let mass_kg = (density_kg_m3 * lx * ly * thickness_m).clamp(0.04, 25.0);
    let (positions, triangles, pinned) = build_rectangular_plate_mesh(5, 5, lx, ly, true);
    FallbackPlate {
        positions,
        triangles,
        pinned,
        mass_kg,
    }
}

/// Compile a real colliding body (or parametric event-derived fallback plate if `bodies` is empty)
/// into DEC modal data + bidirectional SPR air-load model.
fn compile_body_resonator(
    body: Option<&ColliderAcousticBody>,
    material: ModalMaterial,
    impulse: f64,
    pitch_scale: f64,
) -> Option<(DecModalData, BidirectionalRadiationModel, f64, usize)> {
    let (mat_scale, damp_scale, k_stretch, k_bend) = material.acoustic_params();
    let (pos, tris, pinned, mass_kg) = if let Some(b) = body
        && b.positions.len() >= 4
        && !b.triangles.is_empty()
    {
        (
            b.positions.clone(),
            b.triangles.clone(),
            if b.pinned.len() == b.positions.len() {
                b.pinned.clone()
            } else {
                let mut p = vec![false; b.positions.len()];
                p[0] = true;
                p
            },
            b.mass_kg.clamp(0.02, 500.0),
        )
    } else {
        let fp = parametric_fallback_plate(material, impulse, pitch_scale);
        (fp.positions, fp.triangles, fp.pinned, fp.mass_kg)
    };
    let mut data = compile_dec_mesh_to_modal(
        &pos,
        &tris,
        &pinned,
        DecCompileSpec {
            k_stretch,
            k_bend,
            freq_scale_hz: 320.0 * mat_scale,
            decay_base: 5.5 * damp_scale,
            decay_hf: 2.2 * damp_scale,
            num_modes: 12,
            airy_channels: 0,
            airy_rank: 0,
            airy_strength: 0.0,
        },
    )
    .ok()?;
    let spr = BidirectionalRadiationModel::compile(
        &pos,
        &data.areas,
        &data.mode_shapes,
        &data.omega,
        BidirectionalRadiationSpec {
            num_coupled_modes: 3,
            include_diag_self_mass: true,
            ..Default::default()
        },
    );
    let strike_v = pos.len() / 2;
    for w in &mut data.omega {
        *w = w.min(0.42 * TAU * f64::from(RATE));
    }
    Some((data, spr, mass_kg, strike_v))
}

/// Synthesize physics-synchronized [`FoleyEvent`]s from **real colliding body meshes & masses**
/// (`bodies`) through 5-Atom DEC `ModalField` + `BidirectionalRadiationModel` + Flicks-exact
/// `MultirateDiracPort` (`240 Hz -> 48 kHz`) + unified 3-Band [`HybridRoomAcoustics`]
/// (Band 1 DEC cavity modes + Band 2 BVH/ARC/BTM + Band 3 GEODE-accelerated `CoupledRoomModel`).
pub fn synthesize_atomic_foley_from_bodies(
    events: &[FoleyEvent],
    bodies: &[ColliderAcousticBody],
    duration_sec: f64,
    scene: &AcousticScene<'_>,
    listener: AcousticListener,
) -> Vec<f32> {
    let frames = (duration_sec.clamp(0.02, 120.0) * f64::from(RATE)).round() as usize;
    let mut mix = vec![0.0f32; frames * CHANNELS];
    if events.is_empty() {
        return mix;
    }

    let mut impacts: Vec<(f64, f64, [f64; 3], ModalMaterial, f64)> = Vec::new();
    let mut continuous: Vec<FoleyEvent> = Vec::new();
    for &ev in events {
        match ev {
            FoleyEvent::Impact {
                time,
                impulse,
                position,
                material,
                pitch_scale,
            } => {
                impacts.push((
                    time.seconds(),
                    impulse.abs(),
                    position,
                    material,
                    pitch_scale,
                ));
            }
            FoleyEvent::Fracture {
                time,
                impulse,
                position,
                material,
                pitch_scale,
                ..
            } => {
                impacts.push((
                    time.seconds(),
                    impulse.abs() * 1.2,
                    position,
                    material,
                    pitch_scale,
                ));
            }
            _ => continuous.push(ev),
        }
    }
    if !continuous.is_empty() {
        let cont = synthesize_foley_spatial(&continuous, duration_sec, scene, listener);
        for (o, &s) in mix.iter_mut().zip(&cont) {
            *o += s;
        }
    }
    if impacts.is_empty() {
        return mix;
    }

    // Pre-compile each unique real colliding body mesh once (zero redundant eigensolves).
    let compiled_bodies: Vec<Option<(DecModalData, BidirectionalRadiationModel, f64, usize)>> =
        bodies
            .iter()
            .map(|b| compile_body_resonator(Some(b), b.material, 8.0, 1.0))
            .collect();

    for (idx, &(t_sec, impulse, position, material, pitch_scale)) in impacts.iter().enumerate() {
        let start_frame = (t_sec.max(0.0) * f64::from(RATE)).round() as usize;
        if start_frame >= frames {
            continue;
        }
        // Pick nearest real colliding body mesh if provided; else build parametric event resonator.
        let nearest = bodies
            .iter()
            .enumerate()
            .filter_map(|(bi, b)| {
                let dx = b.center[0] - position[0];
                let dy = b.center[1] - position[1];
                let dz = b.center[2] - position[2];
                compiled_bodies[bi]
                    .as_ref()
                    .map(|res| (dx * dx + dy * dy + dz * dz, res))
            })
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(_, res)| res);
        let owned_fallback;
        let Some((data, spr, body_mass, strike_v)) = (match nearest {
            Some(res) => Some(res),
            None => {
                owned_fallback = compile_body_resonator(None, material, impulse, pitch_scale);
                owned_fallback.as_ref()
            }
        }) else {
            continue;
        };

        let k_modes = data.omega.len();
        let phi_strike: Vec<f64> = (0..k_modes)
            .map(|m| data.mode_shapes[m][(*strike_v).min(data.mode_shapes[m].len() - 1)])
            .collect();
        let (mat_scale, damp_scale, _, _) = material.acoustic_params();
        let ps = pitch_scale.clamp(0.25, 4.0) * (mat_scale / 1.35);
        let omega_scaled: Vec<f64> = data
            .omega
            .iter()
            .map(|&w| (w * ps).min(0.42 * TAU * f64::from(RATE)))
            .collect();
        let sigma_scaled: Vec<f64> = data.sigma.iter().map(|&s| s * damp_scale).collect();

        let mut net = AtomicNetwork::new(2, 1);
        let modal = ModalField::new(
            omega_scaled,
            sigma_scaled,
            Vec::new(),
            vec![(Port::grounded(1), phi_strike)],
            vec![1.0; k_modes],
        );
        let m_id = net.add_modal(modal);
        spr.attach_to_network(&mut net, m_id);

        let emitter = AcousticEmitter::new(format!("atomic_foley_{idx}"), position, [0.0; 3]);
        // Production 3-Band Hybrid Room Acoustics (Band 1 DEC Cavity + Band 2 BVH/ARC/BTM
        // + Band 3 GEODE-accelerated CoupledRoomModel) whenever scene has enclosed room geometry.
        let mut hybrid_room =
            HybridRoomAcoustics::from_scene_enclosure(scene, &emitter, &listener, 280.0, 12).ok();
        let mut fallback_node = if hybrid_room.is_none() {
            let transfer = crate::accel::solve_scene_transfer(scene, &emitter, &listener);
            let mut node = AcousticTransferNode::new(SpatialTransferConfig::default());
            node.set_transfer(&transfer);
            Some(node)
        } else {
            None
        };

        let k_port = (1.2e4 * (*body_mass / 0.1).sqrt()).clamp(2.0e3, 1.5e5);
        let Ok(mut bridge) = MultirateDiracPort::attach_with_clock(
            net,
            1,
            *body_mass,
            k_port,
            0.0,
            MultirateClock::mech_240_audio_48k(),
        ) else {
            continue;
        };
        let v_imp = (impulse.clamp(0.05, 50.0) / body_mass.sqrt()).min(12.0);
        bridge.set_macro_state(0.0, v_imp);

        let render_frames = (frames - start_frame).min(RATE as usize);
        let substeps = bridge.substeps_per_macro.max(1);
        let macro_steps = render_frames.div_ceil(substeps);
        let mut dry_chunk = vec![0.0f32; substeps];

        let mut cur = start_frame;
        for _ in 0..macro_steps {
            let _ = bridge.step_macro(0.0, &mut dry_chunk);
            for &s in &dry_chunk {
                if cur >= frames {
                    break;
                }
                let [l, r] = if let Some(room) = hybrid_room.as_mut() {
                    room.process_sample(f64::from(s) * 0.25)
                } else if let Some(node) = fallback_node.as_mut() {
                    node.process_sample(s * 0.25)
                } else {
                    [0.0, 0.0]
                };
                mix[cur * CHANNELS] += l;
                mix[cur * CHANNELS + 1] += r;
                cur += 1;
            }
        }
    }
    mix
}

/// Convenience wrapper for [`synthesize_atomic_foley_from_bodies`] when no collider meshes are passed.
pub fn synthesize_atomic_foley_spatial(
    events: &[FoleyEvent],
    duration_sec: f64,
    scene: &AcousticScene<'_>,
    listener: AcousticListener,
) -> Vec<f32> {
    synthesize_atomic_foley_from_bodies(events, &[], duration_sec, scene, listener)
}

/// Encode interleaved 48 kHz stereo `f32` PCM (`[-1, 1]`) as a standard 16-bit PCM RIFF `.wav`.
pub fn encode_wav_stereo_48k(interleaved_stereo: &[f32]) -> Vec<u8> {
    let sample_count = interleaved_stereo.len();
    let data_bytes = (sample_count * 2) as u32;
    let riff_size = 36u32.saturating_add(data_bytes);
    let byte_rate = RATE * CHANNELS as u32 * 2;
    let block_align = (CHANNELS * 2) as u16;
    let mut out = Vec::with_capacity(44 + sample_count * 2);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&(CHANNELS as u16).to_le_bytes());
    out.extend_from_slice(&RATE.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in interleaved_stereo {
        let clamped = if s.is_finite() {
            s.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let q = (clamped * 32767.0).round() as i16;
        out.extend_from_slice(&q.to_le_bytes());
    }
    out
}

/// Helper to build a default listener `Se3` from a [`FoleyListener`] and yaw (deg).
pub fn listener_to_acoustic(listener: FoleyListener, yaw_deg: f64) -> AcousticListener {
    let rad = yaw_deg.to_radians();
    let pose = Se3::new(
        kerf_geom::lie::Quat::from_axis_angle([0.0, 1.0, 0.0], rad),
        listener.position,
    );
    AcousticListener::new(pose, [0.0; 3])
}

/// Extract a real [`ColliderAcousticBody`] (triangulated mesh + true physical mass) from a
/// [`crate::RigidBody`] collider.
pub fn collider_body_from_rigid(
    body: &crate::RigidBody,
    material: ModalMaterial,
) -> Option<ColliderAcousticBody> {
    let mass_kg = if body.inv_mass > 1e-9 {
        (1.0 / body.inv_mass).clamp(0.02, 500.0)
    } else {
        2.0
    };
    let (positions, triangles) = match &body.collider {
        crate::Collider::Box {
            half_extents: [hx, hy, hz],
        } => {
            let (lx, ly) = ((2.0 * hx).max(0.04), (2.0 * hy).max(0.04));
            let (p, t, _) = build_rectangular_plate_mesh(4, 4, lx, ly, true);
            let shifted = p
                .into_iter()
                .map(|q| [q[0], q[1], q[2] + 0.5 * hz])
                .collect();
            (shifted, t)
        }
        crate::Collider::Sphere { radius } => {
            let d = (2.0 * radius).max(0.04);
            let (p, t, _) = build_rectangular_plate_mesh(4, 4, d, d, true);
            (p, t)
        }
        crate::Collider::Capsule { radius, length } => {
            let lx = (2.0 * radius).max(0.04);
            let ly = (length + 2.0 * radius).max(0.04);
            let (p, t, _) = build_rectangular_plate_mesh(4, 4, lx, ly, true);
            (p, t)
        }
        crate::Collider::Cup {
            outer_radius,
            height,
            ..
        } => {
            let lx = (2.0 * outer_radius).max(0.04);
            let ly = height.max(0.04);
            let (p, t, _) = build_rectangular_plate_mesh(4, 4, lx, ly, true);
            (p, t)
        }
        crate::Collider::TriangleMesh(tm) if !tm.triangles().is_empty() => {
            let mut vmap = std::collections::HashMap::<[i64; 3], u32>::new();
            let mut pos = Vec::new();
            let mut tris = Vec::with_capacity(tm.triangles().len());
            for tri in tm.triangles() {
                let mut idx = [0u32; 3];
                for (k, &v) in tri.iter().enumerate() {
                    let key = [
                        (v[0] * 1e5).round() as i64,
                        (v[1] * 1e5).round() as i64,
                        (v[2] * 1e5).round() as i64,
                    ];
                    idx[k] = *vmap.entry(key).or_insert_with(|| {
                        let id = pos.len() as u32;
                        pos.push(v);
                        id
                    });
                }
                tris.push(idx);
            }
            if pos.len() < 4 {
                return None;
            }
            (pos, tris)
        }
        _ => return None,
    };
    let mut pinned = vec![false; positions.len()];
    if !pinned.is_empty() {
        pinned[0] = true;
    }
    Some(ColliderAcousticBody {
        positions,
        triangles,
        pinned,
        mass_kg,
        material,
        center: body.pose.trans,
    })
}

/// Extract a real [`ColliderAcousticBody`] from a deformable DEC surface (`SurfaceMeshSpec`, `SurfaceState`).
pub fn collider_body_from_surface(
    spec: &crate::SurfaceMeshSpec,
    state: &crate::SurfaceState,
    material: ModalMaterial,
) -> Option<ColliderAcousticBody> {
    if state.positions.len() < 4 || spec.triangles().is_empty() {
        return None;
    }
    let center = state.positions[state.positions.len() / 2];
    let mut pinned = vec![false; state.positions.len()];
    pinned[0] = true;
    Some(ColliderAcousticBody {
        positions: state.positions.clone(),
        triangles: spec.triangles().to_vec(),
        pinned,
        mass_kg: 0.35,
        material,
        center,
    })
}
