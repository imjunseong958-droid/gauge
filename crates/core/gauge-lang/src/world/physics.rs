//! Compact `.gauge` printer & parser for [`gauge_model::world::PhysicsSystem`] under a `world` block.

use super::{name, numbers, places, read_number, read_numbers, Step};
use crate::text::{number, quote, Fields};
use gauge_model::world::physics::{GeoGraphSpec, Quat, Se3};
use gauge_model::world::{
    AnnotationInterpolation, AnnotationOrigin, AnnotationValue, BezierAnnotationKey, ColliderDecl,
    ControlAnnotation, DiracCouplingKind, DiracPortDecl, EmitterDecl, EmitterKind,
    FluidAdvectionDecl, FluidMultiphaseDecl, FluidTurbulenceDecl, LightDecl, LightKind,
    MediaSourceDecl, MediaSourceKind, MpmIntegratorDecl, MpmMaterialDecl, PhysicsDomainSpec as D,
    PhysicsSystem, SensorDecl, SensorKind, ToricFramingDecl, VisualMeshProps,
};
use std::collections::BTreeMap;
use std::fmt::Write as _;

fn read_u32(text: &str) -> Result<u32, String> {
    text.parse::<u32>()
        .map_err(|_| format!("`{text}` is not a non-negative integer"))
}

fn read_i64(text: &str) -> Result<i64, String> {
    text.parse::<i64>()
        .map_err(|_| format!("`{text}` is not an integer"))
}

fn read_dims(text: &str) -> Result<[usize; 3], String> {
    let v: Vec<usize> = text
        .split(',')
        .map(|p| {
            p.parse::<usize>()
                .map_err(|_| format!("`{p}` is not a dimension"))
        })
        .collect::<Result<_, _>>()?;
    <[usize; 3]>::try_from(v.as_slice()).map_err(|_| format!("`{text}` must be `nx,ny,nz`"))
}

fn read_pose(f: &mut Fields<'_>) -> Step<Se3> {
    let pos = f.take_with("pos", places::<3>)?.unwrap_or([0.0; 3]);
    let q = f
        .take_with("q", places::<4>)?
        .unwrap_or([1.0, 0.0, 0.0, 0.0]);
    Ok(Se3::new(Quat::new(q[0], q[1], q[2], q[3]), pos))
}

fn fmt_pose(p: &Se3) -> String {
    format!(
        "pos={} q={}",
        numbers(&p.trans),
        numbers(&[p.rot.w, p.rot.x, p.rot.y, p.rot.z])
    )
}

pub(super) fn print_physics(out: &mut String, phys: &PhysicsSystem, depth: usize) {
    let (p1, p2) = ("  ".repeat(depth), "  ".repeat(depth + 1));
    let _ = write!(out, "{p1}physics gravity={}", numbers(&phys.gravity));
    if let Some(gy) = phys.ground_y {
        let _ = write!(out, " ground={}", number(gy));
    }
    let _ = writeln!(out, " substeps={}", phys.substeps);
    let gj = |g: &GeoGraphSpec| quote(&serde_json::to_string(g).unwrap_or_default());
    for d in &phys.domains {
        match d {
            D::RigidBody {
                id,
                pose,
                linear_vel,
                angular_vel,
                mass,
                restitution,
                friction,
                collider,
                color,
                is_static,
            } => {
                let _ = writeln!(
                    out,
                    "{p2}body {} {} vel={} omega={} mass={} restitution={} friction={} shape={} color={} static={is_static}",
                    name(id),
                    fmt_pose(pose),
                    numbers(linear_vel),
                    numbers(angular_vel),
                    number(*mass),
                    number(*restitution),
                    number(*friction),
                    quote(&collider.format_spec()),
                    numbers(&color.map(f64::from))
                );
            }
            D::Fracture {
                id,
                graph,
                density,
                glue_strength,
                restitution,
                friction,
            } => {
                let _ = writeln!(
                    out,
                    "{p2}fracture {} density={} glue={} restitution={} friction={} graph={}",
                    name(id),
                    number(*density),
                    number(*glue_strength),
                    number(*restitution),
                    number(*friction),
                    gj(graph)
                );
            }
            D::Cloth {
                id,
                graph,
                stretch_stiffness,
                bending_stiffness,
                damping,
                use_ipc,
                pinned_vertices,
                area_density,
                contact_margin,
                self_collision,
            } => {
                let _ = write!(
                    out,
                    "{p2}cloth {} stretch={} bend={} damping={} ipc={use_ipc}",
                    name(id),
                    number(*stretch_stiffness),
                    number(*bending_stiffness),
                    number(*damping)
                );
                if !pinned_vertices.is_empty() {
                    let pins: Vec<String> = pinned_vertices.iter().map(usize::to_string).collect();
                    let _ = write!(out, " pins={}", pins.join(","));
                }
                if let Some(rho) = area_density {
                    let _ = write!(out, " area_density={}", number(*rho));
                }
                if let Some(margin) = contact_margin {
                    let _ = write!(out, " margin={}", number(*margin));
                }
                if *self_collision {
                    let _ = write!(out, " self_collision=true");
                }
                let _ = writeln!(out, " graph={}", gj(graph));
            }
            D::TetFem {
                id,
                graph,
                youngs_modulus,
                poisson_ratio,
                density,
                damping,
                pinned_vertices,
            } => {
                let _ = write!(
                    out,
                    "{p2}tet_fem {} youngs={} poisson={} density={}",
                    name(id),
                    number(*youngs_modulus),
                    number(*poisson_ratio),
                    number(*density),
                );
                if let Some(d) = damping {
                    let _ = write!(out, " damping={}", number(*d));
                }
                if !pinned_vertices.is_empty() {
                    let pins: Vec<String> =
                        pinned_vertices.iter().map(ToString::to_string).collect();
                    let _ = write!(out, " pins={}", pins.join(","));
                }
                let _ = writeln!(out, " graph={}", gj(graph));
            }
            D::Mpm {
                id,
                graph,
                material,
                dims,
                voxel_size,
                origin,
                density,
                field_wrangle,
                particle_spacing,
                initial_velocity,
                integrator,
                flip_ratio,
                boundary_friction,
                cfl,
            } => {
                let _ = write!(
                    out,
                    "{p2}mpm {} material={} dims={},{},{} voxel={} origin={} density={}",
                    name(id),
                    quote(&material.format_spec()),
                    dims[0],
                    dims[1],
                    dims[2],
                    number(*voxel_size),
                    numbers(origin),
                    number(*density)
                );
                if let Some(sp) = particle_spacing {
                    let _ = write!(out, " spacing={}", number(*sp));
                }
                if *initial_velocity != [0.0; 3] {
                    let _ = write!(out, " vel={}", numbers(initial_velocity));
                }
                if *integrator != MpmIntegratorDecl::ExplicitApic {
                    let _ = write!(out, " integrator={}", quote(&integrator.format_spec()));
                }
                if *flip_ratio != 0.0 {
                    let _ = write!(out, " flip={}", number(*flip_ratio));
                }
                if let Some(mu) = boundary_friction {
                    let _ = write!(out, " friction={}", number(*mu));
                }
                if let Some(c) = cfl {
                    let _ = write!(out, " cfl={}", number(*c));
                }
                if let Some(fw) = field_wrangle {
                    let _ = write!(out, " wrangle={}", quote(fw));
                }
                let _ = writeln!(out, " graph={}", gj(graph));
            }
            D::Fluid {
                id,
                dims,
                voxel_size,
                origin,
                buoyancy_beta,
                vorticity_confinement,
                field_wrangle,
                advection,
                turbulence,
                open_top,
                use_mgpcg,
                density_dissipation,
                temperature_cooling,
                multiphase,
            } => {
                let _ = write!(
                    out,
                    "{p2}fluid {} dims={},{},{} voxel={} origin={} buoyancy={} vorticity={}",
                    name(id),
                    dims[0],
                    dims[1],
                    dims[2],
                    number(*voxel_size),
                    numbers(origin),
                    number(*buoyancy_beta),
                    number(*vorticity_confinement)
                );
                if *advection != FluidAdvectionDecl::MacCormack {
                    let _ = write!(out, " advection={}", quote(&advection.format_spec()));
                }
                if *turbulence != FluidTurbulenceDecl::LegacyVorticity {
                    let _ = write!(out, " turbulence={}", quote(&turbulence.format_spec()));
                }
                if !*open_top {
                    let _ = write!(out, " open_top=false");
                }
                if !*use_mgpcg {
                    let _ = write!(out, " mgpcg=false");
                }
                if let Some(d) = density_dissipation {
                    let _ = write!(out, " dissipation={}", number(*d));
                }
                if let Some(c) = temperature_cooling {
                    let _ = write!(out, " cooling={}", number(*c));
                }
                if let Some(mp) = multiphase {
                    let _ = write!(out, " multiphase={}", quote(&mp.format_spec()));
                }
                if let Some(fw) = field_wrangle {
                    let _ = write!(out, " wrangle={}", quote(fw));
                }
                out.push('\n');
            }
            D::Articulation {
                id,
                urdf_xml,
                base_pose,
                initial_q,
                use_hydroelastic,
                enable_self_collision,
                hydroelastic_modulus,
            } => {
                let _ = write!(out, "{p2}articulation {} {}", name(id), fmt_pose(base_pose));
                if !initial_q.is_empty() {
                    let _ = write!(out, " q0={}", numbers(initial_q));
                }
                if *use_hydroelastic {
                    let _ = write!(out, " hydroelastic=true");
                }
                if *enable_self_collision {
                    let _ = write!(out, " self_collision=true");
                }
                if let Some(e) = hydroelastic_modulus {
                    let _ = write!(out, " hydro_modulus={}", number(*e));
                }
                if let Some(xml) = urdf_xml {
                    let _ = write!(out, " urdf={}", quote(xml));
                }
                out.push('\n');
            }
            D::CosseratRod {
                id,
                points,
                radius,
                density,
                stretch_compliance,
                bend_compliance,
                twist_compliance,
                pinned_nodes,
            } => {
                let pts: Vec<String> = points.iter().map(|p| numbers(p)).collect();
                let _ = write!(
                    out,
                    "{p2}rod {} points={} radius={} density={} stretch={} bend={} twist={}",
                    name(id),
                    quote(&pts.join(";")),
                    number(*radius),
                    number(*density),
                    number(*stretch_compliance),
                    number(*bend_compliance),
                    number(*twist_compliance)
                );
                if !pinned_nodes.is_empty() {
                    let pins: Vec<String> = pinned_nodes.iter().map(usize::to_string).collect();
                    let _ = write!(out, " pins={}", pins.join(","));
                }
                out.push('\n');
            }
            D::AcousticCavity {
                id,
                dims,
                voxel_size,
                origin,
                speed_of_sound,
                air_density,
                absorption,
                material,
            } => {
                let _ = write!(
                    out,
                    "{p2}cavity {} dims={},{},{} voxel={} origin={} c={} rho={}",
                    name(id),
                    dims[0],
                    dims[1],
                    dims[2],
                    number(*voxel_size),
                    numbers(origin),
                    number(*speed_of_sound),
                    number(*air_density)
                );
                if let Some(a) = absorption {
                    let _ = write!(out, " absorption={}", number(*a));
                }
                if let Some(m) = material {
                    let _ = write!(out, " material={}", name(m));
                }
                out.push('\n');
            }
            D::ChipCochainField {
                id,
                axiom_mask,
                dims,
                voxel_size,
                origin,
            } => {
                let _ = writeln!(
                    out,
                    "{p2}chip {} mask={axiom_mask} dims={},{},{} voxel={} origin={}",
                    name(id),
                    dims[0],
                    dims[1],
                    dims[2],
                    number(*voxel_size),
                    numbers(origin)
                );
            }
            D::AcousticBody {
                id,
                pose,
                graph_json,
                material,
            } => {
                let _ = writeln!(
                    out,
                    "{p2}acoustic_body {} {} material={} graph={}",
                    name(id),
                    fmt_pose(pose),
                    name(material),
                    quote(graph_json)
                );
            }
            D::AnalogCircuit {
                id,
                pose,
                graph_json,
            } => {
                let _ = writeln!(
                    out,
                    "{p2}circuit {} {} graph={}",
                    name(id),
                    fmt_pose(pose),
                    quote(graph_json)
                );
            }
            D::VisualMesh {
                id,
                asset_path,
                geo_graph,
                pose,
                scale,
                is_environment_shell,
                material_override,
                props,
            } => {
                let _ = write!(out, "{p2}visual_mesh {} {}", name(id), fmt_pose(pose));
                if *scale != [1.0, 1.0, 1.0] {
                    let _ = write!(out, " scale={}", numbers(scale));
                }
                if *is_environment_shell {
                    let _ = write!(out, " shell=true");
                }
                if let Some(asset) = asset_path {
                    let _ = write!(out, " asset={}", quote(asset));
                }
                if let Some(mat) = material_override {
                    let _ = write!(out, " material={}", quote(mat));
                }
                if let Some(p) = props.as_deref() {
                    if let Some(parent) = &p.parent {
                        let _ = write!(out, " parent={}", name(parent));
                    }
                    if let Some(fh) = p.fit_height {
                        let _ = write!(out, " fit_height={}", number(fh));
                    }
                    if let Some(u) = p.unlit {
                        let _ = write!(out, " unlit={u}");
                    }
                    if let Some(rgb) = p.color_rgb {
                        let _ = write!(out, " color={}", numbers(&rgb));
                    }
                    if let Some(r) = p.roughness {
                        let _ = write!(out, " roughness={}", number(r));
                    }
                    if let Some(m) = p.metallic {
                        let _ = write!(out, " metallic={}", number(m));
                    }
                    if let Some(e) = p.emissive {
                        let _ = write!(out, " emissive={}", number(e));
                    }
                    if let Some(o) = p.opacity {
                        let _ = write!(out, " opacity={}", number(o));
                    }
                    if let Some(en) = p.enabled {
                        let _ = write!(out, " enabled={en}");
                    }
                    if let Some(role) = &p.role {
                        let _ = write!(out, " role={}", name(role));
                    }
                    if let Some(handles) = &p.handles {
                        let _ = write!(out, " handles={}", quote(handles));
                    }
                    if let Some(surf) = &p.surface_shader {
                        let _ = write!(out, " surface={}", quote(surf));
                    }
                    if let Some(fl) = p.filmed {
                        let _ = write!(out, " filmed={fl}");
                    }
                    if let Some(pr) = &p.prompt {
                        let _ = write!(out, " prompt={}", quote(pr));
                    }
                }
                if let Some(g) = geo_graph {
                    let _ = write!(out, " graph={}", gj(g));
                }
                out.push('\n');
            }
            D::VisualText {
                id,
                text,
                pose,
                scale,
                parent,
                font,
                size_m,
                color_rgb,
                opacity,
                enabled,
            } => {
                let _ = write!(
                    out,
                    "{p2}visual_text {} {} text={} size={} color={}",
                    name(id),
                    fmt_pose(pose),
                    quote(text),
                    number(*size_m),
                    numbers(color_rgb)
                );
                if *scale != [1.0, 1.0, 1.0] {
                    let _ = write!(out, " scale={}", numbers(scale));
                }
                if let Some(p) = parent {
                    let _ = write!(out, " parent={}", name(p));
                }
                if let Some(f) = font {
                    let _ = write!(out, " font={}", quote(f));
                }
                if (*opacity - 1.0).abs() > 0.0 {
                    let _ = write!(out, " opacity={}", number(*opacity));
                }
                if !*enabled {
                    let _ = write!(out, " enabled=false");
                }
                out.push('\n');
            }
        }
    }
    for p in &phys.ports {
        let _ = write!(
            out,
            "{p2}port {} a={} b={} kind={} z0={}",
            name(&p.id),
            name(&p.endpoint_a),
            name(&p.endpoint_b),
            p.kind.id(),
            number(p.z0_impedance)
        );
        if let Some(sub) = p.multirate_substeps {
            let _ = write!(out, " substeps={sub}");
        }
        out.push('\n');
    }
    for s in &phys.sensors {
        let _ = write!(
            out,
            "{p2}sensor {} kind={} {}",
            name(&s.id),
            s.kind.id(),
            fmt_pose(&s.pose)
        );
        if let Some(m) = &s.mount_domain {
            let _ = write!(out, " mount={}", name(m));
        }
        if let (Some(w), Some(h)) = (s.width, s.height) {
            let _ = write!(out, " size={w},{h}");
        }
        if let Some(fov) = s.fov_y_deg {
            let _ = write!(out, " fov={}", number(fov));
        }
        if let Some(t) = &s.toric {
            if !t.look_at.is_empty() {
                let _ = write!(out, " look_at={}", name(&t.look_at));
            }
            if let Some(fr) = &t.framing {
                let _ = write!(out, " framing={}", name(fr));
            }
            if let Some(hr) = t.headroom {
                let _ = write!(out, " headroom={}", number(hr));
            }
            if let Some(fx) = t.frame_x {
                let _ = write!(out, " frame_x={}", number(fx));
            }
            if let Some(av) = &t.avoid {
                let _ = write!(out, " avoid={}", quote(av));
            }
        }
        out.push('\n');
    }
    for e in &phys.emitters {
        let _ = write!(
            out,
            "{p2}emitter {} kind={} pos={} vel={} intensity={}",
            name(&e.id),
            e.kind.id(),
            numbers(&e.position),
            numbers(&e.velocity),
            number(e.intensity)
        );
        if let Some(r) = e.radius {
            let _ = write!(out, " radius={}", number(r));
        }
        if let Some(f) = e.freq_hz {
            let _ = write!(out, " freq={}", number(f));
        }
        out.push('\n');
    }
    for l in &phys.lights {
        let _ = write!(
            out,
            "{p2}light {} kind={} {} color={} intensity={}",
            name(&l.id),
            l.kind.id(),
            fmt_pose(&l.pose),
            numbers(&l.color_rgb),
            number(l.intensity)
        );
        if let Some(r) = l.radius_m {
            let _ = write!(out, " radius={}", number(r));
        }
        if let Some(deg) = l.spot_cone_deg {
            let _ = write!(out, " cone={}", number(deg));
        }
        if let Some(st) = l.shadow_strength {
            let _ = write!(out, " shadow={}", number(st));
        } else if !l.shadow {
            let _ = write!(out, " shadow=false");
        }
        if let Some(env_path) = &l.environment_path {
            let _ = write!(out, " env={}", quote(env_path));
        }
        if let Some(sh) = &l.sh_coeffs {
            let _ = write!(out, " sh={}", numbers(sh));
        }
        out.push('\n');
    }
    for ms in &phys.media_sources {
        let _ = write!(
            out,
            "{p2}media_source {} kind={} media={} {} size={}",
            name(&ms.id),
            ms.kind.id(),
            quote(&ms.media_path),
            fmt_pose(&ms.pose),
            numbers(&ms.size_m)
        );
        if ms.start_flicks != 0 {
            let _ = write!(out, " start={}", ms.start_flicks);
        }
        if ms.source_in_flicks != 0 {
            let _ = write!(out, " source_in={}", ms.source_in_flicks);
        }
        if let Some(dur) = ms.duration_flicks {
            let _ = write!(out, " dur={dur}");
        }
        if (ms.rate_scale - 1.0).abs() > 0.0 {
            let _ = write!(out, " rate={}", number(ms.rate_scale));
        }
        if ms.gain_db != 0.0 {
            let _ = write!(out, " gain={}", number(ms.gain_db));
        }
        if ms.loop_media {
            let _ = write!(out, " loop=true");
        }
        if !ms.enabled {
            let _ = write!(out, " enabled=false");
        }
        out.push('\n');
    }
    for a in &phys.annotations {
        print_annotation(out, a, &p2);
    }
}

pub(super) fn print_annotation(out: &mut String, a: &ControlAnnotation, indent: &str) {
    let _ = write!(
        out,
        "{indent}annotate {} domain={} port={} t={}",
        name(&a.id),
        name(&a.domain),
        name(&a.port),
        a.t_flicks
    );
    if let Some(dur) = a.duration_flicks {
        let _ = write!(out, " dur={dur}");
    }
    if a.interpolation != AnnotationInterpolation::Linear {
        let _ = write!(out, " interp={}", a.interpolation.id());
    }
    if a.origin != AnnotationOrigin::UserControl {
        let _ = write!(out, " origin={}", a.origin.id());
    }
    if !a.tags.is_empty() {
        let tags_json = serde_json::to_string(&a.tags).unwrap_or_else(|_| "{}".to_owned());
        let _ = write!(out, " tags={}", quote(&tags_json));
    }
    let _ = writeln!(out, " value={}", quote(&a.value.to_json()));
}

pub(super) fn read_physics_header(mut f: Fields<'_>) -> Step<PhysicsSystem> {
    let mut phys = PhysicsSystem {
        gravity: f
            .take_with("gravity", places::<3>)?
            .unwrap_or([0.0, -9.81, 0.0]),
        ground_y: f.take_with("ground", read_number)?,
        substeps: f.take_with("substeps", read_u32)?.unwrap_or(4),
        ..Default::default()
    };
    f.finish(1)?;
    if phys.substeps == 0 {
        phys.substeps = 1;
    }
    Ok(phys)
}

pub(super) fn read_physics_entry(phys: &mut PhysicsSystem, word: &str, mut f: Fields<'_>) -> Step {
    let line = f.line();
    let id = f.word(1, "a physics entry id")?.to_owned();
    let parse_g = |f: &mut Fields<'_>| -> Step<GeoGraphSpec> {
        let raw = f
            .take_text("graph")?
            .ok_or_else(|| line.error(1, "missing `graph=` JSON"))?;
        serde_json::from_str(raw).map_err(|e| line.error(1, format!("invalid graph JSON: {e}")))
    };
    match word {
        "body" => {
            let pose = read_pose(&mut f)?;
            let linear_vel = f.take_with("vel", places::<3>)?.unwrap_or([0.0; 3]);
            let angular_vel = f.take_with("omega", places::<3>)?.unwrap_or([0.0; 3]);
            let mass = f.take_with("mass", read_number)?.unwrap_or(1.0);
            let restitution = f.take_with("restitution", read_number)?.unwrap_or(0.2);
            let friction = f.take_with("friction", read_number)?.unwrap_or(0.5);
            let collider = ColliderDecl::parse_spec(
                f.take_text("shape")?
                    .ok_or_else(|| line.error(1, "body requires `shape=`"))?,
            )
            .map_err(|e| line.error(1, e))?;
            let color = f
                .take_with("color", places::<3>)?
                .unwrap_or([0.75, 0.35, 0.22])
                .map(|c| c as f32);
            let is_static = f.take_text("static")?.is_some_and(|s| s == "true");
            f.finish(2)?;
            phys.domains.push(D::RigidBody {
                id,
                pose,
                linear_vel,
                angular_vel,
                mass,
                restitution,
                friction,
                collider,
                color,
                is_static,
            });
        }
        "fracture" => {
            let density = f.take_with("density", read_number)?.unwrap_or(2400.0);
            let glue_strength = f.take_with("glue", read_number)?.unwrap_or(50.0);
            let restitution = f.take_with("restitution", read_number)?.unwrap_or(0.2);
            let friction = f.take_with("friction", read_number)?.unwrap_or(0.5);
            let graph = parse_g(&mut f)?;
            f.finish(2)?;
            phys.domains.push(D::Fracture {
                id,
                graph,
                density,
                glue_strength,
                restitution,
                friction,
            });
        }
        "cloth" => {
            let stretch_stiffness = f.take_with("stretch", read_number)?.unwrap_or(10.0);
            let bending_stiffness = f.take_with("bend", read_number)?.unwrap_or(0.1);
            let damping = f.take_with("damping", read_number)?.unwrap_or(0.02);
            let use_ipc = f.take_text("ipc")?.is_some_and(|s| s == "true");
            let pinned_vertices = match f.take_text("pins")? {
                Some(s) if !s.is_empty() => s
                    .split(',')
                    .map(|p| p.parse::<usize>().map_err(|_| line.error(1, "bad pin")))
                    .collect::<Step<Vec<_>>>()?,
                _ => Vec::new(),
            };
            let area_density = f.take_with("area_density", read_number)?;
            let contact_margin = f.take_with("margin", read_number)?;
            let self_collision = f.take_text("self_collision")?.is_some_and(|s| s == "true");
            let graph = parse_g(&mut f)?;
            f.finish(2)?;
            phys.domains.push(D::Cloth {
                id,
                graph,
                stretch_stiffness,
                bending_stiffness,
                damping,
                use_ipc,
                pinned_vertices,
                area_density,
                contact_margin,
                self_collision,
            });
        }
        "tet_fem" => {
            let youngs_modulus = f.take_with("youngs", read_number)?.unwrap_or(5000.0);
            let poisson_ratio = f.take_with("poisson", read_number)?.unwrap_or(0.3);
            let density = f.take_with("density", read_number)?.unwrap_or(1000.0);
            let damping = f.take_with("damping", read_number)?;
            let pinned_vertices = match f.take_text("pins")? {
                Some(s) if !s.is_empty() => s
                    .split(',')
                    .map(|p| p.parse::<usize>().map_err(|_| line.error(1, "bad pin")))
                    .collect::<Step<Vec<_>>>()?,
                _ => Vec::new(),
            };
            let graph = parse_g(&mut f)?;
            f.finish(2)?;
            phys.domains.push(D::TetFem {
                id,
                graph,
                youngs_modulus,
                poisson_ratio,
                density,
                damping,
                pinned_vertices,
            });
        }
        "mpm" => {
            let material = MpmMaterialDecl::parse_spec(
                f.take_text("material")?
                    .ok_or_else(|| line.error(1, "mpm requires `material=`"))?,
            )
            .map_err(|e| line.error(1, e))?;
            let dims = f.take_with("dims", read_dims)?.unwrap_or([16, 16, 16]);
            let voxel_size = f.take_with("voxel", read_number)?.unwrap_or(0.1);
            let origin = f.take_with("origin", places::<3>)?.unwrap_or([0.0; 3]);
            let density = f.take_with("density", read_number)?.unwrap_or(1000.0);
            let particle_spacing = f.take_with("spacing", read_number)?;
            let initial_velocity = f.take_with("vel", places::<3>)?.unwrap_or([0.0; 3]);
            let integrator = match f.take_text("integrator")? {
                Some(s) => MpmIntegratorDecl::parse_spec(s).map_err(|e| line.error(1, e))?,
                None => MpmIntegratorDecl::ExplicitApic,
            };
            let flip_ratio = f.take_with("flip", read_number)?.unwrap_or(0.0);
            let boundary_friction = f.take_with("friction", read_number)?;
            let cfl = f.take_with("cfl", read_number)?;
            let field_wrangle = f.take_text("wrangle")?.map(str::to_owned);
            let graph = parse_g(&mut f)?;
            f.finish(2)?;
            phys.domains.push(D::Mpm {
                id,
                graph,
                material,
                dims,
                voxel_size,
                origin,
                density,
                field_wrangle,
                particle_spacing,
                initial_velocity,
                integrator,
                flip_ratio,
                boundary_friction,
                cfl,
            });
        }
        "fluid" => {
            let dims = f.take_with("dims", read_dims)?.unwrap_or([16, 16, 16]);
            let voxel_size = f.take_with("voxel", read_number)?.unwrap_or(0.1);
            let origin = f.take_with("origin", places::<3>)?.unwrap_or([0.0; 3]);
            let buoyancy_beta = f.take_with("buoyancy", read_number)?.unwrap_or(1.5);
            let vorticity_confinement = f.take_with("vorticity", read_number)?.unwrap_or(0.2);
            let advection = match f.take_text("advection")? {
                Some(s) => FluidAdvectionDecl::parse_spec(s).map_err(|e| line.error(1, e))?,
                None => FluidAdvectionDecl::MacCormack,
            };
            let turbulence = match f.take_text("turbulence")? {
                Some(s) => FluidTurbulenceDecl::parse_spec(s).map_err(|e| line.error(1, e))?,
                None => FluidTurbulenceDecl::LegacyVorticity,
            };
            let open_top = f.take_text("open_top")?.is_none_or(|s| s != "false");
            let use_mgpcg = f.take_text("mgpcg")?.is_none_or(|s| s != "false");
            let density_dissipation = f.take_with("dissipation", read_number)?;
            let temperature_cooling = f.take_with("cooling", read_number)?;
            let multiphase = match f.take_text("multiphase")? {
                Some(s) => Some(FluidMultiphaseDecl::parse_spec(s).map_err(|e| line.error(1, e))?),
                None => None,
            };
            let field_wrangle = f.take_text("wrangle")?.map(str::to_owned);
            f.finish(2)?;
            phys.domains.push(D::Fluid {
                id,
                dims,
                voxel_size,
                origin,
                buoyancy_beta,
                vorticity_confinement,
                field_wrangle,
                advection,
                turbulence,
                open_top,
                use_mgpcg,
                density_dissipation,
                temperature_cooling,
                multiphase,
            });
        }
        "articulation" => {
            let base_pose = read_pose(&mut f)?;
            let initial_q = f.take_with("q0", read_numbers)?.unwrap_or_default();
            let use_hydroelastic = f.take_text("hydroelastic")?.is_some_and(|s| s == "true");
            let enable_self_collision = f.take_text("self_collision")?.is_some_and(|s| s == "true");
            let hydroelastic_modulus = f.take_with("hydro_modulus", read_number)?;
            let urdf_xml = f.take_text("urdf")?.map(str::to_owned);
            f.finish(2)?;
            phys.domains.push(D::Articulation {
                id,
                urdf_xml,
                base_pose,
                initial_q,
                use_hydroelastic,
                enable_self_collision,
                hydroelastic_modulus,
            });
        }
        "rod" => {
            let pts = f.take_text("points")?.unwrap_or("");
            let points = if pts.is_empty() {
                Vec::new()
            } else {
                pts.split(';')
                    .map(|p| places::<3>(p).map_err(|e| line.error(1, e)))
                    .collect::<Step<Vec<_>>>()?
            };
            let radius = f.take_with("radius", read_number)?.unwrap_or(0.01);
            let density = f.take_with("density", read_number)?.unwrap_or(1200.0);
            let stretch_compliance = f.take_with("stretch", read_number)?.unwrap_or(1e-4);
            let bend_compliance = f.take_with("bend", read_number)?.unwrap_or(1e-3);
            let twist_compliance = f.take_with("twist", read_number)?.unwrap_or(1e-3);
            let pinned_nodes = match f.take_text("pins")? {
                Some(s) if !s.is_empty() => s
                    .split(',')
                    .map(|p| p.parse::<usize>().map_err(|_| line.error(1, "bad pin")))
                    .collect::<Step<Vec<_>>>()?,
                _ => Vec::new(),
            };
            f.finish(2)?;
            phys.domains.push(D::CosseratRod {
                id,
                points,
                radius,
                density,
                stretch_compliance,
                bend_compliance,
                twist_compliance,
                pinned_nodes,
            });
        }
        "cavity" => {
            let dims = f.take_with("dims", read_dims)?.unwrap_or([8, 8, 8]);
            let voxel_size = f.take_with("voxel", read_number)?.unwrap_or(0.25);
            let origin = f.take_with("origin", places::<3>)?.unwrap_or([0.0; 3]);
            let speed_of_sound = f.take_with("c", read_number)?.unwrap_or(343.0);
            let air_density = f.take_with("rho", read_number)?.unwrap_or(1.225);
            let absorption = f.take_with("absorption", read_number)?;
            let material = f.take_text("material")?.map(str::to_owned);
            f.finish(2)?;
            phys.domains.push(D::AcousticCavity {
                id,
                dims,
                voxel_size,
                origin,
                speed_of_sound,
                air_density,
                absorption,
                material,
            });
        }
        "chip" => {
            let axiom_mask = f.take_with("mask", read_u32)?.unwrap_or(0) as u16;
            let dims = f.take_with("dims", read_dims)?.unwrap_or([8, 8, 8]);
            let voxel_size = f.take_with("voxel", read_number)?.unwrap_or(1e-4);
            let origin = f.take_with("origin", places::<3>)?.unwrap_or([0.0; 3]);
            f.finish(2)?;
            phys.domains.push(D::ChipCochainField {
                id,
                axiom_mask,
                dims,
                voxel_size,
                origin,
            });
        }
        "acoustic_body" => {
            let pose = read_pose(&mut f)?;
            let material = f.take_text("material")?.unwrap_or("metal").to_owned();
            let graph_json = f
                .take_text("graph")?
                .ok_or_else(|| line.error(1, "acoustic_body requires `graph=` JSON"))?
                .to_owned();
            f.finish(2)?;
            phys.domains.push(D::AcousticBody {
                id,
                pose,
                graph_json,
                material,
            });
        }
        "circuit" => {
            let pose = read_pose(&mut f)?;
            let graph_json = f
                .take_text("graph")?
                .ok_or_else(|| line.error(1, "circuit requires `graph=` JSON"))?
                .to_owned();
            f.finish(2)?;
            phys.domains.push(D::AnalogCircuit {
                id,
                pose,
                graph_json,
            });
        }
        "visual_mesh" => {
            let pose = read_pose(&mut f)?;
            let scale = f
                .take_with("scale", places::<3>)?
                .unwrap_or([1.0, 1.0, 1.0]);
            let is_environment_shell = f.take_text("shell")?.is_some_and(|s| s == "true");
            let asset_path = f.take_text("asset")?.map(str::to_owned);
            let material_override = f.take_text("material")?.map(str::to_owned);
            let parent = f.take_text("parent")?.map(str::to_owned);
            let fit_height = f.take_with("fit_height", read_number)?;
            let unlit = f.take_text("unlit")?.map(|s| s == "true");
            let color_rgb = f.take_with("color", places::<3>)?;
            let roughness = f.take_with("roughness", read_number)?;
            let metallic = f.take_with("metallic", read_number)?;
            let emissive = f.take_with("emissive", read_number)?;
            let opacity = f.take_with("opacity", read_number)?;
            let enabled = f.take_text("enabled")?.map(|s| s != "false");
            let role = f.take_text("role")?.map(str::to_owned);
            let handles = match f.take_text("handles")? {
                Some(raw) => {
                    validate_visual_mesh_handles(raw).map_err(|msg| line.error(1, msg))?;
                    Some(raw.to_owned())
                }
                None => None,
            };
            let surface_shader = f.take_text("surface")?.map(str::to_owned);
            let filmed = f.take_text("filmed")?.map(|s| s != "false");
            let prompt = f.take_text("prompt")?.map(str::to_owned);
            let geo_graph = match f.take_text("graph")? {
                Some(raw) => Some(
                    serde_json::from_str(raw)
                        .map_err(|e| line.error(1, format!("invalid graph JSON: {e}")))?,
                ),
                None => None,
            };
            f.finish(2)?;
            let raw_props = VisualMeshProps {
                parent,
                fit_height,
                unlit,
                color_rgb,
                roughness,
                metallic,
                emissive,
                opacity,
                enabled,
                role,
                handles,
                surface_shader,
                filmed,
                prompt,
            };
            let props = (!raw_props.is_empty()).then(|| Box::new(raw_props));
            phys.domains.push(D::VisualMesh {
                id,
                asset_path,
                geo_graph,
                pose,
                scale,
                is_environment_shell,
                material_override,
                props,
            });
        }
        "visual_text" => {
            let pose = read_pose(&mut f)?;
            let text = f
                .take_text("text")?
                .ok_or_else(|| line.error(1, "visual_text requires `text=`"))?
                .to_owned();
            let size_m = f.take_with("size", read_number)?.unwrap_or(0.1);
            let color_rgb = f
                .take_with("color", places::<3>)?
                .unwrap_or([1.0, 1.0, 1.0]);
            let scale = f
                .take_with("scale", places::<3>)?
                .unwrap_or([1.0, 1.0, 1.0]);
            let parent = f.take_text("parent")?.map(str::to_owned);
            let font = f.take_text("font")?.map(str::to_owned);
            let opacity = f.take_with("opacity", read_number)?.unwrap_or(1.0);
            let enabled = f.take_text("enabled")?.is_none_or(|s| s != "false");
            f.finish(2)?;
            phys.domains.push(D::VisualText {
                id,
                text,
                pose,
                scale,
                parent,
                font,
                size_m,
                color_rgb,
                opacity,
                enabled,
            });
        }
        "light" => {
            let ks = f.take_text("kind")?.unwrap_or("directional");
            let kind = LightKind::from_id(ks)
                .ok_or_else(|| line.error(1, format!("unknown light kind `{ks}`")))?;
            let pose = read_pose(&mut f)?;
            let color_rgb = f
                .take_with("color", places::<3>)?
                .unwrap_or([1.0, 1.0, 1.0]);
            let intensity = f.take_with("intensity", read_number)?.unwrap_or(1.0);
            let radius_m = f.take_with("radius", read_number)?;
            let spot_cone_deg = f.take_with("cone", read_number)?;
            let (shadow, shadow_strength) = match f.take_text("shadow")? {
                None | Some("true") => (true, None),
                Some("false") => (false, None),
                Some(raw) => {
                    let v = read_number(raw)
                        .map_err(|e| line.error(1, e))?
                        .clamp(0.0, 1.0);
                    (v > 0.0, Some(v))
                }
            };
            let environment_path = f.take_text("env")?.map(str::to_owned);
            let sh_coeffs = match f.take_with("sh", read_numbers)? {
                Some(v) => Some(<[f64; 27]>::try_from(v.as_slice()).map_err(|_| {
                    line.error(1, format!("light `sh=` expects 27 floats, got {}", v.len()))
                })?),
                None => None,
            };
            f.finish(2)?;
            phys.lights.push(LightDecl {
                id,
                kind,
                pose,
                color_rgb,
                intensity,
                radius_m,
                spot_cone_deg,
                shadow,
                shadow_strength,
                environment_path,
                sh_coeffs,
            });
        }
        "media_source" => {
            let ks = f.take_text("kind")?.unwrap_or("video_screen");
            let kind = MediaSourceKind::from_id(ks)
                .ok_or_else(|| line.error(1, format!("unknown media_source kind `{ks}`")))?;
            let media_path = f
                .take_text("media")?
                .ok_or_else(|| line.error(1, "media_source requires `media=`"))?
                .to_owned();
            let pose = read_pose(&mut f)?;
            let size_m = f.take_with("size", places::<2>)?.unwrap_or([1.6, 0.9]);
            let start_flicks = f.take_with("start", read_i64)?.unwrap_or(0);
            let source_in_flicks = f.take_with("source_in", read_i64)?.unwrap_or(0);
            let duration_flicks = f.take_with("dur", read_i64)?;
            let rate_scale = f.take_with("rate", read_number)?.unwrap_or(1.0);
            let gain_db = f.take_with("gain", read_number)?.unwrap_or(0.0);
            let loop_media = f.take_text("loop")?.is_some_and(|s| s == "true");
            let enabled = f.take_text("enabled")?.is_none_or(|s| s != "false");
            f.finish(2)?;
            phys.media_sources.push(MediaSourceDecl {
                id,
                kind,
                media_path,
                pose,
                size_m,
                start_flicks,
                source_in_flicks,
                duration_flicks,
                rate_scale,
                gain_db,
                loop_media,
                enabled,
            });
        }
        "annotate" => {
            phys.annotations.push(read_annotation(id, f, 2)?);
        }
        "port" => {
            let endpoint_a = f
                .take_text("a")?
                .ok_or_else(|| line.error(1, "port requires `a=`"))?
                .to_owned();
            let endpoint_b = f
                .take_text("b")?
                .ok_or_else(|| line.error(1, "port requires `b=`"))?
                .to_owned();
            let ks = f.take_text("kind")?.unwrap_or("mechanical");
            let kind = DiracCouplingKind::from_id(ks)
                .ok_or_else(|| line.error(1, format!("unknown port kind `{ks}`")))?;
            let z0_impedance = f.take_with("z0", read_number)?.unwrap_or(1.0);
            let multirate_substeps = f.take_with("substeps", read_u32)?;
            f.finish(2)?;
            phys.ports.push(DiracPortDecl {
                id,
                endpoint_a,
                endpoint_b,
                kind,
                z0_impedance,
                multirate_substeps,
            });
        }
        "sensor" => {
            let ks = f.take_text("kind")?.unwrap_or("camera");
            let kind = SensorKind::from_id(ks)
                .ok_or_else(|| line.error(1, format!("unknown sensor kind `{ks}`")))?;
            let pose = read_pose(&mut f)?;
            let mount_domain = f.take_text("mount")?.map(str::to_owned);
            let (width, height) = match f.take_text("size")? {
                Some(s) => {
                    let (w, h) = s
                        .split_once(',')
                        .ok_or_else(|| line.error(1, "size must be `W,H`"))?;
                    (
                        Some(read_u32(w).map_err(|e| line.error(1, e))?),
                        Some(read_u32(h).map_err(|e| line.error(1, e))?),
                    )
                }
                None => (None, None),
            };
            let fov_y_deg = f.take_with("fov", read_number)?;
            let look_at = f.take_text("look_at")?.map(str::to_owned);
            let framing = f.take_text("framing")?.map(str::to_owned);
            let headroom = f.take_with("headroom", read_number)?;
            let frame_x = f.take_with("frame_x", read_number)?;
            let avoid = f.take_text("avoid")?.map(str::to_owned);
            let toric = if look_at.is_some()
                || framing.is_some()
                || headroom.is_some()
                || frame_x.is_some()
                || avoid.is_some()
            {
                Some(ToricFramingDecl {
                    look_at: look_at.unwrap_or_default(),
                    framing,
                    headroom,
                    frame_x,
                    avoid,
                })
            } else {
                None
            };
            f.finish(2)?;
            phys.sensors.push(SensorDecl {
                id,
                kind,
                pose,
                mount_domain,
                width,
                height,
                fov_y_deg,
                toric,
            });
        }
        "emitter" => {
            let ks = f.take_text("kind")?.unwrap_or("acoustic_source");
            let kind = EmitterKind::from_id(ks)
                .ok_or_else(|| line.error(1, format!("unknown emitter kind `{ks}`")))?;
            let position = f.take_with("pos", places::<3>)?.unwrap_or([0.0; 3]);
            let velocity = f.take_with("vel", places::<3>)?.unwrap_or([0.0; 3]);
            let intensity = f.take_with("intensity", read_number)?.unwrap_or(1.0);
            let radius = f.take_with("radius", read_number)?;
            let freq_hz = f.take_with("freq", read_number)?;
            f.finish(2)?;
            phys.emitters.push(EmitterDecl {
                id,
                kind,
                position,
                velocity,
                intensity,
                radius,
                freq_hz,
            });
        }
        other => return Err(line.error(1, format!("unknown physics entry `{other}`"))),
    }
    Ok(())
}

pub(super) fn read_annotation(
    id: String,
    mut f: Fields<'_>,
    finish_at: usize,
) -> Step<ControlAnnotation> {
    let line = f.line();
    let domain = f
        .take_text("domain")?
        .ok_or_else(|| line.error(1, "annotate requires `domain=`"))?
        .to_owned();
    let port = f
        .take_text("port")?
        .ok_or_else(|| line.error(1, "annotate requires `port=`"))?
        .to_owned();
    let t_flicks = f.take_with("t", read_i64)?.unwrap_or(0);
    let duration_flicks = f.take_with("dur", read_i64)?;
    let interpolation = match f.take_text("interp")? {
        Some(s) => AnnotationInterpolation::from_id(s)
            .ok_or_else(|| line.error(1, format!("unknown annotation interp `{s}`")))?,
        None => AnnotationInterpolation::Linear,
    };
    let origin = match f.take_text("origin")? {
        Some(s) => AnnotationOrigin::from_id(s)
            .ok_or_else(|| line.error(1, format!("unknown annotation origin `{s}`")))?,
        None => AnnotationOrigin::UserControl,
    };
    let tags: BTreeMap<String, String> = match f.take_text("tags")? {
        Some(raw) => serde_json::from_str(raw)
            .map_err(|e| line.error(1, format!("invalid annotation tags JSON: {e}")))?,
        None => BTreeMap::new(),
    };
    let val_raw = f
        .take_text("value")?
        .ok_or_else(|| line.error(1, "annotate requires `value=` JSON"))?;
    let value = parse_annotation_value_json(val_raw).map_err(|e| line.error(1, e))?;
    f.finish(finish_at)?;
    Ok(ControlAnnotation {
        id,
        domain,
        port,
        t_flicks,
        duration_flicks,
        value,
        interpolation,
        origin,
        tags,
    })
}

fn parse_annotation_value_json(raw: &str) -> Result<AnnotationValue, String> {
    let v: serde_json::Value =
        serde_json::from_str(raw).map_err(|e| format!("invalid annotation value JSON: {e}"))?;
    let kind = v
        .get("kind")
        .and_then(|k| k.as_str())
        .ok_or_else(|| "annotation value requires `kind`".to_owned())?;
    let data = v
        .get("data")
        .ok_or_else(|| "annotation value requires `data`".to_owned())?;
    let as_f64 = |val: &serde_json::Value| -> Result<f64, String> {
        val.as_f64()
            .filter(|x| x.is_finite())
            .ok_or_else(|| "annotation numeric element must be finite".to_owned())
    };
    let as_f64_vec = |val: &serde_json::Value| -> Result<Vec<f64>, String> {
        val.as_array()
            .ok_or_else(|| "annotation vector must be JSON array".to_owned())?
            .iter()
            .map(as_f64)
            .collect()
    };
    match kind {
        "scalar" => Ok(AnnotationValue::Scalar(as_f64(data)?)),
        "vec" => Ok(AnnotationValue::Vec(as_f64_vec(data)?)),
        "map" => {
            let obj = data
                .as_object()
                .ok_or_else(|| "annotation map data must be JSON object".to_owned())?;
            let mut out = BTreeMap::new();
            for (k, val) in obj {
                out.insert(k.clone(), as_f64(val)?);
            }
            Ok(AnnotationValue::Map(out))
        }
        "curve" => {
            let arr = data
                .as_array()
                .ok_or_else(|| "annotation curve data must be JSON array".to_owned())?;
            let mut pts = Vec::with_capacity(arr.len());
            for item in arr {
                let pair = item
                    .as_array()
                    .filter(|a| a.len() == 2)
                    .ok_or_else(|| "curve keyframe must be `[t_flicks, [values...]]`".to_owned())?;
                let t = pair[0]
                    .as_i64()
                    .ok_or_else(|| "curve keyframe timestamp must be integer flicks".to_owned())?;
                let vals = as_f64_vec(&pair[1])?;
                pts.push((t, vals));
            }
            Ok(AnnotationValue::Curve(pts))
        }
        "se3_spline" => {
            let arr = data
                .as_array()
                .ok_or_else(|| "annotation se3_spline data must be JSON array".to_owned())?;
            let mut pts = Vec::with_capacity(arr.len());
            for item in arr {
                let pair = item.as_array().filter(|a| a.len() == 2).ok_or_else(|| {
                    "se3_spline keyframe must be `[t_flicks, {pos, q_wxyz}]`".to_owned()
                })?;
                let t = pair[0]
                    .as_i64()
                    .ok_or_else(|| "se3_spline timestamp must be integer flicks".to_owned())?;
                let pos = pair[1]
                    .get("pos")
                    .or_else(|| pair[1].get("trans"))
                    .ok_or_else(|| "se3_spline pose requires `pos`".to_owned())?;
                let pos_v = as_f64_vec(pos)?;
                let trans = <[f64; 3]>::try_from(pos_v.as_slice())
                    .map_err(|_| "se3_spline `pos` must have 3 floats".to_owned())?;
                let q = pair[1]
                    .get("q_wxyz")
                    .or_else(|| pair[1].get("q"))
                    .ok_or_else(|| "se3_spline pose requires `q_wxyz`".to_owned())?;
                let q_v = as_f64_vec(q)?;
                let q4 = <[f64; 4]>::try_from(q_v.as_slice())
                    .map_err(|_| "se3_spline `q_wxyz` must have 4 floats".to_owned())?;
                pts.push((t, Se3::new(Quat::new(q4[0], q4[1], q4[2], q4[3]), trans)));
            }
            Ok(AnnotationValue::Se3Spline(pts))
        }
        "bool" => {
            Ok(AnnotationValue::Bool(data.as_bool().ok_or_else(|| {
                "annotation bool data must be boolean".to_owned()
            })?))
        }
        "symbol" => Ok(AnnotationValue::Symbol(
            data.as_str()
                .ok_or_else(|| "annotation symbol data must be string".to_owned())?
                .to_owned(),
        )),
        "color" => {
            let v = as_f64_vec(data)?;
            let rgba = <[f64; 4]>::try_from(v.as_slice())
                .map_err(|_| "annotation color data must have 4 floats [r,g,b,a]".to_owned())?;
            Ok(AnnotationValue::Color(rgba))
        }
        "bezier_curve" => {
            let arr = data
                .as_array()
                .ok_or_else(|| "annotation bezier_curve data must be JSON array".to_owned())?;
            let mut keys = Vec::with_capacity(arr.len());
            for item in arr {
                let quad = item.as_array().filter(|a| a.len() == 4).ok_or_else(|| {
                    "bezier_curve keyframe must be `[t_flicks, [values...], [ox,oy], [ix,iy]]`"
                        .to_owned()
                })?;
                let t_flicks = quad[0]
                    .as_i64()
                    .ok_or_else(|| "bezier_curve timestamp must be integer flicks".to_owned())?;
                let values = as_f64_vec(&quad[1])?;
                let out_v = as_f64_vec(&quad[2])?;
                let in_v = as_f64_vec(&quad[3])?;
                let out_tangent = <[f64; 2]>::try_from(out_v.as_slice())
                    .map_err(|_| "bezier_curve out_tangent must have 2 floats".to_owned())?;
                let in_tangent = <[f64; 2]>::try_from(in_v.as_slice())
                    .map_err(|_| "bezier_curve in_tangent must have 2 floats".to_owned())?;
                keys.push(BezierAnnotationKey {
                    t_flicks,
                    values,
                    out_tangent,
                    in_tangent,
                });
            }
            Ok(AnnotationValue::BezierCurve(keys))
        }
        other => Err(format!("unknown annotation value kind `{other}`")),
    }
}

fn validate_visual_mesh_handles(raw: &str) -> Result<(), String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(());
    }
    let Some(inner) = trimmed.strip_prefix('{').and_then(|s| s.strip_suffix('}')) else {
        gauge_model::handles::parse(trimmed)?;
        return Ok(());
    };
    let mut entries = 0usize;
    let mut prev_t: Option<(u8, f64)> = None;
    for entry in inner.split_whitespace() {
        let Some((t_tok, rest)) = entry.split_once(':') else {
            return Err(format!(
                "keyframed handle entry `{entry}` should read time:handles"
            ));
        };
        let (unit, parsed_t) = if let Some(f) = t_tok.strip_suffix('f') {
            (b'f', f.parse::<f64>().ok())
        } else if let Some(s) = t_tok.strip_suffix('s') {
            (b's', s.parse::<f64>().ok())
        } else {
            (0u8, t_tok.parse::<f64>().ok())
        };
        let t = parsed_t
            .filter(|v| v.is_finite())
            .ok_or_else(|| format!("keyframed handle time `{t_tok}` is not a time"))?;
        if let Some((prev_unit, prev)) = prev_t
            && prev_unit == unit
            && t <= prev
        {
            return Err("keyframed handle times must be strictly increasing".to_owned());
        }
        prev_t = Some((unit, t));
        let body = match rest.rsplit_once(':') {
            Some((lhs, rhs))
                if matches!(rhs, "linear" | "hold" | "ease" | "ease-in" | "ease-out")
                    || (rhs.split(',').count() == 4
                        && rhs.split(',').all(|n| n.parse::<f64>().is_ok())) =>
            {
                lhs
            }
            _ => rest,
        };
        gauge_model::handles::parse_key(body)?;
        entries += 1;
    }
    if entries == 0 {
        return Err("empty keyframe list in handles".to_owned());
    }
    Ok(())
}
