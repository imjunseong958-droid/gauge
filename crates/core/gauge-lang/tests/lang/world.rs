//! A sequence's 4D world as a document and a script write it, what each edit does to it, and the
//! forms it was written in before: a shell named `bg_shell…`, and the `world_meta` anchor.

use gauge_lang::legacy::{lift_world_anchor, AnchorFile, Lifted};
use gauge_lang::{apply_script, parse_document, print_document, print_ops, PrintOptions};
use gauge_model::world::{AutoLight, Entity, EntityRole, LensKey, LightSaid, PoseKey, Said, World};
use gauge_model::{Catalog, Id, Op, Project};
use proptest::prelude::*;

/// A camera, a light, two objects, and an environment shell, as a world writes them.
const WORLD: &str = "gauge 1
project name=\"w\"

sequence main name=\"\" rate=24 size=64x36 audio=48000 start=00:00:00:00
  track V1 video
    clip cam gen=camera@1 at=00:00:00:00 dur=00:00:02:00
  track V2 video
    clip key gen=light@1 at=00:00:00:00 dur=00:00:02:00
  track V3 video
    clip sky gen=mesh@1 at=00:00:00:00 dur=00:00:02:00
  track V4 video
    clip hero gen=mesh@1 at=00:00:00:00 dur=00:00:02:00
  track V5 video
    clip prop gen=mesh@1 at=00:00:00:00 dur=00:00:02:00 parent=hero
";

fn read(document: &str) -> Project {
    parse_document(document, Catalog::builtin())
        .unwrap_or_else(|errors| panic!("{document}\n{errors:?}"))
        .project
}

fn printed(project: &Project) -> String {
    print_document(project, Catalog::builtin(), PrintOptions::default())
}

fn run(project: &Project, script: &str) -> Project {
    apply_script(project, Catalog::builtin(), script)
        .unwrap_or_else(|errors| panic!("`{script}`: {errors:?}"))
        .project
}

fn id(text: &str) -> Id {
    Id::new(text).expect("an id")
}

fn role(project: &Project, clip: &str) -> EntityRole {
    let at = project.locate(clip).expect("the clip");
    project.clip_at(at).role
}

fn finite() -> impl Strategy<Value = f64> {
    prop_oneof![
        prop::num::f64::NORMAL | prop::num::f64::SUBNORMAL | prop::num::f64::ZERO,
        -10.0..10.0f64,
    ]
}

fn places<const N: usize>() -> impl Strategy<Value = [f64; N]> {
    prop::collection::vec(finite(), N)
        .prop_map(|values| <[f64; N]>::try_from(values.as_slice()).expect("as many as asked for"))
}

fn text() -> impl Strategy<Value = String> {
    prop::collection::vec(any::<char>(), 0..6).prop_map(String::from_iter)
}

fn said() -> impl Strategy<Value = Said> {
    prop_oneof![
        Just(Said::None),
        any::<bool>().prop_map(Said::Bool),
        finite().prop_map(Said::Number),
        text().prop_map(Said::Text),
    ]
}

fn saids() -> impl Strategy<Value = Vec<(String, Said)>> {
    prop::collection::btree_map("[a-z][a-z0-9_]{0,6}", said(), 0..4)
        .prop_map(|values| values.into_iter().collect())
}

fn lens_key() -> impl Strategy<Value = LensKey> {
    places::<8>().prop_map(|[t, x, y, z, pan, tilt, roll, fov]| LensKey {
        t,
        x,
        y,
        z,
        pan,
        tilt,
        roll,
        fov,
    })
}

fn light_said() -> impl Strategy<Value = LightSaid> {
    (
        (text(), places::<3>(), text(), finite(), finite()),
        (
            prop::option::of(finite()),
            prop::option::of(text()),
            prop::option::of(prop::collection::vec(finite(), 0..4)),
        ),
    )
        .prop_map(
            |((kind, at, color, intensity, shadow), (size, image, sh))| LightSaid {
                kind,
                at,
                color,
                intensity,
                shadow,
                size,
                image,
                sh,
            },
        )
}

fn pose_key() -> impl Strategy<Value = PoseKey> {
    (
        finite(),
        places::<3>(),
        prop::option::of(places::<3>()),
        prop::option::of(places::<4>()),
    )
        .prop_map(|(t, at, turn, q)| PoseKey { t, at, turn, q })
}

/// What a world keeps of the clip `of`.
fn entity(of: &'static str) -> impl Strategy<Value = Entity> {
    (
        (
            prop::option::of(places::<2>()),
            prop::option::of(prop::option::of(prop::sample::select(vec!["hero", "gone"]))),
            prop::option::of(places::<3>()),
            prop::option::of(places::<3>()),
            prop::option::of(places::<3>()),
        ),
        (prop::collection::vec(pose_key(), 0..3), saids(), saids()),
    )
        .prop_map(
            move |((retime, parent, mid, min, max), (base, has, said))| Entity {
                id: id(of),
                retime,
                parent: parent.map(|parent| parent.map(id)),
                mid,
                min,
                max,
                base,
                has,
                said,
            },
        )
}

fn ids() -> impl Strategy<Value = Vec<Id>> {
    prop::collection::vec(
        prop::sample::select(vec!["key", "fill", "hero", "prop", "sky"]),
        0..4,
    )
    .prop_map(|ids| ids.into_iter().map(id).collect())
}

fn world() -> impl Strategy<Value = World> {
    (
        (
            prop::option::of(0.001..1000.0f64),
            prop::option::of(0.001..1000.0f64),
            prop::collection::vec(lens_key(), 0..3),
        ),
        (
            prop::option::of(light_said()),
            prop::option::of(prop::option::of(light_said())),
            ids(),
            ids(),
        ),
        prop::collection::vec(prop::sample::select(vec!["hero", "prop", "sky"]), 0..3),
        (entity("hero"), entity("prop"), entity("sky")),
    )
        .prop_map(
            |(
                (fps, seconds, base_camera),
                (key, fill, light_order, object_order),
                kept,
                (hero, prop, sky),
            )| {
                let mut auto_lights = vec![AutoLight {
                    id: id("key"),
                    said: key,
                }];
                if let Some(said) = fill {
                    auto_lights.push(AutoLight {
                        id: id("fill"),
                        said,
                    });
                }
                let mut entities: Vec<Entity> = Vec::new();
                for of in kept {
                    let entity = match of {
                        "hero" => hero.clone(),
                        "prop" => prop.clone(),
                        _ => sky.clone(),
                    };
                    if !entities.iter().any(|had| had.id == entity.id) {
                        entities.push(entity);
                    }
                }
                World {
                    fps,
                    seconds,
                    base_camera,
                    auto_lights,
                    light_order,
                    object_order,
                    entities,
                    ..World::default()
                }
            },
        )
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 256, ..ProptestConfig::default() })]

    /// Any world, and any role of each mesh, prints, reads back as itself, and prints as it
    /// read; and a script that gives a sequence that world replays as itself.
    #[test]
    fn any_world_reads_as_written_and_prints_as_it_reads(
        world in world(),
        roles in prop::collection::vec(prop::sample::select(EntityRole::ALL.to_vec()), 3),
    ) {
        let base = read(WORLD);
        let mut project = base.clone();
        project.sequences[0].world = Some(world.clone());
        for (clip, role) in ["sky", "hero", "prop"].into_iter().zip(&roles) {
            let at = project.locate(clip).expect("the clip");
            project.clip_at_mut(at).role = *role;
        }
        let text = printed(&project);
        let once = read(&text);
        prop_assert_eq!(&once, &project, "{}", text);
        prop_assert_eq!(printed(&once), text);

        let ops = vec![Op::SetWorld { sequence: id("main"), world: Some(world) }];
        let script = print_ops(&base, Catalog::builtin(), &ops);
        let applied = apply_script(&base, Catalog::builtin(), &script)
            .unwrap_or_else(|errors| panic!("{script}\n{errors:?}"));
        prop_assert_eq!(&applied.ops, &ops, "{}", script);
        prop_assert_eq!(print_ops(&base, Catalog::builtin(), &applied.ops), script);
    }
}

#[test]
fn a_world_is_written_under_its_sequence_before_its_tracks() {
    let document = WORLD.replace(
        "  track V1 video\n",
        "  world seconds=2.5 objects=prop,hero
    camera t=0 x=0.1 y=0 z=0 pan=5 tilt=0 roll=0 fov=40
    light key kind=point at=0.5,-1,1 color=\"#ffffff\" intensity=1.2 shadow=0.5 sh=\"\"
    object hero retime=2,0.1 parent=\"\" mid=0.4,-0.1,2
      key t=0 at=0.4,-0.1,2 turn=0,90,0
      has roughness=0.3 visible=false title_text=\"Hi \\\"there\\\"\"
      said roughness=none
  track V1 video\n",
    );
    let project = read(&document);
    let world = project.sequences[0].world.as_ref().expect("the world");
    assert_eq!(world.seconds, Some(2.5));
    assert_eq!(world.object_order, [id("prop"), id("hero")]);
    assert_eq!(world.base_camera[0].pan, 5.0);
    assert_eq!(world.auto_lights[0].said.as_ref().unwrap().sh, Some(vec![]));
    let hero = world.entity("hero").expect("hero");
    assert_eq!(hero.parent, Some(None));
    assert_eq!(hero.base[0].turn, Some([0.0, 90.0, 0.0]));
    assert_eq!(
        hero.has[2],
        (
            "title_text".to_owned(),
            Said::Text("Hi \"there\"".to_owned())
        )
    );
    assert_eq!(printed(&project), document);

    for (bad, says) in [
        ("    camera t=0\n", "a camera key says `x=`"),
        ("    object hero\n    object hero\n", "keeps `hero` twice"),
        ("    key t=0 at=0,0,0\n", "not `key`"),
        (
            "      key t=0 at=0,0,0\n",
            "key, has, and said lines belong under an object",
        ),
        ("    object hero mid=1,2\n", "is 3 numbers"),
        ("    object hero\n      has a=b\n", "text is quoted"),
        // One `has` and one `said` line an object: a second would put the first out of mind.
        (
            "    object hero\n      has a=1\n      has b=2\n",
            "`hero` has one `has` line",
        ),
        (
            "    object hero\n      said a=1\n      key t=0 at=0,0,0\n      said b=2\n",
            "`hero` has one `said` line",
        ),
    ] {
        let document = WORLD.replace(
            "  track V1 video\n",
            &format!("  world\n{bad}  track V1 video\n"),
        );
        let errors = parse_document(&document, Catalog::builtin()).expect_err(bad);
        assert!(
            errors.iter().any(|error| error.message.contains(says)),
            "{bad}: {errors:?}"
        );
    }
    let twice = WORLD.replace("  track V1 video\n", "  world\n  world\n  track V1 video\n");
    assert!(parse_document(&twice, Catalog::builtin()).is_err());
}

#[test]
fn a_shell_named_as_before_roles_reads_as_one_and_is_written_with_its_role() {
    let document = WORLD
        .replace("clip sky gen=mesh@1", "clip bg_shell_sky gen=mesh@1")
        .replace(
            "    clip prop",
            "    clip bg_shell_title gen=title@1 at=00:00:00:00 dur=00:00:02:00\n  track V6 video\n    clip prop",
        );
    let project = read(&document);
    assert_eq!(role(&project, "bg_shell_sky"), EntityRole::EnvironmentShell);
    // Only a mesh was ever a shell by its name.
    assert_eq!(role(&project, "bg_shell_title"), EntityRole::Foreground);
    assert_eq!(role(&project, "hero"), EntityRole::Foreground);
    let text = printed(&project);
    assert!(
        text.contains("clip bg_shell_sky gen=mesh@1 at=00:00:00:00 dur=00:00:02:00 role=shell\n"),
        "{text}"
    );
    assert!(
        !text.contains("bg_shell_title gen=title@1 at=00:00:00:00 dur=00:00:02:00 role"),
        "{text}"
    );
    assert_eq!(read(&text), project);

    // A role a document writes is the one it has, a shell's name or not.
    let said = text.replace("role=shell", "role=foreground");
    let project = read(&said);
    assert_eq!(role(&project, "bg_shell_sky"), EntityRole::Foreground);
    assert_eq!(printed(&project), said);
    let plate = run(&project, "set hero role=plate");
    assert_eq!(role(&plate, "hero"), EntityRole::BackdropPlate);
    let applied = apply_script(&project, Catalog::builtin(), "set hero role=plate").unwrap();
    assert_eq!(
        print_ops(&project, Catalog::builtin(), &applied.ops),
        "set hero role=plate\n"
    );
    // A mesh an edit makes under a shell's name of before is one too, as it was for a script
    // of before, unless the script says otherwise; and the document then says so itself.
    let made = run(
        &project,
        "overwrite gen=mesh@1 at=0f dur=24f on=V1 as=bg_shell_room\n\
         overwrite gen=mesh@1 at=0f dur=24f on=V2 as=bg_shell_actor\n\
         set bg_shell_actor role=foreground\n\
         overwrite gen=title@1 at=0f dur=24f on=V3 as=bg_shell_card",
    );
    assert_eq!(role(&made, "bg_shell_room"), EntityRole::EnvironmentShell);
    assert_eq!(role(&made, "bg_shell_actor"), EntityRole::Foreground);
    assert_eq!(role(&made, "bg_shell_card"), EntityRole::Foreground);
    let text = printed(&made);
    let line = |clip: &str| {
        text.lines()
            .find(|line| line.trim_start().starts_with(&format!("clip {clip} ")))
            .unwrap_or_else(|| panic!("no {clip} in {text}"))
            .to_owned()
    };
    assert!(line("bg_shell_room").ends_with(" role=shell"), "{text}");
    assert!(
        line("bg_shell_actor").ends_with(" role=foreground"),
        "{text}"
    );
    assert!(!line("bg_shell_card").contains("role="), "{text}");
    assert_eq!(read(&text), made);
    let errors = apply_script(&project, Catalog::builtin(), "set hero role=sky").unwrap_err();
    assert!(
        errors[0]
            .message
            .contains("not foreground, shell, or plate"),
        "{errors:?}"
    );
}

/// The anchor of a world an author wrote with an edited camera, a retimed object, an object
/// whose material and parent the document does not say, and the lights it wrote itself.
fn anchor() -> serde_json::Value {
    serde_json::json!({
        "asset": {"version": "2.0", "extras": {"gauge": {
            "schema": "gauge.world.v2",
            "fps": 30.0,
            "duration_s": 2.5,
            "camera_base_keys": [{"t": 0.0, "x": 0.1, "y": 0.0, "z": 0.0, "pan": 5.0, "tilt": 0.0, "roll": 0.0}],
            "auto_lights": ["key"],
            "auto_lights_said": [{
                "id": "key", "kind": "point", "pos": [0.5, -1.0, 1.0], "color": "#ffffff",
                "intensity": 1.2, "shadow": 0.5, "size": null, "image": null, "sh_coeffs": null
            }],
            "object_order": ["prop", "hero"],
            "objects": {
                "hero": {
                    "retime": [2.0, 0.1],
                    "material": {"roughness": 0.3, "metallic": 0.0, "emissive": 0.0},
                    "parent_id": null,
                    "base_track": [[0.0, {"t": [0.4, -0.1, 2.0], "euler_deg": [0.0, 90.0, 0.0]}]],
                    "mid_world": [0.4, -0.1, 2.0],
                    "fields": {"title_text": "Hi", "visible": false},
                    "doc": {
                        "material": {"roughness": 0.5, "metallic": 0.0, "emissive": 0.0},
                        "parent_id": "prop",
                        "fields": {"title_text": null, "visible": true}
                    }
                }
            }
        }}}
    })
}

/// [`anchor`]'s world, as a document says it.
const LIFTED: &str = "  world frame=legacy_y_down fps=30 seconds=2.5 objects=prop,hero
    camera t=0 x=0.1 y=0 z=0 pan=5 tilt=0 roll=0 fov=40
    light key kind=point at=0.5,-1,1 color=\"#ffffff\" intensity=1.2 shadow=0.5
    object hero retime=2,0.1 parent=\"\" mid=0.4,-0.1,2
      key t=0 at=0.4,-0.1,2 turn=0,90,0
      has emissive=0 metallic=0 roughness=0.3 title_text=\"Hi\" visible=false
      said emissive=0 metallic=0 roughness=0.5 title_text=none visible=true parent_id=\"prop\"
";

#[test]
fn an_anchor_is_lifted_into_the_world_it_kept_and_its_clip_is_gone() {
    let old = format!(
        "{WORLD}  track META video\n    clip world_meta gen=mesh@1 at=00:00:00:00 dur=00:00:02:00 enabled=false\n      set file=\"assets/world_0123456789ab.glb\"\n"
    );
    let loaded = read(&old);
    let mut project = loaded.clone();
    let mut asked = Vec::new();
    let lifted = lift_world_anchor(&mut project, 0, &mut |file: &str| {
        asked.push(file.to_owned());
        AnchorFile::Read(anchor())
    });
    assert_eq!(asked, ["assets/world_0123456789ab.glb"]);
    assert_eq!(
        lifted,
        Lifted::Lifted {
            clip: id("world_meta"),
            file: "assets/world_0123456789ab.glb".to_owned()
        }
    );
    assert!(project.locate("world_meta").is_none());
    assert!(project.retired.contains(&id("world_meta")));

    // Old, loaded and saved, reads as the new form, which a save writes as it read.
    let saved = printed(&project);
    let new = format!("{WORLD}  track META video\n")
        .replace("  track V1 video\n", &format!("{LIFTED}  track V1 video\n"))
        .replace(
            "project name=\"w\"",
            "project name=\"w\" retired=world_meta",
        );
    assert_eq!(saved, new);
    let again = read(&saved);
    assert_eq!(again, project);
    assert_eq!(printed(&again), saved);
    let mut twice = again.clone();
    assert_eq!(
        lift_world_anchor(&mut twice, 0, &mut |_| unreachable!()),
        Lifted::Nothing
    );

    // A file that is not there leaves the world the clips say; one that cannot be read, all
    // as it was.
    let mut missing = loaded.clone();
    let lifted = lift_world_anchor(&mut missing, 0, &mut |_| AnchorFile::Missing);
    assert!(matches!(lifted, Lifted::Missing { .. }), "{lifted:?}");
    assert_eq!(missing.sequences[0].world, None);
    assert!(missing.locate("world_meta").is_none());
    let mut unread = loaded.clone();
    let lifted = lift_world_anchor(&mut unread, 0, &mut |_| AnchorFile::Unread("bad".into()));
    assert!(matches!(lifted, Lifted::Unread { .. }), "{lifted:?}");
    assert_eq!(unread, loaded);
}

#[test]
fn a_split_object_is_the_same_thing_of_the_world_and_a_deleted_one_is_forgotten() {
    let document = WORLD.replace(
        "  track V1 video\n",
        "  world lights=key objects=prop,hero
    light key
    object hero retime=2,0.1
  track V1 video\n",
    );
    let project = read(&document);
    let cut = run(&project, "split hero at=12f as=hero2");
    let world = cut.sequences[0].world.as_ref().unwrap();
    assert_eq!(world.object_order, [id("prop"), id("hero"), id("hero2")]);
    assert_eq!(world.entity("hero2").unwrap().retime, Some([2.0, 0.1]));
    let cut = run(&cut, "split key at=12f as=key2");
    let world = cut.sequences[0].world.as_ref().unwrap();
    assert_eq!(world.light_order, [id("key"), id("key2")]);
    assert_eq!(
        world.auto_lights.len(),
        1,
        "the lights it wrote are as written"
    );

    let gone = run(&cut, "delete hero key");
    let world = gone.sequences[0].world.as_ref().unwrap();
    assert!(world.entity("hero").is_none());
    assert!(world.entity("hero2").is_some());
    assert_eq!(world.object_order, [id("prop"), id("hero2")]);
    assert_eq!(world.light_order, [id("key2")]);
    assert_eq!(world.auto_lights[0].id, id("key"));
    assert_eq!(read(&printed(&gone)), gone);

    let removed = run(&gone, "world remove");
    assert_eq!(removed.sequences[0].world, None);
    let set = run(
        &removed,
        "world set seconds=3\n  object hero2 retime=1,0.5\nset hero2 role=plate",
    );
    let world = set.sequences[0].world.as_ref().unwrap();
    assert_eq!(world.seconds, Some(3.0));
    assert_eq!(world.entity("hero2").unwrap().retime, Some([1.0, 0.5]));
    assert_eq!(role(&set, "hero2"), EntityRole::BackdropPlate);
}

#[test]
fn metric_y_up_world_is_default_and_legacy_frame_round_trips() {
    let base = read(WORLD);
    let metric = run(
        &base,
        "world set frame=metric_y_up strata=60,240,48000 seconds=4\n  object hero mid=0,1,0",
    );
    let text = printed(&metric);
    // MetricYUp is canonical default so `frame=` is omitted on print.
    assert!(!text.contains("frame="));
    assert!(text.contains("strata=60,240,48000"));
    let parsed = read(&text);
    assert_eq!(parsed, metric);
    let w = parsed.sequences[0].world.as_ref().unwrap();
    assert_eq!(w.frame, gauge_model::world::SpatialFrame::MetricYUp);
    assert_eq!(
        w.clock_strata
            .as_ref()
            .unwrap()
            .acoustic_substeps_per_macro(),
        Some(200)
    );
    // Legacy Y-down worlds print `frame=legacy_y_down` explicitly and round-trip losslessly.
    let legacy = run(
        &base,
        "world set frame=legacy_y_down seconds=4\n  object hero mid=0,1,0",
    );
    let legacy_text = printed(&legacy);
    assert!(legacy_text.contains("frame=legacy_y_down"));
    assert_eq!(read(&legacy_text), legacy);
}

#[test]
fn physics_system_round_trips_losslessly_in_gauge_document() {
    use gauge_model::world::physics::{GeoGraphSpec, Se3};
    use gauge_model::world::{
        ColliderDecl, DiracCouplingKind, DiracPortDecl, EmitterDecl, EmitterKind, MpmMaterialDecl,
        PhysicsDomainSpec, PhysicsSystem, SensorDecl, SensorKind,
    };
    let mut project = read(WORLD);
    let mut w = gauge_model::World::metric_y_up();
    w.seconds = Some(2.0);
    w.physics = Some(Box::new(PhysicsSystem {
        gravity: [0.0, -9.81, 0.0],
        ground_y: Some(0.0),
        substeps: 6,
        domains: vec![
            PhysicsDomainSpec::RigidBody {
                id: "crate_01".to_owned(),
                pose: Se3::from_translation([0.2, 0.6, -0.4]),
                linear_vel: [0.1, 0.0, 0.0],
                angular_vel: [0.0; 3],
                mass: 2.5,
                restitution: 0.3,
                friction: 0.6,
                collider: ColliderDecl::Box {
                    half_extents: [0.15, 0.15, 0.15],
                },
                color: [0.8, 0.3, 0.2],
                is_static: false,
            },
            PhysicsDomainSpec::Mpm {
                id: "water".to_owned(),
                graph: GeoGraphSpec::parse_json(
                    r#"{"nodes":[{"id":"b","op":"seed_box","size":[0.2,0.2,0.2],"divs":[1,1,1]}]}"#,
                )
                .unwrap(),
                material: MpmMaterialDecl::Liquid {
                    bulk_modulus: 300.0,
                    gamma: 3.0,
                    viscosity: 0.04,
                },
                dims: [12, 12, 12],
                voxel_size: 0.1,
                origin: [-0.6, 0.0, -0.6],
                density: 1000.0,
                field_wrangle: None,
                particle_spacing: None,
                initial_velocity: [0.0; 3],
                integrator: gauge_model::world::MpmIntegratorDecl::ExplicitApic,
                flip_ratio: 0.0,
                boundary_friction: None,
                cfl: None,
            },
            PhysicsDomainSpec::Fluid {
                id: "plume".to_owned(),
                dims: [8, 8, 8],
                voxel_size: 0.1,
                origin: [-0.4, 0.0, -0.4],
                buoyancy_beta: 1.5,
                vorticity_confinement: 0.25,
                field_wrangle: None,
                advection: gauge_model::world::FluidAdvectionDecl::MacCormack,
                turbulence: gauge_model::world::FluidTurbulenceDecl::LegacyVorticity,
                open_top: true,
                use_mgpcg: true,
                density_dissipation: None,
                temperature_cooling: None,
                multiphase: None,
            },
            PhysicsDomainSpec::CosseratRod {
                id: "cable".to_owned(),
                points: vec![[0.0, 0.8, 0.0], [0.4, 0.8, 0.0]],
                radius: 0.01,
                density: 1200.0,
                stretch_compliance: 1e-4,
                bend_compliance: 1e-3,
                twist_compliance: 1e-3,
                pinned_nodes: Vec::new(),
            },
            PhysicsDomainSpec::AcousticCavity {
                id: "room".to_owned(),
                dims: [8, 8, 8],
                voxel_size: 0.25,
                origin: [-1.0, 0.0, -1.0],
                speed_of_sound: 343.0,
                air_density: 1.225,
                absorption: None,
                material: None,
            },
        ],
        ports: vec![DiracPortDecl {
            id: "p0".to_owned(),
            endpoint_a: "crate_01".to_owned(),
            endpoint_b: "room".to_owned(),
            kind: DiracCouplingKind::VibroAcoustic,
            z0_impedance: 413.0,
            multirate_substeps: Some(200),
        }],
        sensors: vec![SensorDecl {
            id: "cam0".to_owned(),
            kind: SensorKind::Camera,
            pose: Se3::from_translation([0.0, 1.0, 2.5]),
            mount_domain: None,
            width: Some(64),
            height: Some(48),
            fov_y_deg: Some(50.0),
            toric: None,
        }],
        emitters: vec![EmitterDecl {
            id: "hum".to_owned(),
            kind: EmitterKind::AcousticSource,
            position: [0.5, 0.4, -0.3],
            velocity: [0.0; 3],
            intensity: 0.8,
            radius: None,
            freq_hz: Some(220.0),
        }],
        lights: Vec::new(),
        media_sources: Vec::new(),
        annotations: Vec::new(),
    }));
    project.sequences[0].world = Some(w);
    let text = printed(&project);
    assert!(text.contains("physics gravity=0,-9.81,0 ground=0 substeps=6"));
    // Default advanced options are omitted on print for backwards compatibility.
    assert!(!text.contains("advection="));
    assert!(!text.contains("integrator="));
    assert!(!text.contains("open_top="));
    let parsed = read(&text);
    assert_eq!(parsed, project);
}

#[test]
fn physics_advanced_domain_options_round_trip_losslessly() {
    use gauge_model::world::physics::{GeoGraphSpec, Se3};
    use gauge_model::world::{
        FluidAdvectionDecl, FluidMultiphaseDecl, FluidTurbulenceDecl, MpmIntegratorDecl,
        MpmMaterialDecl, PhysicsDomainSpec, PhysicsSystem,
    };

    let mut project = read(WORLD);
    let mut w = gauge_model::World::metric_y_up();
    let box_g = GeoGraphSpec::parse_json(
        r#"{"nodes":[{"id":"b","op":"seed_box","size":[0.2,0.2,0.2],"divs":[1,1,1]}]}"#,
    )
    .unwrap();
    w.physics = Some(Box::new(PhysicsSystem {
        gravity: [0.0, -9.81, 0.0],
        ground_y: Some(0.0),
        substeps: 4,
        domains: vec![
            PhysicsDomainSpec::Fluid {
                id: "sgs_plume".to_owned(),
                dims: [10, 12, 10],
                voxel_size: 0.08,
                origin: [-0.4, 0.0, -0.4],
                buoyancy_beta: 2.0,
                vorticity_confinement: 0.0,
                field_wrangle: None,
                advection: FluidAdvectionDecl::CovectorFlowMap { reinit_interval: 6 },
                turbulence: FluidTurbulenceDecl::SymplecticReservoirSgs {
                    gamma_helical: 0.3,
                    gamma_curl: 0.12,
                    eddy_viscosity: 0.015,
                    t_sgs_scale: 0.4,
                    vorticity_mode: true,
                    seed: 7,
                },
                open_top: false,
                use_mgpcg: false,
                density_dissipation: Some(0.05),
                temperature_cooling: Some(0.4),
                multiphase: Some(FluidMultiphaseDecl {
                    rho_heavy: 1000.0,
                    rho_light: 1.2,
                    surface_tension_sigma: 0.072,
                    interface_y: 0.3,
                }),
            },
            PhysicsDomainSpec::AcousticCavity {
                id: "anechoic_box".to_owned(),
                dims: [6, 6, 6],
                voxel_size: 0.25,
                origin: [-0.75, 0.0, -0.75],
                speed_of_sound: 343.0,
                air_density: 1.225,
                absorption: Some(1.0),
                material: Some("anechoic".to_owned()),
            },
            PhysicsDomainSpec::Mpm {
                id: "impm_gel".to_owned(),
                graph: box_g.clone(),
                material: MpmMaterialDecl::NeoHookean {
                    youngs_modulus: 6000.0,
                    poisson_ratio: 0.3,
                },
                dims: [12, 12, 12],
                voxel_size: 0.05,
                origin: [-0.3, 0.0, -0.3],
                density: 950.0,
                field_wrangle: None,
                particle_spacing: Some(0.03),
                initial_velocity: [0.5, -0.2, 0.1],
                integrator: MpmIntegratorDecl::ImplicitCg {
                    max_cg_iters: 40,
                    tol: 1e-5,
                },
                flip_ratio: 0.45,
                boundary_friction: Some(0.6),
                cfl: Some(0.35),
            },
            PhysicsDomainSpec::Articulation {
                id: "hydro_arm".to_owned(),
                urdf_xml: None,
                base_pose: Se3::from_translation([0.0, 0.5, 0.0]),
                initial_q: vec![0.1, -0.2],
                use_hydroelastic: true,
                enable_self_collision: true,
                hydroelastic_modulus: Some(3.5e6),
            },
            PhysicsDomainSpec::Cloth {
                id: "flag".to_owned(),
                graph: box_g.clone(),
                stretch_stiffness: 25.0,
                bending_stiffness: 0.3,
                damping: 0.04,
                use_ipc: true,
                pinned_vertices: vec![0, 3],
                area_density: Some(0.45),
                contact_margin: Some(0.008),
                self_collision: true,
            },
            PhysicsDomainSpec::TetFem {
                id: "jello".to_owned(),
                graph: box_g,
                youngs_modulus: 4500.0,
                poisson_ratio: 0.35,
                density: 980.0,
                damping: Some(0.05),
                pinned_vertices: vec![0, 1],
            },
            PhysicsDomainSpec::CosseratRod {
                id: "arch_wire".to_owned(),
                points: vec![[0.0, 0.5, 0.0], [0.2, 0.7, 0.0], [0.4, 0.5, 0.0]],
                radius: 0.012,
                density: 800.0,
                stretch_compliance: 1e-5,
                bend_compliance: 2e-3,
                twist_compliance: 3e-3,
                pinned_nodes: vec![0, 2],
            },
        ],
        ..Default::default()
    }));
    project.sequences[0].world = Some(w);
    let text = printed(&project);
    assert!(text.contains("advection=\"covector_flow_map:6\""));
    assert!(
        text.contains("integrator=\"implicit_cg:40,0.00001\"")
            || text.contains("integrator=\"implicit_cg:40,1e-5\"")
    );
    assert!(text.contains("hydroelastic=true"));
    assert!(text.contains("self_collision=true"));
    assert!(text.contains("pins=0,2"));
    assert!(text.contains(
        "tet_fem jello youngs=4500 poisson=0.35 density=980 damping=0.05 pins=0,1 graph="
    ));
    let parsed = read(&text);
    assert_eq!(parsed, project);
}

#[test]
fn post_daw_acoustic_body_circuit_annotations_and_audio_atomic_round_trip() {
    use gauge_model::world::physics::Se3;
    use gauge_model::world::{
        AnnotationInterpolation, AnnotationOrigin, AnnotationTable, AnnotationValue,
        ControlAnnotation, PhysicsDomainSpec, PhysicsSystem,
    };
    use std::collections::BTreeMap;

    let mut project = read(
        r#"gauge 1

project name="PostDaw"

sequence s1 rate=24 size=160x90 audio=48000
  track a1 audio
    clip body_synth gen=audio.atomic@1 at=0s dur=1s
      set graph="{\"num_nodes\":2}"
"#,
    );
    let mut w = gauge_model::World::metric_y_up();
    let mut map_val = BTreeMap::new();
    map_val.insert("bow_force".to_owned(), 0.75);
    map_val.insert("bow_vel".to_owned(), 0.35);
    let mut tags = BTreeMap::new();
    tags.insert("voice".to_owned(), "solo".to_owned());
    w.physics = Some(Box::new(PhysicsSystem {
        domains: vec![
            PhysicsDomainSpec::AcousticBody {
                id: "cello".to_owned(),
                pose: Se3::from_translation([0.5, 0.8, -0.2]),
                graph_json: "{\"num_nodes\":2}".to_owned(),
                material: "wood".to_owned(),
            },
            PhysicsDomainSpec::AnalogCircuit {
                id: "moog".to_owned(),
                pose: Se3::from_translation([-0.5, 0.4, 0.0]),
                graph_json: "{\"num_nodes\":3}".to_owned(),
            },
        ],
        annotations: vec![
            ControlAnnotation {
                id: "a_scalar".to_owned(),
                domain: "arm".to_owned(),
                port: "joint_torque".to_owned(),
                t_flicks: 0,
                duration_flicks: Some(352_800_000),
                value: AnnotationValue::Scalar(2.5),
                interpolation: AnnotationInterpolation::Impulse,
                origin: AnnotationOrigin::UserControl,
                tags: BTreeMap::new(),
            },
            ControlAnnotation {
                id: "a_vec".to_owned(),
                domain: "arm".to_owned(),
                port: "joint_torque".to_owned(),
                t_flicks: 11_760_000,
                duration_flicks: None,
                value: AnnotationValue::Vec(vec![1.0, -0.5]),
                interpolation: AnnotationInterpolation::StepZoh,
                origin: AnnotationOrigin::UserControl,
                tags: BTreeMap::new(),
            },
            ControlAnnotation {
                id: "a_map".to_owned(),
                domain: "cello".to_owned(),
                port: "bow_contact".to_owned(),
                t_flicks: 0,
                duration_flicks: Some(705_600_000),
                value: AnnotationValue::Map(map_val),
                interpolation: AnnotationInterpolation::Linear,
                origin: AnnotationOrigin::UserControl,
                tags,
            },
            ControlAnnotation {
                id: "a_curve".to_owned(),
                domain: "moog".to_owned(),
                port: "v_in".to_owned(),
                t_flicks: 0,
                duration_flicks: Some(705_600_000),
                value: AnnotationValue::Curve(vec![(0, vec![0.0]), (705_600_000, vec![5.0])]),
                interpolation: AnnotationInterpolation::Pchip,
                origin: AnnotationOrigin::UserControl,
                tags: BTreeMap::new(),
            },
            ControlAnnotation {
                id: "a_cam".to_owned(),
                domain: "cam0".to_owned(),
                port: "se3_pose".to_owned(),
                t_flicks: 0,
                duration_flicks: Some(705_600_000),
                value: AnnotationValue::Se3Spline(vec![
                    (0, Se3::from_translation([0.0, 1.0, 2.5])),
                    (705_600_000, Se3::from_translation([0.5, 1.1, 2.0])),
                ]),
                interpolation: AnnotationInterpolation::Se3LieSpline,
                origin: AnnotationOrigin::AutoRecordedEvent,
                tags: BTreeMap::new(),
            },
        ],
        ..Default::default()
    }));
    let table = AnnotationTable {
        records: w.physics.as_ref().unwrap().annotations.clone(),
    };
    let parsed_table: serde_json::Value =
        serde_json::from_str(&table.to_json()).expect("valid AnnotationTable JSON");
    assert_eq!(parsed_table.as_array().unwrap().len(), 5);
    assert_eq!(table.to_jsonl().lines().count(), 5);

    project.sequences[0].world = Some(w);
    let text = printed(&project);
    assert!(text.contains("gen=audio.atomic@1"));
    assert!(text.contains("acoustic_body cello pos=0.5,0.8,-0.2 q=1,0,0,0 material=wood graph="));
    assert!(text.contains("circuit moog pos=-0.5,0.4,0 q=1,0,0,0 graph="));
    assert!(text.contains(
        "annotate a_scalar domain=arm port=joint_torque t=0 dur=352800000 interp=impulse"
    ));
    assert!(text.contains("annotate a_cam domain=cam0 port=se3_pose t=0 dur=705600000 interp=se3_lie_spline origin=auto_recorded_event"));
    let parsed = read(&text);
    assert_eq!(parsed, project);
}

#[test]
fn unified_layer_p_and_layer_e_output_graph_round_trip() {
    use gauge_model::world::physics::Se3;
    use gauge_model::world::{
        AnnotationInterpolation, AnnotationOrigin, AnnotationValue, BezierAnnotationKey,
        ControlAnnotation, LightDecl, LightKind, MediaSourceDecl, MediaSourceKind,
    };
    use gauge_model::{ObserverCut, OutputKernelOp, OutputOverlay, OverlayKind};
    use std::collections::BTreeMap;

    let mut project = read(WORLD);
    let mut w = gauge_model::World::metric_y_up();
    w.add_visual_mesh(
        "stage",
        Se3::from_translation([0.0, 0.0, -2.0]),
        Some("assets/stage.glb".into()),
        None,
        true,
    )
    .add_light(LightDecl {
        id: "sun".into(),
        kind: LightKind::Directional,
        pose: Se3::from_translation([1.0, 6.0, 2.0]),
        color_rgb: [1.0, 0.96, 0.9],
        intensity: 3.2,
        radius_m: Some(0.25),
        spot_cone_deg: None,
        shadow: true,
        environment_path: None,
        ..Default::default()
    })
    .add_media_source(MediaSourceDecl {
        id: "screen0".into(),
        kind: MediaSourceKind::VideoScreen,
        media_path: "media/clip.mp4".into(),
        pose: Se3::from_translation([0.0, 1.5, -3.0]),
        size_m: [3.2, 1.8],
        start_flicks: 705_600_000,
        source_in_flicks: 11_760_000,
        duration_flicks: Some(1_411_200_000),
        rate_scale: 1.0,
        gain_db: -3.0,
        loop_media: true,
        enabled: true,
    })
    .add_media_source(MediaSourceDecl {
        id: "score_bed".into(),
        kind: MediaSourceKind::AudioBed,
        media_path: "audio/bed.wav".into(),
        gain_db: -6.0,
        ..Default::default()
    })
    .annotate(ControlAnnotation {
        id: "fade".into(),
        domain: "sun".into(),
        port: "intensity".into(),
        t_flicks: 0,
        duration_flicks: Some(705_600_000),
        value: AnnotationValue::BezierCurve(vec![
            BezierAnnotationKey {
                t_flicks: 0,
                values: vec![0.0],
                out_tangent: [0.42, 0.0],
                in_tangent: [0.0, 0.0],
            },
            BezierAnnotationKey {
                t_flicks: 705_600_000,
                values: vec![1.0],
                out_tangent: [1.0, 1.0],
                in_tangent: [0.58, 1.0],
            },
        ]),
        interpolation: AnnotationInterpolation::Bezier,
        origin: AnnotationOrigin::UserControl,
        tags: BTreeMap::new(),
    })
    .annotate(ControlAnnotation {
        id: "gate".into(),
        domain: "sun".into(),
        port: "enabled".into(),
        t_flicks: 0,
        duration_flicks: None,
        value: AnnotationValue::Bool(true),
        interpolation: AnnotationInterpolation::StepZoh,
        origin: AnnotationOrigin::UserControl,
        tags: BTreeMap::new(),
    })
    .annotate(ControlAnnotation {
        id: "mat".into(),
        domain: "stage".into(),
        port: "material".into(),
        t_flicks: 0,
        duration_flicks: None,
        value: AnnotationValue::Symbol("obsidian".into()),
        interpolation: AnnotationInterpolation::StepZoh,
        origin: AnnotationOrigin::UserControl,
        tags: BTreeMap::new(),
    })
    .annotate(ControlAnnotation {
        id: "tint".into(),
        domain: "sun".into(),
        port: "color".into(),
        t_flicks: 0,
        duration_flicks: Some(705_600_000),
        value: AnnotationValue::Color([1.0, 0.8, 0.6, 1.0]),
        interpolation: AnnotationInterpolation::MinimumJerk,
        origin: AnnotationOrigin::UserControl,
        tags: BTreeMap::new(),
    })
    .add_observer_cut(ObserverCut {
        id: "cut0".into(),
        observer_id: "cam0".into(),
        layer: 1,
        out_start_flicks: 0,
        duration_flicks: 705_600_000,
        world_start_flicks: 0,
        time_scale: 1.0,
        audio_observer_id: Some("mic0".into()),
        audio_offset_flicks: -11_760_000,
        transition: Some("dissolve".into()),
        transition_flicks: 11_760_000,
        audio_crossfade: Some("equal-power".into()),
        rect_norm: [0.0, 0.0, 0.5, 1.0],
        blend: Some("screen".into()),
        opacity: 0.95,
        ..Default::default()
    })
    .add_optical_op(OutputKernelOp {
        id: "lut0".into(),
        kind: "lut".into(),
        op: Some("lut".into()),
        params: BTreeMap::from([("p0".into(), 0.75)]),
        asset_path: Some("luts/cinema.cube".into()),
        mix: 0.8,
        enabled: true,
        ..Default::default()
    })
    .add_audio_op(OutputKernelOp {
        id: "dsp0".into(),
        kind: "audio.kernel".into(),
        code: Some("let y = x * 0.5; y".into()),
        params: BTreeMap::from([("p0".into(), 0.5)]),
        enabled: false,
        ..Default::default()
    })
    .add_overlay(OutputOverlay {
        id: "ov0".into(),
        kind: OverlayKind::Title,
        stage: gauge_model::OverlayStage::PreGrade,
        z_order: 2,
        start_flicks: 0,
        duration_flicks: 352_800_000,
        text: Some("UNIFIED".into()),
        rect_norm: [0.1, 0.8, 0.8, 0.1],
        opacity: 0.9,
        blend: Some("add".into()),
        style: BTreeMap::from([("font".into(), "Inter".into())]),
        ..Default::default()
    });

    project.sequences[0].world = Some(w);
    let text = printed(&project);
    assert!(text.contains("visual_mesh stage"));
    assert!(text.contains("light sun kind=directional"));
    assert!(text.contains("media_source screen0 kind=video_screen"));
    assert!(text.contains("media_source score_bed kind=audio_bed"));
    assert!(text.contains("interp=bezier"));
    assert!(text.contains("interp=minimum_jerk"));
    assert!(text.contains("  output\n"));
    assert!(text.contains("cut cut0 observer=cam0"));
    assert!(text.contains("layer=1"));
    assert!(text.contains("audio_observer=mic0"));
    assert!(text.contains("optical_op lut0 kind=lut"));
    assert!(text.contains("audio_op dsp0 kind=audio.kernel"));
    assert!(text.contains("overlay ov0 kind=title"));
    assert!(text.contains("stage=pre_grade"));
    let parsed = read(&text);
    assert_eq!(parsed, project);
    assert_eq!(printed(&parsed), text);

    // Granular Op::Output script commands round-trip cleanly.
    let applied = gauge_lang::apply_script(
        &project,
        Catalog::builtin(),
        "output toggle audio_op dsp0 enabled=true\noutput remove overlay ov0\n",
    )
    .expect("output script applies");
    let out = applied.project.sequences[0]
        .world
        .as_ref()
        .and_then(|world| world.output.as_deref())
        .unwrap();
    assert!(out.audio_ops[0].enabled);
    assert!(out.overlays.is_empty());
}

#[test]
fn layer_p_completeness_visual_mesh_props_visual_text_toric_and_lights_round_trip() {
    use gauge_model::world::physics::{Quat, Se3};
    use gauge_model::world::{
        LightDecl, LightKind, PhysicsDomainSpec, SensorDecl, SensorKind, ToricFramingDecl,
        VisualMeshProps,
    };

    let mut project = read(WORLD);
    let mut w = gauge_model::World::metric_y_up();
    w.physics_mut().domains.push(PhysicsDomainSpec::VisualMesh {
        id: "hero".into(),
        asset_path: Some("assets/hero.glb".into()),
        geo_graph: None,
        pose: Se3::new(
            Quat::from_axis_angle([0.0, 1.0, 0.0], 0.5),
            [1.0, 0.25, -2.0],
        ),
        scale: [1.2, 1.0, 1.2],
        is_environment_shell: false,
        material_override: Some("plastic".into()),
        props: Some(Box::new(VisualMeshProps {
            parent: Some("rig_root".into()),
            fit_height: Some(1.75),
            unlit: Some(false),
            color_rgb: Some([0.9, 0.4, 0.2]),
            roughness: Some(0.35),
            metallic: Some(0.15),
            emissive: Some(0.4),
            opacity: Some(0.85),
            enabled: Some(true),
            role: Some("foreground".into()),
            handles: Some("head=0,1.6,0".into()),
            surface_shader: Some("vec4(0.9, 0.2, 0.1, 1.0)".into()),
            filmed: Some(true),
            prompt: Some("hero actor".into()),
        })),
    });
    w.physics_mut().domains.push(PhysicsDomainSpec::VisualText {
        id: "label_3d".into(),
        text: "HELLO 4D".into(),
        pose: Se3::from_translation([0.0, 1.8, -1.5]),
        scale: [1.0, 1.0, 1.0],
        parent: Some("hero".into()),
        font: Some("Inter".into()),
        size_m: 0.28,
        color_rgb: [0.95, 0.9, 0.2],
        opacity: 0.9,
        enabled: true,
    });
    w.physics_mut().sensors.push(SensorDecl {
        id: "cam_toric".into(),
        kind: SensorKind::Camera,
        pose: Se3::from_translation([0.0, 1.2, 3.5]),
        mount_domain: None,
        width: Some(1920),
        height: Some(1080),
        fov_y_deg: Some(45.0),
        toric: Some(ToricFramingDecl {
            look_at: "hero".into(),
            framing: Some("medium".into()),
            headroom: Some(0.12),
            frame_x: Some(0.15),
            avoid: Some("bottom,subtitle".into()),
        }),
    });
    let mut sh = [0.0; 27];
    sh[0] = 0.6;
    sh[9] = 0.5;
    sh[18] = 0.4;
    sh[2] = 0.25;
    w.add_light(LightDecl {
        id: "key_soft".into(),
        kind: LightKind::Directional,
        pose: Se3::from_translation([2.0, 5.0, 3.0]),
        color_rgb: [1.0, 0.98, 0.94],
        intensity: 2.5,
        shadow: true,
        shadow_strength: Some(0.65),
        ..Default::default()
    })
    .add_light(LightDecl {
        id: "amb0".into(),
        kind: LightKind::Ambient,
        color_rgb: [0.1, 0.12, 0.15],
        intensity: 0.4,
        ..Default::default()
    })
    .add_light(LightDecl {
        id: "probe_sh".into(),
        kind: LightKind::Sh,
        color_rgb: [1.0, 1.0, 1.0],
        intensity: 1.0,
        sh_coeffs: Some(sh),
        ..Default::default()
    })
    .add_light(LightDecl {
        id: "bounce0".into(),
        kind: LightKind::Bounce,
        intensity: 0.35,
        radius_m: Some(0.05),
        ..Default::default()
    });

    let d0 = w.physics_digest();
    project.sequences[0].world = Some(w.clone());
    let text = printed(&project);
    assert!(text.contains("parent=rig_root"));
    assert!(text.contains("fit_height=1.75"));
    assert!(text.contains("surface="));
    assert!(text.contains("visual_text label_3d"));
    assert!(text.contains("look_at=hero"));
    assert!(text.contains("framing=medium"));
    assert!(text.contains("shadow=0.65"));
    assert!(text.contains("kind=ambient"));
    assert!(text.contains("kind=sh"));
    assert!(text.contains("kind=bounce"));
    let parsed = read(&text);
    assert_eq!(parsed, project);
    assert_eq!(printed(&parsed), text);

    // Mutating any new Layer-P field must change World::physics_digest().
    let mut w_toric = w.clone();
    w_toric.physics_mut().sensors[0]
        .toric
        .as_mut()
        .unwrap()
        .frame_x = Some(-0.2);
    assert_ne!(d0, w_toric.physics_digest());

    let mut w_sh = w.clone();
    w_sh.physics_mut().lights[2].sh_coeffs.as_mut().unwrap()[2] = 0.8;
    assert_ne!(d0, w_sh.physics_digest());

    let mut w_txt = w;
    if let PhysicsDomainSpec::VisualText { text, .. } = &mut w_txt.physics_mut().domains[1] {
        *text = "UPDATED".into();
    }
    assert_ne!(d0, w_txt.physics_digest());
}
