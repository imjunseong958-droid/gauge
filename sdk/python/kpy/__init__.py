"""`kpy` — Kerf Python authoring SDK for Industrial Kerf.

Author timelines, procedural PBR `.glb` 3D scenes (`Scene3D`), 4D worlds (`World`),
E-Graph-fused programmable kernels & transitions (`Kernel`, `Transition`), zero-model
Rust solvers (`kpy.solve`), and Posterior v2 packets (`kpy.posterior`) in standard
Python, compiling deterministically into canonical `.kerf` IR executed by Kerf's native
Rust/WGPU engine.
"""

from __future__ import annotations

import importlib

_LAZY_SUBMODULES = frozenset({"env", "music", "posterior", "sfx", "sim", "solve"})

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # contract
    "CLI_CONTRACT": (".contract", "CLI_CONTRACT"),
    "ContractMismatch": (".contract", "ContractMismatch"),
    "KerfError": (".contract", "KerfError"),
    "__version__": (".contract", "__version__"),
    "engine_contract": (".contract", "engine_contract"),
    # sfx (always-on procedural physics & transition SFX, zero external plugin exposure)
    "SfxDownlifter": (".sfx", "SfxDownlifter"),
    "SfxFire": (".sfx", "SfxFire"),
    "SfxImpact": (".sfx", "SfxImpact"),
    "SfxRiser": (".sfx", "SfxRiser"),
    "SfxWhoosh": (".sfx", "SfxWhoosh"),
    "SfxWind": (".sfx", "SfxWind"),
    "render_sfx": (".sfx", "render_sfx"),
    # env (Closed-loop Physical AI Env & Headless Dataset Exporter)
    "DiffusionGuide": (".env", "DiffusionGuide"),
    "DomainRandomization": (".env", "DomainRandomization"),
    "EnvCamera": (".env", "EnvCamera"),
    "EnvProp": (".env", "EnvProp"),
    "ForceTorqueSensor": (".env", "ForceTorqueSensor"),
    "ImuSensor": (".env", "ImuSensor"),
    "KerfEnv": (".env", "KerfEnv"),
    "LidarSensor": (".env", "LidarSensor"),
    "TactileSensor": (".env", "TactileSensor"),
    "export_dataset": (".env", "export_dataset"),
    "stereo_camera_pair": (".env", "stereo_camera_pair"),
    # geo (Houdini-style procedural SOPs, SparseSdf VDB, Geometry Wrangle)
    "FractureConstraint": (".geo", "FractureConstraint"),
    "Geo": (".geo", "Geo"),
    "GeoReport": (".geo", "GeoReport"),
    # sim (Houdini-style DOPs & Bi-Level Differentiable 4D Inverse Design)
    "BreakEvent": (".sim", "BreakEvent"),
    "CoupledSolid": (".sim", "CoupledSolid"),
    "FluidEmitter": (".sim", "FluidEmitter"),
    "InverseDesignReport": (".sim", "InverseDesignReport"),
    "InversePhysics": (".sim", "InversePhysics"),
    "IpcPlane": (".sim", "IpcPlane"),
    "IpcSphere": (".sim", "IpcSphere"),
    "LandmarkTarget": (".sim", "LandmarkTarget"),
    "MpmLiquid": (".sim", "MpmLiquid"),
    "MpmNeoHookean": (".sim", "MpmNeoHookean"),
    "MpmSnow": (".sim", "MpmSnow"),
    "PhsBody": (".sim", "PhsBody"),
    "PhsPort": (".sim", "PhsPort"),
    "ShardImpulse": (".sim", "ShardImpulse"),
    "SimReport": (".sim", "SimReport"),
    "VolumeRender": (".sim", "VolumeRender"),
    "optimize_wrangle_design": (".sim", "optimize_wrangle_design"),
    "simulate_articulation": (".sim", "simulate_articulation"),
    "simulate_coupled": (".sim", "simulate_coupled"),
    "simulate_fluid": (".sim", "simulate_fluid"),
    "simulate_fracture": (".sim", "simulate_fracture"),
    "simulate_ipc": (".sim", "simulate_ipc"),
    "simulate_mpm": (".sim", "simulate_mpm"),
    "simulate_port_hamiltonian": (".sim", "simulate_port_hamiltonian"),
    "simulate_rod": (".sim", "simulate_rod"),
    # glb
    "GlbDocument": (".glb", "GlbDocument"),
    "Material": (".glb", "Material"),
    "ProjectedTextures": (".glb", "ProjectedTextures"),
    "Scene3D": (".glb", "Scene3D"),
    "VdtmRender": (".glb", "VdtmRender"),
    "gltf_to_world": (".glb", "gltf_to_world"),
    "project_mesh_textures": (".glb", "project_mesh_textures"),
    "read_glb": (".glb", "read_glb"),
    "render_vdtm_view": (".glb", "render_vdtm_view"),
    "tex_checker": (".glb", "tex_checker"),
    "tex_concrete": (".glb", "tex_concrete"),
    "tex_gradient": (".glb", "tex_gradient"),
    "tex_image": (".glb", "tex_image"),
    "tex_stripes": (".glb", "tex_stripes"),
    "tex_water": (".glb", "tex_water"),
    "tex_wood": (".glb", "tex_wood"),
    "world_to_gltf": (".glb", "world_to_gltf"),
    # kernel
    "BLEND_MODES": (".kernel", "BLEND_MODES"),
    "KERNEL_DOMAINS": (".kernel", "KERNEL_DOMAINS"),
    "KERNEL_OPS": (".kernel", "KERNEL_OPS"),
    "STDLIB_ALL": (".kernel", "STDLIB_ALL"),
    "STDLIB_EFFECTS": (".kernel", "STDLIB_EFFECTS"),
    "STDLIB_FX": (".kernel", "STDLIB_FX"),
    "STDLIB_OPTICS": (".kernel", "STDLIB_OPTICS"),
    "STDLIB_SURFACE": (".kernel", "STDLIB_SURFACE"),
    "STDLIB_TRANSITIONS": (".kernel", "STDLIB_TRANSITIONS"),
    "Kernel": (".kernel", "Kernel"),
    "Transition": (".kernel", "Transition"),
    "compile_check": (".kernel", "compile_check"),
    # project
    "ClipRef": (".project", "ClipRef"),
    "DocumentError": (".project", "DocumentError"),
    "EngineUnavailable": (".project", "EngineUnavailable"),
    "Project": (".project", "Project"),
    "Sequence": (".project", "Sequence"),
    "look": (".project", "look"),
    "read_project": (".project", "read_project"),
    # vision
    "analyze_video_beats_and_cuts": (".vision", "analyze_video_beats_and_cuts"),
    "extract_foreground_mask": (".vision", "extract_foreground_mask"),
    "extract_instance_crop": (".vision", "extract_instance_crop"),
    "show_image": (".vision", "show_image"),
    # world
    "SE3": (".world", "SE3"),
    "CameraKey": (".world", "CameraKey"),
    "World": (".world", "World"),
    "WorldCamera": (".world", "WorldCamera"),
    "WorldLight": (".world", "WorldLight"),
    "WorldObject": (".world", "WorldObject"),
}

__all__ = [
    "__version__",
    "engine_contract",
    "BLEND_MODES",
    "BreakEvent",
    "CameraKey",
    "CLI_CONTRACT",
    "ClipRef",
    "ContractMismatch",
    "CoupledSolid",
    "DiffusionGuide",
    "DocumentError",
    "DomainRandomization",
    "EngineUnavailable",
    "EnvCamera",
    "EnvProp",
    "FluidEmitter",
    "ForceTorqueSensor",
    "FractureConstraint",
    "Geo",
    "GeoReport",
    "GlbDocument",
    "ImuSensor",
    "InverseDesignReport",
    "InversePhysics",
    "IpcPlane",
    "IpcSphere",
    "KERNEL_DOMAINS",
    "KERNEL_OPS",
    "KerfEnv",
    "Kernel",
    "KerfError",
    "LandmarkTarget",
    "LidarSensor",
    "Material",
    "MpmLiquid",
    "MpmNeoHookean",
    "MpmSnow",
    "PhsBody",
    "PhsPort",
    "Project",
    "ProjectedTextures",
    "SE3",
    "SfxDownlifter",
    "SfxFire",
    "SfxImpact",
    "SfxRiser",
    "SfxWhoosh",
    "SfxWind",
    "ShardImpulse",
    "SimReport",
    "STDLIB_ALL",
    "TactileSensor",
    "VolumeRender",
    "export_dataset",
    "optimize_wrangle_design",
    "sfx",
    "sim",
    "simulate_articulation",
    "simulate_coupled",
    "simulate_fluid",
    "simulate_fracture",
    "simulate_ipc",
    "simulate_mpm",
    "simulate_port_hamiltonian",
    "simulate_rod",
    "stereo_camera_pair",
    "STDLIB_EFFECTS",
    "STDLIB_FX",
    "STDLIB_OPTICS",
    "STDLIB_SURFACE",
    "STDLIB_TRANSITIONS",
    "Scene3D",
    "Sequence",
    "Transition",
    "VdtmRender",
    "World",
    "WorldCamera",
    "WorldLight",
    "WorldObject",
    "analyze_video_beats_and_cuts",
    "compile_check",
    "extract_foreground_mask",
    "extract_instance_crop",
    "gltf_to_world",
    "look",
    "music",
    "posterior",
    "project_mesh_textures",
    "read_glb",
    "read_project",
    "render_sfx",
    "render_vdtm_view",
    "show_image",
    "solve",
    "tex_checker",
    "tex_concrete",
    "tex_gradient",
    "tex_image",
    "tex_stripes",
    "tex_water",
    "tex_wood",
    "world_to_gltf",
]


def __getattr__(name: str) -> Any:
    if name in _LAZY_SUBMODULES:
        mod = importlib.import_module(f".{name}", __name__)
        globals()[name] = mod
        return mod
    spec = _LAZY_EXPORTS.get(name)
    if spec is not None:
        mod_name, attr_name = spec
        mod = importlib.import_module(mod_name, __name__)
        val = getattr(mod, attr_name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))

