"""`kpy` — Kerf Python authoring SDK for Industrial Kerf.

Author unified 4D worlds (`World`, `Collider`, `MpmMaterial`, `ClockStrata`), timelines
(`Project`, `Sequence`), procedural PBR `.glb` 3D scenes (`Scene3D`), Houdini-style SOP/VDB
geometry (`Geo`), closed-loop Physical AI environments (`KerfEnv`, `KerfVecEnv`), E-Graph-fused
programmable kernels & transitions (`Kernel`, `Transition`), procedural SFX (`kpy.sfx`),
pure-code physical-modeling music (`kpy.music`), and native Rust vision/camera solvers
(`kpy.solve`) in standard Python, compiling deterministically into canonical `.kerf` IR
executed by Kerf's native Rust/WGPU engine.
"""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_SUBMODULES = frozenset({"env", "music", "sfx", "solve"})

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # contract
    "CLI_CONTRACT": (".contract", "CLI_CONTRACT"),
    "ContractMismatch": (".contract", "ContractMismatch"),
    "KerfError": (".contract", "KerfError"),
    "__version__": (".contract", "__version__"),
    "engine_contract": (".contract", "engine_contract"),
    # sfx (always-on procedural timeline SFX)
    "SfxDownlifter": (".sfx", "SfxDownlifter"),
    "SfxFire": (".sfx", "SfxFire"),
    "SfxImpact": (".sfx", "SfxImpact"),
    "SfxRiser": (".sfx", "SfxRiser"),
    "SfxWhoosh": (".sfx", "SfxWhoosh"),
    "SfxWind": (".sfx", "SfxWind"),
    "render_sfx": (".sfx", "render_sfx"),
    # env (pure runtime closed-loop Physical AI environments instantiated via World.to_env / to_vec_env)
    "DomainRandomization": (".env", "DomainRandomization"),
    "KerfEnv": (".env", "KerfEnv"),
    "KerfVecEnv": (".env", "KerfVecEnv"),
    "VecShmViews": (".env", "VecShmViews"),
    # geo (Houdini-style procedural SOPs, SparseSdf VDB, Geometry Wrangle)
    "FractureConstraint": (".geo", "FractureConstraint"),
    "Geo": (".geo", "Geo"),
    "GeoReport": (".geo", "GeoReport"),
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
    "AudioKernel": (".kernel", "AudioKernel"),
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
    "FLICKS_PER_SECOND": (".project", "FLICKS_PER_SECOND"),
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
    # world (Layer-1 canonical 4D World + Exterior-GENERIC PhysicsSystem)
    "SE3": (".world", "SE3"),
    "CameraKey": (".world", "CameraKey"),
    "ClockStrata": (".world", "ClockStrata"),
    "Collider": (".world", "Collider"),
    "FluidAdvection": (".world", "FluidAdvection"),
    "FluidTurbulence": (".world", "FluidTurbulence"),
    "InverseDesignReport": (".world", "InverseDesignReport"),
    "MpmIntegrator": (".world", "MpmIntegrator"),
    "MpmLiquid": (".world", "MpmLiquid"),
    "MpmMaterial": (".world", "MpmMaterial"),
    "MpmMetal": (".world", "MpmMetal"),
    "MpmNeoHookean": (".world", "MpmNeoHookean"),
    "MpmSand": (".world", "MpmSand"),
    "MpmSnow": (".world", "MpmSnow"),
    "SimReport": (".world", "SimReport"),
    "World": (".world", "World"),
    "WorldCamera": (".world", "WorldCamera"),
    "WorldLight": (".world", "WorldLight"),
    "WorldObject": (".world", "WorldObject"),
}

__all__ = [
    "__version__",
    "engine_contract",
    "AudioKernel",
    "BLEND_MODES",
    "CameraKey",
    "CLI_CONTRACT",
    "ClipRef",
    "ClockStrata",
    "Collider",
    "ContractMismatch",
    "DocumentError",
    "DomainRandomization",
    "EngineUnavailable",
    "FLICKS_PER_SECOND",
    "FluidAdvection",
    "FluidTurbulence",
    "FractureConstraint",
    "Geo",
    "GeoReport",
    "GlbDocument",
    "InverseDesignReport",
    "KERNEL_DOMAINS",
    "KERNEL_OPS",
    "KerfEnv",
    "KerfVecEnv",
    "Kernel",
    "KerfError",
    "Material",
    "MpmIntegrator",
    "MpmLiquid",
    "MpmMaterial",
    "MpmMetal",
    "MpmNeoHookean",
    "MpmSand",
    "MpmSnow",
    "Project",
    "ProjectedTextures",
    "SE3",
    "SfxDownlifter",
    "SfxFire",
    "SfxImpact",
    "SfxRiser",
    "SfxWhoosh",
    "SfxWind",
    "SimReport",
    "STDLIB_ALL",
    "STDLIB_EFFECTS",
    "STDLIB_FX",
    "STDLIB_OPTICS",
    "STDLIB_SURFACE",
    "STDLIB_TRANSITIONS",
    "Scene3D",
    "Sequence",
    "Transition",
    "VecShmViews",
    "VdtmRender",
    "World",
    "WorldCamera",
    "WorldLight",
    "WorldObject",
    "analyze_video_beats_and_cuts",
    "compile_check",
    "env",
    "extract_foreground_mask",
    "extract_instance_crop",
    "gltf_to_world",
    "look",
    "music",
    "project_mesh_textures",
    "read_glb",
    "read_project",
    "render_sfx",
    "render_vdtm_view",
    "sfx",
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
