"""Houdini-style procedural geometry DAG (`Geo`: SOPs, Sparse SDF VDB, and Geometry Wrangle).

Instead of hand-assembling raw vertex/index arrays or relying on coarse built-in placeholders,
agents compose pure procedural operators over atomic topological seeds (`box`, `grid`, `sphere`,
`tube`, `line`, `circle`), sparse $8^3$ narrow-band SDF volumes (`vdb_*`), exact 3D Voronoi
fracture with surviving-interface constraint networks, DEC heat smoothing / curvature, and
E-Graph-optimized `kerf-kernel` Geometry Wrangles (`.wrangle(...)`).

All execution happens natively in Rust (`kerf scene` op `"geo"` or embedded inside `Scene3D.add_geo`),
making `.to_graph_spec()` pure Python and deterministic to the last bit.
"""

from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from .glb import Material, Vec3, _coerce_material, _colour_spec, _run_scene_json, _vec3


@dataclass(frozen=True)
class FractureConstraint:
    """Surviving contact-interface constraint edge between two adjacent Voronoi fracture shards."""

    piece_a: int
    piece_b: int
    contact_area: float
    normal: tuple[float, float, float]
    anchor: tuple[float, float, float]


@dataclass(frozen=True)
class GeoReport:
    """Result returned by evaluating or exporting a procedural [`Geo`] DAG."""

    out: Path | None
    bytes: int
    nodes: int
    meshes: int
    point_count: int
    prim_count: int
    polygon_count: int
    watertight: bool
    euler_characteristic: int
    content_hash: str
    piece_count: int
    constraints: tuple[FractureConstraint, ...]
    usd_out: Path | None = None
    usd_bytes: int = 0

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> GeoReport:
        out_raw = data.get("out")
        usd_raw = data.get("usd_out")
        constraints = tuple(
            FractureConstraint(
                piece_a=int(c["piece_a"]),
                piece_b=int(c["piece_b"]),
                contact_area=float(c["contact_area"]),
                normal=(float(c["normal"][0]), float(c["normal"][1]), float(c["normal"][2])),
                anchor=(float(c["anchor"][0]), float(c["anchor"][1]), float(c["anchor"][2])),
            )
            for c in data.get("constraints", ())
        )
        return cls(
            out=Path(out_raw) if out_raw else None,
            bytes=int(data.get("bytes", 0)),
            nodes=int(data.get("nodes", 0)),
            meshes=int(data.get("meshes", 0)),
            point_count=int(data.get("point_count", 0)),
            prim_count=int(data.get("prim_count", 0)),
            polygon_count=int(data.get("polygon_count", 0)),
            watertight=bool(data.get("watertight", False)),
            euler_characteristic=int(data.get("euler_characteristic", 0)),
            content_hash=str(data.get("content_hash", "")),
            piece_count=int(data.get("piece_count", 1)),
            constraints=constraints,
            usd_out=Path(usd_raw) if usd_raw else None,
            usd_bytes=int(data.get("usd_bytes", 0)),
        )


def _material_dict(mat: Material | str | tuple[float, float, float] | None) -> dict[str, Any] | None:
    if mat is None:
        return None
    m = _coerce_material(mat)
    if m.texture is not None:
        raise ValueError(
            "standalone `Geo.save` does not embed external PNG textures; use `Scene3D.add_geo` for textured PBR materials"
        )
    spec: dict[str, Any] = {
        "color": _colour_spec(m.color),
        "roughness": float(m.roughness),
        "metallic": float(m.metallic),
        "emissive_strength": float(m.emissive_strength),
        "double_sided": bool(m.double_sided),
        "unlit": bool(m.unlit),
    }
    if m.emissive is not None:
        spec["emissive"] = _colour_spec(m.emissive)
    if m.alpha is not None:
        spec["alpha"] = float(m.alpha)
    if m.alpha_mode is not None:
        spec["alpha_mode"] = str(m.alpha_mode)
    if m.alpha_cutoff is not None:
        spec["alpha_cutoff"] = float(m.alpha_cutoff)
    return spec


class Geo:
    """Immutable node handle in a declarative Houdini-style procedural geometry DAG."""

    __slots__ = ("_op", "_params", "_inputs")

    def __init__(
        self,
        op: str,
        params: dict[str, Any],
        inputs: dict[str, Geo | list[Geo]] | None = None,
    ) -> None:
        self._op = op
        self._params = params
        self._inputs = inputs or {}

    # ------------------------------------------------------------------ Atomic topological seeds

    @classmethod
    def box(
        cls,
        size: Vec3 | float = (1.0, 1.0, 1.0),
        divs: tuple[int, int, int] | int = (1, 1, 1),
    ) -> Geo:
        """Subdivided watertight quad box centered at the origin."""
        s = (float(size), float(size), float(size)) if isinstance(size, (int, float)) else _vec3(size)
        d = [int(divs), int(divs), int(divs)] if isinstance(divs, int) else [int(x) for x in divs]
        if len(d) != 3:
            raise ValueError(f"divs must have 3 components, got {d!r}")
        return cls("seed_box", {"size": list(s), "divs": d})

    @classmethod
    def grid(
        cls,
        width: float = 1.0,
        depth: float = 1.0,
        rows: int = 4,
        cols: int = 4,
    ) -> Geo:
        """Subdivided planar quad grid on `y = 0`."""
        return cls(
            "seed_grid",
            {"width": float(width), "depth": float(depth), "rows": int(rows), "cols": int(cols)},
        )

    @classmethod
    def sphere(cls, radius: float = 1.0, subdivisions: int = 2) -> Geo:
        """Uniform geodesic icosphere (watertight manifold, zero polar pinching)."""
        return cls("seed_sphere", {"radius": float(radius), "subdivisions": int(subdivisions)})

    @classmethod
    def tube(
        cls,
        radius_bottom: float = 0.5,
        radius_top: float | None = None,
        height: float = 1.0,
        cols: int = 24,
        rows: int = 1,
        capped: bool = True,
    ) -> Geo:
        """Quad-walled $S^1 \\times I$ tube/cylinder/frustum along Y with watertight caps and UVs."""
        rt = float(radius_bottom) if radius_top is None else float(radius_top)
        return cls(
            "seed_tube",
            {
                "radius_bottom": float(radius_bottom),
                "radius_top": rt,
                "height": float(height),
                "cols": int(cols),
                "rows": int(rows),
                "capped": bool(capped),
            },
        )

    @classmethod
    def line(
        cls,
        start: Vec3 = (0.0, 0.0, 0.0),
        end: Vec3 = (0.0, 1.0, 0.0),
        points: int = 8,
        *,
        closed: bool = False,
        radius: float | None = None,
    ) -> Geo:
        """1D curve seed carrying `curveu` in `[0, 1]`.

        Pass `radius=<r>` (with `closed=True` by default for loops) to generate an XY circle
        cross-section for `.sweep()`.
        """
        params: dict[str, Any] = {
            "start": _vec3(start),
            "end": _vec3(end),
            "points": int(points),
            "closed": bool(closed),
        }
        if radius is not None:
            params["radius"] = float(radius)
        return cls("seed_line", params)

    # ------------------------------------------------------------------ Modeling & instancing SOPs

    def transform(
        self,
        *,
        translate: Vec3 = (0.0, 0.0, 0.0),
        rotate_deg: Vec3 = (0.0, 0.0, 0.0),
        scale: Vec3 | float = (1.0, 1.0, 1.0),
    ) -> Geo:
        """Apply TRS transform with exact inverse-transpose normal transformation."""
        sc = (
            [float(scale), float(scale), float(scale)]
            if isinstance(scale, (int, float))
            else _vec3(scale)
        )
        return Geo(
            "transform",
            {"translate": _vec3(translate), "rotate_deg": _vec3(rotate_deg), "scale": sc},
            {"input": self},
        )

    def merge(self, *others: Geo) -> Geo:
        """Merge this geometry with one or more other `Geo` nodes, harmonizing all attributes."""
        return Geo("merge", {}, {"inputs": [self, *others]})

    def scatter(self, count: int, *, seed: int = 0, relax_iters: int = 0) -> Geo:
        """Surface-area-weighted deterministic point scatter with optional Lloyd relaxation."""
        return Geo(
            "scatter",
            {"count": int(count), "seed": int(seed), "relax_iters": int(relax_iters)},
            {"input": self},
        )

    def copy_to_points(self, targets: Geo) -> Geo:
        """Stamp `self` as template onto every point of `targets` (reads `P`, `N`, `up`, `orient`, `pscale`, `Cd`, `id`)."""
        return Geo("copy_to_points", {}, {"template": self, "targets": targets})

    def extrude(self, distance: float, *, inset: float = 0.0, group: str | None = None) -> Geo:
        """PolyExtrude faces along normals with optional inset; emits `extrude_front`/`extrude_side` groups."""
        params: dict[str, Any] = {"distance": float(distance), "inset": float(inset)}
        if group is not None:
            params["group"] = str(group)
        return Geo("extrude", params, {"input": self})

    def subdivide(self, levels: int = 1) -> Geo:
        """Exact Catmull–Clark subdivision supporting quads, triangles, n-gons, and open boundaries."""
        return Geo("subdivide", {"levels": int(levels)}, {"input": self})

    def sweep(
        self,
        profile: Geo,
        *,
        twist_deg: float = 0.0,
        scale_start: float = 1.0,
        scale_end: float = 1.0,
        cap_ends: bool = True,
    ) -> Geo:
        """Sweep cross-section `profile` along backbone curve `self` using Rotation-Minimizing Frames."""
        return Geo(
            "sweep",
            {
                "twist_deg": float(twist_deg),
                "scale_start": float(scale_start),
                "scale_end": float(scale_end),
                "cap_ends": bool(cap_ends),
            },
            {"backbone": self, "profile": profile},
        )

    # ------------------------------------------------------------------ Sparse SDF (VDB)

    def vdb_from_geo(self, voxel_size: float, *, half_width: float = 3.0) -> Geo:
        """Convert polygonal geometry to a sparse narrow-band $8^3$ Signed Distance Field."""
        return Geo(
            "vdb_from_geo",
            {"voxel_size": float(voxel_size), "half_width": float(half_width)},
            {"input": self},
        )

    def vdb_union(self, other: Geo, *, blend_radius: float = 0.0) -> Geo:
        """Exact or $C^1$ polynomial-smooth CSG union of two `SparseSdf` volumes."""
        return Geo(
            "vdb_boolean",
            {"mode": "union", "blend_radius": float(blend_radius)},
            {"a": self, "b": other},
        )

    def vdb_subtract(self, other: Geo, *, blend_radius: float = 0.0) -> Geo:
        """Exact or $C^1$ polynomial-smooth CSG subtraction (`self \\ other`)."""
        return Geo(
            "vdb_boolean",
            {"mode": "subtract", "blend_radius": float(blend_radius)},
            {"a": self, "b": other},
        )

    def vdb_intersect(self, other: Geo, *, blend_radius: float = 0.0) -> Geo:
        """Exact or $C^1$ polynomial-smooth CSG intersection (`self & other`)."""
        return Geo(
            "vdb_boolean",
            {"mode": "intersect", "blend_radius": float(blend_radius)},
            {"a": self, "b": other},
        )

    def vdb_offset(self, delta: float) -> Geo:
        """Morphological level-set offset (`delta > 0` dilates, `delta < 0` erodes)."""
        return Geo("vdb_offset", {"delta": float(delta)}, {"input": self})

    def vdb_smooth(self, *, iterations: int = 1, strength: float = 0.5) -> Geo:
        """CFL-stable level-set smoothing of a `SparseSdf` volume."""
        return Geo(
            "vdb_smooth",
            {"iterations": int(iterations), "strength": float(strength)},
            {"input": self},
        )

    def vdb_to_geo(self) -> Geo:
        """Extract a watertight quad-dominant manifold mesh via Surface Nets."""
        return Geo("vdb_to_geo", {}, {"input": self})

    # ------------------------------------------------------------------ Destruction

    def voronoi_fracture(
        self,
        *,
        count: int = 8,
        seed: int = 0,
        sites: Sequence[Vec3] | None = None,
        sites_geo: Geo | None = None,
        interior_group: str = "inside",
    ) -> Geo:
        """Exact 3D Voronoi half-space fracture with watertight shards and glue constraint network."""
        params: dict[str, Any] = {
            "count": int(count),
            "seed": int(seed),
            "interior_group": str(interior_group),
        }
        if sites is not None:
            params["sites"] = [_vec3(p) for p in sites]
        inputs: dict[str, Geo | list[Geo]] = {"input": self}
        if sites_geo is not None:
            inputs["sites_input"] = sites_geo
        return Geo("voronoi_fracture", params, inputs)

    # ------------------------------------------------------------------ Geometry Wrangle & DEC

    def wrangle(
        self,
        code: str,
        *,
        target: str = "P",
        group: str | None = None,
        time: float = 0.0,
        u: float = 0.0,
        params: Sequence[float] | None = None,
        recompute_normals: bool = True,
        p0: float | None = None,
        p1: float | None = None,
        p2: float | None = None,
        p3: float | None = None,
        p4: float | None = None,
        p5: float | None = None,
        p6: float | None = None,
        p7: float | None = None,
    ) -> Geo:
        """Run an E-Graph-optimized `kerf-kernel` Geometry Wrangle over every point.

        Available variables: `P`/`pos`, `N`/`normal`, `Cd`/`color`, `rest`, `pscale`, `id`,
        `curvature` (lazy DEC), `uv`, `ptnum`, `numpt`, `time`/`t`, `u`, `p0..p7`.
        """
        p_arr = [0.0] * 8
        if params is not None:
            for idx, val in enumerate(params[:8]):
                p_arr[idx] = float(val)
        for idx, val in enumerate((p0, p1, p2, p3, p4, p5, p6, p7)):
            if val is not None:
                p_arr[idx] = float(val)
        spec_params: dict[str, Any] = {
            "code": str(code),
            "target": str(target),
            "time": float(time),
            "u": float(u),
            "params": p_arr,
            "recompute_normals": bool(recompute_normals),
        }
        if group is not None:
            spec_params["group"] = str(group)
        return Geo("wrangle", spec_params, {"input": self})

    def dec_smooth(self, dt: float, *, steps: int = 1) -> Geo:
        """Implicit backward-Euler DEC heat-flow smoothing (`CotangentOperator`)."""
        return Geo("dec_smooth", {"dt": float(dt), "steps": int(steps)}, {"input": self})

    def compute_normals(self) -> Geo:
        """Compute area-weighted smooth point normals into `@N`."""
        return Geo("compute_normals", {}, {"input": self})

    def compute_curvature(self) -> Geo:
        """Compute DEC signed mean curvature into point attribute `@curvature`."""
        return Geo("compute_curvature", {}, {"input": self})

    def attrib_promote(
        self,
        name: str,
        from_class: str,
        to_class: str,
        *,
        mode: str = "mean",
    ) -> Geo:
        """Promote an attribute between `point`, `prim`, and `detail` (`mean`/`min`/`max`/`sum`)."""
        return Geo(
            "attrib_promote",
            {
                "name": str(name),
                "from": str(from_class),
                "to": str(to_class),
                "mode": str(mode),
            },
            {"input": self},
        )

    def group_by_bounds(self, group: str, lo: Vec3, hi: Vec3) -> Geo:
        """Select primitives whose centroids fall inside axis-aligned bounds `[lo, hi]`."""
        return Geo(
            "group_by_bounds",
            {"group": str(group), "min": _vec3(lo), "max": _vec3(hi)},
            {"input": self},
        )

    def delete_by_group(self, group: str, *, invert: bool = False) -> Geo:
        """Delete primitives in `group` (or keep only `group` when `invert=True`)."""
        return Geo("delete_by_group", {"group": str(group), "invert": bool(invert)}, {"input": self})

    # ------------------------------------------------------------------ Serialization & evaluation

    def to_graph_spec(self) -> dict[str, Any]:
        """Compile this immutable `Geo` DAG into a canonical topological `GeoGraphSpec` dict."""
        nodes: list[dict[str, Any]] = []
        ids: dict[int, str] = {}

        def visit(node: Geo) -> str:
            key = id(node)
            existing = ids.get(key)
            if existing is not None:
                return existing
            resolved_inputs: dict[str, Any] = {}
            for field_name, dep in node._inputs.items():
                if isinstance(dep, list):
                    resolved_inputs[field_name] = [visit(item) for item in dep]
                else:
                    resolved_inputs[field_name] = visit(dep)
            nid = f"n{len(nodes)}"
            ids[key] = nid
            entry: dict[str, Any] = {"id": nid, "op": node._op}
            entry.update(resolved_inputs)
            entry.update(node._params)
            nodes.append(entry)
            return nid

        out_id = visit(self)
        return {"nodes": nodes, "output": out_id}

    def inspect(self) -> GeoReport:
        """Evaluate the DAG in Rust without writing a `.glb` and return topological/manifold diagnostics."""
        req: dict[str, Any] = {"op": "geo", "graph": self.to_graph_spec()}
        with tempfile.TemporaryDirectory(prefix="kerf_geo_") as tmp_s:
            spec_path = Path(tmp_s) / "geo.json"
            spec_path.write_text(json.dumps(req, allow_nan=False), encoding="utf-8")
            return GeoReport.from_json(_run_scene_json(spec_path, "geo"))

    def save(
        self,
        path: str | Path,
        *,
        mat: Material | str | tuple[float, float, float] | None = None,
        split_by: str | None = None,
        usd_out: str | Path | None = None,
        constraints_out: str | Path | None = None,
        name: str = "geo",
    ) -> GeoReport:
        """Evaluate the DAG natively in Rust and write binary `.glb` (plus optional `.usda` and constraints JSON)."""
        out_path = Path(path).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        req: dict[str, Any] = {
            "op": "geo",
            "graph": self.to_graph_spec(),
            "out": str(out_path),
            "name": str(name),
        }
        mat_spec = _material_dict(mat)
        if mat_spec is not None:
            req["material"] = mat_spec
        if split_by is not None:
            req["split_by"] = str(split_by)
        if usd_out is not None:
            u_path = Path(usd_out).resolve()
            u_path.parent.mkdir(parents=True, exist_ok=True)
            req["usd_out"] = str(u_path)
        if constraints_out is not None:
            req["constraints_out"] = str(Path(constraints_out).resolve())

        with tempfile.TemporaryDirectory(prefix="kerf_geo_") as tmp_s:
            spec_path = Path(tmp_s) / "geo.json"
            spec_path.write_text(json.dumps(req, allow_nan=False), encoding="utf-8")
            return GeoReport.from_json(_run_scene_json(spec_path, "geo"))

    def save_usd(
        self,
        path: str | Path,
        *,
        mat: Material | str | tuple[float, float, float] | None = None,
        split_by: str | None = None,
        constraints_out: str | Path | None = None,
        name: str = "geo",
    ) -> GeoReport:
        """Evaluate the DAG natively in Rust and write OpenUSD ASCII (`.usda`) preserving quad/n-gon topology, primvars, and `GeomSubset`s."""
        usd_path = Path(path).resolve()
        usd_path.parent.mkdir(parents=True, exist_ok=True)
        req: dict[str, Any] = {
            "op": "geo",
            "graph": self.to_graph_spec(),
            "usd_out": str(usd_path),
            "name": str(name),
        }
        mat_spec = _material_dict(mat)
        if mat_spec is not None:
            req["material"] = mat_spec
        if split_by is not None:
            req["split_by"] = str(split_by)
        if constraints_out is not None:
            req["constraints_out"] = str(Path(constraints_out).resolve())

        with tempfile.TemporaryDirectory(prefix="kerf_geo_") as tmp_s:
            spec_path = Path(tmp_s) / "geo.json"
            spec_path.write_text(json.dumps(req, allow_nan=False), encoding="utf-8")
            return GeoReport.from_json(_run_scene_json(spec_path, "geo"))

    def to_usda_text(
        self,
        *,
        mat: Material | str | tuple[float, float, float] | None = None,
        split_by: str | None = None,
        name: str = "geo",
    ) -> str:
        """Evaluate the DAG and return the canonical OpenUSD ASCII (`#usda 1.0`) text."""
        with tempfile.TemporaryDirectory(prefix="kerf_geo_") as tmp_s:
            out_path = Path(tmp_s) / "out.usda"
            self.save_usd(out_path, mat=mat, split_by=split_by, name=name)
            return out_path.read_text(encoding="utf-8")

    def to_json(self) -> str:
        """Serialize this DAG to compact canonical JSON for `gen=mesh@1 geo="..."` live evaluation."""
        return json.dumps(self.to_graph_spec(), separators=(",", ":"), allow_nan=False)

    def spreadsheet(self, *, max_rows: int = 16, name: str = "geo") -> dict[str, Any]:
        """Evaluate this DAG in Rust and return its 4-class Geometry Spreadsheet (Detail/Prim/Point/Vertex)."""
        req: dict[str, Any] = {
            "op": "geo",
            "graph": self.to_graph_spec(),
            "name": str(name),
            "spreadsheet_rows": int(max_rows),
        }
        with tempfile.TemporaryDirectory(prefix="kerf_geo_") as tmp_s:
            spec_path = Path(tmp_s) / "geo.json"
            spec_path.write_text(json.dumps(req, allow_nan=False), encoding="utf-8")
            raw = _run_scene_json(spec_path, "geo")
            return dict(raw.get("spreadsheet") or {})

    def strike(
        self,
        *hits: dict[str, Any] | Vec3,
        material: str = "metal",
        density: float | None = None,
        young: float | None = None,
        poisson: float | None = None,
        loss: float | None = None,
    ) -> list[dict[str, Any]]:
        """Strike this geometry as one solid body and return the sounds, for `audio_foley(events=...)`.

        The pitch, the ring and the change of tone from place to place come from the body's own
        shape and size (metres). It must be one closed mesh. A thin bowl or a fork, whose parts
        move on their own, comes out too high.

        A hit is a point, or a dict of `point` and any of `direction` (into the surface when left
        out), `time_sec`, `impulse` (N·s) and `contact_ms` (0.2; longer is a softer, darker blow).
        `material` is `concrete`, `metal`, `wood`, `glass` or `ceramic`; `density` (kg/m³), `young`
        (Pa), `poisson` and `loss` replace its constants.
        """
        solid: dict[str, Any] = {"name": str(material)}
        for key, value in (
            ("density", density),
            ("young", young),
            ("poisson", poisson),
            ("loss", loss),
        ):
            if value is not None:
                solid[key] = float(value)
        req: dict[str, Any] = {
            "op": "geo",
            "graph": self.to_graph_spec(),
            "strikes": [dict(h) if isinstance(h, dict) else {"point": _vec3(h)} for h in hits],
            "solid": solid,
        }
        with tempfile.TemporaryDirectory(prefix="kerf_geo_") as tmp_s:
            spec_path = Path(tmp_s) / "geo.json"
            spec_path.write_text(json.dumps(req, allow_nan=False), encoding="utf-8")
            return list(_run_scene_json(spec_path, "geo").get("strikes") or [])

    def to_glb_bytes(
        self,
        *,
        mat: Material | str | tuple[float, float, float] | None = None,
        split_by: str | None = None,
        name: str = "geo",
    ) -> bytes:
        """Evaluate the DAG and return the binary `.glb` bytes."""
        with tempfile.TemporaryDirectory(prefix="kerf_geo_") as tmp_s:
            out_path = Path(tmp_s) / "out.glb"
            self.save(out_path, mat=mat, split_by=split_by, name=name)
            return out_path.read_bytes()

    # ------------------------------------------------------------------ DOP Physics Simulation

    def simulate_fracture(self, **kwargs: Any) -> Any:
        """Run RBD Voronoi fracture + glue network simulation on this fractured `Geo` DAG."""
        from .sim import simulate_fracture as _sim_frac

        return _sim_frac(self, **kwargs)

    def simulate_ipc(self, **kwargs: Any) -> Any:
        """Run intersection-free IPC deformable cloth simulation on this `Geo` DAG."""
        from .sim import simulate_ipc as _sim_ipc

        return _sim_ipc(self, **kwargs)

    def simulate_mpm(self, **kwargs: Any) -> Any:
        """Run unified MLS-MPM / APIC continuum physics (liquid / elastic / snow) seeded from this `Geo`."""
        from .sim import simulate_mpm as _sim_mpm

        return _sim_mpm(self, **kwargs)

    # ------------------------------------------------------------------ KineFX Rigging & URDF

    @classmethod
    def from_urdf(cls, urdf_xml: str, *, q: Sequence[float] = ()) -> Geo:
        """Load a URDF robot XML string as a bound visual `Geo` posed at joint angles `q`."""
        return cls("load_urdf", {"urdf_xml": str(urdf_xml), "q": [float(v) for v in q]})

    def bone_capture_proximity(self, skeleton: dict[str, Any], *, falloff: float = 0.15) -> Geo:
        """Bind vertices to `skeleton` via inverse-distance bone segment proximity weights."""
        return Geo(
            "bone_capture_proximity",
            {"skeleton": skeleton, "falloff": float(falloff)},
            {"input": self},
        )

    def bone_deform_dqs(
        self,
        skeleton: dict[str, Any],
        *,
        q: Sequence[float] = (),
        ik_targets: Sequence[dict[str, Any]] = (),
        ik_iters: int = 40,
    ) -> Geo:
        """Deform this captured `Geo` via PGA Dual-Quaternion Skinning (optionally solving DLS FBIK)."""
        return Geo(
            "bone_deform_dqs",
            {
                "skeleton": skeleton,
                "q": [float(v) for v in q],
                "ik_targets": list(ik_targets),
                "ik_iters": int(ik_iters),
            },
            {"input": self},
        )

