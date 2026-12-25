//! Houdini-style Geometry Wrangle executor over [`gauge_geom::geo::GeoTable`].
//!
//! Bridges [`CompiledProgram`] (`KernelDomain::Geometry`) directly onto a [`GeoTable`]:
//! - Extracts per-point [`GeoPoint`] payloads (`P`, `N`, `Cd`, `rest`, `pscale`, `id`, `uv`,
//!   `ptnum`, `numpt`, and lazily computed DEC `curvature` only when `InputMask::CURVATURE` is read).
//! - Evaluates E-Graph-optimized CPU bytecode (with WGSL `@compute fn fused_geometry` parity).
//! - Writes outputs into `P`, `N`, `Cd`, any scalar/vec3 point attribute, or a point group mask.
//! - Exposes exact Forward-Mode AD parameter Jacobians (`wrangle_param_jacobian`) via [`DualSeed`].

use gauge_geom::bvh::try_unit3;
use gauge_geom::geo::{AttrColumn, GeoError, GeoTable};

use crate::program::{
    CompiledProgram, DualSeed, GeoPoint, InputMask, KernelDomain, ProgramUniforms,
};

/// Which attribute or group a Geometry Wrangle writes its output into.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WrangleTarget {
    /// Overwrite point positions (`@P`).
    Position,
    /// Overwrite unit point normals (`@N`).
    Normal,
    /// Overwrite RGB point colors (`@Cd`).
    Color,
    /// Write scalar channel `.x` to a float point attribute (e.g. `"pscale"`, `"density"`).
    FloatAttr(String),
    /// Write `.xyz` to a vec3 point attribute (e.g. `"v"`, `"up"`, `"scale"`).
    Vec3Attr(String),
    /// Write boolean mask (`out.x > 0.5`) to a named point group.
    PointGroup(String),
}

impl WrangleTarget {
    /// Parse a concise target specifier: `"P"`, `"N"`, `"Cd"`, `"group:<name>"`, `"vec3:<name>"`,
    /// or any other identifier as a scalar float point attribute name.
    pub fn parse(spec: &str) -> Self {
        match spec.trim() {
            "" | "P" | "pos" | "position" => Self::Position,
            "N" | "normal" => Self::Normal,
            "Cd" | "color" => Self::Color,
            s if let Some(rest) = s.strip_prefix("group:") => Self::PointGroup(rest.to_owned()),
            s if let Some(rest) = s.strip_prefix("vec3:") => Self::Vec3Attr(rest.to_owned()),
            other => Self::FloatAttr(other.to_owned()),
        }
    }
}

/// Build [`GeoPoint`] buffers from a [`GeoTable`], lazily computing smooth normals and/or DEC
/// mean curvature only when `inputs` requires them.
pub fn extract_geo_points(geo: &GeoTable, inputs: InputMask) -> Result<Vec<GeoPoint>, GeoError> {
    geo.validate()?;
    let n = geo.point_count();
    if n == 0 {
        return Ok(Vec::new());
    }

    let need_n = inputs.contains(InputMask::SURFACE_NORMAL) && !geo.point_attrs.contains_key("N");
    let need_curv =
        inputs.contains(InputMask::CURVATURE) && !geo.point_attrs.contains_key("curvature");

    let mut prepared = if need_n || need_curv {
        Some(geo.clone())
    } else {
        None
    };
    if let Some(p) = &mut prepared {
        if need_n {
            p.compute_normals()?;
        }
        if need_curv {
            p.compute_dec_curvature()?;
        }
    }
    let src = prepared.as_ref().unwrap_or(geo);

    let normals = match src.point_attrs.get("N") {
        Some(AttrColumn::Vec3(v)) => Some(v.as_slice()),
        _ => None,
    };
    let rest = match src.point_attrs.get("rest") {
        Some(AttrColumn::Vec3(v)) => Some(v.as_slice()),
        _ => None,
    };
    let colors = match src.point_attrs.get("Cd") {
        Some(AttrColumn::Vec3(v)) => Some(v.as_slice()),
        _ => None,
    };
    let uvs = match src.point_attrs.get("uv") {
        Some(AttrColumn::Vec2(v)) => Some(v.as_slice()),
        _ => None,
    };
    let pscales = match src.point_attrs.get("pscale") {
        Some(AttrColumn::Float(v)) => Some(v.as_slice()),
        _ => None,
    };
    let ids = match src.point_attrs.get("id") {
        Some(AttrColumn::Int(v)) => Some(v.as_slice()),
        _ => None,
    };
    let curvs = match src.point_attrs.get("curvature") {
        Some(AttrColumn::Float(v)) => Some(v.as_slice()),
        _ => None,
    };

    let numpt = n as f32;
    let mut pts = Vec::with_capacity(n);
    for i in 0..n {
        let p = src.positions[i];
        let nrm = normals.map_or([0.0, 1.0, 0.0], |s| s[i]);
        let r = rest.map_or(p, |s| s[i]);
        let c = colors.map_or([1.0, 1.0, 1.0], |s| s[i]);
        let uv = uvs.map_or([0.0, 0.0], |s| s[i]);
        let pscale = pscales.map_or(1.0, |s| s[i]);
        let id = ids.map_or(i as f32, |s| s[i] as f32);
        let curv = curvs.map_or(0.0, |s| s[i]);
        pts.push(GeoPoint {
            pos: [p[0] as f32, p[1] as f32, p[2] as f32],
            normal: [nrm[0] as f32, nrm[1] as f32, nrm[2] as f32],
            rest: [r[0] as f32, r[1] as f32, r[2] as f32],
            color: [c[0] as f32, c[1] as f32, c[2] as f32, 1.0],
            uv: [uv[0] as f32, uv[1] as f32],
            pscale: pscale as f32,
            id,
            curvature: curv as f32,
            ptnum: i as f32,
            numpt,
        });
    }
    Ok(pts)
}

/// Apply a compiled [`KernelDomain::Geometry`] Wrangle to `geo`, writing its result into `target`.
///
/// If `group` is `Some(name)`, only points belonging to that point group are updated.
pub fn apply_wrangle(
    geo: &GeoTable,
    program: &CompiledProgram,
    uniforms: &ProgramUniforms,
    target: &WrangleTarget,
    group: Option<&str>,
    recompute_normals: bool,
) -> Result<GeoTable, GeoError> {
    apply_wrangle_with_eval(
        geo,
        program,
        uniforms,
        target,
        group,
        recompute_normals,
        |points, u| program.eval_geometry_slice(points, u),
    )
}

/// Apply a compiled [`KernelDomain::Geometry`] Wrangle using a custom pointwise evaluator (such as
/// `gauge-gpu`'s cached WGSL `fused_geometry` compute pipeline with Rayon CPU fallback), sharing
/// identical validation, group masking, attribute writeback, and normal recomputation.
pub fn apply_wrangle_with_eval<F>(
    geo: &GeoTable,
    program: &CompiledProgram,
    uniforms: &ProgramUniforms,
    target: &WrangleTarget,
    group: Option<&str>,
    recompute_normals: bool,
    eval: F,
) -> Result<GeoTable, GeoError>
where
    F: FnOnce(&[GeoPoint], &ProgramUniforms) -> Vec<[f32; 4]>,
{
    if program.domain() != KernelDomain::Geometry {
        return Err(GeoError::InvalidParameter {
            op: "apply_wrangle",
            reason: "compiled program must use KernelDomain::Geometry".to_owned(),
        });
    }
    geo.validate()?;
    let mask = if let Some(gname) = group {
        let Some(m) = geo.point_groups.get(gname) else {
            return Err(GeoError::InvalidParameter {
                op: "apply_wrangle",
                reason: format!("point group `{gname}` not found"),
            });
        };
        Some(m.as_slice())
    } else {
        None
    };

    let points = extract_geo_points(geo, program.inputs())?;
    let evaluated = eval(&points, uniforms);
    if evaluated.len() != points.len() {
        return Err(GeoError::InvalidParameter {
            op: "apply_wrangle_with_eval",
            reason: format!(
                "evaluator returned {} outputs for {} points",
                evaluated.len(),
                points.len()
            ),
        });
    }

    let mut out = geo.clone();
    match target {
        WrangleTarget::Position => {
            for (i, val) in evaluated.iter().enumerate() {
                if mask.is_none_or(|m| m[i]) {
                    let p = [val[0] as f64, val[1] as f64, val[2] as f64];
                    if !p.iter().all(|v| v.is_finite()) {
                        return Err(GeoError::NonFiniteCoordinate {
                            what: "wrangle position output",
                            index: i,
                        });
                    }
                    out.positions[i] = p;
                }
            }
            if recompute_normals && out.polygon_count() > 0 {
                out.compute_normals()?;
            }
        }
        WrangleTarget::Normal => {
            let mut ns = match out.point_attrs.get("N") {
                Some(AttrColumn::Vec3(v)) => v.clone(),
                _ => vec![[0.0, 1.0, 0.0]; out.point_count()],
            };
            for (i, val) in evaluated.iter().enumerate() {
                if mask.is_none_or(|m| m[i]) {
                    let raw = [val[0] as f64, val[1] as f64, val[2] as f64];
                    ns[i] = try_unit3(raw).unwrap_or([0.0, 1.0, 0.0]);
                }
            }
            out.set_point_attr("N", AttrColumn::Vec3(ns))?;
        }
        WrangleTarget::Color => {
            let mut cs = match out.point_attrs.get("Cd") {
                Some(AttrColumn::Vec3(v)) => v.clone(),
                _ => vec![[1.0, 1.0, 1.0]; out.point_count()],
            };
            for (i, val) in evaluated.iter().enumerate() {
                if mask.is_none_or(|m| m[i]) {
                    let c = [val[0] as f64, val[1] as f64, val[2] as f64];
                    if !c.iter().all(|v| v.is_finite()) {
                        return Err(GeoError::NonFiniteCoordinate {
                            what: "wrangle color output",
                            index: i,
                        });
                    }
                    cs[i] = c;
                }
            }
            out.set_point_attr("Cd", AttrColumn::Vec3(cs))?;
        }
        WrangleTarget::FloatAttr(name) => {
            let mut vals = match out.point_attrs.get(name) {
                Some(AttrColumn::Float(v)) => v.clone(),
                _ => vec![0.0; out.point_count()],
            };
            for (i, val) in evaluated.iter().enumerate() {
                if mask.is_none_or(|m| m[i]) {
                    let f = val[0] as f64;
                    if !f.is_finite() {
                        return Err(GeoError::NonFiniteCoordinate {
                            what: "wrangle float attribute output",
                            index: i,
                        });
                    }
                    vals[i] = f;
                }
            }
            out.set_point_attr(name.clone(), AttrColumn::Float(vals))?;
        }
        WrangleTarget::Vec3Attr(name) => {
            let mut vals = match out.point_attrs.get(name) {
                Some(AttrColumn::Vec3(v)) => v.clone(),
                _ => vec![[0.0; 3]; out.point_count()],
            };
            for (i, val) in evaluated.iter().enumerate() {
                if mask.is_none_or(|m| m[i]) {
                    let v = [val[0] as f64, val[1] as f64, val[2] as f64];
                    if !v.iter().all(|x| x.is_finite()) {
                        return Err(GeoError::NonFiniteCoordinate {
                            what: "wrangle vec3 attribute output",
                            index: i,
                        });
                    }
                    vals[i] = v;
                }
            }
            out.set_point_attr(name.clone(), AttrColumn::Vec3(vals))?;
        }
        WrangleTarget::PointGroup(name) => {
            let mut grp = out
                .point_groups
                .get(name)
                .cloned()
                .unwrap_or_else(|| vec![false; out.point_count()]);
            for (i, val) in evaluated.iter().enumerate() {
                if mask.is_none_or(|m| m[i]) {
                    grp[i] = val[0] > 0.5;
                }
            }
            out.set_point_group(name.clone(), grp)?;
        }
    }
    Ok(out)
}

/// Exact analytical Forward-Mode AD sensitivity $\partial \text{out}_i / \partial p_{\text{param}}$
/// for every point in `geo`, enabling gradient-based inverse procedural asset optimization.
pub fn wrangle_param_jacobian(
    geo: &GeoTable,
    program: &CompiledProgram,
    uniforms: &ProgramUniforms,
    param_index: usize,
) -> Result<Vec<[f32; 4]>, GeoError> {
    if program.domain() != KernelDomain::Geometry {
        return Err(GeoError::InvalidParameter {
            op: "wrangle_param_jacobian",
            reason: "compiled program must use KernelDomain::Geometry".to_owned(),
        });
    }
    if param_index >= 8 {
        return Err(GeoError::InvalidParameter {
            op: "wrangle_param_jacobian",
            reason: format!("param_index must be in 0..8, got {param_index}"),
        });
    }
    let points = extract_geo_points(geo, program.inputs())?;
    let seed = DualSeed::Param {
        stage: 0,
        index: param_index,
    };
    if points.len() >= 1024 {
        use rayon::prelude::*;
        Ok(points
            .par_iter()
            .map(|pt| {
                let d = program.eval_geometry_dual(pt, uniforms, seed);
                [d[0].deriv, d[1].deriv, d[2].deriv, d[3].deriv]
            })
            .collect())
    } else {
        Ok(points
            .iter()
            .map(|pt| {
                let d = program.eval_geometry_dual(pt, uniforms, seed);
                [d[0].deriv, d[1].deriv, d[2].deriv, d[3].deriv]
            })
            .collect())
    }
}
