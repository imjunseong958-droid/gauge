//! Universal linear physical observation operators ($L_{\text{obs}} : \mathbb{R}^N \to \mathbb{R}^M$)
//! with exact transpose adjoints ($L_{\text{obs}}^\top : \mathbb{R}^M \to \mathbb{R}^N$) for
//! ZeroModel Real2Sim Bayesian inversion.

use serde::{Deserialize, Serialize};

use crate::accel::{SimSolveError, SimSolveResult};

/// Physical observation modality supported by the ZeroModel Real2Sim inverse engine.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ObservationModality {
    OpticalHdr,
    IrThermography,
    TactileArray,
    Lidar,
    ForceTorque,
    AcousticMic,
    Composite,
    Linear,
}

/// Universal linear observation operator $L_{\text{obs}} : \mathbb{R}^N \to \mathbb{R}^M$ with
/// exact transpose adjoint $L_{\text{obs}}^\top : \mathbb{R}^M \to \mathbb{R}^N$ and optional
/// per-observation measurement noise variance diagonal $R_{ii} = \sigma_i^2$.
pub trait ObservationOperator: Send + Sync {
    fn modality(&self) -> ObservationModality;
    fn state_dim(&self) -> usize;
    fn obs_dim(&self) -> usize;
    fn apply(&self, state: &[f64], y_out: &mut [f64]) -> SimSolveResult<()>;
    fn apply_transpose(&self, dy: &[f64], grad_out: &mut [f64]) -> SimSolveResult<()>;

    fn obs_variance(&self) -> Option<Vec<f64>> {
        None
    }
}

/// Certify exact FP64 adjointness $|\langle y, L x \rangle - \langle L^\top y, x \rangle| / \max(|\langle y, L x \rangle|, 10^{-12})$.
pub fn verify_operator_adjoint(op: &dyn ObservationOperator, seed: u64) -> SimSolveResult<f64> {
    let (n, m) = (op.state_dim(), op.obs_dim());
    let mut state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut next_f = || -> f64 {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        2.0 * (((z ^ (z >> 31)) >> 11) as f64 / ((1u64 << 53) as f64)) - 1.0
    };
    let x: Vec<f64> = (0..n).map(|_| next_f()).collect();
    let y: Vec<f64> = (0..m).map(|_| next_f()).collect();
    let (mut lx, mut lty) = (vec![0.0; m], vec![0.0; n]);
    op.apply(&x, &mut lx)?;
    op.apply_transpose(&y, &mut lty)?;
    let lhs: f64 = y.iter().zip(&lx).map(|(a, b)| a * b).sum();
    let rhs: f64 = lty.iter().zip(&x).map(|(a, b)| a * b).sum();
    Ok((lhs - rhs).abs() / lhs.abs().max(rhs.abs()).max(1e-12))
}

#[inline]
fn dim_err(msg: &str) -> SimSolveError {
    SimSolveError::InvalidInput(msg.to_owned())
}

fn expand_sigma_to_var(sigma: &Option<Vec<f64>>, obs_dim: usize) -> Option<Vec<f64>> {
    let s = sigma.as_ref()?;
    if s.len() == 1 {
        Some(vec![s[0].max(1e-12).powi(2); obs_dim])
    } else if s.len() == obs_dim {
        Some(s.iter().map(|&v| v.max(1e-12).powi(2)).collect())
    } else {
        None
    }
}

/// 2D block-averaging + optional separable Gaussian PSF sensor operator (IR thermography).
#[derive(Clone, Debug, PartialEq)]
pub struct GridDownsampleOperator {
    pub nx: usize,
    pub ny: usize,
    pub stride: usize,
    pub stride_y: usize,
    pub psf_radius: usize,
    pub psf_kernel_1d: Option<Vec<f64>>,
    pub sigma_obs: Option<Vec<f64>>,
    pub modality: ObservationModality,
}

impl GridDownsampleOperator {
    pub fn new(nx: usize, ny: usize, stride: usize, modality: ObservationModality) -> Self {
        let s = stride.max(1);
        Self {
            nx,
            ny,
            stride: s,
            stride_y: s,
            psf_radius: 0,
            psf_kernel_1d: None,
            sigma_obs: None,
            modality,
        }
    }

    pub fn with_strides(mut self, stride_x: usize, stride_y: usize) -> Self {
        (self.stride, self.stride_y) = (stride_x.max(1), stride_y.max(1));
        self
    }

    /// Attach a zero-padded separable 2D Gaussian PSF (`psf_sigma > 0`, `psf_radius > 0`).
    pub fn with_psf(mut self, psf_sigma: f64, psf_radius: usize) -> Self {
        if psf_sigma > 0.0 && psf_radius > 0 {
            let mut k1d: Vec<f64> = (-(psf_radius as isize)..=(psf_radius as isize))
                .map(|d| (-0.5 * (d as f64 / psf_sigma).powi(2)).exp())
                .collect();
            let sum: f64 = k1d.iter().sum::<f64>().max(1e-18);
            for w in &mut k1d {
                *w /= sum;
            }
            (self.psf_radius, self.psf_kernel_1d) = (psf_radius, Some(k1d));
        } else {
            (self.psf_radius, self.psf_kernel_1d) = (0, None);
        }
        self
    }

    pub fn with_sigma_obs(mut self, sigma: f64) -> Self {
        self.sigma_obs = Some(vec![sigma]);
        self
    }

    pub fn with_sigma_vec(mut self, sigmas: Vec<f64>) -> Self {
        self.sigma_obs = Some(sigmas);
        self
    }

    #[inline]
    pub fn out_dims(&self) -> (usize, usize) {
        (self.nx / self.stride, self.ny / self.stride_y)
    }

    fn apply_psf_2d(&self, src: &[f64], flip: bool) -> Vec<f64> {
        let Some(ref k1d) = self.psf_kernel_1d else {
            return src.to_vec();
        };
        let (r, nx, ny) = (self.psf_radius as isize, self.nx, self.ny);
        let mut tmp = vec![0.0; nx * ny];
        for y in 0..ny {
            let row = y * nx;
            for x in 0..nx {
                let mut acc = 0.0;
                for (ki, &kw) in k1d.iter().enumerate() {
                    let dx = ki as isize - r;
                    let sx = if flip {
                        x as isize - dx
                    } else {
                        x as isize + dx
                    };
                    if sx >= 0 && (sx as usize) < nx {
                        acc += kw * src[row + sx as usize];
                    }
                }
                tmp[row + x] = acc;
            }
        }
        let mut out = vec![0.0; nx * ny];
        for y in 0..ny {
            let row = y * nx;
            for x in 0..nx {
                let mut acc = 0.0;
                for (ki, &kw) in k1d.iter().enumerate() {
                    let dy = ki as isize - r;
                    let sy = if flip {
                        y as isize - dy
                    } else {
                        y as isize + dy
                    };
                    if sy >= 0 && (sy as usize) < ny {
                        acc += kw * tmp[(sy as usize) * nx + x];
                    }
                }
                out[row + x] = acc;
            }
        }
        out
    }
}

impl ObservationOperator for GridDownsampleOperator {
    fn modality(&self) -> ObservationModality {
        self.modality
    }
    fn state_dim(&self) -> usize {
        self.nx * self.ny
    }
    fn obs_dim(&self) -> usize {
        let (ox, oy) = self.out_dims();
        ox * oy
    }
    fn obs_variance(&self) -> Option<Vec<f64>> {
        expand_sigma_to_var(&self.sigma_obs, self.obs_dim())
    }
    fn apply(&self, state: &[f64], y_out: &mut [f64]) -> SimSolveResult<()> {
        let (ox, oy) = self.out_dims();
        if state.len() != self.state_dim() || y_out.len() != ox * oy {
            return Err(dim_err("GridDownsampleOperator dimension mismatch"));
        }
        let blurred;
        let field = if self.psf_kernel_1d.is_some() {
            blurred = self.apply_psf_2d(state, false);
            blurred.as_slice()
        } else {
            state
        };
        let (sx, sy) = (self.stride, self.stride_y);
        let inv_area = 1.0 / ((sx * sy) as f64);
        for bj in 0..oy {
            for bi in 0..ox {
                let mut sum = 0.0;
                for dj in 0..sy {
                    let row = (bj * sy + dj) * self.nx;
                    for di in 0..sx {
                        sum += field[row + bi * sx + di];
                    }
                }
                y_out[bj * ox + bi] = sum * inv_area;
            }
        }
        Ok(())
    }

    fn apply_transpose(&self, dy: &[f64], grad_out: &mut [f64]) -> SimSolveResult<()> {
        let (ox, oy) = self.out_dims();
        if dy.len() != ox * oy || grad_out.len() != self.state_dim() {
            return Err(dim_err(
                "GridDownsampleOperator transpose dimension mismatch",
            ));
        }
        let (sx, sy) = (self.stride, self.stride_y);
        let inv_area = 1.0 / ((sx * sy) as f64);
        let mut up = vec![0.0; self.state_dim()];
        for bj in 0..oy {
            for bi in 0..ox {
                let val = dy[bj * ox + bi] * inv_area;
                for dj in 0..sy {
                    let row = (bj * sy + dj) * self.nx;
                    for di in 0..sx {
                        up[row + bi * sx + di] += val;
                    }
                }
            }
        }
        if self.psf_kernel_1d.is_some() {
            grad_out.copy_from_slice(&self.apply_psf_2d(&up, true));
        } else {
            grad_out.copy_from_slice(&up);
        }
        Ok(())
    }
}

/// Sparse node-probe or bilinear-interpolated probe operator (thermocouples, tactile taxels, mics).
#[derive(Clone, Debug, PartialEq)]
pub struct PointProbeOperator {
    pub state_len: usize,
    pub indices: Vec<usize>,
    pub stencils: Vec<Vec<(usize, f64)>>,
    pub sigma_obs: Option<Vec<f64>>,
    pub modality: ObservationModality,
}

impl PointProbeOperator {
    pub fn from_indices(
        state_len: usize,
        indices: Vec<usize>,
        modality: ObservationModality,
    ) -> Self {
        Self {
            state_len,
            indices,
            stencils: Vec::new(),
            sigma_obs: None,
            modality,
        }
    }

    /// Build exact bilinear probes from continuous `(y, x)` coords in `[0, ny - 1] x [0, nx - 1]`.
    pub fn from_grid_coords(
        nx: usize,
        ny: usize,
        coords_yx: &[[f64; 2]],
        modality: ObservationModality,
    ) -> SimSolveResult<Self> {
        if nx == 0 || ny == 0 {
            return Err(dim_err(
                "PointProbeOperator::from_grid_coords requires positive dims",
            ));
        }
        let mut stencils = Vec::with_capacity(coords_yx.len());
        for &[yc_raw, xc_raw] in coords_yx {
            let (yc, xc) = (
                yc_raw.clamp(0.0, (ny - 1) as f64),
                xc_raw.clamp(0.0, (nx - 1) as f64),
            );
            let y0 = (yc.floor() as usize).min(ny.saturating_sub(2));
            let x0 = (xc.floor() as usize).min(nx.saturating_sub(2));
            let (y1, x1) = ((y0 + 1).min(ny - 1), (x0 + 1).min(nx - 1));
            let (fy, fx) = (
                (yc - y0 as f64).clamp(0.0, 1.0),
                (xc - x0 as f64).clamp(0.0, 1.0),
            );
            stencils.push(vec![
                (y0 * nx + x0, (1.0 - fy) * (1.0 - fx)),
                (y0 * nx + x1, (1.0 - fy) * fx),
                (y1 * nx + x0, fy * (1.0 - fx)),
                (y1 * nx + x1, fy * fx),
            ]);
        }
        Ok(Self {
            state_len: nx * ny,
            indices: Vec::new(),
            stencils,
            sigma_obs: None,
            modality,
        })
    }

    pub fn with_sigma_obs(mut self, sigma: f64) -> Self {
        self.sigma_obs = Some(vec![sigma]);
        self
    }

    pub fn with_sigma_vec(mut self, sigmas: Vec<f64>) -> Self {
        self.sigma_obs = Some(sigmas);
        self
    }
}

impl ObservationOperator for PointProbeOperator {
    fn modality(&self) -> ObservationModality {
        self.modality
    }
    fn state_dim(&self) -> usize {
        self.state_len
    }
    fn obs_dim(&self) -> usize {
        if !self.stencils.is_empty() {
            self.stencils.len()
        } else {
            self.indices.len()
        }
    }
    fn obs_variance(&self) -> Option<Vec<f64>> {
        expand_sigma_to_var(&self.sigma_obs, self.obs_dim())
    }
    fn apply(&self, state: &[f64], y_out: &mut [f64]) -> SimSolveResult<()> {
        if state.len() != self.state_len || y_out.len() != self.obs_dim() {
            return Err(dim_err("PointProbeOperator dimension mismatch"));
        }
        if !self.stencils.is_empty() {
            for (dst, st) in y_out.iter_mut().zip(&self.stencils) {
                *dst = st
                    .iter()
                    .map(|&(idx, w)| w * state.get(idx).copied().unwrap_or(0.0))
                    .sum();
            }
        } else {
            for (dst, &idx) in y_out.iter_mut().zip(&self.indices) {
                *dst = state.get(idx).copied().unwrap_or(0.0);
            }
        }
        Ok(())
    }

    fn apply_transpose(&self, dy: &[f64], grad_out: &mut [f64]) -> SimSolveResult<()> {
        if dy.len() != self.obs_dim() || grad_out.len() != self.state_len {
            return Err(dim_err("PointProbeOperator transpose dimension mismatch"));
        }
        grad_out.fill(0.0);
        if !self.stencils.is_empty() {
            for (&val, st) in dy.iter().zip(&self.stencils) {
                for &(idx, w) in st {
                    if let Some(slot) = grad_out.get_mut(idx) {
                        *slot += val * w;
                    }
                }
            }
        } else {
            for (&val, &idx) in dy.iter().zip(&self.indices) {
                if let Some(slot) = grad_out.get_mut(idx) {
                    *slot += val;
                }
            }
        }
        Ok(())
    }
}

/// Explicit row-major dense linear observation operator $y = L u$ with exact transpose adjoint.
#[derive(Clone, Debug, PartialEq)]
pub struct LinearMatrixOperator {
    pub obs_len: usize,
    pub state_len: usize,
    pub rows: Vec<f64>,
    pub sigma_obs: Option<Vec<f64>>,
    pub modality: ObservationModality,
}

impl LinearMatrixOperator {
    pub fn new(
        obs_len: usize,
        state_len: usize,
        rows: Vec<f64>,
        modality: ObservationModality,
    ) -> SimSolveResult<Self> {
        if rows.len() != obs_len.saturating_mul(state_len) {
            return Err(dim_err("LinearMatrixOperator matrix size mismatch"));
        }
        Ok(Self {
            obs_len,
            state_len,
            rows,
            sigma_obs: None,
            modality,
        })
    }

    pub fn with_sigma_obs(mut self, sigma: f64) -> Self {
        self.sigma_obs = Some(vec![sigma]);
        self
    }

    pub fn with_sigma_vec(mut self, sigmas: Vec<f64>) -> Self {
        self.sigma_obs = Some(sigmas);
        self
    }
}

impl ObservationOperator for LinearMatrixOperator {
    fn modality(&self) -> ObservationModality {
        self.modality
    }
    fn state_dim(&self) -> usize {
        self.state_len
    }
    fn obs_dim(&self) -> usize {
        self.obs_len
    }
    fn obs_variance(&self) -> Option<Vec<f64>> {
        expand_sigma_to_var(&self.sigma_obs, self.obs_len)
    }
    fn apply(&self, state: &[f64], y_out: &mut [f64]) -> SimSolveResult<()> {
        if state.len() != self.state_len || y_out.len() != self.obs_len {
            return Err(dim_err("LinearMatrixOperator apply dimension mismatch"));
        }
        for (r, out) in y_out.iter_mut().enumerate() {
            let row = &self.rows[r * self.state_len..(r + 1) * self.state_len];
            *out = row.iter().zip(state).map(|(a, b)| a * b).sum();
        }
        Ok(())
    }

    fn apply_transpose(&self, dy: &[f64], grad_out: &mut [f64]) -> SimSolveResult<()> {
        if dy.len() != self.obs_len || grad_out.len() != self.state_len {
            return Err(dim_err("LinearMatrixOperator transpose dimension mismatch"));
        }
        grad_out.fill(0.0);
        for (r, &yr) in dy.iter().enumerate() {
            let row = &self.rows[r * self.state_len..(r + 1) * self.state_len];
            for (g, &a) in grad_out.iter_mut().zip(row) {
                *g += a * yr;
            }
        }
        Ok(())
    }
}

/// 2-channel tangential gradient/shear operator `(du/dx, du/dy)` averaged over blocks on a 2D grid.
#[derive(Clone, Debug, PartialEq)]
pub struct TactileShearOperator {
    inner: LinearMatrixOperator,
}

fn add_fd_2d(
    mat: &mut [f64],
    dims: (usize, usize),
    row_base: usize,
    pos: (usize, usize),
    scale: f64,
) {
    let ((nx, ny), (x, y)) = (dims, pos);
    let n = nx * ny;
    if nx > 1 {
        let (xp, xm) = ((x + 1).min(nx - 1), x.saturating_sub(1));
        if xp > xm {
            let w = scale / ((xp - xm) as f64);
            mat[row_base * n + y * nx + xp] += w;
            mat[row_base * n + y * nx + xm] -= w;
        }
    }
    if ny > 1 {
        let (yp, ym) = ((y + 1).min(ny - 1), y.saturating_sub(1));
        if yp > ym {
            let w = scale / ((yp - ym) as f64);
            mat[(row_base + 1) * n + yp * nx + x] += w;
            mat[(row_base + 1) * n + ym * nx + x] -= w;
        }
    }
}

impl TactileShearOperator {
    pub fn from_grid_blocks(
        nx: usize,
        ny: usize,
        stride_x: usize,
        stride_y: usize,
        dx: f64,
    ) -> SimSolveResult<Self> {
        let (sx, sy) = (stride_x.max(1), stride_y.max(1));
        if nx == 0 || ny == 0 || !nx.is_multiple_of(sx) || !ny.is_multiple_of(sy) {
            return Err(dim_err(
                "TactileShearOperator grid must be divisible by stride",
            ));
        }
        let ((ox, oy), n) = ((nx / sx, ny / sy), nx * ny);
        let m = 2 * ox * oy;
        let scale = 1.0 / (((sx * sy) as f64) * dx.max(1e-12));
        let mut mat = vec![0.0; m * n];
        for by in 0..oy {
            for bx in 0..ox {
                let base = (by * ox + bx) * 2;
                for y in (by * sy)..((by + 1) * sy) {
                    for x in (bx * sx)..((bx + 1) * sx) {
                        add_fd_2d(&mut mat, (nx, ny), base, (x, y), scale);
                    }
                }
            }
        }
        Ok(Self {
            inner: LinearMatrixOperator::new(m, n, mat, ObservationModality::TactileArray)?,
        })
    }

    pub fn with_sigma_obs(mut self, sigma: f64) -> Self {
        self.inner = self.inner.with_sigma_obs(sigma);
        self
    }
}

impl ObservationOperator for TactileShearOperator {
    fn modality(&self) -> ObservationModality {
        self.inner.modality()
    }
    fn state_dim(&self) -> usize {
        self.inner.state_dim()
    }
    fn obs_dim(&self) -> usize {
        self.inner.obs_dim()
    }
    fn obs_variance(&self) -> Option<Vec<f64>> {
        self.inner.obs_variance()
    }
    fn apply(&self, state: &[f64], y_out: &mut [f64]) -> SimSolveResult<()> {
        self.inner.apply(state, y_out)
    }
    fn apply_transpose(&self, dy: &[f64], grad_out: &mut [f64]) -> SimSolveResult<()> {
        self.inner.apply_transpose(dy, grad_out)
    }
}

/// 6-axis Force/Torque boundary wrench sensor `[Fx, Fy, Fz, Tx, Ty, Tz]` over nodal tractions.
#[derive(Clone, Debug, PartialEq)]
pub struct ForceTorqueOperator {
    pub num_nodes: usize,
    pub node_indices: Vec<usize>,
    pub lever_arms: Vec<[f64; 3]>,
    pub sigma_obs: Option<Vec<f64>>,
    pub modality: ObservationModality,
}

impl ForceTorqueOperator {
    pub fn new(
        num_nodes: usize,
        node_indices: Vec<usize>,
        positions: &[[f64; 3]],
        origin: [f64; 3],
    ) -> SimSolveResult<Self> {
        if node_indices.len() != positions.len() || node_indices.iter().any(|&i| i >= num_nodes) {
            return Err(dim_err("ForceTorqueOperator invalid indices or positions"));
        }
        let lever_arms = positions
            .iter()
            .map(|p| [p[0] - origin[0], p[1] - origin[1], p[2] - origin[2]])
            .collect();
        Ok(Self {
            num_nodes,
            node_indices,
            lever_arms,
            sigma_obs: None,
            modality: ObservationModality::ForceTorque,
        })
    }

    pub fn with_sigma_obs(mut self, sigma: f64) -> Self {
        self.sigma_obs = Some(vec![sigma]);
        self
    }
}

impl ObservationOperator for ForceTorqueOperator {
    fn modality(&self) -> ObservationModality {
        self.modality
    }
    fn state_dim(&self) -> usize {
        3 * self.num_nodes
    }
    fn obs_dim(&self) -> usize {
        6
    }
    fn obs_variance(&self) -> Option<Vec<f64>> {
        expand_sigma_to_var(&self.sigma_obs, 6)
    }
    fn apply(&self, state: &[f64], y_out: &mut [f64]) -> SimSolveResult<()> {
        if state.len() != self.state_dim() || y_out.len() != 6 {
            return Err(dim_err("ForceTorqueOperator apply dimension mismatch"));
        }
        let (mut f_sum, mut t_sum) = ([0.0; 3], [0.0; 3]);
        for (&idx, &r) in self.node_indices.iter().zip(&self.lever_arms) {
            let f = [state[3 * idx], state[3 * idx + 1], state[3 * idx + 2]];
            for k in 0..3 {
                f_sum[k] += f[k];
            }
            t_sum[0] += r[1] * f[2] - r[2] * f[1];
            t_sum[1] += r[2] * f[0] - r[0] * f[2];
            t_sum[2] += r[0] * f[1] - r[1] * f[0];
        }
        y_out[..3].copy_from_slice(&f_sum);
        y_out[3..6].copy_from_slice(&t_sum);
        Ok(())
    }

    fn apply_transpose(&self, dy: &[f64], grad_out: &mut [f64]) -> SimSolveResult<()> {
        if dy.len() != 6 || grad_out.len() != self.state_dim() {
            return Err(dim_err("ForceTorqueOperator transpose dimension mismatch"));
        }
        grad_out.fill(0.0);
        let (df, dt) = ([dy[0], dy[1], dy[2]], [dy[3], dy[4], dy[5]]);
        for (&idx, &r) in self.node_indices.iter().zip(&self.lever_arms) {
            grad_out[3 * idx] += df[0] + (dt[1] * r[2] - dt[2] * r[1]);
            grad_out[3 * idx + 1] += df[1] + (dt[2] * r[0] - dt[0] * r[2]);
            grad_out[3 * idx + 2] += df[2] + (dt[0] * r[1] - dt[1] * r[0]);
        }
        Ok(())
    }
}

/// Sparse LiDAR ray-hit projection operator: $y_m = \langle d_m, \sum_k w_{m,k} u[\text{idx}_{m,k}] \rangle$.
#[derive(Clone, Debug, PartialEq)]
pub struct LidarRayOperator {
    pub num_nodes: usize,
    pub channels: usize,
    pub stencils: Vec<Vec<(usize, f64)>>,
    pub ray_dirs: Vec<Vec<f64>>,
    pub sigma_obs: Option<Vec<f64>>,
    pub modality: ObservationModality,
}

impl LidarRayOperator {
    pub fn new(
        num_nodes: usize,
        channels: usize,
        stencils: Vec<Vec<(usize, f64)>>,
        ray_dirs: Vec<Vec<f64>>,
    ) -> SimSolveResult<Self> {
        if channels == 0
            || stencils.len() != ray_dirs.len()
            || stencils
                .iter()
                .zip(&ray_dirs)
                .any(|(st, d)| d.len() != channels || st.iter().any(|&(i, _)| i >= num_nodes))
        {
            return Err(dim_err(
                "LidarRayOperator invalid channels, dirs, or indices",
            ));
        }
        Ok(Self {
            num_nodes,
            channels,
            stencils,
            ray_dirs,
            sigma_obs: None,
            modality: ObservationModality::Lidar,
        })
    }

    pub fn with_sigma_obs(mut self, sigma: f64) -> Self {
        self.sigma_obs = Some(vec![sigma]);
        self
    }
}

impl ObservationOperator for LidarRayOperator {
    fn modality(&self) -> ObservationModality {
        self.modality
    }
    fn state_dim(&self) -> usize {
        self.num_nodes * self.channels
    }
    fn obs_dim(&self) -> usize {
        self.stencils.len()
    }
    fn obs_variance(&self) -> Option<Vec<f64>> {
        expand_sigma_to_var(&self.sigma_obs, self.obs_dim())
    }
    fn apply(&self, state: &[f64], y_out: &mut [f64]) -> SimSolveResult<()> {
        if state.len() != self.state_dim() || y_out.len() != self.obs_dim() {
            return Err(dim_err("LidarRayOperator apply dimension mismatch"));
        }
        let ch = self.channels;
        for ((dst, st), dir) in y_out.iter_mut().zip(&self.stencils).zip(&self.ray_dirs) {
            let mut acc = 0.0;
            for &(idx, w) in st {
                for c in 0..ch {
                    acc += w * dir[c] * state[idx * ch + c];
                }
            }
            *dst = acc;
        }
        Ok(())
    }

    fn apply_transpose(&self, dy: &[f64], grad_out: &mut [f64]) -> SimSolveResult<()> {
        if dy.len() != self.obs_dim() || grad_out.len() != self.state_dim() {
            return Err(dim_err("LidarRayOperator transpose dimension mismatch"));
        }
        grad_out.fill(0.0);
        let ch = self.channels;
        for ((&ym, st), dir) in dy.iter().zip(&self.stencils).zip(&self.ray_dirs) {
            for &(idx, w) in st {
                for c in 0..ch {
                    grad_out[idx * ch + c] += ym * w * dir[c];
                }
            }
        }
        Ok(())
    }
}

/// Block-stacked multi-modal sensor fusion operator $[L_1; L_2; \dots; L_K]$.
pub struct CompositeSensorOperator {
    operators: Vec<Box<dyn ObservationOperator>>,
    state_len: usize,
    obs_len: usize,
}

impl CompositeSensorOperator {
    pub fn new(operators: Vec<Box<dyn ObservationOperator>>) -> SimSolveResult<Self> {
        let Some(first) = operators.first() else {
            return Err(dim_err(
                "CompositeSensorOperator requires at least one child",
            ));
        };
        let state_len = first.state_dim();
        if operators.iter().any(|op| op.state_dim() != state_len) {
            return Err(dim_err("CompositeSensorOperator child state_dim mismatch"));
        }
        let obs_len = operators.iter().map(|op| op.obs_dim()).sum();
        Ok(Self {
            operators,
            state_len,
            obs_len,
        })
    }
}

impl ObservationOperator for CompositeSensorOperator {
    fn modality(&self) -> ObservationModality {
        ObservationModality::Composite
    }
    fn state_dim(&self) -> usize {
        self.state_len
    }
    fn obs_dim(&self) -> usize {
        self.obs_len
    }
    fn obs_variance(&self) -> Option<Vec<f64>> {
        if self.operators.iter().all(|op| op.obs_variance().is_none()) {
            return None;
        }
        let mut out = Vec::with_capacity(self.obs_len);
        for op in &self.operators {
            if let Some(v) = op.obs_variance() {
                out.extend(v);
            } else {
                out.extend(std::iter::repeat_n(1.0, op.obs_dim()));
            }
        }
        Some(out)
    }
    fn apply(&self, state: &[f64], y_out: &mut [f64]) -> SimSolveResult<()> {
        if state.len() != self.state_len || y_out.len() != self.obs_len {
            return Err(dim_err("CompositeSensorOperator apply dimension mismatch"));
        }
        let mut off = 0;
        for op in &self.operators {
            let m = op.obs_dim();
            op.apply(state, &mut y_out[off..off + m])?;
            off += m;
        }
        Ok(())
    }

    fn apply_transpose(&self, dy: &[f64], grad_out: &mut [f64]) -> SimSolveResult<()> {
        if dy.len() != self.obs_len || grad_out.len() != self.state_len {
            return Err(dim_err(
                "CompositeSensorOperator transpose dimension mismatch",
            ));
        }
        grad_out.fill(0.0);
        let mut part = vec![0.0; self.state_len];
        let mut off = 0;
        for op in &self.operators {
            let m = op.obs_dim();
            op.apply_transpose(&dy[off..off + m], &mut part)?;
            for (g, &p) in grad_out.iter_mut().zip(&part) {
                *g += p;
            }
            off += m;
        }
        Ok(())
    }
}
