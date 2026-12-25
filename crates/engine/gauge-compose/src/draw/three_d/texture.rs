//! A mesh's own colors: the picture a glTF material lays over its part.
//!
//! A picture in a glTF file is a PNG or a JPEG (or a WebP, by an extension), in the file's bytes
//! or beside it. libav decodes it from its bytes, with no container to open. It is kept as it
//! was written, eight bits a channel (sRGB RGB + linear alpha), with each smaller size of it made
//! once by halving in linear light, so that a part far from the camera reads a size near its own
//! and does not shimmer as it moves.

/// The widest a picture is kept: one wider is kept from its first smaller size that is not.
const WIDEST: usize = 4096;

/// What a picture does past its edges, one way.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Wrap {
    Repeat,
    Mirror,
    Clamp,
}

impl Wrap {
    /// As glTF's sampler numbers it.
    pub(super) fn of(told: Option<u64>) -> Self {
        match told {
            Some(33071) => Self::Clamp,
            Some(33648) => Self::Mirror,
            _ => Self::Repeat,
        }
    }

    /// Compact 2-bit code read by `raster_tex.wgsl::raster_wrap`.
    fn code(self) -> u32 {
        match self {
            Self::Repeat => 0,
            Self::Mirror => 1,
            Self::Clamp => 2,
        }
    }

    /// Which of `size` texels texel `at` is.
    fn within(self, at: i64, size: usize) -> usize {
        let size = size as i64;
        (match self {
            Self::Clamp => at.clamp(0, size - 1),
            Self::Repeat => at.rem_euclid(size),
            Self::Mirror => {
                let twice = at.rem_euclid(size * 2);
                if twice < size {
                    twice
                } else {
                    size * 2 - 1 - twice
                }
            }
        }) as usize
    }
}

/// Pack horizontal and vertical wrap modes into 4 bits (`u | (v << 2)`) for GPU sampling.
pub(super) fn wrap_bits(wrap: [Wrap; 2]) -> u32 {
    wrap[0].code() | (wrap[1].code() << 2)
}

struct Level {
    width: usize,
    height: usize,
    /// Red, green, blue (sRGB u8 as the file had them), and linear alpha (u8).
    px: Vec<[u8; 4]>,
}

impl Level {
    fn linear(&self, x: usize, y: usize) -> [f32; 3] {
        let table = gauge_draw::color::decode_table();
        let p = self.px[y * self.width + x];
        [
            table[p[0] as usize],
            table[p[1] as usize],
            table[p[2] as usize],
        ]
    }

    fn linear_rgba(&self, x: usize, y: usize) -> [f32; 4] {
        let table = gauge_draw::color::decode_table();
        let p = self.px[y * self.width + x];
        [
            table[p[0] as usize],
            table[p[1] as usize],
            table[p[2] as usize],
            f32::from(p[3]) * (1.0 / 255.0),
        ]
    }

    fn raw_rgba(&self, x: usize, y: usize) -> [f32; 4] {
        let p = self.px[y * self.width + x];
        const INV: f32 = 1.0 / 255.0;
        [
            f32::from(p[0]) * INV,
            f32::from(p[1]) * INV,
            f32::from(p[2]) * INV,
            f32::from(p[3]) * INV,
        ]
    }

    /// Half the size, each texel the mean of the four it covers, in linear light.
    ///
    /// Fully opaque 2×2 quads (`a == 255`) execute exact unweighted linear RGB averaging (bit-
    /// identical to RGB-only mipmaps); partially transparent quads use linear-alpha premultiplied
    /// averaging so transparent neighbors do not bleed dark fringes into cut-out silhouettes.
    fn halved(&self) -> Self {
        let (width, height) = ((self.width / 2).max(1), (self.height / 2).max(1));
        let mut px = Vec::with_capacity(width * height);
        for y in 0..height {
            for x in 0..width {
                let coords = [(0, 0), (1, 0), (0, 1), (1, 1)].map(|(dx, dy)| {
                    (
                        (x * 2 + dx).min(self.width - 1),
                        (y * 2 + dy).min(self.height - 1),
                    )
                });
                let alphas = coords.map(|(cx, cy)| self.px[cy * self.width + cx][3]);
                if alphas == [255, 255, 255, 255] {
                    let mut sum = [0.0f32; 3];
                    for (cx, cy) in coords {
                        let texel = self.linear(cx, cy);
                        for (sum, channel) in sum.iter_mut().zip(texel) {
                            *sum += channel * 0.25;
                        }
                    }
                    let [r, g, b] = sum.map(gauge_draw::color::encode);
                    px.push([r, g, b, 255]);
                } else {
                    let mut premul = [0.0f32; 3];
                    let mut plain = [0.0f32; 3];
                    let mut sum_a = 0.0f32;
                    for ((cx, cy), a_u8) in coords.into_iter().zip(alphas) {
                        let texel = self.linear(cx, cy);
                        let a = f32::from(a_u8) * (1.0 / 255.0);
                        sum_a += a * 0.25;
                        for c in 0..3 {
                            premul[c] += texel[c] * a * 0.25;
                            plain[c] += texel[c] * 0.25;
                        }
                    }
                    let rgb = if sum_a > 1e-6 {
                        premul.map(|v| gauge_draw::color::encode(v / sum_a))
                    } else {
                        plain.map(gauge_draw::color::encode)
                    };
                    let a_out = (sum_a.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    px.push([rgb[0], rgb[1], rgb[2], a_out]);
                }
            }
        }
        Self { width, height, px }
    }

    /// Half the size for linear non-color data maps (normals, metallicRoughness, occlusion):
    /// exact unweighted integer 2×2 averaging with no sRGB transfer curve and no alpha premul.
    fn halved_linear(&self) -> Self {
        let (width, height) = ((self.width / 2).max(1), (self.height / 2).max(1));
        let mut px = Vec::with_capacity(width * height);
        for y in 0..height {
            for x in 0..width {
                let coords = [(0, 0), (1, 0), (0, 1), (1, 1)].map(|(dx, dy)| {
                    (
                        (x * 2 + dx).min(self.width - 1),
                        (y * 2 + dy).min(self.height - 1),
                    )
                });
                let mut sum = [0u16; 4];
                for (cx, cy) in coords {
                    let t = self.px[cy * self.width + cx];
                    for c in 0..4 {
                        sum[c] += u16::from(t[c]);
                    }
                }
                px.push(sum.map(|s| ((s + 2) / 4) as u8));
            }
        }
        Self { width, height, px }
    }

    fn uv_taps(&self, u: f64, v: f64, wrap: [Wrap; 2]) -> ([usize; 2], [usize; 2], f32, f32) {
        let norm = |coord: f64, mode: Wrap| -> f64 {
            if !coord.is_finite() {
                return 0.0;
            }
            match mode {
                Wrap::Clamp => coord.clamp(0.0, 1.0),
                Wrap::Repeat => coord.rem_euclid(1.0),
                Wrap::Mirror => coord.rem_euclid(2.0),
            }
        };
        let u = norm(u, wrap[0]);
        let v = norm(v, wrap[1]);
        let (x, y) = (u * self.width as f64 - 0.5, v * self.height as f64 - 0.5);
        let (left, top) = (x.floor(), y.floor());
        let (right_share, bottom_share) = ((x - left) as f32, (y - top) as f32);
        let left_i = left as i64;
        let top_i = top as i64;
        let cols = [
            wrap[0].within(left_i, self.width),
            wrap[0].within(left_i.saturating_add(1), self.width),
        ];
        let rows = [
            wrap[1].within(top_i, self.height),
            wrap[1].within(top_i.saturating_add(1), self.height),
        ];
        (cols, rows, right_share, bottom_share)
    }

    /// The color at `u` and `v`, shares of the picture from its top left, between the four
    /// texels nearest.
    fn at(&self, u: f64, v: f64, wrap: [Wrap; 2]) -> [f32; 3] {
        let ([c0, c1], [r0, r1], right_share, bottom_share) = self.uv_taps(u, v, wrap);
        let (a, b, c, d) = (
            self.linear(c0, r0),
            self.linear(c1, r0),
            self.linear(c0, r1),
            self.linear(c1, r1),
        );
        [0, 1, 2].map(|channel| {
            let upper = a[channel] + (b[channel] - a[channel]) * right_share;
            let lower = c[channel] + (d[channel] - c[channel]) * right_share;
            upper + (lower - upper) * bottom_share
        })
    }

    fn at_rgba(&self, u: f64, v: f64, wrap: [Wrap; 2]) -> [f32; 4] {
        let ([c0, c1], [r0, r1], right_share, bottom_share) = self.uv_taps(u, v, wrap);
        let (a, b, c, d) = (
            self.linear_rgba(c0, r0),
            self.linear_rgba(c1, r0),
            self.linear_rgba(c0, r1),
            self.linear_rgba(c1, r1),
        );
        [0, 1, 2, 3].map(|channel| {
            let upper = a[channel] + (b[channel] - a[channel]) * right_share;
            let lower = c[channel] + (d[channel] - c[channel]) * right_share;
            upper + (lower - upper) * bottom_share
        })
    }

    fn at_raw_rgba(&self, u: f64, v: f64, wrap: [Wrap; 2]) -> [f32; 4] {
        let ([c0, c1], [r0, r1], right_share, bottom_share) = self.uv_taps(u, v, wrap);
        let (a, b, c, d) = (
            self.raw_rgba(c0, r0),
            self.raw_rgba(c1, r0),
            self.raw_rgba(c0, r1),
            self.raw_rgba(c1, r1),
        );
        [0, 1, 2, 3].map(|channel| {
            let upper = a[channel] + (b[channel] - a[channel]) * right_share;
            let lower = c[channel] + (d[channel] - c[channel]) * right_share;
            upper + (lower - upper) * bottom_share
        })
    }
}

/// A picture and its smaller sizes, the largest first.
pub(super) struct Texture {
    levels: Vec<Level>,
}

impl Texture {
    /// The picture in `bytes`: a PNG, a JPEG, or a WebP file's (sRGB color mipmaps).
    pub(super) fn read(bytes: &[u8]) -> Result<Self, String> {
        let (width, height, rgba) = decoded(bytes)?;
        Ok(Self::of(width, height, &rgba))
    }

    /// A non-color linear data texture (`normalTexture`, `metallicRoughnessTexture`,
    /// `occlusionTexture`): unweighted linear-`u8` mipmaps without sRGB decode/encode.
    pub(super) fn read_linear(bytes: &[u8]) -> Result<Self, String> {
        let (width, height, rgba) = decoded(bytes)?;
        Ok(Self::of_linear(width, height, &rgba))
    }

    /// The picture `rgba`, four bytes a texel from the top left (sRGB RGB + linear alpha).
    pub(super) fn of(width: usize, height: usize, rgba: &[u8]) -> Self {
        Self::build(width, height, rgba, true)
    }

    /// The linear data picture `rgba`, four linear `u8` channels per texel.
    pub(super) fn of_linear(width: usize, height: usize, rgba: &[u8]) -> Self {
        Self::build(width, height, rgba, false)
    }

    fn build(width: usize, height: usize, rgba: &[u8], is_srgb: bool) -> Self {
        if width == 0 || height == 0 || rgba.len() < width.saturating_mul(height).saturating_mul(4)
        {
            return Self {
                levels: vec![Level {
                    width: 1,
                    height: 1,
                    px: vec![[0, 0, 0, 0]],
                }],
            };
        }
        let step = |lvl: &Level| {
            if is_srgb {
                lvl.halved()
            } else {
                lvl.halved_linear()
            }
        };
        let mut level = Level {
            width,
            height,
            px: rgba[..width * height * 4].as_chunks::<4>().0.to_vec(),
        };
        while level.width > WIDEST || level.height > WIDEST {
            level = step(&level);
        }
        let mut levels = vec![level];
        while levels
            .last()
            .is_some_and(|last| last.width > 1 || last.height > 1)
        {
            let next = step(&levels[levels.len() - 1]);
            levels.push(next);
        }
        Self { levels }
    }

    /// How many texels across and down it is.
    pub(super) fn size(&self) -> (usize, usize) {
        (self.levels[0].width, self.levels[0].height)
    }

    /// Append this texture's mipmap pyramid descriptors (`[rel_texel_off, w, h, max_level]`)
    /// into `meta` and packed RGBA8 texels (`r | (g << 8) | (b << 16) | (a << 24)`) into
    /// `texels`, returning the entry index of mip level 0.
    pub(super) fn append_packed(&self, meta: &mut Vec<u32>, texels: &mut Vec<u32>) -> u32 {
        let first_level = (meta.len() / 4) as u32;
        let max_level = self.levels.len().saturating_sub(1) as u32;
        for level in &self.levels {
            let rel_off = texels.len() as u32;
            meta.extend_from_slice(&[rel_off, level.width as u32, level.height as u32, max_level]);
            texels.reserve(level.px.len());
            for &[r, g, b, a] in &level.px {
                texels.push(
                    u32::from(r)
                        | (u32::from(g) << 8)
                        | (u32::from(b) << 16)
                        | (u32::from(a) << 24),
                );
            }
        }
        first_level
    }

    #[inline]
    fn mip_pair(&self, level: f32) -> (usize, f32) {
        let max = (self.levels.len() - 1) as f32;
        let clamped = if level.is_finite() {
            level.clamp(0.0, max)
        } else {
            0.0
        };
        let finer = (clamped.floor() as usize).min(self.levels.len() - 1);
        (finer, clamped - finer as f32)
    }

    /// Its color in linear light at `u` and `v`, read from the sizes either side of `level`:
    /// 0 is the picture as it is, and each one more is half the size.
    pub(super) fn at(&self, [u, v]: [f64; 2], level: f32, wrap: [Wrap; 2]) -> [f32; 3] {
        let (finer, share) = self.mip_pair(level);
        let fine = self.levels[finer].at(u, v, wrap);
        if !share.is_finite() || share <= 0.0 || finer + 1 >= self.levels.len() {
            return fine;
        }
        let coarse = self.levels[finer + 1].at(u, v, wrap);
        [0, 1, 2].map(|channel| fine[channel] + (coarse[channel] - fine[channel]) * share)
    }

    /// Its color in linear light plus linear alpha `[r, g, b, a]` via trilinear sampling.
    pub(super) fn at_rgba(&self, [u, v]: [f64; 2], level: f32, wrap: [Wrap; 2]) -> [f32; 4] {
        let (finer, share) = self.mip_pair(level);
        let fine = self.levels[finer].at_rgba(u, v, wrap);
        if !share.is_finite() || share <= 0.0 || finer + 1 >= self.levels.len() {
            return fine;
        }
        let coarse = self.levels[finer + 1].at_rgba(u, v, wrap);
        [0, 1, 2, 3].map(|channel| fine[channel] + (coarse[channel] - fine[channel]) * share)
    }

    /// Raw unweighted linear `[r, g, b, a]` in `[0, 1]` (no sRGB decode) for PBR data maps.
    pub(super) fn at_linear(&self, [u, v]: [f64; 2], level: f32, wrap: [Wrap; 2]) -> [f32; 4] {
        let (finer, share) = self.mip_pair(level);
        let fine = self.levels[finer].at_raw_rgba(u, v, wrap);
        if !share.is_finite() || share <= 0.0 || finer + 1 >= self.levels.len() {
            return fine;
        }
        let coarse = self.levels[finer + 1].at_raw_rgba(u, v, wrap);
        [0, 1, 2, 3].map(|channel| fine[channel] + (coarse[channel] - fine[channel]) * share)
    }
}

/// A picture file's size and its texels, four bytes each from the top left.
fn decoded(bytes: &[u8]) -> Result<(usize, usize, Vec<u8>), String> {
    gauge_decode::decode_image_rgba(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alpha_is_preserved_in_packed_atlas_and_halved_without_dark_bleed() {
        // 2×2 RGBA texture: two fully opaque red texels + two fully transparent black texels.
        // Premultiplied linear averaging must keep mip 1 pure red with 50% alpha (`~128`),
        // not dark maroon from averaging transparent black into RGB!
        let rgba: Vec<u8> = vec![
            255, 0, 0, 255, // (0, 0) opaque red
            255, 0, 0, 255, // (1, 0) opaque red
            0, 0, 0, 0, // (0, 1) transparent black
            0, 0, 0, 0, // (1, 1) transparent black
        ];
        let tex = Texture::of(2, 2, &rgba);
        assert_eq!(tex.levels.len(), 2);
        let mut meta = Vec::new();
        let mut texels = Vec::new();
        let first = tex.append_packed(&mut meta, &mut texels);
        assert_eq!(first, 0);
        // 4 base texels + 1 mip-1 texel = 5 u32 words (zero extra bytes over RGB8).
        assert_eq!(texels.len(), 5);
        // Base texels carry exact alpha in top byte.
        assert_eq!(texels[0] >> 24, 255);
        assert_eq!(texels[2] >> 24, 0);
        // Mip 1 texel has half alpha (~128) and retains bright red (>250), zero dark fringe!
        let mip1 = texels[4];
        let (r1, g1, b1, a1) = (
            (mip1 & 255) as u8,
            ((mip1 >> 8) & 255) as u8,
            ((mip1 >> 16) & 255) as u8,
            (mip1 >> 24) as u8,
        );
        assert!(r1 >= 254 && g1 == 0 && b1 == 0, "mip1 RGB=({r1},{g1},{b1})");
        assert!(a1.abs_diff(128) <= 1, "mip1 alpha={a1}");

        // Opaque (a == 255) texture produces exact bit-identical RGB8 mip average with a=255.
        let opaque: Vec<u8> = vec![
            200, 100, 50, 255, 40, 220, 10, 255, 100, 60, 180, 255, 255, 0, 120, 255,
        ];
        let tex_op = Texture::of(2, 2, &opaque);
        let mut m2 = Vec::new();
        let mut t2 = Vec::new();
        tex_op.append_packed(&mut m2, &mut t2);
        let table = gauge_draw::color::decode_table();
        let expected_rgb = [0, 1, 2].map(|c| {
            let avg = (0..4)
                .map(|i| table[opaque[i * 4 + c] as usize] * 0.25)
                .sum::<f32>();
            gauge_draw::color::encode(avg)
        });
        let expected_word = u32::from(expected_rgb[0])
            | (u32::from(expected_rgb[1]) << 8)
            | (u32::from(expected_rgb[2]) << 16)
            | (255u32 << 24);
        assert_eq!(t2[4], expected_word);
    }

    #[test]
    fn linear_data_mipmaps_preserve_flat_normals_and_unweighted_channels() {
        // Flat tangent-space normal (128, 128, 255) paired with a=0 and a=255 must stay exact
        // under linear mip averaging without sRGB decode/encode or alpha premultiplication.
        let flat = vec![
            128, 128, 255, 0, //
            128, 128, 255, 255, //
            128, 128, 255, 0, //
            128, 128, 255, 255,
        ];
        let lin = Texture::of_linear(2, 2, &flat);
        assert_eq!(lin.levels.len(), 2);
        assert_eq!(lin.levels[1].px[0], [128, 128, 255, 128]);
        let sampled = lin.at_linear([0.5, 0.5], 1.0, [Wrap::Clamp, Wrap::Clamp]);
        assert!((sampled[0] - 128.0 / 255.0).abs() < 1e-5);
        assert!((sampled[1] - 128.0 / 255.0).abs() < 1e-5);
        assert!((sampled[2] - 1.0).abs() < 1e-5);
        assert!((sampled[3] - 128.0 / 255.0).abs() < 1e-5);

        // Two-value linear ramp averages unweighted to (0 + 200 + 0 + 200)/4 = 100 (whereas sRGB
        // linear-light halving yields ~146).
        let ramp = vec![
            0, 0, 0, 255, //
            200, 100, 50, 0, //
            0, 0, 0, 255, //
            200, 100, 50, 0,
        ];
        let lin_ramp = Texture::of_linear(2, 2, &ramp);
        assert_eq!(lin_ramp.levels[1].px[0], [100, 50, 25, 128]);
        let srgb_ramp = Texture::of(2, 2, &ramp);
        assert_ne!(srgb_ramp.levels[1].px[0][0], 100);

        // `at_rgba` interpolates linear alpha between transparent (0) and opaque (255).
        let half_alpha = srgb_ramp.at_rgba([0.5, 0.25], 0.0, [Wrap::Clamp, Wrap::Clamp]);
        assert!((half_alpha[3] - 0.5).abs() < 1e-5, "got {:?}", half_alpha);

        // Non-finite UVs, huge finite UVs, NaN LOD, and empty buffers never panic or yield NaN.
        for wrap in [Wrap::Repeat, Wrap::Mirror, Wrap::Clamp] {
            for uv in [
                [f64::NAN, 0.5],
                [f64::INFINITY, f64::NEG_INFINITY],
                [1e30, -1e30],
            ] {
                for lod in [0.0f32, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                    assert!(lin
                        .at_linear(uv, lod, [wrap, wrap])
                        .iter()
                        .all(|v| v.is_finite()));
                    assert!(srgb_ramp
                        .at_rgba(uv, lod, [wrap, wrap])
                        .iter()
                        .all(|v| v.is_finite()));
                    assert!(srgb_ramp
                        .at(uv, lod, [wrap, wrap])
                        .iter()
                        .all(|v| v.is_finite()));
                }
            }
        }
        let empty = Texture::of_linear(0, 0, &[]);
        assert_eq!(
            empty.at_linear([0.5, 0.5], 0.0, [Wrap::Repeat, Wrap::Repeat]),
            [0.0; 4]
        );
    }
}
