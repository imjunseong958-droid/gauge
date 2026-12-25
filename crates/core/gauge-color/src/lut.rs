//! Lookup-table files: reading and writing `.cube` (a 1D table, a 3D cube, or a 1D shaper in
//! front of a cube) and Autodesk `.3dl`, and evaluating them.
//!
//! * `.cube` is the text format of the published Cube LUT Specification 1.0. Recognised
//!   keywords: `TITLE`, `LUT_1D_SIZE` (2–65536), `LUT_3D_SIZE` (2–256), `DOMAIN_MIN` and
//!   `DOMAIN_MAX`, and the older `LUT_1D_INPUT_RANGE` / `LUT_3D_INPUT_RANGE`; `#` starts a
//!   comment and other keywords are skipped. Rows list red as the fastest-varying axis. When a
//!   file gives both sizes, the 1D rows come first and act as a shaper for the cube.
//! * `.3dl` (Lustre, Flame) may open with `3DMESH` and `Mesh <in bits> <out bits>`. Then comes
//!   one line of input mesh points such as `0 64 … 1023`, which fixes the input bit depth and
//!   may be unevenly spaced, then `n³` integer rows in which **blue** varies fastest. The output
//!   depth is the header's, or else the smallest of 8/10/12/14/16 bits that holds every value.
//!
//! 1D tables interpolate linearly per channel. Cubes interpolate tetrahedrally: each cell is cut
//! into the six tetrahedra that share its black-to-white diagonal, which reproduces any affine
//! LUT exactly and is continuous from cell to cell.

use std::fmt::Write as _;

/// `a + (b − a)·t`.
#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// Where `v` falls between `lo` and `hi`, clamped to 0..1.
#[inline]
fn unit_position(v: f32, lo: f32, hi: f32) -> f32 {
    let fraction = (v - lo) / (hi - lo);
    fraction.clamp(0.0, 1.0)
}

/// A per-channel 1D table.
#[derive(Clone, Debug, PartialEq)]
pub struct Lut1d {
    pub domain_min: [f32; 3],
    pub domain_max: [f32; 3],
    pub data: Vec<[f32; 3]>,
}

impl Lut1d {
    /// Number of entries.
    pub fn size(&self) -> usize {
        self.data.len()
    }

    /// Looks each channel up in its own column, interpolating linearly.
    #[inline]
    pub fn apply(&self, color: [f32; 3]) -> [f32; 3] {
        let last = self.data.len() - 1;
        std::array::from_fn(|ch| {
            let unit = unit_position(color[ch], self.domain_min[ch], self.domain_max[ch]);
            let position = unit * last as f32;
            let below = (position as usize).min(last.saturating_sub(1));
            let above = (below + 1).min(last);
            lerp(
                self.data[below][ch],
                self.data[above][ch],
                position - below as f32,
            )
        })
    }
}

/// A 3D cube, `size³` entries, red fastest.
#[derive(Clone, Debug, PartialEq)]
pub struct Lut3d {
    pub title: String,
    pub size: usize,
    pub domain_min: [f32; 3],
    pub domain_max: [f32; 3],
    pub data: Vec<[f32; 3]>,
}

/// The order of the three axes by decreasing fractional position inside a cell, which picks the
/// tetrahedron the point lies in. Ties and NaNs resolve the way the comparisons fall.
fn axes_by_fraction([fr, fg, fb]: [f32; 3]) -> [usize; 3] {
    const R: usize = 0;
    const G: usize = 1;
    const B: usize = 2;
    if fr > fg {
        if fg > fb {
            [R, G, B]
        } else if fr > fb {
            [R, B, G]
        } else {
            [B, R, G]
        }
    } else if fb > fg {
        [B, G, R]
    } else if fb > fr {
        [G, B, R]
    } else {
        [G, R, B]
    }
}

impl Lut3d {
    #[cfg(test)]
    pub fn identity(size: usize) -> Self {
        Self::from_fn(size, |c| c)
    }

    /// Sample a colour transform on a `size³` grid over 0..1.
    pub fn from_fn(size: usize, f: impl Fn([f32; 3]) -> [f32; 3]) -> Self {
        let steps = (size - 1) as f32;
        let mut data = Vec::with_capacity(size * size * size);
        for index in 0..size * size * size {
            let (r, g, b) = (index % size, (index / size) % size, index / (size * size));
            data.push(f([r as f32 / steps, g as f32 / steps, b as f32 / steps]));
        }
        Lut3d {
            title: String::new(),
            size,
            domain_min: [0.0; 3],
            domain_max: [1.0; 3],
            data,
        }
    }

    /// The entry at grid point (`r`, `g`, `b`).
    #[inline]
    pub fn at(&self, r: usize, g: usize, b: usize) -> [f32; 3] {
        let n = self.size;
        self.data[(b * n + g) * n + r]
    }

    #[cfg(test)]
    /// Parse a `.cube` file that contains a 3D table (a shaper, if present, is rejected; use
    /// [`Lut::parse_cube`] for those).
    pub fn parse_cube(text: &str) -> Result<Lut3d, String> {
        let lut = Lut::parse_cube(text)?;
        if lut.shaper.is_some() {
            return Err("the file has a 1D shaper; load it as a Lut".into());
        }
        lut.cube.ok_or_else(|| "no 3D table".into())
    }

    #[cfg(test)]
    pub fn to_cube(&self) -> String {
        Lut::from_cube(self.clone()).to_cube()
    }

    /// The cell containing `rgb` (its lowest corner) and the position inside it, per axis.
    #[inline]
    fn locate(&self, rgb: [f32; 3]) -> ([usize; 3], [f32; 3]) {
        let steps = (self.size - 1) as f32;
        let mut corner = [0usize; 3];
        let mut fraction = [0f32; 3];
        for axis in 0..3 {
            let unit = unit_position(rgb[axis], self.domain_min[axis], self.domain_max[axis]);
            let grid = unit * steps;
            corner[axis] = (grid as usize).min(self.size - 2);
            fraction[axis] = grid - corner[axis] as f32;
        }
        (corner, fraction)
    }

    /// Tetrahedral interpolation.
    pub fn apply(&self, color: [f32; 3]) -> [f32; 3] {
        let ([r, g, b], fraction) = self.locate(color);
        let [first, second, third] = axes_by_fraction(fraction);
        // walk from the cell's black corner to its white corner, one axis at a time
        let mut step = [0usize; 3];
        step[first] = 1;
        let near = self.at(r + step[0], g + step[1], b + step[2]);
        step[second] = 1;
        let far = self.at(r + step[0], g + step[1], b + step[2]);
        let black = self.at(r, g, b);
        let white = self.at(r + 1, g + 1, b + 1);
        let weights = [
            1.0 - fraction[first],
            fraction[first] - fraction[second],
            fraction[second] - fraction[third],
            fraction[third],
        ];
        std::array::from_fn(|k| {
            weights[0] * black[k]
                + weights[1] * near[k]
                + weights[2] * far[k]
                + weights[3] * white[k]
        })
    }

    #[cfg(test)]
    /// Trilinear interpolation (kept for comparison; LUTs render tetrahedrally).
    pub fn apply_trilinear(&self, rgb: [f32; 3]) -> [f32; 3] {
        let ([r, g, b], [fr, fg, fb]) = self.locate(rgb);
        std::array::from_fn(|k| {
            let corner = |dr: usize, dg: usize, db: usize| self.at(r + dr, g + dg, b + db)[k];
            // along red, then green, then blue
            let edge = |dg, db| lerp(corner(0, dg, db), corner(1, dg, db), fr);
            let near_face = lerp(edge(0, 0), edge(1, 0), fg);
            let far_face = lerp(edge(0, 1), edge(1, 1), fg);
            lerp(near_face, far_face, fb)
        })
    }
}

/// A LUT file: an optional 1D table (alone, or as a shaper) and an optional 3D cube.
#[derive(Clone, Debug, PartialEq)]
pub struct Lut {
    pub title: String,
    pub shaper: Option<Lut1d>,
    pub cube: Option<Lut3d>,
}

/// File formats [`Lut::parse`] understands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LutFormat {
    Cube,
    ThreeDl,
}

impl LutFormat {
    /// The format a file name's extension (any letter case) names.
    pub fn from_path(path: &str) -> Option<LutFormat> {
        let extension = match path.rfind('.') {
            Some(dot) => &path[dot + 1..],
            None => path,
        };
        if extension.eq_ignore_ascii_case("cube") {
            Some(LutFormat::Cube)
        } else if extension.eq_ignore_ascii_case("3dl") {
            Some(LutFormat::ThreeDl)
        } else {
            None
        }
    }
}

/// The non-blank lines of a LUT file without their `#` comments, with 1-based line numbers.
fn content_lines(text: &str) -> impl Iterator<Item = (usize, &str)> {
    text.lines().enumerate().filter_map(|(index, raw)| {
        let content = match raw.find('#') {
            Some(hash) => &raw[..hash],
            None => raw,
        }
        .trim();
        (!content.is_empty()).then_some((index + 1, content))
    })
}

/// An error message that points at a line.
fn at_line(number: usize, message: &str) -> String {
    format!("line {number}: {message}")
}

/// Every whitespace-separated number on a line; all must be finite.
fn finite_numbers(text: &str) -> Result<Vec<f32>, String> {
    let mut out = Vec::new();
    for word in text.split_whitespace() {
        match word.parse::<f32>() {
            Ok(v) if v.is_finite() => out.push(v),
            _ => return Err(format!("not a finite number: {word:?}")),
        }
    }
    Ok(out)
}

/// A data row of exactly three numbers.
fn rgb_row(line: usize, content: &str) -> Result<[f32; 3], String> {
    let numbers = finite_numbers(content).map_err(|e| at_line(line, &e))?;
    match numbers[..] {
        [r, g, b] => Ok([r, g, b]),
        _ => Err(at_line(line, "data rows need 3 values")),
    }
}

/// What a `.cube` file's keywords say.
struct CubeKeywords {
    title: String,
    size_1d: usize,
    size_3d: usize,
    domain_min: [f32; 3],
    domain_max: [f32; 3],
    input_range_1d: Option<[f32; 2]>,
    input_range_3d: Option<[f32; 2]>,
}

impl CubeKeywords {
    fn new() -> Self {
        CubeKeywords {
            title: String::new(),
            size_1d: 0,
            size_3d: 0,
            domain_min: [0.0; 3],
            domain_max: [1.0; 3],
            input_range_1d: None,
            input_range_3d: None,
        }
    }

    /// Takes in one keyword line; `rest` is what follows the keyword.
    fn read(&mut self, line: usize, keyword: &str, rest: &str) -> Result<(), String> {
        let fail = |message: &str| Err(at_line(line, message));
        let numbers = || finite_numbers(rest).map_err(|e| at_line(line, &e));
        let size = |most: usize| -> Result<usize, String> {
            let parsed = rest.split_whitespace().next().and_then(|v| v.parse().ok());
            let Some(n) = parsed else {
                return Err(at_line(line, &format!("bad {keyword}")));
            };
            if n < 2 || n > most {
                return Err(at_line(line, &format!("{keyword} must be 2–{most}")));
            }
            Ok(n)
        };
        match keyword {
            "TITLE" => self.title = rest.trim().trim_matches('"').to_string(),
            "LUT_1D_SIZE" => self.size_1d = size(65536)?,
            "LUT_3D_SIZE" => self.size_3d = size(256)?,
            "DOMAIN_MIN" | "DOMAIN_MAX" => {
                let [x, y, z] = numbers()?[..] else {
                    return fail(&format!("{keyword} needs 3 values"));
                };
                let bound = if keyword == "DOMAIN_MAX" {
                    &mut self.domain_max
                } else {
                    &mut self.domain_min
                };
                *bound = [x, y, z];
            }
            "LUT_1D_INPUT_RANGE" | "LUT_3D_INPUT_RANGE" => {
                let [low, high] = numbers()?[..] else {
                    return fail(&format!("{keyword} needs 2 values"));
                };
                if high <= low {
                    return fail(&format!("{keyword} maximum must exceed its minimum"));
                }
                let range = Some([low, high]);
                if keyword == "LUT_3D_INPUT_RANGE" {
                    self.input_range_3d = range;
                } else {
                    self.input_range_1d = range;
                }
            }
            // the specification lets readers skip keywords they do not know
            _ => {}
        }
        Ok(())
    }

    /// The input domain of a table: its own input range if given, else the file's domain if the
    /// table may use it, else 0..1.
    fn domain_of(&self, input_range: Option<[f32; 2]>, owns_domain: bool) -> ([f32; 3], [f32; 3]) {
        if let Some([low, high]) = input_range {
            ([low; 3], [high; 3])
        } else if owns_domain {
            (self.domain_min, self.domain_max)
        } else {
            ([0.0; 3], [1.0; 3])
        }
    }
}

/// Writes `DOMAIN_MIN` / `DOMAIN_MAX` unless they are the default 0..1.
fn push_domain(out: &mut String, min: [f32; 3], max: [f32; 3]) {
    if min == [0.0; 3] && max == [1.0; 3] {
        return;
    }
    // writing into a String cannot fail
    let _ = writeln!(out, "DOMAIN_MIN {} {} {}", min[0], min[1], min[2]);
    let _ = writeln!(out, "DOMAIN_MAX {} {} {}", max[0], max[1], max[2]);
}

/// Six decimals, never a negative zero.
fn six_places(v: f32) -> String {
    let text = format!("{v:.6}");
    match text.as_str() {
        "-0.000000" => "0.000000".to_string(),
        _ => text,
    }
}

/// Full-scale value of the smallest common integer depth that holds `v`.
fn bit_max(v: f32) -> f32 {
    const FULL_SCALES: [f32; 5] = [255.0, 1023.0, 4095.0, 16383.0, 65535.0];
    for full in FULL_SCALES {
        if v <= full {
            return full;
        }
    }
    65535.0
}

/// How many 3D rows a `.3dl` with `n` mesh points has.
fn rows_for_mesh(n: usize) -> usize {
    n * n * n
}

impl Lut {
    pub fn from_cube(cube: Lut3d) -> Self {
        let title = cube.title.clone();
        Lut {
            title,
            shaper: None,
            cube: Some(cube),
        }
    }

    /// Parse by format (sniffs `LUT_*_SIZE` for `.cube` when the format is unknown).
    pub fn parse(text: &str, format: Option<LutFormat>) -> Result<Lut, String> {
        let format = format.unwrap_or_else(|| {
            let has_cube_size = ["LUT_3D_SIZE", "LUT_1D_SIZE"]
                .iter()
                .any(|keyword| text.contains(keyword));
            if has_cube_size {
                LutFormat::Cube
            } else {
                LutFormat::ThreeDl
            }
        });
        match format {
            LutFormat::Cube => Lut::parse_cube(text),
            LutFormat::ThreeDl => Lut::parse_3dl(text),
        }
    }

    /// Parse a `.cube` file.
    pub fn parse_cube(text: &str) -> Result<Lut, String> {
        let mut keywords = CubeKeywords::new();
        let mut rows: Vec<[f32; 3]> = Vec::new();
        for (line, content) in content_lines(text) {
            let starts_alphabetic = content.starts_with(|c: char| c.is_ascii_alphabetic());
            if !starts_alphabetic {
                rows.push(rgb_row(line, content)?);
                continue;
            }
            if !rows.is_empty() {
                return Err(at_line(line, "keyword after table data"));
            }
            let keyword = content.split_whitespace().next().unwrap_or_default();
            keywords.read(line, keyword, &content[keyword.len()..])?;
        }
        let (n1, n3) = (keywords.size_1d, keywords.size_3d);
        if n1 == 0 && n3 == 0 {
            return Err("no LUT_1D_SIZE or LUT_3D_SIZE".into());
        }
        let expected = n1 + n3 * n3 * n3;
        if rows.len() != expected {
            return Err(format!(
                "expected {expected} table rows, found {}",
                rows.len()
            ));
        }
        let empty_domain = (0..3).any(|k| keywords.domain_max[k] <= keywords.domain_min[k]);
        if empty_domain {
            return Err("DOMAIN_MAX must exceed DOMAIN_MIN".into());
        }
        let (shaper_rows, cube_rows) = rows.split_at(n1);
        let shaper = if n1 == 0 {
            None
        } else {
            let (domain_min, domain_max) = keywords.domain_of(keywords.input_range_1d, true);
            Some(Lut1d {
                domain_min,
                domain_max,
                data: shaper_rows.to_vec(),
            })
        };
        let cube = if n3 == 0 {
            None
        } else {
            // Behind a shaper the cube's input is the shaper's output, 0..1 unless stated; the
            // DOMAIN keywords then belong to the shaper.
            let (domain_min, domain_max) = keywords.domain_of(keywords.input_range_3d, n1 == 0);
            Some(Lut3d {
                title: keywords.title.clone(),
                size: n3,
                domain_min,
                domain_max,
                data: cube_rows.to_vec(),
            })
        };
        Ok(Lut {
            title: keywords.title,
            shaper,
            cube,
        })
    }

    /// Write the LUT as a `.cube` file.
    pub fn to_cube(&self) -> String {
        // writes into a String cannot fail
        let mut out = String::new();
        if !self.title.is_empty() {
            let title = self.title.replace('"', "'");
            let _ = writeln!(out, "TITLE \"{title}\"");
        }
        let shaper_and_cube = self.shaper.is_some() && self.cube.is_some();
        if let Some(shaper) = &self.shaper {
            let _ = writeln!(out, "LUT_1D_SIZE {}", shaper.size());
            let (min, max) = (shaper.domain_min, shaper.domain_max);
            let same_on_all_channels =
                min.iter().all(|v| *v == min[0]) && max.iter().all(|v| *v == max[0]);
            if !shaper_and_cube || !same_on_all_channels {
                // alone, or with differing channels: the DOMAIN keywords (which belong to the
                // shaper when both tables are present)
                push_domain(&mut out, min, max);
            } else if min != [0.0; 3] || max != [1.0; 3] {
                let _ = writeln!(out, "LUT_1D_INPUT_RANGE {} {}", min[0], max[0]);
            }
        }
        if let Some(cube) = &self.cube {
            let _ = writeln!(out, "LUT_3D_SIZE {}", cube.size);
            let (min, max) = (cube.domain_min, cube.domain_max);
            if !shaper_and_cube {
                push_domain(&mut out, min, max);
            } else if min != [0.0; 3] || max != [1.0; 3] {
                let _ = writeln!(out, "LUT_3D_INPUT_RANGE {} {}", min[0], max[0]);
            }
        }
        let shaper_rows = self.shaper.iter().flat_map(|t| t.data.iter());
        let cube_rows = self.cube.iter().flat_map(|t| t.data.iter());
        for [r, g, b] in shaper_rows.chain(cube_rows) {
            let _ = writeln!(
                out,
                "{} {} {}",
                six_places(*r),
                six_places(*g),
                six_places(*b)
            );
        }
        out
    }

    /// Parse an Autodesk `.3dl`.
    pub fn parse_3dl(text: &str) -> Result<Lut, String> {
        let mut mesh: Option<Vec<f32>> = None;
        let mut output_bits: Option<u32> = None;
        let mut rows: Vec<[f32; 3]> = Vec::new();
        for (line, content) in content_lines(text) {
            let first = content.split_whitespace().next().unwrap_or_default();
            let is = |word: &str| first.eq_ignore_ascii_case(word);
            if is("3DMESH") || is("LUT8") || is("GAMMA") {
                continue;
            }
            if is("Mesh") {
                // `Mesh <input bits> <output bits>`
                let bits: Vec<u32> = content
                    .split_whitespace()
                    .skip(1)
                    .filter_map(|word| word.parse().ok())
                    .collect();
                if let [_, output] = bits[..] {
                    output_bits = Some(output);
                }
                continue;
            }
            if mesh.is_some() {
                rows.push(rgb_row(line, content)?);
                continue;
            }
            let points = finite_numbers(content).map_err(|e| at_line(line, &e))?;
            if points.len() < 2 {
                return Err(at_line(line, "expected the input mesh line"));
            }
            mesh = Some(points);
        }
        let Some(mesh) = mesh else {
            return Err("empty .3dl".into());
        };
        let n = mesh.len();
        let 2..=256 = n else {
            return Err(format!("input mesh must have 2–256 values, found {n}"));
        };
        let cells = rows_for_mesh(n);
        if rows.len() != cells {
            return Err(format!(
                "expected {n}³ = {cells} rows, found {}",
                rows.len()
            ));
        }
        if mesh.windows(2).any(|pair| pair[1] <= pair[0]) {
            return Err("input mesh must increase".into());
        }
        let (first_point, last_point) = (mesh[0], mesh[n - 1]);
        let input_full_scale = bit_max(last_point);
        let output_full_scale = match output_bits {
            Some(bits @ 8..=16) => ((1u32 << bits) - 1) as f32,
            _ => {
                let largest = rows.iter().flatten().fold(0f32, |acc, v| acc.max(*v));
                bit_max(largest)
            }
        };
        // the file runs blue fastest; memory runs red fastest
        let mut data = vec![[0f32; 3]; cells];
        for (index, row) in rows.iter().enumerate() {
            let (r, g, b) = (index / (n * n), (index / n) % n, index % n);
            data[r + g * n + b * n * n] = row.map(|v| v / output_full_scale);
        }
        let span = last_point - first_point;
        let evenly_spaced = mesh.iter().enumerate().all(|(i, point)| {
            let expected = first_point + span * i as f32 / (n - 1) as f32;
            (point - expected).abs() <= 1.0
        });
        let (shaper, domain_min, domain_max) = if evenly_spaced {
            let low = first_point / input_full_scale;
            let high = last_point / input_full_scale;
            (None, [low; 3], [high; 3])
        } else {
            let shaper = mesh_shaper(&mesh, input_full_scale);
            (Some(shaper), [0.0; 3], [1.0; 3])
        };
        Ok(Lut {
            title: String::new(),
            shaper,
            cube: Some(Lut3d {
                title: String::new(),
                size: n,
                domain_min,
                domain_max,
                data,
            }),
        })
    }

    #[cfg(test)]
    /// Write a `.3dl` (10-bit input mesh, 12-bit output). Shapers are baked into the cube.
    pub fn to_3dl(&self) -> Result<String, String> {
        let cube = self.baked_cube(33)?;
        let n = cube.size;
        let mut out = String::from("# written by Gauge\n");
        if !self.title.is_empty() {
            let _ = writeln!(out, "# {}", self.title);
        }
        let last = (n - 1) as f64;
        let points: Vec<String> = (0..n)
            .map(|i| ((i as f64 * 1023.0 / last).round() as u32).to_string())
            .collect();
        let _ = writeln!(out, "{}", points.join(" "));
        let twelve_bit = |v: f32| (v.clamp(0.0, 1.0) * 4095.0).round() as u32;
        for index in 0..n * n * n {
            let (r, g, b) = (index / (n * n), (index / n) % n, index % n);
            let [x, y, z] = cube.at(r, g, b).map(twelve_bit);
            let _ = writeln!(out, "{x} {y} {z}");
        }
        Ok(out)
    }

    /// Effective input domain `(min, max)`: the shaper's domain when present, else the 3D cube's,
    /// else `[0, 1]^3`.
    pub fn input_domain(&self) -> ([f32; 3], [f32; 3]) {
        if let Some(shaper) = &self.shaper {
            (shaper.domain_min, shaper.domain_max)
        } else if let Some(cube) = &self.cube {
            (cube.domain_min, cube.domain_max)
        } else {
            ([0.0; 3], [1.0; 3])
        }
    }

    /// The LUT as a single cube over `[domain_min, domain_max]` of at most `size^3` entries.
    pub fn baked_cube_in_domain(
        &self,
        size: usize,
        domain_min: [f32; 3],
        domain_max: [f32; 3],
    ) -> Result<Lut3d, String> {
        if self.shaper.is_none() {
            match &self.cube {
                None => return Err("empty LUT".into()),
                Some(cube)
                    if cube.size <= size
                        && cube.domain_min == domain_min
                        && cube.domain_max == domain_max =>
                {
                    return Ok(cube.clone());
                }
                Some(_) => {}
            }
        }
        let mut resampled = Lut3d::from_fn(size, |t| {
            let c = [
                domain_min[0] + t[0] * (domain_max[0] - domain_min[0]),
                domain_min[1] + t[1] * (domain_max[1] - domain_min[1]),
                domain_min[2] + t[2] * (domain_max[2] - domain_min[2]),
            ];
            self.apply(c)
        });
        resampled.domain_min = domain_min;
        resampled.domain_max = domain_max;
        resampled.title = self.title.clone();
        Ok(resampled)
    }

    /// The LUT as a single cube over 0..1 (resampled when there is a shaper, non-unit domain, or size > `size`).
    pub fn baked_cube(&self, size: usize) -> Result<Lut3d, String> {
        self.baked_cube_in_domain(size, [0.0; 3], [1.0; 3])
    }

    /// The shaper (if any), then the cube (if any).
    #[inline]
    pub fn apply(&self, color: [f32; 3]) -> [f32; 3] {
        let shaped = match &self.shaper {
            Some(shaper) => shaper.apply(color),
            None => color,
        };
        match &self.cube {
            Some(cube) => cube.apply(shaped),
            None => shaped,
        }
    }
}

/// A 1D table that maps an input value onto the position of an uneven `.3dl` mesh, piecewise
/// linearly, so the cube behind it can be indexed evenly.
fn mesh_shaper(mesh: &[f32], input_full_scale: f32) -> Lut1d {
    const ENTRIES: usize = 4096;
    let n = mesh.len();
    let intervals = (n - 1) as f32;
    let data = (0..ENTRIES)
        .map(|k| {
            let x = k as f32 / (ENTRIES - 1) as f32 * input_full_scale;
            // the mesh interval [j − 1, j] holding x
            let above = mesh.iter().position(|point| *point > x);
            let j = above.unwrap_or(n).clamp(1, n - 1);
            let t = unit_position(x, mesh[j - 1], mesh[j]);
            [((j - 1) as f32 + t) / intervals; 3]
        })
        .collect();
    Lut1d {
        domain_min: [0.0; 3],
        domain_max: [1.0; 3],
        data,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spaces::{inverse, mul_vec};

    /// Reference tetrahedral interpolation by brute force: for each of the six Kuhn simplices of
    /// the cell (the tetrahedra along its main diagonal), solve the 3×3 system for the point's
    /// barycentric coordinates and use the one where all of them are ≥ 0.
    fn brute_tetra(lut: &Lut3d, rgb: [f32; 3]) -> [f32; 3] {
        let steps = (lut.size - 1) as f64;
        let grid: [f64; 3] = std::array::from_fn(|axis| {
            let unit = ((rgb[axis] - lut.domain_min[axis])
                / (lut.domain_max[axis] - lut.domain_min[axis]))
                .clamp(0.0, 1.0);
            unit as f64 * steps
        });
        let origin = grid.map(|v| (v as usize).min(lut.size - 2));
        let local: [f64; 3] = std::array::from_fn(|axis| grid[axis] - origin[axis] as f64);
        let orders = [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ];
        for order in orders {
            // corners other than the origin: one axis, two axes, all three
            let mut first = [0usize; 3];
            first[order[0]] = 1;
            let mut second = first;
            second[order[1]] = 1;
            let corners = [[0usize; 3], first, second, [1, 1, 1]];
            // columns are the three non-origin corners
            let system: [[f64; 3]; 3] =
                std::array::from_fn(|row| std::array::from_fn(|col| corners[col + 1][row] as f64));
            let [a1, a2, a3] = mul_vec(&inverse(&system), local);
            let weights = [1.0 - a1 - a2 - a3, a1, a2, a3];
            if !weights.iter().all(|w| *w >= -1e-9) {
                continue;
            }
            let mut sum = [0f64; 3];
            for (weight, corner) in weights.iter().zip(corners) {
                let value = lut.at(
                    origin[0] + corner[0],
                    origin[1] + corner[1],
                    origin[2] + corner[2],
                );
                for (acc, v) in sum.iter_mut().zip(value) {
                    *acc += weight * v as f64;
                }
            }
            return sum.map(|v| v as f32);
        }
        unreachable!("point in no tetrahedron")
    }

    /// A non-linear LUT whose channels mix the inputs.
    fn wild(size: usize) -> Lut3d {
        Lut3d::from_fn(size, |[r, g, b]| {
            [
                (r * g + b.powi(2)).sin(),
                g.powf(0.45) * (1.0 - 0.3 * r),
                (r - b).abs() + 0.1 * g,
            ]
        })
    }

    /// xorshift64 with a fixed seed, mapped to 0..1.
    struct Noise(u64);

    impl Noise {
        fn next(&mut self) -> f32 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            (x % 1_000_001) as f32 / 1_000_000.0
        }
    }

    #[test]
    fn tetrahedral_matches_brute_force() {
        let mut noise = Noise(12345);
        for size in [2, 5, 17, 33] {
            let lut = wild(size);
            for _ in 0..2000 {
                let red = noise.next() * 1.1 - 0.05;
                let rgb = [red, noise.next(), noise.next()];
                let fast = lut.apply(rgb);
                let slow = brute_tetra(&lut, rgb);
                let agree = fast.iter().zip(slow).all(|(a, b)| (a - b).abs() < 1e-5);
                assert!(agree, "size {size} {rgb:?}: {fast:?} vs {slow:?}");
            }
        }
    }

    fn rows_close(a: &[[f32; 3]], b: &[[f32; 3]], tolerance: f32) -> bool {
        a.iter()
            .zip(b)
            .all(|(x, y)| x.iter().zip(y).all(|(p, q)| (p - q).abs() < tolerance))
    }

    #[test]
    fn cube_roundtrip_3d_1d_and_shaper() {
        // a 3D table with a title and an uneven domain
        let cube = Lut3d {
            title: "wild".into(),
            domain_min: [-0.1, 0.0, 0.0],
            domain_max: [1.5, 1.0, 2.0],
            ..wild(17)
        };
        let lut = Lut::from_cube(cube);
        let text = lut.to_cube();
        assert!(text.contains("DOMAIN_MIN -0.1 0 0") && text.contains("LUT_3D_SIZE 17"));
        let parsed = Lut::parse_cube(&text).unwrap();
        assert_eq!(parsed.title, "wild");
        let written = lut.cube.as_ref().unwrap();
        let read = parsed.cube.as_ref().unwrap();
        assert_eq!(
            (written.size, written.domain_min, written.domain_max),
            (read.size, read.domain_min, read.domain_max)
        );
        assert!(rows_close(&written.data, &read.data, 1e-6));

        // a lone 1D table
        let gamma: Vec<[f32; 3]> = (0..1024)
            .map(|i| [(i as f32 / 1023.0).powf(2.2); 3])
            .collect();
        let curve_only = Lut {
            title: String::new(),
            shaper: Some(Lut1d {
                domain_min: [0.0; 3],
                domain_max: [1.0; 3],
                data: gamma,
            }),
            cube: None,
        };
        let parsed = Lut::parse_cube(&curve_only.to_cube()).unwrap();
        assert_eq!(parsed.shaper.as_ref().unwrap().size(), 1024);
        assert!((parsed.apply([0.5; 3])[0] - 0.5f32.powf(2.2)).abs() < 1e-4);

        // the same 1D table as a shaper in front of a cube
        let shaped = Lut {
            title: "s".into(),
            shaper: curve_only.shaper.clone(),
            cube: Some(Lut3d::identity(9)),
        };
        let parsed = Lut::parse_cube(&shaped.to_cube()).unwrap();
        assert!(parsed.shaper.is_some() && parsed.cube.is_some());
        assert!((parsed.apply([0.5; 3])[1] - 0.5f32.powf(2.2)).abs() < 1e-3);
    }

    #[test]
    fn threedl_roundtrip_and_orientation() {
        // red and blue swapped, so any axis-order mistake shows
        let swapped = Lut::from_cube(Lut3d::from_fn(17, |[r, g, b]| [b, g * 0.5, r]));
        let text = swapped.to_3dl().unwrap();
        let mesh_line = text.lines().nth(1).unwrap();
        assert!(mesh_line.starts_with("0 64 128"));
        let parsed = Lut::parse_3dl(&text).unwrap();
        for rgb in [[0.1, 0.2, 0.9], [0.8, 0.5, 0.3]] {
            let (want, got) = (swapped.apply(rgb), parsed.apply(rgb));
            let close = want
                .iter()
                .zip(got)
                .all(|(a, b)| (a - b).abs() < 1.0 / 4095.0 + 1e-4);
            assert!(close, "{want:?} vs {got:?}");
        }

        // a hand-written two-point Lustre file: blue fastest, 12-bit output
        let mut lustre = String::from("3DMESH\nMesh 1 12\n0 1023\n");
        for index in 0..8 {
            let bit = |shift: u32| if index >> shift & 1 == 1 { 4095 } else { 0 };
            lustre += &format!("{} {} {}\n", bit(2), bit(1), bit(0));
        }
        let identity = Lut::parse_3dl(&lustre).unwrap();
        let out = identity.apply([0.2, 0.4, 0.6]);
        let close = out
            .iter()
            .zip([0.2, 0.4, 0.6])
            .all(|(got, want)| (got - want).abs() < 1e-4);
        assert!(close, "{out:?}");

        // an uneven mesh becomes a shaper
        let mut uneven = String::from("0 100 1023\n");
        for index in 0..27 {
            let level = |k: usize| k * 2047;
            let (r, g, b) = (index / 9, (index / 3) % 3, index % 3);
            uneven += &format!("{} {} {}\n", level(r), level(g), level(b));
        }
        let shaped = Lut::parse_3dl(&uneven).unwrap();
        assert!(shaped.shaper.is_some());
        let out = shaped.apply([100.0 / 1023.0, 0.0, 1.0]);
        assert!((out[0] - 2047.0 / 4095.0).abs() < 2e-3, "{out:?}");
        assert!(Lut::parse_3dl("0 512 1023\n1 2 3\n").is_err());

        // telling the formats apart
        assert!(Lut::parse(&swapped.to_cube(), None).is_ok());
        assert!(Lut::parse(&text, None).is_ok());
        assert_eq!(LutFormat::from_path("a/b/Look.CUBE"), Some(LutFormat::Cube));
    }

    fn counting_line(count: u32) -> String {
        let words: Vec<String> = (0..count).map(|i| i.to_string()).collect();
        words.join(" ") + "\n"
    }

    #[test]
    fn huge_3dl_mesh_is_rejected() {
        let huge = counting_line(1 << 22);
        let outcome =
            std::panic::catch_unwind(|| Lut::parse_3dl(&huge).map(|lut| lut.apply([0.5; 3])));
        assert!(
            matches!(outcome, Ok(Err(_))),
            "huge mesh must be rejected without panicking"
        );
        assert!(Lut::parse_3dl(&counting_line(257)).is_err());
    }
}
