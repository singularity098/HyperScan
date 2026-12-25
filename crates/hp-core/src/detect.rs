//! Multi-photo detection on a flatbed scan.
//!
//! Pipeline:
//!
//! 1. At a low "working" resolution (default 100 DPI): convert to CIE Lab and lightly blur.
//! 2. Pick the background colour: of the colour modes in a ring just inside the scan border,
//!    the one that turns up most widely around the perimeter. Photos that run off the bed can
//!    cover much of the border, so a plain median is not safe.
//! 3. Grow the background from there into a *surface*: a lid is never evenly lit, so the
//!    background spreads from cell to cell as long as it stays smooth, and is interpolated
//!    under the prints. The shadow and frame strip along the scan borders are measured where
//!    the background is bare and added to it.
//! 4. Foreground = colour distance from that surface above a noise-adaptive threshold, OR
//!    strong luminance gradient (catches the faint outline of light prints on a white lid).
//! 5. Morphological close → fill holes → open, then connected components.
//! 6. Per component: look for a straight *seam* that cuts it into two photos: a run of
//!    background, a thin ridge towards the background colour (the white paper edge of a
//!    print), a long straight edge, or a step in the outline. This uses a finer resolution
//!    (default 300 DPI), where gaps of a few tenths of a millimetre show. Several candidate
//!    cuts are judged by that evidence and by how much better two boxes fit the pieces than
//!    one fits the whole. Each half remembers the seam so its edges cannot be placed on the
//!    neighbour. Very non-rectangular blobs are also tried with erosion-based splitting.
//! 7. Sub-pixel edge refinement at the fine resolution, in a wide pass and then a narrow one:
//!    sample many profiles across each side of the rectangle, take the strongest rise of
//!    background distance that has background just outside it (so a touching neighbour's
//!    edge is not taken), robustly fit a line per side and solve for the best rectangle.
//!    This starts from up to three boxes, and the best supported result wins.
//! 8. On a white lid, take the shadow beside a print off again, and look for the faint outer
//!    edge of a white paper border.
//!
//! Results are reported in millimetres in scanner-bed coordinates so they can be mapped
//! between a low-resolution preview and the high-resolution final scan.
//!
//! Set `HP_DETECT_DEBUG=<dir>` to write the intermediate masks and seam evidence as PNGs.

use crate::geom::{Point, RotatedRect, fit_line_robust, min_area_rect};
use crate::raster::{Lab, Mask, Plane, lab_planes, lab_to_rgb, percentile, rgb_to_lab};
use image::DynamicImage;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum BackgroundHint {
    /// Estimate from the scan border.
    #[default]
    Auto,
    /// Dark backing sheet (recommended).
    Dark,
    /// Scanner lid / white sheet.
    Light,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct DetectParams {
    /// Resolution detection runs at. Higher is slower but slightly more precise.
    pub work_dpi: f64,
    /// Resolution for seam finding and edge refinement (capped at the scan resolution).
    pub fine_dpi: f64,
    pub background: BackgroundHint,
    /// Objects whose shorter side is below this are ignored (mm).
    pub min_size_mm: f64,
    /// 1.0 = default. Higher finds fainter photos but may pick up more junk.
    pub sensitivity: f64,
    /// Try to separate photos that touch each other.
    pub split_touching: bool,
}

impl Default for DetectParams {
    fn default() -> Self {
        Self {
            work_dpi: 100.0,
            fine_dpi: 300.0,
            background: BackgroundHint::Auto,
            min_size_mm: 20.0,
            sensitivity: 1.0,
            split_touching: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Detection {
    /// Photo rectangle in bed millimetres.
    pub rect: RotatedRect,
    /// 0..1 rough confidence.
    pub confidence: f64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DetectReport {
    pub photos: Vec<Detection>,
    /// Estimated background lightness (L*, 0..100).
    pub background_l: f64,
    /// True if the background looked dark.
    pub dark_background: bool,
}

/// Geometry of a scan relative to the scanner bed.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ScanGeometry {
    pub dpi: f64,
    /// Bed position of the image's top-left pixel corner, mm.
    pub origin_mm: (f64, f64),
}

impl ScanGeometry {
    pub fn new(dpi: f64) -> Self {
        Self {
            dpi,
            origin_mm: (0.0, 0.0),
        }
    }
    pub fn px_per_mm(&self) -> f64 {
        self.dpi / 25.4
    }
    /// Convert a rect in this image's pixel coordinates to bed mm.
    pub fn px_to_mm(&self, r: &RotatedRect) -> RotatedRect {
        r.scaled(1.0 / self.px_per_mm())
            .translated(self.origin_mm.0, self.origin_mm.1)
    }
    /// Convert a rect in bed mm to this image's pixel coordinates.
    pub fn mm_to_px(&self, r: &RotatedRect) -> RotatedRect {
        r.translated(-self.origin_mm.0, -self.origin_mm.1)
            .scaled(self.px_per_mm())
    }
}

/// Background distance and lightness at the fine resolution.
struct Fine {
    dist: Plane,
    /// Colour relative to the background: lightness and chroma differences.
    dl: Plane,
    da: Plane,
    db: Plane,
    l: Plane,
    /// Fine pixels per working pixel.
    k: f64,
}

struct Ctx<'a> {
    w: usize,
    h: usize,
    /// Background-distance threshold at the fine resolution (texture such as foam grain is
    /// stronger there).
    fine_threshold: f32,
    /// Working pixels per mm.
    px_per_mm: f64,
    min_side_px: f64,
    split: bool,
    dark: bool,
    fine: &'a Fine,
}

/// Detect individual photos in a flatbed scan.
pub fn detect_photos(img: &DynamicImage, geo: ScanGeometry, params: &DetectParams) -> DetectReport {
    let scale = (params.work_dpi / geo.dpi).min(1.0);
    let work_dpi = geo.dpi * scale;
    let px_per_mm = work_dpi / 25.4;
    let lab = lab_planes(img, scale);
    let lab = Lab {
        l: lab.l.blur(0.7),
        a: lab.a.blur(0.7),
        b: lab.b.blur(0.7),
    };
    let (w, h) = (lab.l.w, lab.l.h);
    if w < 16 || h < 16 {
        return DetectReport::default();
    }
    let grad = lab.l.gradient();

    // --- Background colour and noise from the border ring ------------------------------
    let bg = estimate_background(&lab, params.background);
    let (bl, ba, bb) = (bg.l, bg.a, bg.b);
    let sens = params.sensitivity.clamp(0.25, 4.0) as f32;
    let ring_g: Vec<f32> = bg.ring_bg.iter().map(|&i| grad.data[i]).collect();
    let gthr = (percentile(&ring_g, 0.98) * 2.5).max(1.2) / sens;

    // --- Background surface and foreground mask ------------------------------------------
    let (surface, noise) = background_surface(&lab, &grad, &bg, px_per_mm);
    let threshold = (noise * 3.0).max(MIN_THRESHOLD) / sens;
    let mut dist = Plane::new(w, h);
    let mut level = Plane::new(w, h);
    for i in 0..w * h {
        let dl = lab.l.data[i] - surface.l.data[i];
        level.data[i] = dl;
        let da = lab.a.data[i] - surface.a.data[i];
        let db = lab.b.data[i] - surface.b.data[i];
        dist.data[i] = (dl * dl + da * da + db * db).sqrt();
    }
    let mp = MaskParams {
        threshold,
        grad_threshold: gthr,
        close_r: (CLOSE_MM * px_per_mm) as f32,
        open_r: (1.2 * px_per_mm).max(1.5) as f32,
        border: (BORDER_MM * px_per_mm).ceil() as usize,
    };
    let fg = build_mask(&dist, &level.gradient(), &mp);
    debug_mask("fg", &fg);
    debug_plane("dist", &dist, 4.0 * threshold);
    log::debug!(
        "bg L {bl:.1} a {ba:.1} b {bb:.1}, noise {:.2} (ring {:.2}), thr {threshold:.2}, gthr {gthr:.2}",
        noise,
        bg.noise
    );

    // --- Fine level for seams and edges --------------------------------------------------
    let fine_scale = (params.fine_dpi.max(work_dpi) / geo.dpi).min(1.0);
    let fine = build_fine(img, fine_scale, geo.px_per_mm() * fine_scale, &surface);

    let fine_noise: Vec<f32> = bg
        .ring_bg
        .iter()
        .map(|&i| {
            let (x, y) = ((i % w) as f64 + 0.5, (i / w) as f64 + 0.5);
            fine.dist.sample(x * fine.k - 0.5, y * fine.k - 0.5)
        })
        .collect();
    let fine_threshold = threshold.max(percentile(&fine_noise, 0.9) * 2.5 / sens);
    log::debug!("fine threshold {fine_threshold:.2}");

    // --- Components → rectangles --------------------------------------------------------
    let ctx = Ctx {
        w,
        h,
        fine_threshold,
        px_per_mm,
        min_side_px: params.min_size_mm * px_per_mm,
        split: params.split_touching,
        dark: bl < 50.0,
        fine: &fine,
    };
    let (_, comps) = fg.components();
    let mut found: Vec<(RotatedRect, f64)> = comps
        .par_iter()
        .filter(|comp| comp.len() as f64 >= ctx.min_side_px * ctx.min_side_px * 0.5)
        .flat_map_iter(|comp| {
            let mut out = Vec::new();
            process_component(&ctx, comp, 0, &[], &mut out);
            out
        })
        .collect();

    // Remove detections largely contained in a bigger one.
    found.sort_by(|a, b| b.0.area().total_cmp(&a.0.area()));
    let mut kept: Vec<(RotatedRect, f64)> = Vec::new();
    for (r, c) in found {
        let dup = kept.iter().any(|(k, _)| {
            let inter =
                crate::geom::polygon_area(&crate::geom::clip_convex(&r.corners(), &k.corners()));
            inter > 0.6 * r.area()
        });
        if !dup {
            kept.push((r, c));
        }
    }
    // Reading order: top-to-bottom rows, then left-to-right.
    let row_tol = 15.0 * px_per_mm;
    kept.sort_by(|a, b| {
        if (a.0.cy - b.0.cy).abs() < row_tol {
            a.0.cx.total_cmp(&b.0.cx)
        } else {
            a.0.cy.total_cmp(&b.0.cy)
        }
    });

    let work_geo = ScanGeometry {
        dpi: work_dpi,
        origin_mm: geo.origin_mm,
    };
    // The working image may be very slightly rescaled due to rounding; correct for it.
    let sx = img.width() as f64 * scale / w as f64;
    let photos = kept
        .into_iter()
        .map(|(r, c)| Detection {
            rect: work_geo.px_to_mm(&r.scaled(sx)),
            confidence: c,
        })
        .collect();
    DetectReport {
        photos,
        background_l: bl as f64,
        dark_background: bl < 50.0,
    }
}

/// Width of the band along the scan border that is ignored (see `replicate_border`).
const BORDER_MM: f64 = 1.2;
/// The same for edge refinement, where photo edges very close to the border must survive.
const FINE_BORDER_MM: f64 = 0.8;
/// Gaussian sigma (fine pixels) applied to the fine background distance when the fine level
/// is 3× the working resolution or more (scaled down below that).
const FINE_SMOOTH_PX: f32 = 1.0;
/// Edge search range of the first refinement pass, either side of the coarse edge.
const FIRST_SEARCH_MM: f64 = 3.0;
/// See `robust_extents`.
const EXTENT_FRACTION: f64 = 0.5;
/// Pieces thinner than this at the end of a component, beyond a gap, are not part of the photo.
const SLIVER_MM: f64 = 1.5;
/// Smallest background distance (ΔE) that counts as foreground.
const MIN_THRESHOLD: f32 = 2.5;
/// How far (ΔE) an unevenly lit background may drift from its colour at the border.
const MAX_UNEVEN: f32 = 14.0;
/// Closing radius for the coarse mask.
const CLOSE_MM: f64 = 0.8;
/// How much lighter or darker than the rest a closed-in piece of bare lid may be (L units).
const MAX_POCKET_STEP: f32 = 6.0;

struct Background {
    l: f32,
    a: f32,
    b: f32,
    noise: f32,
    /// Ring pixels that clearly match the background.
    ring_bg: Vec<usize>,
}

/// Estimate the background colour from a ring just inside the border.
///
/// Candidates are the main colour modes of the ring. The winner is the one that shows up in
/// the most places around the perimeter: a photo running off the bed covers one stretch of
/// the border, while the lid or backing sheet shows between photos all the way round.
fn estimate_background(lab: &Lab, hint: BackgroundHint) -> Background {
    const SEGS: usize = 32;
    let (w, h) = (lab.l.w, lab.l.h);
    let m = w.min(h) as f64;
    let i0 = (m * 0.01).max(1.0) as usize;
    let i1 = i0 + (m * 0.03).max(3.0) as usize;
    let per = 2 * (w + h);
    let mut ring: Vec<usize> = Vec::new();
    let mut seg: Vec<u8> = Vec::new();
    for y in 0..h {
        for x in 0..w {
            let e = x.min(y).min(w - 1 - x).min(h - 1 - y);
            if e < i0 || e >= i1 {
                continue;
            }
            // Position along the perimeter, measured at the nearest edge.
            let pos = if e == y {
                x
            } else if e == w - 1 - x {
                w + y
            } else if e == h - 1 - y {
                w + h + (w - 1 - x)
            } else {
                2 * w + h + (h - 1 - y)
            };
            ring.push(y * w + x);
            seg.push((pos * SEGS / per).min(SEGS - 1) as u8);
        }
    }
    let px = |i: usize| (lab.l.data[i], lab.a.data[i], lab.b.data[i]);
    let de = |p: (f32, f32, f32), q: (f32, f32, f32)| {
        ((p.0 - q.0).powi(2) + (p.1 - q.1).powi(2) + (p.2 - q.2).powi(2)).sqrt()
    };
    // Mode finding happens in gamma-encoded RGB (0..255), where scanner noise is roughly
    // the same from black to white; in Lab, chroma noise blows up in the darks.
    let rgb: Vec<[f32; 3]> = ring
        .iter()
        .map(|&i| {
            let (r, g, b) = lab_to_rgb(lab.l.data[i], lab.a.data[i], lab.b.data[i]);
            [r * 255.0, g * 255.0, b * 255.0]
        })
        .collect();
    let drgb = |p: &[f32; 3], q: &[f32; 3]| {
        ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2)).sqrt()
    };
    const RADIUS: f32 = 20.0;

    // Colour histogram of the ring (8-unit bins), smoothed over neighbouring bins.
    let q = |v: f32| (v / 8.0).round() as i32;
    let mut hist: std::collections::HashMap<(i32, i32, i32), u32> = Default::default();
    for c in &rgb {
        *hist.entry((q(c[0]), q(c[1]), q(c[2]))).or_default() += 1;
    }
    let mut smooth: Vec<((i32, i32, i32), u32)> = hist
        .keys()
        .map(|&(r, g, b)| {
            let mut s = 0;
            for dr in -1..=1 {
                for dg in -1..=1 {
                    for db in -1..=1 {
                        s += hist.get(&(r + dr, g + dg, b + db)).copied().unwrap_or(0);
                    }
                }
            }
            ((r, g, b), s)
        })
        .collect();
    smooth.sort_by(|x, y| y.1.cmp(&x.1).then(x.0.cmp(&y.0)));
    let lightness = |c: &[f32; 3]| rgb_to_lab(c[0] / 255.0, c[1] / 255.0, c[2] / 255.0).0;
    let allowed = |c: &[f32; 3]| match hint {
        BackgroundHint::Auto => true,
        BackgroundHint::Dark => lightness(c) < 50.0,
        BackgroundHint::Light => lightness(c) >= 50.0,
    };
    let mut candidates: Vec<[f32; 3]> = Vec::new();
    for &((r, g, b), _) in &smooth {
        if candidates.len() >= 8 {
            break;
        }
        let c = [r as f32 * 8.0, g as f32 * 8.0, b as f32 * 8.0];
        if !allowed(&c) || candidates.iter().any(|o| drgb(o, &c) < RADIUS) {
            continue;
        }
        candidates.push(c);
    }

    let mut seg_total = [0u32; SEGS];
    for &s in &seg {
        seg_total[s as usize] += 1;
    }
    let median_of = |idx: &[usize], ch: usize| {
        percentile(&idx.iter().map(|&k| rgb[k][ch]).collect::<Vec<_>>(), 0.5)
    };
    let mut best: Option<(f64, Vec<usize>)> = None;
    for mut c in candidates {
        // A few mean-shift steps (with medians) to centre on the mode.
        let mut members: Vec<usize> = Vec::new();
        for _ in 0..3 {
            members = (0..ring.len())
                .filter(|&k| drgb(&rgb[k], &c) < RADIUS)
                .collect();
            if members.is_empty() {
                break;
            }
            c = [
                median_of(&members, 0),
                median_of(&members, 1),
                median_of(&members, 2),
            ];
        }
        if members.is_empty() {
            continue;
        }
        let mut seg_hits = [0u32; SEGS];
        for &k in &members {
            seg_hits[seg[k] as usize] += 1;
        }
        // Saturating per-segment coverage: wide presence beats a big solid patch.
        let score: f64 = (0..SEGS)
            .filter(|&s| seg_total[s] > 0)
            .map(|s| (seg_hits[s] as f64 / seg_total[s] as f64).min(0.4))
            .sum();
        log::trace!("background candidate {c:?}: score {score:.2}");
        if best.as_ref().is_none_or(|(b, _)| score > *b) {
            best = Some((score, members));
        }
    }
    let (bl, ba, bb, mut ring_bg) = match best {
        Some((_, members)) => {
            let idx: Vec<usize> = members.iter().map(|&k| ring[k]).collect();
            let med =
                |p: &Plane| percentile(&idx.iter().map(|&i| p.data[i]).collect::<Vec<_>>(), 0.5);
            (med(&lab.l), med(&lab.a), med(&lab.b), idx)
        }
        None => {
            // No ring colour fits the hint: fall back to the darkest/lightest common colour.
            let l = percentile(
                &lab.l.data,
                if hint == BackgroundHint::Dark {
                    0.05
                } else {
                    0.95
                },
            );
            (l, 0.0, 0.0, ring.clone())
        }
    };
    if ring_bg.len() < 20 {
        ring_bg = ring.clone();
    }
    // Noise: spread of the clearly-background ring pixels. Light photo areas near the
    // background colour would inflate a plain percentile, so cut off at a multiple of the
    // median first.
    let near: Vec<f32> = ring_bg.iter().map(|&i| de(px(i), (bl, ba, bb))).collect();
    let cut = (percentile(&near, 0.5) * 2.5).max(3.0);
    let core: Vec<usize> = ring_bg
        .iter()
        .zip(&near)
        .filter(|(_, d)| **d < cut)
        .map(|(i, _)| *i)
        .collect();
    if core.len() >= 20 {
        ring_bg = core;
    }
    let noise = percentile(
        &ring_bg
            .iter()
            .map(|&i| de(px(i), (bl, ba, bb)))
            .collect::<Vec<_>>(),
        0.9,
    )
    .max(0.8);
    // The tightest background pixels (within the noise level) for texture statistics.
    let tight: Vec<usize> = ring_bg
        .iter()
        .cloned()
        .filter(|&i| de(px(i), (bl, ba, bb)) <= noise)
        .collect();
    if tight.len() >= 20 {
        ring_bg = tight;
    }
    Background {
        l: bl,
        a: ba,
        b: bb,
        noise,
        ring_bg,
    }
}

/// Lightness and background distance at the fine resolution (`px_per_mm` there). The
/// background surface comes from the working resolution and is interpolated.
fn build_fine(img: &DynamicImage, scale: f64, px_per_mm: f64, surface: &Lab) -> Fine {
    let lab = lab_planes(img, scale);
    let (fw, fh) = (lab.l.w, lab.l.h);
    let k = fw as f64 / surface.l.w as f64;
    let ky = fh as f64 / surface.l.h as f64;
    let mut dist = Plane::new(fw, fh);
    let mut dl = Plane::new(fw, fh);
    let (mut da, mut db) = (lab.a, lab.b);
    dist.data
        .par_chunks_mut(fw)
        .zip(dl.data.par_chunks_mut(fw))
        .zip(da.data.par_chunks_mut(fw).zip(db.data.par_chunks_mut(fw)))
        .enumerate()
        .for_each(|(y, ((dist, dl), (da, db)))| {
            let sy = (y as f64 + 0.5) / ky - 0.5;
            for x in 0..fw {
                let sx = (x as f64 + 0.5) / k - 0.5;
                dl[x] = lab.l.data[y * fw + x] - surface.l.sample(sx, sy);
                da[x] -= surface.a.sample(sx, sy);
                db[x] -= surface.b.sample(sx, sy);
                dist[x] = (dl[x] * dl[x] + da[x] * da[x] + db[x] * db[x]).sqrt();
            }
        });
    let border = (FINE_BORDER_MM * px_per_mm).ceil() as usize;
    replicate_border(&mut dist.data, fw, fh, border);
    // Light smoothing against grain (foam backing sheets are rough at 300 DPI) when the fine
    // level is much sharper than the working one; thin gaps stay a couple of pixels wide.
    let sigma = (FINE_SMOOTH_PX * (k as f32 - 1.0) / 2.0).clamp(0.0, FINE_SMOOTH_PX);
    Fine {
        dist: dist.blur(sigma),
        dl,
        da,
        db,
        l: lab.l,
        k,
    }
}

/// Write an intermediate mask to `$HP_DETECT_DEBUG/<name>.png` when that variable is set.
fn debug_mask(name: &str, m: &Mask) {
    debug_image(name, m.w, m.h, |i| if m.data[i] { 255 } else { 0 });
}

fn debug_plane(name: &str, p: &Plane, max: f32) {
    debug_image(name, p.w, p.h, |i| {
        (p.data[i] / max * 255.0).clamp(0.0, 255.0) as u8
    });
}

fn debug_image(name: &str, w: usize, h: usize, f: impl Fn(usize) -> u8) {
    let Some(dir) = std::env::var_os("HP_DETECT_DEBUG") else {
        return;
    };
    let buf: Vec<u8> = (0..w * h).map(f).collect();
    if let Some(img) = image::GrayImage::from_raw(w as u32, h as u32, buf) {
        let _ = img.save(std::path::Path::new(&dir).join(format!("{name}.png")));
    }
}

struct MaskParams {
    threshold: f32,
    grad_threshold: f32,
    close_r: f32,
    open_r: f32,
    border: usize,
}

fn build_mask(dist: &Plane, grad: &Plane, p: &MaskParams) -> Mask {
    let (w, h) = (dist.w, dist.h);
    let mut m = Mask::new(w, h);
    for i in 0..w * h {
        m.data[i] = dist.data[i] > p.threshold || grad.data[i] > p.grad_threshold;
    }
    replicate_border(&mut m.data, w, h, p.border);
    // The opening treats everything outside the scan as background, so a thin shadow along the
    // scan border does not survive it, while photos running off the bed do.
    let m = m.close(p.close_r).fill_holes();
    m.erode_from_outside(p.open_r).dilate(p.open_r)
}

/// Overwrite the outermost `b` pixels with the nearest pixel just inside that band.
///
/// The edges of a full-bed scan often show a strip of the scanner frame or the shadow of the
/// lid edge. Copying the inside outwards hides it, while photos that run off the bed still
/// reach the border.
fn replicate_border<T: Copy>(data: &mut [T], w: usize, h: usize, b: usize) {
    if b == 0 || w <= 2 * b || h <= 2 * b {
        return;
    }
    for y in 0..h {
        let sy = y.clamp(b, h - 1 - b);
        for x in 0..w {
            if x >= b && y >= b && x < w - b && y < h - b {
                continue;
            }
            let sx = x.clamp(b, w - 1 - b);
            data[y * w + x] = data[sy * w + sx];
        }
    }
}

/// Add the shading along the scan borders to the background surface.
///
/// The edge of the lid throws a shadow a few mm wide along some borders, and a strip of the
/// scanner's frame can show there. Both look the same all along a border, so how they change
/// with the distance from it is measured where the background is bare, and applied to all of it.
fn border_shading(lab: &Lab, surface: &mut Lab, px_per_mm: f64) {
    let (w, h) = (lab.l.w, lab.l.h);
    let depth = (4.0 * px_per_mm).round() as usize;
    let beyond = (3.0 * px_per_mm).round() as usize;
    if w.min(h) < 8 * (depth + beyond) {
        return;
    }
    let at = |side: usize, t: usize, d: usize| match side {
        0 => d * w + t,
        1 => t * w + (w - 1 - d),
        2 => (h - 1 - d) * w + t,
        _ => t * w + d,
    };
    let diff = |s: &Lab, i: usize| {
        [
            lab.l.data[i] - s.l.data[i],
            lab.a.data[i] - s.a.data[i],
            lab.b.data[i] - s.b.data[i],
        ]
    };
    let norm = |c: [f32; 3]| (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt();
    let mut shades: Vec<Vec<[f32; 3]>> = Vec::new();
    for side in 0..4 {
        let len = if side % 2 == 0 { w } else { h };
        // Places where the background is bare just beyond the shading.
        let bare: Vec<usize> = (depth + beyond..len - depth - beyond)
            .filter(|&t| {
                (depth..depth + beyond).all(|d| norm(diff(surface, at(side, t, d))) < MIN_THRESHOLD)
            })
            .collect();
        if bare.len() < len / 8 {
            shades.push(Vec::new());
            continue;
        }
        shades.push(
            (0..depth)
                .map(|d| {
                    std::array::from_fn(|k| {
                        let v: Vec<f32> = bare
                            .iter()
                            .map(|&t| diff(surface, at(side, t, d))[k])
                            .collect();
                        percentile(&v, 0.5)
                    })
                })
                .collect(),
        );
    }
    // In a corner, the stronger of the two.
    for y in 0..h {
        for x in 0..w {
            let depths = [y, w - 1 - x, h - 1 - y, x];
            let mut best = [0f32; 3];
            for (s, &d) in shades.iter().zip(&depths) {
                if let Some(&c) = s.get(d)
                    && norm(c) > norm(best)
                {
                    best = c;
                }
            }
            if best != [0.0; 3] {
                let i = y * w + x;
                surface.l.data[i] += best[0];
                surface.a.data[i] += best[1];
                surface.b.data[i] += best[2];
            }
        }
    }
}

/// Smooth estimate of the background's colour everywhere on the bed, and the noise around it
/// (90th percentile of the distance from it).
///
/// A lid is never evenly lit, so one colour does not fit all of it. The bed is divided into
/// cells; starting from the border cells of the background's colour, the background spreads to
/// smooth neighbours that differ only a little from the last one. The edge of a print stops it.
/// Under the prints, the surface is interpolated.
fn background_surface(lab: &Lab, grad: &Plane, bg: &Background, px_per_mm: f64) -> (Lab, f32) {
    let (w, h) = (lab.l.w, lab.l.h);
    let cell = (3.0 * px_per_mm).round().max(4.0) as usize;
    let gw = w.div_ceil(cell);
    let gh = h.div_ceil(cell);
    let mode = [bg.l, bg.a, bg.b];
    let de = |p: &[f32; 3], q: &[f32; 3]| {
        ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2)).sqrt()
    };
    // Colour (median) and texture (upper quartile of the gradient) of each cell.
    let cells: Vec<([f32; 3], f32)> = (0..gw * gh)
        .into_par_iter()
        .map(|g| {
            let (x0, y0) = ((g % gw) * cell, (g / gw) * cell);
            let idx: Vec<usize> = (y0..(y0 + cell).min(h))
                .flat_map(|y| (x0..(x0 + cell).min(w)).map(move |x| y * w + x))
                .collect();
            let q = |p: &Plane, f: f64| {
                percentile(&idx.iter().map(|&i| p.data[i]).collect::<Vec<_>>(), f)
            };
            (
                [q(&lab.l, 0.5), q(&lab.a, 0.5), q(&lab.b, 0.5)],
                q(grad, 0.75),
            )
        })
        .collect();
    let ring_grad: Vec<f32> = bg.ring_bg.iter().map(|&i| grad.data[i]).collect();
    let smooth_lim = (percentile(&ring_grad, 0.75) * 1.8).max(0.35);
    let seed_lim = (bg.noise * 1.5).max(3.0);
    let step_lim = (bg.noise * 0.7).max(1.0);
    // Connected patches of background, largest first. In a second round, those a bit further off
    // in lightness: bare lid closed in by prints, where the light is different.
    let mut taken = vec![false; gw * gh];
    let mut patches: Vec<Vec<usize>> = Vec::new();
    let pocket_lim = seed_lim + if bg.l > 50.0 { MAX_POCKET_STEP } else { 0.0 };
    for lim in [seed_lim, pocket_lim] {
        for g in 0..gw * gh {
            let (x, y) = (g % gw, g / gw);
            let e = x.min(y).min(gw - 1 - x).min(gh - 1 - y);
            if e >= 2 || taken[g] || cells[g].1 > smooth_lim || de(&cells[g].0, &mode) > lim {
                continue;
            }
            taken[g] = true;
            let mut patch = vec![g];
            let mut i = 0;
            while let Some(&g) = patch.get(i) {
                i += 1;
                let (x, y) = (g % gw, g / gw);
                for (nx, ny) in [
                    (x.wrapping_sub(1), y),
                    (x + 1, y),
                    (x, y.wrapping_sub(1)),
                    (x, y + 1),
                ] {
                    if nx >= gw || ny >= gh {
                        continue;
                    }
                    let n = ny * gw + nx;
                    if !taken[n]
                        && cells[n].1 <= smooth_lim
                        && de(&cells[n].0, &cells[g].0) <= step_lim
                        && de(&cells[n].0, &mode) <= MAX_UNEVEN
                    {
                        taken[n] = true;
                        patch.push(n);
                    }
                }
            }
            patches.push(patch);
        }
    }
    patches.sort_by_key(|p| std::cmp::Reverse(p.len()));
    // A small patch may be a dark or white corner of a photo that runs off the bed. It only
    // counts if its colour is that of the big one nearby.
    let mut known = vec![false; gw * gh];
    let main = patches.first().cloned().unwrap_or_default();
    for (i, patch) in patches.iter().enumerate() {
        let mean = |p: &mut dyn Iterator<Item = usize>| {
            let (mut acc, mut n) = ([0f32; 3], 0f32);
            for g in p {
                for (a, c) in acc.iter_mut().zip(cells[g].0) {
                    *a += c;
                }
                n += 1.0;
            }
            acc.map(|a| a / n.max(1.0))
        };
        if i > 0 && patch.len() * 3 < main.len() {
            let own = mean(&mut patch.iter().copied());
            let (cx, cy) = ((patch[0] % gw) as i64, (patch[0] / gw) as i64);
            let mut near = main.clone();
            near.sort_by_key(|&g| ((g % gw) as i64 - cx).pow(2) + ((g / gw) as i64 - cy).pow(2));
            let there = mean(&mut near.iter().copied().take(40));
            // Or it is a pocket of bare lid between prints: as smooth and of the same tint, only
            // lit differently, and nowhere near the big one, or there would be a print's edge.
            let texture =
                |p: &[usize]| percentile(&p.iter().map(|&g| cells[g].1).collect::<Vec<_>>(), 0.5);
            let apart = || {
                let mut is_main = vec![false; gw * gh];
                main.iter().for_each(|&g| is_main[g] = true);
                patch.iter().all(|&g| {
                    let (x, y) = (g % gw, g / gw);
                    (y.saturating_sub(3)..=(y + 3).min(gh - 1)).all(|yy| {
                        (x.saturating_sub(3)..=(x + 3).min(gw - 1)).all(|xx| !is_main[yy * gw + xx])
                    })
                })
            };
            // On black foam, a black corner of a photo looks just like that.
            let pocket = bg.l > 50.0
                && patch.len() >= 20
                && (own[0] - there[0]).abs() <= MAX_POCKET_STEP
                && (own[1] - there[1]).hypot(own[2] - there[2]) <= 1.0
                && texture(patch) <= 1.25 * texture(&main)
                && apart();
            log::debug!(
                "background patch of {} cells: {own:.1?} against {there:.1?}, pocket {pocket}",
                patch.len()
            );
            if de(&own, &there) > step_lim && !pocket {
                continue;
            }
        }
        for &g in patch {
            known[g] = true;
        }
    }
    // Cells beside unknown ones may hold a bit of a print or its shadow; do without them where
    // there are others.
    let inner: Vec<bool> = (0..gw * gh)
        .map(|g| {
            let (x, y) = (g % gw, g / gw);
            known[g]
                && (y.saturating_sub(1)..=(y + 1).min(gh - 1)).all(|yy| {
                    (x.saturating_sub(1)..=(x + 1).min(gw - 1)).all(|xx| known[yy * gw + xx])
                })
        })
        .collect();

    // Average the known cells around each cell, over a neighbourhood that grows until it
    // holds enough of them.
    let gather = |g: usize| -> [f32; 3] {
        let (x, y) = ((g % gw) as isize, (g / gw) as isize);
        for r in [1isize, 2, 4, 8, 16, 32, 64, 128] {
            let mut acc = [0f64; 3];
            let (mut n, mut wsum) = (0.0, 0.0);
            for yy in (y - 2 * r).max(0)..=(y + 2 * r).min(gh as isize - 1) {
                for xx in (x - 2 * r).max(0)..=(x + 2 * r).min(gw as isize - 1) {
                    let q = yy as usize * gw + xx as usize;
                    if !known[q] {
                        continue;
                    }
                    let d2 = ((xx - x).pow(2) + (yy - y).pow(2)) as f64;
                    let t =
                        (-d2 / (2.0 * (r * r) as f64)).exp() * if inner[q] { 1.0 } else { 0.02 };
                    for (a, c) in acc.iter_mut().zip(cells[q].0) {
                        *a += t * c as f64;
                    }
                    wsum += t;
                    n += if inner[q] { 1.0 } else { 0.1 };
                }
            }
            if n >= 3.0 {
                return acc.map(|a| (a / wsum) as f32);
            }
        }
        mode
    };
    let grid: Vec<[f32; 3]> = (0..gw * gh).into_par_iter().map(gather).collect();

    let mut out = Lab {
        l: Plane::new(w, h),
        a: Plane::new(w, h),
        b: Plane::new(w, h),
    };
    for y in 0..h {
        let fy = ((y as f64 + 0.5) / cell as f64 - 0.5).clamp(0.0, (gh - 1) as f64);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(gh - 1);
        let ty = (fy - y0 as f64) as f32;
        for x in 0..w {
            let fx = ((x as f64 + 0.5) / cell as f64 - 0.5).clamp(0.0, (gw - 1) as f64);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(gw - 1);
            let tx = (fx - x0 as f64) as f32;
            let i = y * w + x;
            let (g00, g10) = (grid[y0 * gw + x0], grid[y0 * gw + x1]);
            let (g01, g11) = (grid[y1 * gw + x0], grid[y1 * gw + x1]);
            let lerp = |k: usize| {
                let a = g00[k] * (1.0 - tx) + g10[k] * tx;
                let b = g01[k] * (1.0 - tx) + g11[k] * tx;
                a * (1.0 - ty) + b * ty
            };
            out.l.data[i] = lerp(0);
            out.a.data[i] = lerp(1);
            out.b.data[i] = lerp(2);
        }
    }

    border_shading(lab, &mut out, px_per_mm);

    // Noise around the surface, over every known cell.
    let mut res: Vec<f32> = Vec::new();
    for y in (0..h).step_by(2) {
        for x in (0..w).step_by(2) {
            if inner[(y / cell) * gw + x / cell] {
                let i = y * w + x;
                let p = [lab.l.data[i], lab.a.data[i], lab.b.data[i]];
                res.push(de(&p, &[out.l.data[i], out.a.data[i], out.b.data[i]]));
            }
        }
    }
    let noise = if res.len() >= 200 {
        percentile(&res, 0.9)
    } else {
        bg.noise
    };
    debug_image("background", w, h, |i| {
        let g = (i / w / cell) * gw + (i % w) / cell;
        known[g] as u8 * 120 + inner[g] as u8 * 120
    });
    (out, noise)
}

/// Points with the same convex hull as the component: both ends of each of its rows, as pixel
/// corners, so that the hull encloses whole pixels.
fn outline(ctx: &Ctx, comp: &[usize]) -> Vec<Point> {
    let mut rows = vec![(usize::MAX, 0usize); ctx.h];
    for &i in comp {
        let (x, r) = (i % ctx.w, &mut rows[i / ctx.w]);
        *r = (r.0.min(x), r.1.max(x + 1));
    }
    rows.iter()
        .enumerate()
        .filter(|(_, r)| r.0 < r.1)
        .flat_map(|(y, &(x0, x1))| {
            let (x0, x1, y) = (x0 as f64, x1 as f64, y as f64);
            [(x0, y), (x1, y), (x0, y + 1.0), (x1, y + 1.0)].map(|(x, y)| Point::new(x, y))
        })
        .collect()
}

/// A seam a photo must stay on one side of: points with `(p - p0) · n > 0` are beyond it.
/// Working pixels.
#[derive(Clone, Copy)]
struct Limit {
    p0: Point,
    n: Point,
}

impl Limit {
    fn beyond(&self, p: Point) -> f64 {
        (p.x - self.p0.x) * self.n.x + (p.y - self.p0.y) * self.n.y
    }
}

fn process_component(
    ctx: &Ctx,
    comp: &[usize],
    depth: usize,
    limits: &[Limit],
    out: &mut Vec<(RotatedRect, f64)>,
) {
    let pts = outline(ctx, comp);
    let Some(rect) = min_area_rect(&pts) else {
        return;
    };
    if rect.w.min(rect.h) < ctx.min_side_px {
        return;
    }
    let rectangularity = comp.len() as f64 / rect.area();

    if ctx.split && depth < 4 {
        if let Some((parts, seam)) = seam_split(ctx, comp, &rect, rectangularity) {
            // Part 0 lies on the negative side of the seam normal, part 1 on the positive.
            for (k, p) in parts.iter().enumerate() {
                let n = if k == 0 {
                    seam.n
                } else {
                    Point::new(-seam.n.x, -seam.n.y)
                };
                let mut lim = limits.to_vec();
                lim.push(Limit { p0: seam.p0, n });
                process_component(ctx, p, depth + 1, &lim, out);
            }
            return;
        }
        if rectangularity < 0.95
            && let Some(parts) = try_split(ctx, comp)
        {
            // Only a split into pieces that look like prints is one: a dark photo on a dark
            // sheet has a ragged mask that also falls apart, but not into rectangles.
            let (fill, big) = joint_fit(ctx, &parts);
            if big >= 2 && fill > (rectangularity + 0.04).max(0.88) {
                for p in parts {
                    process_component(ctx, &p, depth + 1, limits, out);
                }
                return;
            }
        }
        // Hardly any of its own box: a shadow or a scrap around something, not a photo.
        if rectangularity < 0.45 {
            return;
        }
    }

    // Start from the appendage-free extents, but if they differ from the plain minimum-area
    // rectangle (which keeps faint, patchy parts such as a dark photo's dark half), refine
    // from both.
    let coarse = robust_extents(ctx, comp, &rect);
    log::trace!(
        "component: min-area rect {:?}, robust {:?} (mm), rectangularity {rectangularity:.3}",
        rect.scaled(1.0 / ctx.px_per_mm),
        coarse.scaled(1.0 / ctx.px_per_mm)
    );
    let mut refined = refine_rect(ctx, &coarse, limits);
    // How well a box is supported by its edges and by the mask. An appendage leaves the larger
    // box with a side that has no real edge, and with empty background in it.
    let score = |(r, support): &(RotatedRect, f64)| support + mask_iou(ctx, comp, r);
    if coarse.iou(&rect) < 0.99
        && let Some(alt) = refine_rect(ctx, &rect, limits)
    {
        let (a, b) = (refined.as_ref().map(score), score(&alt));
        log::trace!("score: from robust extents {a:?}, from min-area rect {b:.3}");
        if a.is_none_or(|a| b >= a - 0.02) {
            refined = Some(alt);
        }
    }
    // The mask can bridge a gap to a neighbour, or hold a corner of a print that was cut off
    // elsewhere. The real edge is then too far inside for the search above.
    let trimmed = trim_blank(ctx, refined.as_ref().map_or(&coarse, |r| &r.0));
    if let Some(alt) = trimmed.and_then(|t| refine_rect(ctx, &t, limits)) {
        let (a, b) = (refined.as_ref().map(score), score(&alt));
        log::trace!("score: before trimming {a:?}, trimmed {b:.3}");
        if a.is_none_or(|a| b > a + 0.03) {
            refined = Some(alt);
        }
    }
    if !ctx.dark
        && let Some(r) = &mut refined
    {
        r.0 = grow_to_paper(ctx, &out_of_shadow(ctx, &r.0));
    }
    let conf = (rectangularity.clamp(0.0, 1.0) * if refined.is_some() { 1.0 } else { 0.8 })
        .clamp(0.0, 1.0);
    out.push((refined.map_or(coarse, |r| r.0), conf));
}

/// Move in the sides of `rect` that have a strip of mostly bare background along them. `None`
/// if there is none wider than a millimetre.
fn trim_blank(ctx: &Ctx, rect: &RotatedRect) -> Option<RotatedRect> {
    const MAX_TRIM: f64 = 0.4;
    let (ux, uy) = rect.axes();
    let k = ctx.fine.k;
    let step = 0.25 * ctx.px_per_mm;
    // Share of a line across the rect that is not background; `n` points along the offsets.
    let slices = |n: Point, d: Point, ext_n: f64, ext_d: f64| -> Vec<f64> {
        let (cn, cd) = ((ext_n / step) as usize, (ext_d / (2.0 * step)) as usize);
        (0..cn)
            .map(|i| {
                let u = (i as f64 + 0.5) * step - ext_n / 2.0;
                let hits = (0..cd)
                    .filter(|&j| {
                        let v = (j as f64 + 0.5) * 2.0 * step - ext_d / 2.0;
                        let (x, y) = (rect.cx + n.x * u + d.x * v, rect.cy + n.y * u + d.y * v);
                        ctx.fine.dist.sample(x * k - 0.5, y * k - 0.5) > ctx.fine_threshold
                    })
                    .count();
                hits as f64 / cd.max(1) as f64
            })
            .collect()
    };
    let trims = |s: &[f64]| -> (f64, f64) {
        if s.is_empty() {
            return (0.0, 0.0);
        }
        let mut sorted = s.to_vec();
        sorted.sort_by(f64::total_cmp);
        let lim = sorted[sorted.len() / 2] * EXTENT_FRACTION;
        let solid: Vec<bool> = s.iter().map(|&f| f >= lim).collect();
        solid_span(&solid, (SLIVER_MM * ctx.px_per_mm / step) as usize)
            .map_or((0.0, 0.0), |(lo, hi)| {
                (lo as f64 * step, (s.len() - hi) as f64 * step)
            })
    };
    let (left, right) = trims(&slices(ux, uy, rect.w, rect.h));
    let (top, bottom) = trims(&slices(uy, ux, rect.h, rect.w));
    let t = [top, right, bottom, left];
    if t.iter().all(|&t| t < ctx.px_per_mm)
        || left + right > MAX_TRIM * rect.w
        || top + bottom > MAX_TRIM * rect.h
    {
        return None;
    }
    Some(move_sides(rect, t.map(|t| -t)))
}

/// Overlap (intersection over union) of a rect with the component's pixels.
fn mask_iou(ctx: &Ctx, comp: &[usize], r: &RotatedRect) -> f64 {
    let inside = pixels_in(ctx, comp, r);
    inside / (r.area() + comp.len() as f64 - inside)
}

/// Number of the component's pixels inside a rect.
fn pixels_in(ctx: &Ctx, comp: &[usize], r: &RotatedRect) -> f64 {
    comp.iter()
        .filter(|&&i| {
            r.contains(Point::new(
                (i % ctx.w) as f64 + 0.5,
                (i / ctx.w) as f64 + 0.5,
            ))
        })
        .count() as f64
}

/// Mean colour, relative to the background, along lines parallel to one side of a rect.
struct SideProfile<'a> {
    fine: &'a Fine,
    rect: RotatedRect,
    side: usize,
}

impl SideProfile<'_> {
    /// Outward normal, direction along the side, the side's length and its distance from the
    /// centre. Sides: top, right, bottom, left.
    fn frame(&self) -> (Point, Point, f64, f64) {
        let (ux, uy) = self.rect.axes();
        let neg = |p: Point| Point::new(-p.x, -p.y);
        let (w, h) = (self.rect.w, self.rect.h);
        match self.side {
            0 => (neg(uy), ux, w, h / 2.0),
            1 => (ux, uy, h, w / 2.0),
            2 => (uy, ux, w, h / 2.0),
            _ => (neg(ux), uy, h, w / 2.0),
        }
    }

    /// The colour `out` fine pixels outside the side, averaged over segment `seg` of `segs`,
    /// and the mean background distance there. `None` if that is off the scan.
    fn at(&self, seg: usize, segs: usize, out: f64) -> Option<([f32; 3], f32)> {
        let (n, along, len, off) = self.frame();
        let fine = self.fine;
        // The corners are left out: they may be rounded, or a neighbour's shadow.
        let len = len * 0.9;
        let count = ((len / segs as f64) as usize).clamp(4, 60);
        let mut acc = [0f32; 3];
        let mut dist = 0f32;
        for j in 0..count {
            let t = ((seg as f64 + (j as f64 + 0.5) / count as f64) / segs as f64 - 0.5) * len;
            let x = self.rect.cx + n.x * (off + out) + along.x * t - 0.5;
            let y = self.rect.cy + n.y * (off + out) + along.y * t - 0.5;
            if x < 0.0 || y < 0.0 || x > fine.l.w as f64 - 1.0 || y > fine.l.h as f64 - 1.0 {
                return None;
            }
            for (a, p) in acc.iter_mut().zip([&fine.dl, &fine.da, &fine.db]) {
                *a += p.sample(x, y);
            }
            dist += fine.dist.sample(x, y);
        }
        Some((acc.map(|a| a / count as f32), dist / count as f32))
    }
}

fn color_diff(a: &[f32; 3], b: &[f32; 3]) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

/// Move the sides of a rect outwards by `d` (top, right, bottom, left).
fn move_sides(r: &RotatedRect, d: [f64; 4]) -> RotatedRect {
    let (ux, uy) = r.axes();
    let (cu, cv) = ((d[1] - d[3]) / 2.0, (d[2] - d[0]) / 2.0);
    RotatedRect {
        cx: r.cx + ux.x * cu + uy.x * cv,
        cy: r.cy + ux.y * cu + uy.y * cv,
        w: r.w + d[1] + d[3],
        h: r.h + d[0] + d[2],
        angle: r.angle,
    }
}

/// The value most of `v` agree on within `tol`, if at least `share` of `n` do.
fn consensus(v: &mut [f64], n: usize, tol: f64, share: f64) -> Option<f64> {
    v.sort_by(f64::total_cmp);
    let mut best = (0, 0);
    let mut lo = 0;
    for hi in 0..v.len() {
        while v[hi] - v[lo] > 2.0 * tol {
            lo += 1;
        }
        if hi + 1 - lo > best.1 - best.0 {
            best = (lo, hi + 1);
        }
    }
    let (lo, hi) = best;
    (hi > lo && (hi - lo) as f64 >= share * n as f64).then(|| v[(lo + hi) / 2])
}

/// On a light background, prints throw a soft shadow, and the box may end at its outer rim.
/// Move such sides in to the paper's edge.
///
/// Working outside in, a shadow is a gradual darkening without colour that ends in an abrupt
/// change, at the same depth all along the side.
fn out_of_shadow(ctx: &Ctx, rect: &RotatedRect) -> RotatedRect {
    const SEGMENTS: usize = 12;
    let r = rect.scaled(ctx.fine.k);
    let px_mm = ctx.px_per_mm * ctx.fine.k;
    let step = 0.5;
    let (outer, inner) = ((1.0 * px_mm / step) as isize, (2.0 * px_mm / step) as isize);
    let mut moves = [0.0f64; 4];
    for (side, out) in moves.iter_mut().enumerate() {
        let p = SideProfile {
            fine: ctx.fine,
            rect: r,
            side,
        };
        let mut depths: Vec<f64> = Vec::new();
        for seg in 0..SEGMENTS {
            let prof: Vec<[f32; 3]> = (-outer..=inner)
                .map_while(|q| p.at(seg, SEGMENTS, -q as f64 * step).map(|c| c.0))
                .collect();
            if prof.len() as isize != outer + inner + 1 {
                continue;
            }
            // Change over one pixel, centred.
            let change: Vec<f32> = (0..prof.len())
                .map(|i| {
                    color_diff(
                        &prof[i.saturating_sub(1)],
                        &prof[(i + 1).min(prof.len() - 1)],
                    )
                })
                .collect();
            // Follow the shadow inwards; the paper's edge is the strongest change up to where
            // it ends.
            let shadow =
                |c: &[f32; 3]| c[0] < 1.0 && c[1].abs().max(c[2].abs()) < 3.0 + 0.15 * c[0].abs();
            let end = prof
                .iter()
                .position(|c| !shadow(c))
                .map_or(prof.len(), |e| (e + 2).min(prof.len()));
            let zero = outer as usize;
            let Some(edge) = (0..end).max_by(|&a, &b| change[a].total_cmp(&change[b])) else {
                continue;
            };
            let rim = change
                [zero.saturating_sub(1).min(change.len())..(zero + 2).min(change.len())]
                .iter()
                .cloned()
                .fold(0.0, f32::max);
            let depth = (edge as f64 - zero as f64) * step;
            depths.push(if depth > 0.0 && change[edge] > 2.0 * rim {
                depth
            } else {
                0.0
            });
        }
        let n = depths.len();
        if let Some(d) = consensus(&mut depths, n, 0.25 * px_mm, 0.66) {
            *out = -d;
        }
    }
    log::trace!("shadow removed (mm): {:.2?}", moves.map(|i| i / px_mm));
    move_sides(&r, moves).scaled(1.0 / ctx.fine.k)
}

/// A white border on a white lid hardly differs from it, and the box may enclose only the
/// picture. Look further out for the edge of the paper.
///
/// In any one place it can be fainter than the noise, but it is a straight line parallel to the
/// side: averaged over a stretch of it, it shows, and at the same distance in most stretches.
fn grow_to_paper(ctx: &Ctx, rect: &RotatedRect) -> RotatedRect {
    const SEGMENTS: usize = 10;
    const MAX_BORDER_MM: f64 = 27.0;
    let r = rect.scaled(ctx.fine.k);
    let px_mm = ctx.px_per_mm * ctx.fine.k;
    let step = 0.5;
    let first = (1.0 * px_mm / step) as usize;
    let last = (MAX_BORDER_MM * px_mm / step) as usize;
    let half = ((0.35 * px_mm / step) as usize).max(2);
    let blank = 1.5 * ctx.fine_threshold;
    let mut moves = [0.0f64; 4];
    for (side, out) in moves.iter_mut().enumerate() {
        let p = SideProfile {
            fine: ctx.fine,
            rect: r,
            side,
        };
        let mut edges: Vec<f64> = Vec::new();
        for seg in 0..SEGMENTS {
            let mut prof: Vec<[f32; 3]> = Vec::new();
            // The dark line of a shadow at the paper's edge may be a little stronger than
            // `blank`, but picture content is wider than that.
            let mut busy = 0;
            for q in first..last {
                let Some((c, d)) = p.at(seg, SEGMENTS, q as f64 * step) else {
                    break;
                };
                busy = if d > blank { busy + 1 } else { 0 };
                if busy as f64 * step > 1.5 * px_mm {
                    prof.truncate(prof.len() + 1 - busy);
                    break;
                }
                prof.push(c);
            }
            if prof.len() < 4 * half {
                continue;
            }
            let mean = |r: std::ops::Range<usize>| {
                let n = r.len() as f32;
                let mut m = [0f32; 3];
                for c in &prof[r] {
                    for (m, c) in m.iter_mut().zip(c) {
                        *m += c / n;
                    }
                }
                m
            };
            let change: Vec<f32> = (half..prof.len() - half)
                .map(|i| color_diff(&mean(i - half..i), &mean(i..i + half)))
                .collect();
            let floor = percentile(&change, 0.5);
            // Beyond the paper there has to be bare lid, or it is a neighbour's shadow.
            let (clear0, clear1) = ((1.4 * px_mm / step) as usize, (2.4 * px_mm / step) as usize);
            let bare = |i: usize| {
                let i = i + half;
                i + clear1 <= prof.len()
                    && color_diff(&mean(i + clear0..i + clear1), &[0.0; 3]) < 1.2
            };
            if let Some(i) = (0..change.len()).max_by(|&a, &b| change[a].total_cmp(&change[b]))
                && change[i] > (4.0 * floor).max(0.5)
                && bare(i)
            {
                edges.push((first + half + i) as f64 * step);
            }
        }
        if let Some(d) = consensus(&mut edges, SEGMENTS, 0.4 * px_mm, 0.6)
            && d >= 2.0 * px_mm
        {
            *out = d;
        }
    }
    log::trace!("paper border added (mm): {:.2?}", moves.map(|i| i / px_mm));
    move_sides(&r, moves).scaled(1.0 / ctx.fine.k)
}

/// From the first to the last solid run (as `start..end`), skipping runs shorter than
/// `min_run` at the ends: slivers of a neighbour beyond a gap.
fn solid_span(solid: &[bool], min_run: usize) -> Option<(usize, usize)> {
    let mut runs = Vec::new();
    let mut start = None;
    for i in 0..=solid.len() {
        match (start, solid.get(i) == Some(&true)) {
            (None, true) => start = Some(i),
            (Some(s), false) => {
                runs.push((s, i));
                start = None;
            }
            _ => {}
        }
    }
    let long = |r: &&(usize, usize)| r.1 - r.0 >= min_run;
    let first = runs.iter().find(long).or(runs.first())?;
    let last = runs.iter().rev().find(long).or(runs.last())?;
    Some((first.0, last.1))
}

/// Re-measure the extents of `rect` (same angle) from projection histograms of the
/// component, ignoring thin appendages: a bit of uneven background stuck to one side, or a
/// wedge of background left over from a seam split.
fn robust_extents(ctx: &Ctx, comp: &[usize], rect: &RotatedRect) -> RotatedRect {
    let (ux, uy) = rect.axes();
    let (cx, cy) = (rect.cx, rect.cy);
    let hu = (rect.w / 2.0).ceil() as isize + 2;
    let hv = (rect.h / 2.0).ceil() as isize + 2;
    let mut pu = vec![0u32; (2 * hu + 1) as usize];
    let mut pv = vec![0u32; (2 * hv + 1) as usize];
    for &i in comp {
        let (x, y) = ((i % ctx.w) as f64 + 0.5 - cx, (i / ctx.w) as f64 + 0.5 - cy);
        let u = (x * ux.x + y * ux.y).floor() as isize + hu;
        let v = (x * uy.x + y * uy.y).floor() as isize + hv;
        if let Some(c) = usize::try_from(u).ok().and_then(|u| pu.get_mut(u)) {
            *c += 1;
        }
        if let Some(c) = usize::try_from(v).ok().and_then(|v| pv.get_mut(v)) {
            *c += 1;
        }
    }
    // Extent = where the slice length is at least a fraction of the typical (median) one.
    let extent = |p: &[u32], half: isize| -> Option<(f64, f64)> {
        let mut nz: Vec<u32> = p.iter().cloned().filter(|&c| c > 0).collect();
        if nz.is_empty() {
            return None;
        }
        nz.sort_unstable();
        let lim = (nz[nz.len() / 2] as f64 * EXTENT_FRACTION) as u32;
        let solid: Vec<bool> = p.iter().map(|&c| c >= lim).collect();
        let (lo, hi) = solid_span(&solid, (SLIVER_MM * ctx.px_per_mm) as usize)?;
        Some(((lo as isize - half) as f64, (hi as isize - half) as f64))
    };
    let (Some((u0, u1)), Some((v0, v1))) = (extent(&pu, hu), extent(&pv, hv)) else {
        return *rect;
    };
    if u1 - u0 < 0.5 * rect.w || v1 - v0 < 0.5 * rect.h {
        return *rect;
    }
    let (cu, cv) = ((u0 + u1) / 2.0, (v0 + v1) / 2.0);
    RotatedRect {
        cx: cx + ux.x * cu + uy.x * cv,
        cy: cy + ux.y * cu + uy.y * cv,
        w: u1 - u0,
        h: v1 - v0,
        angle: rect.angle,
    }
}

/// Bounding-box copy of a component, for fast inside tests.
struct LocalMask {
    x0: isize,
    y0: isize,
    w: isize,
    h: isize,
    data: Vec<bool>,
}

impl LocalMask {
    fn new(img_w: usize, comp: &[usize]) -> Self {
        let (mut x0, mut y0, mut x1, mut y1) = (usize::MAX, usize::MAX, 0, 0);
        for &i in comp {
            let (x, y) = (i % img_w, i / img_w);
            x0 = x0.min(x);
            y0 = y0.min(y);
            x1 = x1.max(x);
            y1 = y1.max(y);
        }
        let (w, h) = (x1 + 1 - x0, y1 + 1 - y0);
        let mut data = vec![false; w * h];
        for &i in comp {
            data[(i / img_w - y0) * w + (i % img_w - x0)] = true;
        }
        Self {
            x0: x0 as isize,
            y0: y0 as isize,
            w: w as isize,
            h: h as isize,
            data,
        }
    }
    fn contains(&self, x: f64, y: f64) -> bool {
        let (ix, iy) = (x.floor() as isize - self.x0, y.floor() as isize - self.y0);
        ix >= 0 && iy >= 0 && ix < self.w && iy < self.h && self.data[(iy * self.w + ix) as usize]
    }
}

/// How well boxes around the parts (those big enough to be photos) fit them: the overlap of
/// boxes and parts, and the number of such parts. The boxes ignore thin appendages, so a cut
/// slightly beside the gap, which leaves a sliver of one photo on the other, still scores.
fn joint_fit(ctx: &Ctx, parts: &[Vec<usize>]) -> (f64, usize) {
    let (mut inside, mut union, mut n) = (0.0, 0.0, 0);
    for p in parts {
        let Some(r) = min_area_rect(&outline(ctx, p)) else {
            continue;
        };
        let r = robust_extents(ctx, p, &r);
        if r.w.min(r.h) < ctx.min_side_px {
            continue;
        }
        let i = pixels_in(ctx, p, &r);
        inside += i;
        union += r.area() + p.len() as f64 - i;
        n += 1;
    }
    (if n > 0 { inside / union } else { 0.0 }, n)
}

#[derive(Clone, Copy)]
struct Seam {
    /// Fraction of the line with gap or edge evidence.
    coverage: f64,
    /// Fraction of the line with gap evidence.
    gap: f64,
    /// A point on the seam and its unit normal, in working pixels.
    p0: Point,
    n: Point,
}

/// Look for a straight seam that cuts the component into two photos: a thin line of
/// background between them, or a long straight edge where one photo lies on another.
fn seam_split(
    ctx: &Ctx,
    comp: &[usize],
    rect: &RotatedRect,
    rectangularity: f64,
) -> Option<(Vec<Vec<usize>>, Seam)> {
    let lm = LocalMask::new(ctx.w, comp);
    let (ux, uy) = rect.axes();
    let c = Point::new(rect.cx, rect.cy);
    let mut seams: Vec<Seam> = Vec::new();
    for (n, d, ext_n, ext_d) in [(ux, uy, rect.w, rect.h), (uy, ux, rect.h, rect.w)] {
        if ext_n >= 2.0 * ctx.min_side_px {
            seams.extend(find_seams(ctx, &lm, c, n, d, ext_n, ext_d));
        }
    }
    // How well one box around everything does.
    let whole = rectangularity.max(joint_fit(ctx, std::slice::from_ref(&comp.to_vec())).0);
    let try_cut = |s: Seam| -> Option<(f64, Vec<Vec<usize>>, Seam)> {
        let (a, b): (Vec<usize>, Vec<usize>) = comp.iter().partition(|&&i| {
            let p = Point::new((i % ctx.w) as f64 + 0.5, (i / ctx.w) as f64 + 0.5);
            (p.x - s.p0.x) * s.n.x + (p.y - s.p0.y) * s.n.y < 0.0
        });
        let parts = vec![a, b];
        let (fill, big) = joint_fit(ctx, &parts);
        if big < 2 {
            return None;
        }
        // A thin gap along the whole line is strong evidence. So are parts that fill their
        // boxes much better than the whole does (prints of different sizes side by side).
        // Without either, a long straight line may just be in the picture (a horizon, a door
        // frame).
        let gain = fill - whole;
        let mut prior = 0.0;
        // One box fits everything. Two prints of the same size side by side do that, but a line
        // that cuts a print-shaped box into different pieces is more likely in the picture.
        let share = parts[0].len() as f64 / comp.len() as f64;
        let aspect = |w: f64, h: f64| w.max(h) / w.min(h);
        let across = (s.n.x * ux.x + s.n.y * ux.y).abs() > 0.7;
        let half = if across {
            aspect(rect.w / 2.0, rect.h)
        } else {
            aspect(rect.w, rect.h / 2.0)
        };
        if whole > 0.975 {
            if (share - 0.5).abs() < 0.015 && (1.2..1.6).contains(&half) {
                // Prints that touch do so along the whole edge, and are not worse as two boxes.
                // A lamp post in the middle of a picture stops somewhere.
                if s.coverage >= 0.92 && gain > -0.005 {
                    prior = 0.2;
                }
            } else if whole > 0.985 && (share - 0.5).abs() > 0.02 && aspect(rect.w, rect.h) < 1.65 {
                prior = -0.45;
            }
        }
        let evidence = s.coverage + 0.5 * s.gap + 8.0 * gain + prior;
        let accept = gain > -0.02
            && ((s.coverage >= 0.5 && evidence >= 1.05)
                || (gain > 0.08 && fill > if s.coverage >= 0.3 { 0.93 } else { 0.97 }));
        log::debug!(
            "seam: coverage {:.2}, gap {:.2}, fit {whole:.3} to {fill:.3}, prior {prior:.2}, \
             evidence {evidence:.2} -> {accept}; \
             through ({:.1}, {:.1}) mm, normal ({:.4}, {:.4})",
            s.coverage,
            s.gap,
            s.p0.x / ctx.px_per_mm,
            s.p0.y / ctx.px_per_mm,
            s.n.x,
            s.n.y
        );
        let score = s.coverage + 3.0 * gain + prior;
        accept.then_some((score, parts, s))
    };
    let cuts: Vec<_> = seams.into_par_iter().filter_map(try_cut).collect();
    // The first of equals, so that the result does not depend on the order they finish in.
    let best = cuts
        .into_iter()
        .reduce(|a, b| if b.0 > a.0 { b } else { a });
    best.map(|(_, parts, s)| (parts, s))
}

/// Possible seams parallel (within a few degrees) to `d`, scanning offsets along `n`: the lines
/// with the most evidence, and those where the component's length along `d` changes abruptly.
fn find_seams(
    ctx: &Ctx,
    lm: &LocalMask,
    c: Point,
    n: Point,
    d: Point,
    ext_n: f64,
    ext_d: f64,
) -> Vec<Seam> {
    let fine = ctx.fine;
    let k = fine.k;
    let mm = ctx.px_per_mm;
    // Rows every 0.5 mm along the seam direction; cells one fine pixel apart across it.
    let du = 1.0 / k;
    let dv = 0.5 * mm;
    let nu = (ext_n / du).ceil() as usize + 1;
    let nv = ((ext_d - 2.0 * mm) / dv).floor().max(0.0) as usize;
    if nv < 20 || nu < 8 {
        return Vec::new();
    }
    let u0 = -ext_n / 2.0;
    let v0 = -(nv as f64 - 1.0) * dv / 2.0;
    let cells = |len_mm: f64| ((len_mm * mm / du).round() as usize).max(1);
    let win = cells(0.4);
    let side = cells(0.5);
    let ridge = cells(1.5);
    let narrow = cells(0.6);
    let max_run = cells(4.0);
    let gap_thr = ctx.fine_threshold;
    let edge_thr = 3.0f32;

    let lab_at = |x: f64, y: f64| {
        [
            fine.dl.sample(x, y),
            fine.da.sample(x, y),
            fine.db.sample(x, y),
        ]
    };

    // Per row: inside-component flags, evidence bits, and gap intervals [start, end) with
    // their mean background distance.
    type Row = (Vec<bool>, Vec<u8>, Vec<(usize, usize, f32)>, Vec<bool>);
    let rows: Vec<Row> = (0..nv)
        .into_par_iter()
        .map(|j| {
            let v = v0 + j as f64 * dv;
            let mut dist = vec![0f32; nu];
            let mut color = vec![[0f32; 3]; nu];
            let mut along = vec![0f32; nu];
            let mut inside = vec![false; nu];
            for i in 0..nu {
                let u = u0 + i as f64 * du;
                let p = Point::new(c.x + n.x * u + d.x * v, c.y + n.y * u + d.y * v);
                inside[i] = lm.contains(p.x, p.y);
                let (fx, fy) = (p.x * k - 0.5, p.y * k - 0.5);
                dist[i] = fine.dist.sample(fx, fy);
                color[i] = lab_at(fx, fy);
                along[i] =
                    color_diff(&lab_at(fx + d.x, fy + d.y), &lab_at(fx - d.x, fy - d.y)) * 0.5;
            }
            let edge: Vec<bool> = (0..nu)
                .map(|i| {
                    if i == 0 || i + 1 >= nu {
                        return false;
                    }
                    let gn = color_diff(&color[i + 1], &color[i - 1]) * 0.5;
                    gn > edge_thr && gn > 2.5 * along[i]
                })
                .collect();
            // Evidence bits: 1 = edge, 2 = gap.
            let mut ev = vec![0u8; nu];
            let mut gaps: Vec<(usize, usize, f32)> = Vec::new();
            let mean = |a: usize, b: usize| dist[a..b].iter().sum::<f32>() / (b - a) as f32;
            for (i, e) in ev.iter_mut().enumerate() {
                let lo = i.saturating_sub(win);
                let hi = (i + win).min(nu - 1);
                if edge[lo..=hi].iter().any(|&x| x) {
                    *e |= 1;
                }
            }
            // A gap is a run of background-coloured cells, at most a few mm wide, with
            // photo on both sides.
            let fg_thr = 1.5 * gap_thr;
            let mut i = 0;
            while i < nu {
                if dist[i] >= gap_thr {
                    i += 1;
                    continue;
                }
                let s = i;
                while i < nu && dist[i] < gap_thr {
                    i += 1;
                }
                let left = (s.saturating_sub(side)..s).any(|q| dist[q] > fg_thr);
                let right = (i..(i + side).min(nu)).any(|q| dist[q] > fg_thr);
                if s > 0 && i < nu && i - s <= max_run && left && right {
                    for e in &mut ev[s.saturating_sub(win)..(i + win).min(nu)] {
                        *e |= 2;
                    }
                    gaps.push((s, i, mean(s, i)));
                }
            }
            // Or a narrow ridge towards the background colour (the white paper edge of a
            // print, or a gap thinner than a pixel): a local minimum of background distance
            // well below the photos on both sides.
            for i in 1..nu.saturating_sub(1) {
                if dist[i] > dist[i - 1] || dist[i] > dist[i + 1] {
                    continue;
                }
                let lmax = dist[i.saturating_sub(ridge)..i]
                    .iter()
                    .cloned()
                    .fold(0.0f32, f32::max);
                let rmax = dist[i + 1..(i + 1 + ridge).min(nu)]
                    .iter()
                    .cloned()
                    .fold(0.0f32, f32::max);
                let base = lmax.min(rmax);
                if base - dist[i] <= (2.0 * gap_thr).max(0.25 * base) {
                    continue;
                }
                // Narrow: below the half-way level for at most 0.6 mm.
                let half = (dist[i] + base) / 2.0;
                let lo = (0..i).rev().find(|&q| dist[q] >= half).unwrap_or(0);
                let hi = (i + 1..nu).find(|&q| dist[q] >= half).unwrap_or(nu - 1);
                if hi - lo <= narrow {
                    for e in &mut ev[i.saturating_sub(win)..(i + win + 1).min(nu)] {
                        *e |= 2;
                    }
                    gaps.push((i, i + 1, dist[i]));
                }
            }
            let solid: Vec<bool> = dist.iter().map(|&d| d > gap_thr).collect();
            (inside, ev, gaps, solid)
        })
        .collect();

    if std::env::var_os("HP_DETECT_DEBUG").is_some() {
        static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let id = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        debug_image(&format!("seam{id}"), nu, nv, |q| {
            let (inside, ev, _, _) = &rows[q / nu];
            let i = q % nu;
            (inside[i] as u8) * 60 + (ev[i] & 1) * 80 + ((ev[i] & 2) >> 1) * 115
        });
    }

    // Score straight lines through the grid: offset t along n, small tilt.
    let t_lo = u0 + ctx.min_side_px;
    let t_hi = -u0 - ctx.min_side_px;
    if t_hi <= t_lo {
        return Vec::new();
    }
    let nt = ((t_hi - t_lo) / du) as usize + 1;
    let angles: Vec<f64> = (-6..=6).map(|a| a as f64 * 0.5).collect();
    let min_in = (nv as f64 * 0.3).max(20.0) as u32;
    let scores: Vec<Vec<(f32, f32, u32)>> = angles
        .par_iter()
        .map(|&deg| {
            let tan = deg.to_radians().tan();
            (0..nt)
                .map(|ti| {
                    let t = t_lo + ti as f64 * du;
                    let (mut nin, mut nany, mut ngap) = (0u32, 0u32, 0u32);
                    for (j, (inside, ev, _, _)) in rows.iter().enumerate() {
                        let v = v0 + j as f64 * dv;
                        let i = ((t + v * tan - u0) / du).round();
                        if i < 0.0 || i >= nu as f64 {
                            continue;
                        }
                        let i = i as usize;
                        if inside[i] {
                            nin += 1;
                            nany += (ev[i] != 0) as u32;
                            ngap += (ev[i] & 2 != 0) as u32;
                        }
                    }
                    if nin < min_in {
                        (0.0, 0.0, nin)
                    } else {
                        (nany as f32 / nin as f32, ngap as f32 / nin as f32, nin)
                    }
                })
                .collect()
        })
        .collect();

    // Look closer at the line with angle `a` and offset `ti`. `ridge_only`: it was chosen for
    // its evidence alone, so it has to stand out from the lines beside it.
    let check = |a: usize, ti: usize, ridge_only: bool| -> Option<Seam> {
        let cov = scores[a][ti].0;
        // A real seam is a ridge: find the plateau of near-best lines (a wide gap gives several),
        // which must be narrow, and lines 1.5 mm beyond it must score much lower.
        let row = &scores[a];
        let (mut l, mut r) = (ti, ti);
        while l > 0 && row[l - 1].0 >= cov - 0.1 {
            l -= 1;
        }
        while r + 1 < row.len() && row[r + 1].0 >= cov - 0.1 {
            r += 1;
        }
        if ridge_only && (r - l) as f64 * du > 5.0 * mm {
            return None;
        }
        let off = cells(1.5);
        let side_cov = |t: Option<usize>| t.and_then(|t| row.get(t)).map_or(0.0, |s| s.0);
        let neighbour = side_cov(l.checked_sub(off)).max(side_cov(Some(r + off)));
        if ridge_only && cov - neighbour < 0.3 {
            return None;
        }
        let ti = if ridge_only { (l + r) / 2 } else { ti };
        let cov = row[ti].0;
        let mut tan = angles[a].to_radians().tan();
        let mut t = t_lo + ti as f64 * du;
        // Re-centre on the middle of the gap. A wedge-shaped gap between two photos at different
        // angles scores equally well along either photo's edge; its centre line is the fair cut.
        let mut mids: Vec<(f64, f64)> = Vec::new();
        let mut on_line = 0usize;
        for (j, (inside, _, gaps, _)) in rows.iter().enumerate() {
            let v = v0 + j as f64 * dv;
            let at = (t + v * tan - u0) / du;
            if at < 0.0 || at >= nu as f64 || !inside[at as usize] {
                continue;
            }
            on_line += 1;
            // Nearby gap with the cleanest background (a dark photo next to a white paper edge
            // can look like a gap too, but less background-like than the real one).
            let reach = cells(1.5) as f64;
            let near = gaps
                .iter()
                .filter(|&&(s, e, _)| at >= s as f64 - reach && at <= e as f64 + reach)
                .min_by(|x, y| x.2.total_cmp(&y.2));
            if let Some(&(s, e, _)) = near {
                mids.push((v, u0 + (s + e - 1) as f64 / 2.0 * du));
            }
        }
        if let Some((new_t, new_tan)) = ransac_line(&mids, 0.3 * mm, 4f64.to_radians().tan())
            && mids
                .iter()
                .filter(|m| (m.1 - new_t - m.0 * new_tan).abs() <= 0.3 * mm)
                .count()
                >= on_line * 3 / 10
        {
            log::trace!("seam re-centred: t {:.2} mm, tan {new_tan:.4}", new_t / mm);
            t = new_t;
            tan = new_tan;
        }
        // There must be photo on both sides along the seam. A photo's own straight outer edge,
        // with a strip of background swallowed by the mask beyond it, is not a seam.
        let (near, far) = (cells(1.0), cells(3.0));
        let (mut nin, mut both) = (0u32, 0u32);
        for (j, (inside, _, _, solid)) in rows.iter().enumerate() {
            let v = v0 + j as f64 * dv;
            let at = ((t + v * tan - u0) / du).round();
            if at < 0.0 || at >= nu as f64 || !inside[at as usize] {
                continue;
            }
            let i = at as usize;
            nin += 1;
            let left = (i.saturating_sub(far)..i.saturating_sub(near)).any(|q| solid[q]);
            let right = ((i + near).min(nu)..(i + far).min(nu)).any(|q| solid[q]);
            both += (left && right) as u32;
        }
        if ridge_only && (nin == 0 || (both as f64) < 0.35 * nin as f64) {
            log::debug!("seam candidate has background on one side ({both}/{nin})");
            return None;
        }
        let nn = Point::new(n.x - d.x * tan, n.y - d.y * tan);
        let len = (nn.x * nn.x + nn.y * nn.y).sqrt();
        Some(Seam {
            coverage: cov as f64,
            gap: row[ti].1 as f64,
            p0: Point::new(c.x + n.x * t, c.y + n.y * t),
            n: Point::new(nn.x / len, nn.y / len),
        })
    };

    // Strongest lines first, no two within 4 mm of each other.
    let best_at: Vec<(usize, f32)> = (0..nt)
        .map(|ti| {
            (0..angles.len())
                .map(|a| (a, scores[a][ti].0))
                .fold((0, 0.0), |b, x| if x.1 > b.1 { x } else { b })
        })
        .collect();
    let pick = |value: &dyn Fn(usize) -> f32, min: f32, max_n: usize| -> Vec<usize> {
        let mut order: Vec<usize> = (0..nt).filter(|&t| value(t) >= min).collect();
        order.sort_by(|&x, &y| value(y).total_cmp(&value(x)));
        let mut out: Vec<usize> = Vec::new();
        for t in order {
            if out.len() >= max_n {
                break;
            }
            if out.iter().all(|&o| o.abs_diff(t) as f64 * du > 4.0 * mm) {
                out.push(t);
            }
        }
        out
    };
    let by_evidence = pick(&|t| best_at[t].1, 0.5, 4);
    // Where the outline steps in or out along the seam direction, one print ends beside another.
    let mid = angles.len() / 2;
    let reach = cells(1.5);
    let step_at = |t: usize| {
        let (lo, hi) = (t.saturating_sub(reach), (t + reach).min(nt - 1));
        scores[mid][lo].2.abs_diff(scores[mid][hi].2) as f32 / nv as f32
    };
    let by_step = pick(&step_at, 0.06, 4);
    let mut out: Vec<Seam> = Vec::new();
    for t in by_evidence {
        if let Some(s) = check(best_at[t].0, t, true) {
            out.push(s);
        }
    }
    // Two prints of the same size: the middle.
    let strongest = |lo: f64, hi: f64| {
        (0..nt)
            .filter(|&t| (lo..=hi).contains(&((t_lo + t as f64 * du) / mm)))
            .max_by(|&x, &y| best_at[x].1.total_cmp(&best_at[y].1))
    };
    if let Some(t) = strongest(-1.5, 1.5) {
        if best_at[t].1 >= 0.5 {
            out.extend(check(best_at[t].0, t, false));
        }
        // Where two white borders meet there may be no line to see, but the pictures end at the
        // same distance on both sides, with plain paper between.
        if let (Some(l), Some(r)) = (strongest(-9.0, -1.5), strongest(1.5, 9.0))
            && best_at[l].1.min(best_at[r].1) >= 0.85
        {
            let at = |t: usize| t_lo + t as f64 * du;
            let tan = |t: usize| angles[best_at[t].0].to_radians().tan();
            let (t, slope) = ((at(l) + at(r)) / 2.0, (tan(l) + tan(r)) / 2.0);
            let plain = (0..nv).filter(|&j| {
                let v = v0 + j as f64 * dv;
                let light = |u: f64| {
                    let p = Point::new(c.x + n.x * u + d.x * v, c.y + n.y * u + d.y * v);
                    fine.l.sample(p.x * k - 0.5, p.y * k - 0.5)
                };
                let (a, b) = (at(l) + v * slope + 0.8 * mm, at(r) + v * slope - 0.8 * mm);
                let band: Vec<f32> = (0..=8)
                    .map(|q| light(a + (b - a) * q as f64 / 8.0))
                    .collect();
                let mid = percentile(&band, 0.5);
                mid > 75.0 && band.iter().filter(|&&x| (x - mid).abs() < 4.0).count() >= 7
            });
            if plain.count() * 10 >= nv * 9 {
                let len = (1.0 + slope * slope).sqrt();
                log::debug!("two white borders meet at {:.1} mm from the middle", t / mm);
                out.push(Seam {
                    coverage: best_at[l].1.min(best_at[r].1) as f64,
                    gap: 0.0,
                    p0: Point::new(c.x + n.x * t, c.y + n.y * t),
                    n: Point::new((n.x - d.x * slope) / len, (n.y - d.y * slope) / len),
                });
            }
        }
    }
    for t in by_step {
        // The line with the most evidence near the step, or the step itself.
        let near = (t.saturating_sub(reach)..=(t + reach).min(nt - 1))
            .max_by(|&x, &y| best_at[x].1.total_cmp(&best_at[y].1))
            .filter(|&n| best_at[n].1 >= 0.3);
        let (a, t) = near.map_or((mid, t), |n| (best_at[n].0, n));
        if let Some(s) = check(a, t, false) {
            out.push(s);
        }
    }
    out
}

/// Robust fit of `u = t + v * tan` to (v, u) points: the line through a pair of points with
/// the most inliers (within `tol`), then least squares on those inliers. Needs at least 10
/// inliers, and `|tan| <= max_tan`.
fn ransac_line(pts: &[(f64, f64)], tol: f64, max_tan: f64) -> Option<(f64, f64)> {
    if pts.len() < 10 {
        return None;
    }
    let stride = pts.len().div_ceil(150);
    let sample: Vec<(f64, f64)> = pts.iter().step_by(stride).cloned().collect();
    let mut best: Option<(usize, f64, f64)> = None;
    for (i, a) in sample.iter().enumerate() {
        for b in &sample[i + 1..] {
            if (b.0 - a.0).abs() < 1e-9 {
                continue;
            }
            let tan = (b.1 - a.1) / (b.0 - a.0);
            if tan.abs() > max_tan {
                continue;
            }
            let t = a.1 - a.0 * tan;
            let n = pts
                .iter()
                .filter(|p| (p.1 - t - p.0 * tan).abs() <= tol)
                .count();
            if best.is_none_or(|bb| n > bb.0) {
                best = Some((n, t, tan));
            }
        }
    }
    let (n, t, tan) = best?;
    if n < 10 {
        return None;
    }
    let inl: Vec<&(f64, f64)> = pts
        .iter()
        .filter(|p| (p.1 - t - p.0 * tan).abs() <= tol)
        .collect();
    let k = inl.len() as f64;
    let mv = inl.iter().map(|p| p.0).sum::<f64>() / k;
    let mu = inl.iter().map(|p| p.1).sum::<f64>() / k;
    let svv: f64 = inl.iter().map(|p| (p.0 - mv).powi(2)).sum();
    let svu: f64 = inl.iter().map(|p| (p.0 - mv) * (p.1 - mu)).sum();
    if svv < 1e-9 {
        return Some((t, tan));
    }
    let tan = (svu / svv).clamp(-max_tan, max_tan);
    Some((mu - mv * tan, tan))
}

/// Split a blob into pieces by eroding until it falls apart, then growing the cores back
/// geodesically within the original blob.
fn try_split(ctx: &Ctx, comp: &[usize]) -> Option<Vec<Vec<usize>>> {
    let (w, h) = (ctx.w, ctx.h);
    // Work in the component's bounding box for speed.
    let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0, 0);
    for &i in comp {
        let (x, y) = (i % w, i / w);
        x0 = x0.min(x);
        y0 = y0.min(y);
        x1 = x1.max(x);
        y1 = y1.max(y);
    }
    let (bw, bh) = (x1 - x0 + 3, y1 - y0 + 3);
    let local = |i: usize| (i / w - y0 + 1) * bw + (i % w - x0 + 1);
    let global = |j: usize| (j / bw + y0 - 1) * w + (j % bw + x0 - 1);
    let mut m = Mask::new(bw, bh);
    for &i in comp {
        m.data[local(i)] = true;
    }
    let dt = m.distance_transform();
    let maxd = dt.iter().cloned().fold(0.0f32, f32::max);
    let min_core = (ctx.min_side_px * ctx.min_side_px * 0.05).max(16.0) as usize;
    let mut r = 1.5f32;
    // (A neck wider than this is not one.)
    while r < maxd * 0.8 && r < 10.0 * ctx.px_per_mm as f32 {
        let core = Mask {
            w: bw,
            h: bh,
            data: dt.iter().map(|&d| d > r).collect(),
        };
        let (labels, cores) = core.components();
        let big: Vec<usize> = (0..cores.len())
            .filter(|&k| cores[k].len() >= min_core)
            .collect();
        if big.len() >= 2 {
            // Multi-source BFS from the big cores, restricted to the blob.
            let mut owner = vec![u32::MAX; bw * bh];
            let mut queue = std::collections::VecDeque::new();
            for (n, &k) in big.iter().enumerate() {
                for &j in &cores[k] {
                    owner[j] = n as u32;
                    queue.push_back(j);
                }
            }
            let _ = labels;
            while let Some(j) = queue.pop_front() {
                let (x, y) = (j % bw, j / bw);
                for (dx, dy) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                    let (nx, ny) = (x as isize + dx, y as isize + dy);
                    if nx < 0 || ny < 0 || nx >= bw as isize || ny >= bh as isize {
                        continue;
                    }
                    let k = ny as usize * bw + nx as usize;
                    if m.data[k] && owner[k] == u32::MAX {
                        owner[k] = owner[j];
                        queue.push_back(k);
                    }
                }
            }
            let mut parts = vec![Vec::new(); big.len()];
            for (j, &o) in owner.iter().enumerate() {
                if o != u32::MAX {
                    parts[o as usize].push(global(j));
                }
            }
            return Some(parts);
        }
        r += (0.5 * ctx.px_per_mm as f32).max(1.0);
    }
    None
}

/// Sub-pixel refinement of a rectangle's edges using profiles of background distance at the
/// fine resolution. `rect` is in working pixels, and so is the result.
///
/// A wide first pass recovers from a coarse rectangle that is a few mm off (for example a
/// wedge of background left on after a seam split); a narrow second pass then settles.
///
/// Returns the rectangle and a support score: the mean, over the four sides, of the fraction
/// of edge profiles that agree with the fitted side.
fn refine_rect(ctx: &Ctx, rect_w: &RotatedRect, limits: &[Limit]) -> Option<(RotatedRect, f64)> {
    let first = refine_pass(ctx, rect_w, limits, FIRST_SEARCH_MM)?;
    Some(refine_pass(ctx, &first.0, limits, 1.0).unwrap_or(first))
}

fn refine_pass(
    ctx: &Ctx,
    rect_w: &RotatedRect,
    limits: &[Limit],
    search_mm: f64,
) -> Option<(RotatedRect, f64)> {
    let fine = ctx.fine;
    let k = fine.k;
    let rect = rect_w.scaled(k);
    // Sides without usable edge profiles (e.g. running off the scan) keep the input's.
    let corners = rect.corners();
    let fpx_mm = ctx.px_per_mm * k;
    let (fw, fh) = (fine.dist.w, fine.dist.h);
    let (ux, uy) = rect.axes();
    let c = Point::new(rect.cx, rect.cy);
    let search = (search_mm * fpx_mm).max(3.0);
    let step = 0.25;
    // Background must show just outside a real edge (within 0.04–0.4 mm; gaps between
    // touching photos can be very thin).
    let out0 = ((0.04 * fpx_mm) / step).round() as usize;
    let out1 = ((0.4 * fpx_mm) / step).round().max(out0 as f64 + 2.0) as usize;
    // Sides: (outward normal, along-direction, half-length, distance from centre)
    let sides = [
        (Point::new(-uy.x, -uy.y), ux, rect.w / 2.0, rect.h / 2.0), // top
        (ux, uy, rect.h / 2.0, rect.w / 2.0),                       // right
        (uy, ux, rect.w / 2.0, rect.h / 2.0),                       // bottom
        (Point::new(-ux.x, -ux.y), uy, rect.h / 2.0, rect.w / 2.0), // left
    ];
    // Where a print was cut from a neighbour that touches it, no background shows. The edge is
    // then the strongest change of colour at the seam. From a point on a side and its normal.
    let at_seam = |base: Point, n: Point| -> Option<Point> {
        let seam = limits.iter().find_map(|l| {
            let along = n.x * l.n.x + n.y * l.n.y;
            let d = -l.beyond(Point::new(base.x / k, base.y / k)) * k / along;
            (along > 0.95 && d.abs() < 2.0 * fpx_mm).then_some(d)
        })?;
        let change = |d: f64| {
            let at = |d: f64| {
                let (x, y) = (base.x + n.x * d - 0.5, base.y + n.y * d - 0.5);
                [
                    fine.dl.sample(x, y),
                    fine.da.sample(x, y),
                    fine.db.sample(x, y),
                ]
            };
            color_diff(&at(d + 1.0), &at(d - 1.0))
        };
        let reach = (0.6 * fpx_mm / step) as i32;
        let (d, c) = (-reach..=reach)
            .map(|q| seam + q as f64 * step)
            .map(|d| (d, change(d)))
            .max_by(|a, b| a.1.total_cmp(&b.1))?;
        (c > 2.0 * ctx.fine_threshold).then(|| Point::new(base.x + n.x * d, base.y + n.y * d))
    };
    let mut side_pts: Vec<Vec<Point>> = Vec::new();
    let mut side_samples: Vec<usize> = Vec::new();
    for &(n, along, half, off) in &sides {
        let samples = ((half * 2.0 * 0.8) / fpx_mm).clamp(8.0, 200.0) as usize;
        side_samples.push(samples);
        let pts: Vec<Point> = (0..samples)
            .into_par_iter()
            .filter_map(|j| {
                let t = -half * 0.8 + (half * 1.6) * (j as f64 + 0.5) / samples as f64;
                let base = Point::new(c.x + along.x * t + n.x * off, c.y + along.y * t + n.y * off);
                // Profile from outside (s = +search) to inside (s = -search). Near the scan
                // border the outer end may be cut off; then only an edge with background
                // visibly outside it is accepted.
                let nsteps = (2.0 * search / step) as usize;
                let inside_img = |s: usize| {
                    let d = search - s as f64 * step;
                    let p = Point::new(base.x + n.x * d, base.y + n.y * d);
                    (p.x >= 0.0 && p.y >= 0.0 && p.x <= fw as f64 && p.y <= fh as f64).then_some(p)
                };
                let start = (0..=nsteps).find(|&s| inside_img(s).is_some())?;
                let truncated = start > 0;
                let mut prof = Vec::with_capacity(nsteps + 1 - start);
                for s in start..=nsteps {
                    let p = inside_img(s)?;
                    prof.push(fine.dist.sample(p.x - 0.5, p.y - 0.5));
                }
                if prof.len() < 8 || (truncated && (prof.len() as f64) * step < fpx_mm) {
                    return None;
                }
                // Derivative (rise when moving inward).
                let deriv: Vec<f32> = (1..prof.len() - 1)
                    .map(|i| (prof[i + 1] - prof[i - 1]) / (2.0 * step as f32))
                    .collect();
                let maxd = deriv.iter().cloned().fold(0.0f32, f32::max);
                if maxd < ctx.fine_threshold * 0.05 {
                    return None;
                }
                // Local maxima of the rise. Prefer the strongest one with background just
                // outside it; otherwise (photos overlapping) the strongest overall.
                // Candidate edges: local maxima of the rise. "Clean" ones have background just
                // outside. Take the strongest clean edge; without any (photos overlapping),
                // the strongest edge.
                // An edge may not lie beyond a seam this photo was split off along.
                let tol = 0.3 * ctx.px_per_mm;
                let past_seam = |i: usize| {
                    let d = search - (start + i + 1) as f64 * step;
                    let p = Point::new((base.x + n.x * d) / k, (base.y + n.y * d) / k);
                    limits.iter().any(|l| l.beyond(p) > tol)
                };
                // Noise in empty background rises and falls too: a photo has to follow inside.
                let reach = ((1.5 * fpx_mm / step) as usize).max(6);
                let photo_inside = |pi: usize| {
                    prof[pi..(pi + reach).min(prof.len())]
                        .iter()
                        .any(|&d| d > ctx.fine_threshold)
                };
                let mut clean: Vec<usize> = Vec::new();
                let mut any: Option<usize> = None;
                for i in 1..deriv.len() - 1 {
                    let v = deriv[i];
                    if v < 0.25 * maxd
                        || v < deriv[i - 1]
                        || v < deriv[i + 1]
                        || past_seam(i)
                        || !photo_inside(i + 1)
                    {
                        continue;
                    }
                    if any.is_none_or(|a| v > deriv[a]) {
                        any = Some(i);
                    }
                    // deriv index i is prof index i + 1; outside = smaller prof indices.
                    let pi = i + 1;
                    if pi >= out0 + 2 {
                        let lo = pi.saturating_sub(out1);
                        let outside = prof[lo..=pi - out0]
                            .iter()
                            .cloned()
                            .fold(f32::MAX, f32::min);
                        if outside < ctx.fine_threshold {
                            clean.push(i);
                        }
                    }
                }
                let best_clean = clean
                    .into_iter()
                    .max_by(|&a, &b| deriv[a].total_cmp(&deriv[b]));
                if best_clean.is_none()
                    && let Some(p) = at_seam(base, n)
                {
                    return Some(p);
                }
                let i = if truncated {
                    best_clean?
                } else {
                    best_clean.or(any)?
                };
                let (a, b, cc) = (deriv[i - 1] as f64, deriv[i] as f64, deriv[i + 1] as f64);
                let den = a - 2.0 * b + cc;
                let frac = if den.abs() > 1e-9 {
                    (0.5 * (a - cc) / den).clamp(-0.5, 0.5)
                } else {
                    0.0
                };
                // deriv index i corresponds to prof index i+1, i.e. step start+i+1.
                let d = search - ((start + i + 1) as f64 + frac) * step;
                Some(Point::new(base.x + n.x * d, base.y + n.y * d))
            })
            .collect();
        side_pts.push(pts);
    }

    // Fit lines and estimate a common angle.
    let mut angle_acc = 0.0;
    let mut angle_w = 0.0;
    let mut support = 0.0;
    let mut fits: Vec<Option<Vec<Point>>> = Vec::new();
    for (si, pts) in side_pts.iter().enumerate() {
        if pts.len() < 8 {
            fits.push(None);
            continue;
        }
        let Some((line, inl)) = fit_line_robust(pts, 4, 0.5) else {
            fits.push(None);
            continue;
        };
        // Line direction is perpendicular to its normal.
        let dir_angle = (-line.nx).atan2(line.ny).to_degrees();
        let base = if si % 2 == 0 {
            rect.angle
        } else {
            rect.angle + 90.0
        };
        let mut dlt = (dir_angle - base).rem_euclid(180.0);
        if dlt > 90.0 {
            dlt -= 180.0;
        }
        if dlt.abs() > 5.0 {
            fits.push(None);
            continue;
        }
        let wgt = inl.len() as f64;
        support += wgt / side_samples[si] as f64 / 4.0;
        log::trace!(
            "side {si}: {} of {} points, angle offset {dlt:.2}",
            inl.len(),
            pts.len()
        );
        angle_acc += dlt * wgt;
        angle_w += wgt;
        fits.push(Some(inl.iter().map(|&i| pts[i]).collect()));
    }
    log::debug!(
        "refine: side points {:?}, fitted {:?}",
        side_pts.iter().map(|p| p.len()).collect::<Vec<_>>(),
        fits.iter()
            .map(|f| f.as_ref().map_or(0, |p| p.len()))
            .collect::<Vec<_>>()
    );
    if angle_w == 0.0 {
        return None;
    }
    let angle = rect.angle + angle_acc / angle_w;
    let probe = RotatedRect { angle, ..rect };
    let (nux, nuy) = probe.axes();
    let proj_u = |p: &Point| p.x * nux.x + p.y * nux.y;
    let proj_v = |p: &Point| p.x * nuy.x + p.y * nuy.y;
    let med = |mut v: Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    // Midpoints of the input's sides: top, right, bottom, left.
    let mid = |a: usize, b: usize| {
        Point::new(
            (corners[a].x + corners[b].x) / 2.0,
            (corners[a].y + corners[b].y) / 2.0,
        )
    };
    let fallback = [mid(0, 1), mid(1, 2), mid(2, 3), mid(3, 0)];
    let side_pos = |si: usize, proj: &dyn Fn(&Point) -> f64| {
        fits[si]
            .as_ref()
            .map(|p| med(p.iter().map(proj).collect()))
            .unwrap_or_else(|| proj(&fallback[si]))
    };
    let v_min = side_pos(0, &proj_v);
    let u_max = side_pos(1, &proj_u);
    let v_max = side_pos(2, &proj_v);
    let u_min = side_pos(3, &proj_u);
    log::trace!(
        "sides moved by top {:.2} right {:.2} bottom {:.2} left {:.2} fine px",
        proj_v(&fallback[0]) - v_min,
        u_max - proj_u(&fallback[1]),
        v_max - proj_v(&fallback[2]),
        proj_u(&fallback[3]) - u_min
    );
    if u_max <= u_min || v_max <= v_min {
        return None;
    }
    let (cu, cv) = ((u_min + u_max) / 2.0, (v_min + v_max) / 2.0);
    let refined = RotatedRect {
        cx: nux.x * cu + nuy.x * cv,
        cy: nux.y * cu + nuy.y * cv,
        w: u_max - u_min,
        h: v_max - v_min,
        angle,
    }
    .normalized();
    log::debug!("refine: iou with input {:.3}", refined.iou(&rect));
    (refined.iou(&rect) > 0.85).then_some((refined.scaled(1.0 / k), support))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::{SceneParams, render_scene};

    #[test]
    fn detects_synthetic_photos_dark_background() {
        let mut total_iou = 0.0;
        let mut n = 0;
        for seed in 0..6u64 {
            let scene = render_scene(&SceneParams {
                seed,
                dark_background: true,
                dpi: 100.0,
                ..Default::default()
            });
            let rep = detect_photos(
                &scene.image,
                ScanGeometry::new(scene.dpi),
                &DetectParams::default(),
            );
            assert_eq!(rep.photos.len(), scene.truth.len(), "seed {seed}");
            for t in &scene.truth {
                let best = rep.photos.iter().map(|d| d.rect.iou(t)).fold(0.0, f64::max);
                total_iou += best;
                n += 1;
            }
        }
        let mean = total_iou / n as f64;
        assert!(mean > 0.97, "mean IoU {mean}");
    }

    #[test]
    fn detects_synthetic_photos_light_background() {
        for seed in 100..104u64 {
            let scene = render_scene(&SceneParams {
                seed,
                dark_background: false,
                dpi: 100.0,
                ..Default::default()
            });
            let rep = detect_photos(
                &scene.image,
                ScanGeometry::new(scene.dpi),
                &DetectParams::default(),
            );
            assert_eq!(rep.photos.len(), scene.truth.len(), "seed {seed}");
        }
    }

    /// A white-lid scene drawn directly: textured axis-aligned "prints" (mm boxes), with an
    /// optional bright paper-edge line between neighbours. Returns the image at `dpi`.
    fn lid_scene(dpi: f64, size_mm: (f64, f64), prints: &[(f64, f64, f64, f64)]) -> DynamicImage {
        let ppm = dpi / 25.4;
        let (w, h) = ((size_mm.0 * ppm) as u32, (size_mm.1 * ppm) as u32);
        let mut img = image::RgbImage::from_pixel(w, h, image::Rgb([236, 235, 232]));
        for (k, &(x0, y0, x1, y1)) in prints.iter().enumerate() {
            let base = [40.0 + 50.0 * k as f64, 70.0, 110.0 - 20.0 * k as f64];
            for y in (y0 * ppm) as u32..((y1 * ppm) as u32).min(h) {
                for x in (x0 * ppm) as u32..((x1 * ppm) as u32).min(w) {
                    let t = ((x as f64 * 0.37).sin() + (y as f64 * 0.23).cos()) * 12.0;
                    let px = base.map(|c| (c + t).clamp(0.0, 255.0) as u8);
                    img.put_pixel(x, y, image::Rgb(px));
                }
            }
        }
        DynamicImage::ImageRgb8(img)
    }

    fn best_iou(rep: &DetectReport, t: &RotatedRect) -> f64 {
        rep.photos.iter().map(|d| d.rect.iou(t)).fold(0.0, f64::max)
    }

    #[test]
    fn photos_running_off_a_white_lid() {
        // Two prints cover most of the top and left border; the lid only shows elsewhere.
        let prints = [
            (0.0, 0.0, 95.0, 125.0),
            (0.0, 140.0, 90.0, 210.0),
            (105.0, 30.0, 150.0, 120.0),
        ];
        let img = lid_scene(150.0, (150.0, 210.0), &prints);
        let rep = detect_photos(&img, ScanGeometry::new(150.0), &DetectParams::default());
        assert!(!rep.dark_background, "background L {}", rep.background_l);
        assert_eq!(rep.photos.len(), 3, "{:?}", rep.photos);
        for &(x0, y0, x1, y1) in &prints {
            let t = RotatedRect::new((x0 + x1) / 2.0, (y0 + y1) / 2.0, x1 - x0, y1 - y0, 0.0);
            assert!(best_iou(&rep, &t) > 0.97, "{t:?}: {:?}", rep.photos);
        }
    }

    #[test]
    fn touching_photos_split_at_paper_edge() {
        // Two prints butted together; between them only a 0.3 mm bright paper edge.
        let dpi = 300.0;
        let mut img = lid_scene(
            dpi,
            (130.0, 110.0),
            &[(10.0, 15.0, 60.0, 95.0), (60.0, 12.0, 115.0, 92.0)],
        )
        .to_rgb8();
        let ppm = dpi / 25.4;
        for y in (15.0 * ppm) as u32..(92.0 * ppm) as u32 {
            for x in (59.85 * ppm) as u32..(60.15 * ppm) as u32 {
                img.put_pixel(x, y, image::Rgb([205, 203, 198]));
            }
        }
        let img = DynamicImage::ImageRgb8(img);
        let rep = detect_photos(&img, ScanGeometry::new(dpi), &DetectParams::default());
        assert_eq!(rep.photos.len(), 2, "{:?}", rep.photos);
        let left = RotatedRect::new(35.0, 55.0, 50.0, 80.0, 0.0);
        let right = RotatedRect::new(87.5, 52.0, 55.0, 80.0, 0.0);
        assert!(best_iou(&rep, &left) > 0.97, "{:?}", rep.photos);
        assert!(best_iou(&rep, &right) > 0.97, "{:?}", rep.photos);
    }

    fn detect(img: &DynamicImage, dpi: f64) -> DetectReport {
        detect_photos(img, ScanGeometry::new(dpi), &DetectParams::default())
    }

    /// Change every pixel by a function of its place (mm) and level.
    fn shade(img: &DynamicImage, dpi: f64, f: impl Fn(f64, f64, f64) -> f64) -> DynamicImage {
        let mut img = img.to_rgb8();
        for (x, y, p) in img.enumerate_pixels_mut() {
            let (x, y) = (x as f64 / dpi * 25.4, y as f64 / dpi * 25.4);
            p.0 =
                p.0.map(|c| f(x, y, c as f64).round().clamp(0.0, 255.0) as u8);
        }
        DynamicImage::ImageRgb8(img)
    }

    fn assert_found(rep: &DetectReport, prints: &[(f64, f64, f64, f64)], tol_mm: f64) {
        assert_eq!(rep.photos.len(), prints.len(), "{:?}", rep.photos);
        for &(x0, y0, x1, y1) in prints {
            let t = RotatedRect::new((x0 + x1) / 2.0, (y0 + y1) / 2.0, x1 - x0, y1 - y0, 0.0);
            let e = rep
                .photos
                .iter()
                .map(|d| crate::eval::corner_error(&t, &d.rect))
                .fold(f64::MAX, f64::min);
            assert!(e < tol_mm, "{t:?} is {e:.2} mm off: {:?}", rep.photos);
        }
    }

    #[test]
    fn nothing_on_an_unevenly_lit_lid() {
        let lid = lid_scene(100.0, (216.0, 297.0), &[]);
        // Darker towards one corner, with the shadow of the lid's edge along two borders.
        let img = shade(&lid, 100.0, |x, y, c| {
            let edge = (3.0 - x.min(y)).max(0.0) * 12.0;
            c - 14.0 * (x / 216.0) * (y / 297.0) - edge
        });
        assert!(detect(&img, 100.0).photos.is_empty());
    }

    #[test]
    fn prints_of_different_sizes_side_by_side() {
        // No gap and no line between them, only the step in the outline.
        let prints = [(20.0, 20.0, 110.0, 150.0), (110.0, 20.0, 170.0, 110.0)];
        let img = lid_scene(150.0, (216.0, 200.0), &prints);
        assert_found(&detect(&img, 150.0), &prints, 0.6);
    }

    #[test]
    fn equal_prints_butted_together() {
        // Together they have the shape of one print.
        let prints = [(20.0, 20.0, 108.0, 145.0), (108.0, 20.0, 196.0, 145.0)];
        let img = lid_scene(150.0, (216.0, 200.0), &prints);
        assert_found(&detect(&img, 150.0), &prints, 0.6);
    }

    #[test]
    fn a_post_in_the_middle_of_a_picture_is_no_seam() {
        // A 128 x 90 mm print whose halves would be print-shaped too, with a bright bar down the
        // middle that ends above the lower edge.
        let print = (20.0, 30.0, 148.0, 120.0);
        let img = lid_scene(150.0, (170.0, 150.0), &[print]);
        let img = shade(&img, 150.0, |x, y, c| {
            if (83.0..85.0).contains(&x) && (30.0..107.0).contains(&y) {
                215.0
            } else {
                c
            }
        });
        assert_found(&detect(&img, 150.0), &[print], 1.0);
    }

    #[test]
    fn white_paper_border_on_a_white_lid() {
        // The picture is 6 mm inside paper that is barely lighter than the lid.
        let paper = (40.0, 40.0, 140.0, 190.0);
        let img = lid_scene(150.0, (216.0, 297.0), &[(46.0, 46.0, 134.0, 184.0)]);
        let img = shade(&img, 150.0, |x, y, c| {
            let on_paper = x > paper.0 && x < paper.2 && y > paper.1 && y < paper.3;
            if on_paper && c > 200.0 { c + 7.0 } else { c }
        });
        assert_found(&detect(&img, 150.0), &[paper], 0.6);
    }

    #[test]
    fn bare_lid_closed_in_by_prints() {
        // The lower left corner is cut off from the rest of the lid, and darker.
        let prints = [(0.0, 60.0, 100.0, 220.0), (103.0, 150.0, 216.0, 297.0)];
        let img = lid_scene(150.0, (216.0, 297.0), &prints);
        let img = shade(&img, 150.0, |x, y, c| {
            if c > 200.0 && x < 103.0 && y > 220.0 {
                c - 9.0
            } else {
                c
            }
        });
        assert_found(&detect(&img, 150.0), &prints, 0.8);
    }

    #[test]
    fn slivers_at_the_ends_are_skipped() {
        let of = |s: &str| s.chars().map(|c| c == '#').collect::<Vec<_>>();
        assert_eq!(solid_span(&of("..#...#####..##."), 3), Some((6, 11)));
        assert_eq!(solid_span(&of("##..####..####"), 3), Some((4, 14)));
        assert_eq!(solid_span(&of(".#."), 3), Some((1, 2)));
        assert_eq!(solid_span(&of("..."), 3), None);
    }
}
