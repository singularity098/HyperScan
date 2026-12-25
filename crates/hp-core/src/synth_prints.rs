//! Life-like flatbed scenes: real photographs rendered as paper prints on a scanner bed.
//!
//! [`crate::synth`] draws simple procedural pictures; this module takes any photographs (the
//! `eval_prints` example reads a folder of them) and adds what makes real scans hard: grainy
//! foam or an unevenly lit lid, light from one side (a bright paper edge on one side of a
//! print, a shadow on the other), wavy cut edges, white borders on a white lid, faded and dark
//! prints, prints pushed together, run off the glass or lie crooked, specks on the glass.

use crate::geom::{Point, RotatedRect, clip_convex, polygon_area};
use crate::synth::{Rng, Scene, fbm, hash2, value_noise};
use image::imageops::FilterType;
use image::{DynamicImage, Rgb, RgbImage};
use rayon::prelude::*;

/// What kind of scene to lay out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layout {
    /// A few prints dropped on the glass with some space around them, slightly crooked.
    Loose,
    /// Rows of prints 0–2 mm apart.
    Tight,
    /// Rows starting at the edge of the glass, partly beyond it.
    Edge,
    /// Any angle at all.
    Skewed,
    /// Many small prints (wallet size, passport strips).
    Small,
    /// One print, up to 20×25 cm.
    Single,
    /// Prints with white borders and instant photos only.
    Bordered,
    /// Nothing on the glass.
    Empty,
    /// The arrangements of the real scans in `samples/lide400/`.
    Real,
}

impl Layout {
    pub const ALL: [Layout; 9] = [
        Layout::Loose,
        Layout::Tight,
        Layout::Edge,
        Layout::Skewed,
        Layout::Small,
        Layout::Single,
        Layout::Bordered,
        Layout::Empty,
        Layout::Real,
    ];
}

#[derive(Debug, Clone)]
pub struct PrintScene {
    pub seed: u64,
    pub dpi: f64,
    pub bed_mm: (f64, f64),
    pub dark_background: bool,
    pub layout: Layout,
}

struct Print {
    rect: RotatedRect,
    /// Paper around the picture: left, top, right, bottom (mm).
    border: [f64; 4],
    paper: [f64; 3],
    corner_r: f64,
    /// The picture at about the scan's resolution.
    pic: RgbImage,
    seed: u64,
    waviness: f64,
}

struct Bed {
    seed: u64,
    dark: bool,
    base: [f64; 3],
    grain: f64,
    uneven: f64,
    shadow: f64,
    shadow_mm: f64,
    paper_edge: f64,
    /// Width of the shadow along the top and left border (mm), and of the frame strip.
    lid_shadow_mm: f64,
    frame_mm: f64,
    noise: f64,
    specks: Vec<(Point, f64, f64)>,
}

fn pick<T: Copy>(rng: &mut Rng, v: &[T]) -> T {
    v[(rng.f64() * v.len() as f64) as usize % v.len()]
}

fn overlaps(a: &RotatedRect, b: &RotatedRect, gap: f64) -> bool {
    let (a, b) = (a.inset(-gap / 2.0), b.inset(-gap / 2.0));
    polygon_area(&clip_convex(&a.corners(), &b.corners())) > 0.0
}

/// Print sizes in mm (long side first).
const STANDARD: [(f64, f64); 7] = [
    (152.0, 102.0),
    (150.0, 100.0),
    (127.0, 89.0),
    (130.0, 90.0),
    (178.0, 127.0),
    (89.0, 89.0),
    (102.0, 102.0),
];
const SMALL: [(f64, f64); 5] = [
    (89.0, 63.0),
    (75.0, 50.0),
    (60.0, 60.0),
    (45.0, 35.0),
    (85.0, 54.0),
];
const LARGE: [(f64, f64); 4] = [
    (254.0, 203.0),
    (210.0, 148.0),
    (240.0, 180.0),
    (178.0, 127.0),
];
/// Instant photos: outer size.
const INSTANT: (f64, f64) = (88.0, 107.0);

/// `samples/lide400/`: black foam, then the two on the white lid (cx, cy, w, h, angle).
const REAL: [[[f64; 5]; 4]; 3] = [
    [
        [61.214, 71.784, 88.17, 124.736, -3.655],
        [151.451, 71.984, 88.35, 124.732, -2.196],
        [45.942, 211.609, 88.728, 111.956, 1.255],
        [153.373, 242.377, 123.759, 88.853, 1.187],
    ],
    [
        [67.18, 72.529, 88.182, 124.443, 0.41],
        [155.65, 71.593, 88.21, 124.55, 0.606],
        [47.43, 205.665, 88.82, 112.032, 4.224],
        [152.668, 247.356, 123.589, 88.953, 4.829],
    ],
    [
        [44.113, 61.534, 88.227, 123.068, 0.043],
        [132.862, 61.855, 88.268, 123.71, 0.054],
        [44.692, 197.174, 88.957, 112.038, 1.062],
        [153.615, 254.74, 123.525, 84.548, 0.825],
    ],
];

/// A measured arrangement. The measurements end at the edge of the glass; the paper goes on.
fn real_layout(p: &PrintScene) -> Vec<(RotatedRect, bool)> {
    let scene = if p.dark_background {
        0
    } else {
        1 + (p.seed / 2 % 2) as usize
    };
    let grow = |r: RotatedRect| {
        let c = r.corners();
        let (mut cx, mut cy, mut w, mut h) = (r.cx, r.cy, r.w, r.h);
        let past = 4.0;
        if c.iter().any(|c| c.x < 0.3) {
            (cx, w) = (cx - past / 2.0, w + past);
        }
        if c.iter().any(|c| c.x > p.bed_mm.0 - 1.0) {
            (cx, w) = (cx + past / 2.0, w + past);
        }
        if c.iter().any(|c| c.y < 0.3) {
            (cy, h) = (cy - past / 2.0, h + past);
        }
        if c.iter().any(|c| c.y > p.bed_mm.1 - 0.3) {
            (cy, h) = (cy + past / 2.0, h + past);
        }
        RotatedRect::new(cx, cy, w, h, r.angle)
    };
    REAL[scene]
        .iter()
        .map(|&[cx, cy, w, h, a]| (grow(RotatedRect::new(cx, cy, w, h, a)), false))
        .collect()
}

fn lay_out(p: &PrintScene, rng: &mut Rng) -> Vec<(RotatedRect, bool)> {
    let (bw, bh) = p.bed_mm;
    let mut out: Vec<(RotatedRect, bool)> = Vec::new();
    let size = |rng: &mut Rng| -> ((f64, f64), bool) {
        let (s, instant) = match p.layout {
            Layout::Small => (pick(rng, &SMALL), false),
            Layout::Single => (pick(rng, &LARGE), false),
            Layout::Bordered if rng.f64() < 0.3 => return (INSTANT, true),
            _ => (pick(rng, &STANDARD), false),
        };
        let s = if rng.f64() < 0.5 { s } else { (s.1, s.0) };
        (s, instant)
    };
    match p.layout {
        Layout::Empty => {}
        Layout::Real => out = real_layout(p),
        Layout::Tight | Layout::Edge => {
            let edge = p.layout == Layout::Edge;
            let max_angle = if rng.f64() < 0.6 { 0.6 } else { 3.0 };
            let (gap0, gap1) = if edge { (1.0, 8.0) } else { (0.0, 2.0) };
            let start = |rng: &mut Rng| {
                if edge {
                    rng.range(-8.0, 1.5)
                } else {
                    rng.range(2.0, 6.0)
                }
            };
            let target = 2 + (rng.f64() * 3.0) as usize;
            let y0 = start(rng);
            for _ in 0..40 {
                if out.len() >= target {
                    break;
                }
                let ((w, h), instant) = size(rng);
                let angle = rng.range(-max_angle, max_angle);
                let gap = rng.range(gap0, gap1);
                // Slide in from the right in the current row, or from below in a new one.
                let mut placed = None;
                let last = out.last().map(|r| r.0);
                let mut tries: Vec<(Point, Point)> = Vec::new();
                if let Some(l) = last {
                    let top = l.cy - l.h / 2.0 + rng.range(-3.0, 3.0);
                    tries.push((
                        Point::new(bw + w, top.max(if edge { -8.0 } else { 2.0 }) + h / 2.0),
                        Point::new(-0.05, 0.0),
                    ));
                }
                let x = start(rng) + w / 2.0;
                tries.push((Point::new(x, bh + h), Point::new(0.0, -0.05)));
                for (from, step) in tries {
                    let mut r = RotatedRect::new(from.x, from.y, w, h, angle);
                    let limit = |r: &RotatedRect| {
                        if step.x != 0.0 {
                            r.cx - w / 2.0 > 1.0
                        } else {
                            r.cy - h / 2.0 > y0
                        }
                    };
                    while limit(&r)
                        && !out
                            .iter()
                            .any(|o| overlaps(&o.0, &r.translated(step.x, step.y), gap))
                    {
                        r = r.translated(step.x, step.y);
                    }
                    let over = if edge { 12.0 } else { -2.0 };
                    let c = r.corners();
                    if c.iter().all(|c| c.x < bw + over && c.y < bh + over)
                        && !out.iter().any(|o| overlaps(&o.0, &r, gap.max(0.0)))
                    {
                        placed = Some(r);
                        break;
                    }
                }
                if let Some(r) = placed {
                    out.push((r, instant));
                }
            }
        }
        _ => {
            let (target, max_angle, gap) = match p.layout {
                Layout::Small => (4 + (rng.f64() * 6.0) as usize, 8.0, 2.0),
                Layout::Single => (1, if rng.f64() < 0.7 { 2.0 } else { 8.0 }, 0.0),
                Layout::Skewed => (1 + (rng.f64() * 3.0) as usize, 45.0, 2.0),
                _ => (1 + (rng.f64() * 4.0) as usize, 5.0, 3.0),
            };
            let mut tries = 0;
            while out.len() < target && tries < 4000 {
                tries += 1;
                let ((w, h), instant) = size(rng);
                let r = RotatedRect::new(
                    rng.range(0.0, bw),
                    rng.range(0.0, bh),
                    w,
                    h,
                    rng.range(-max_angle, max_angle),
                );
                let inside = r
                    .corners()
                    .iter()
                    .all(|c| c.x > 1.5 && c.y > 1.5 && c.x < bw - 1.5 && c.y < bh - 1.5);
                if inside && !out.iter().any(|o| overlaps(&o.0, &r, gap)) {
                    out.push((r, instant));
                }
            }
        }
    }
    out
}

/// Age or misexpose a picture.
fn tone(img: &mut RgbImage, rng: &mut Rng) {
    let kind = rng.f64();
    let (gain, lift, tint, grey): (f64, f64, [f64; 3], bool) = if kind < 0.45 {
        (1.0, 0.0, [1.0; 3], false)
    } else if kind < 0.65 {
        // Faded: raised blacks, low contrast, warm.
        let lift = rng.range(20.0, 60.0);
        (
            1.0 - lift / 255.0 - rng.range(0.0, 0.1),
            lift,
            [1.0, rng.range(0.88, 0.97), rng.range(0.72, 0.9)],
            false,
        )
    } else if kind < 0.8 {
        (rng.range(0.85, 1.05), rng.range(0.0, 20.0), [1.0; 3], true)
    } else if kind < 0.87 {
        (0.85, 25.0, [1.0, 0.9, 0.72], true)
    } else if kind < 0.95 {
        (rng.range(0.25, 0.6), 0.0, [1.0; 3], false)
    } else {
        (rng.range(1.2, 1.5), 10.0, [1.0; 3], false)
    };
    for p in img.pixels_mut() {
        let mut c = p.0.map(|v| v as f64);
        if grey {
            let y = 0.3 * c[0] + 0.59 * c[1] + 0.11 * c[2];
            c = [y; 3];
        }
        for k in 0..3 {
            // Photographic paper has no true black.
            p.0[k] = ((c[k] * gain + lift) * tint[k]).clamp(12.0, 250.0) as u8;
        }
    }
}

fn make_print(
    rect: RotatedRect,
    instant: bool,
    p: &PrintScene,
    photos: &[RgbImage],
    rng: &mut Rng,
) -> Print {
    let bordered = p.layout == Layout::Bordered || rng.f64() < 0.25;
    let border = if instant {
        [4.5, 5.0, 4.5, 23.0]
    } else if bordered {
        [rng.range(2.5, 6.5); 4]
    } else {
        [0.0; 4]
    };
    let (w, h) = (
        rect.w - border[0] - border[2],
        rect.h - border[1] - border[3],
    );
    // A random part of a random photo with the print's shape, usually nearly all of it.
    let src = pick(rng, &(0..photos.len()).collect::<Vec<_>>());
    let src = &photos[src];
    let (sw, sh) = (src.width() as f64, src.height() as f64);
    let fit = (sw / w).min(sh / h) * rng.range(0.8, 1.0);
    let (cw, ch) = (w * fit, h * fit);
    let (x, y) = (rng.range(0.0, sw - cw), rng.range(0.0, sh - ch));
    let ppm = p.dpi / 25.4;
    let mut pic = image::imageops::resize(
        &*image::imageops::crop_imm(src, x as u32, y as u32, cw as u32, ch as u32),
        ((w * ppm) as u32).max(8),
        ((h * ppm) as u32).max(8),
        FilterType::Triangle,
    );
    tone(&mut pic, rng);
    let white = rng.range(228.0, 250.0);
    Print {
        rect,
        border,
        paper: [
            white,
            white * rng.range(0.975, 1.0),
            white * rng.range(0.92, 0.99),
        ],
        corner_r: if rng.f64() < 0.2 {
            rng.range(1.0, 4.0)
        } else {
            0.0
        },
        pic,
        seed: rng.next_u64(),
        waviness: rng.range(0.03, 0.15),
    }
}

impl Print {
    /// Coordinates from the print's top-left corner, and how far outside its (wavy) edge the
    /// point is (negative inside), with the side it is nearest to: 0 left, 1 top, 2 right,
    /// 3 bottom.
    fn locate(&self, p: Point) -> (f64, f64, f64, usize) {
        let (ux, uy) = self.rect.axes();
        let d = p - Point::new(self.rect.cx, self.rect.cy);
        let u = d.x * ux.x + d.y * ux.y + self.rect.w / 2.0;
        let v = d.x * uy.x + d.y * uy.y + self.rect.h / 2.0;
        let wave = |t: f64, k: u64| {
            (value_noise(t / 25.0, k as f64 * 7.0, self.seed) - 0.5) * 2.0 * self.waviness
        };
        let out = [
            -u + wave(v, 0),
            -v + wave(u, 1),
            u - self.rect.w + wave(v, 2),
            v - self.rect.h + wave(u, 3),
        ];
        let side = (0..4).max_by(|&a, &b| out[a].total_cmp(&out[b])).unwrap();
        let mut dist = out[side];
        let r = self.corner_r;
        if r > 0.0 {
            let du = (r - u).max(u - self.rect.w + r);
            let dv = (r - v).max(v - self.rect.h + r);
            if du > 0.0 && dv > 0.0 {
                dist = (du * du + dv * dv).sqrt() - r;
            }
        } else if out.iter().filter(|o| **o > 0.0).count() == 2 {
            let du = out[0].max(out[2]);
            let dv = out[1].max(out[3]);
            dist = (du * du + dv * dv).sqrt();
        }
        (u, v, dist, side)
    }

    fn color(&self, u: f64, v: f64, ppm: f64) -> [f64; 3] {
        let (pu, pv) = (u - self.border[0], v - self.border[1]);
        let (w, h) = (
            self.rect.w - self.border[0] - self.border[2],
            self.rect.h - self.border[1] - self.border[3],
        );
        let framed = self.border.iter().any(|b| *b > 0.0);
        if framed && (pu < 0.0 || pv < 0.0 || pu > w || pv > h) {
            let n = (value_noise(u * 3.0, v * 3.0, self.seed) - 0.5) * 2.0;
            return self.paper.map(|c| c + n);
        }
        let (iw, ih) = (self.pic.width() as i64, self.pic.height() as i64);
        let (x, y) = (pu * ppm - 0.5, pv * ppm - 0.5);
        let (x0, y0) = (x.floor(), y.floor());
        let (fx, fy) = (x - x0, y - y0);
        let at = |x: i64, y: i64| {
            self.pic
                .get_pixel(x.clamp(0, iw - 1) as u32, y.clamp(0, ih - 1) as u32)
                .0
        };
        let (x0, y0) = (x0 as i64, y0 as i64);
        let (a, b, c, d) = (
            at(x0, y0),
            at(x0 + 1, y0),
            at(x0, y0 + 1),
            at(x0 + 1, y0 + 1),
        );
        std::array::from_fn(|k| {
            let t = a[k] as f64 * (1.0 - fx) + b[k] as f64 * fx;
            let s = c[k] as f64 * (1.0 - fx) + d[k] as f64 * fx;
            t * (1.0 - fy) + s * fy
        })
    }
}

impl Bed {
    fn new(p: &PrintScene, rng: &mut Rng) -> Self {
        let dark = p.dark_background;
        let base = if dark {
            let l = rng.range(14.0, 42.0);
            [l, l * rng.range(0.95, 1.03), l * rng.range(0.95, 1.1)]
        } else {
            let l = rng.range(222.0, 246.0);
            [l, l * rng.range(0.985, 1.005), l * rng.range(0.95, 1.0)]
        };
        let specks = (0..(rng.f64() * 40.0) as usize)
            .map(|_| {
                (
                    Point::new(rng.range(0.0, p.bed_mm.0), rng.range(0.0, p.bed_mm.1)),
                    rng.range(0.05, 0.3),
                    if dark {
                        rng.range(60.0, 200.0)
                    } else {
                        rng.range(80.0, 200.0)
                    },
                )
            })
            .collect();
        Bed {
            seed: rng.next_u64(),
            dark,
            base,
            grain: if dark {
                rng.range(2.0, 9.0)
            } else {
                rng.range(0.5, 2.0)
            },
            uneven: if dark {
                rng.range(2.0, 8.0)
            } else {
                rng.range(3.0, 14.0)
            },
            shadow: rng.range(12.0, 70.0),
            shadow_mm: rng.range(0.3, 1.2),
            paper_edge: rng.range(0.0, 0.25),
            lid_shadow_mm: if rng.f64() < 0.5 {
                rng.range(0.5, 2.5)
            } else {
                0.0
            },
            frame_mm: if rng.f64() < 0.3 {
                rng.range(0.2, 0.9)
            } else {
                0.0
            },
            noise: rng.range(1.0, 3.5),
            specks,
        }
    }

    fn color(&self, p: Point, size: (f64, f64)) -> [f64; 3] {
        let slow = (fbm(p.x / 90.0, p.y / 90.0, self.seed) - 0.5) * 2.0 * self.uneven;
        let grain = (value_noise(p.x * 4.0, p.y * 4.0, self.seed ^ 5) - 0.5) * 2.0 * self.grain;
        let vig = if self.dark {
            0.0
        } else {
            ((p.x / size.0 - 0.5).powi(2) + (p.y / size.1 - 0.5).powi(2)) * 1.3 * self.uneven
        };
        let d = p.x.min(p.y);
        let lid = if !self.dark && d < self.lid_shadow_mm {
            (1.0 - d / self.lid_shadow_mm) * 60.0
        } else {
            0.0
        };
        self.base.map(|c| c + slow + grain - vig - lid)
    }
}

/// The part of a print on the glass, as the detector should report it. Sides that run off end
/// where the middle of the print meets the border.
fn visible(r: &RotatedRect, bed: (f64, f64)) -> RotatedRect {
    let (ux, uy) = r.axes();
    // Range of t for which c + t·d is on the bed, within ±half.
    let reach = |d: Point, half: f64| {
        let (mut lo, mut hi) = (-half, half);
        for (c, d, size) in [(r.cx, d.x, bed.0), (r.cy, d.y, bed.1)] {
            if d.abs() < 1e-9 {
                continue;
            }
            let (a, b) = ((0.0 - c) / d, (size - c) / d);
            lo = lo.max(a.min(b));
            hi = hi.min(a.max(b));
        }
        (lo, hi)
    };
    let (u0, u1) = reach(ux, r.w / 2.0);
    let (v0, v1) = reach(uy, r.h / 2.0);
    let (cu, cv) = ((u0 + u1) / 2.0, (v0 + v1) / 2.0);
    RotatedRect::new(
        r.cx + ux.x * cu + uy.x * cv,
        r.cy + ux.y * cu + uy.y * cv,
        u1 - u0,
        v1 - v0,
        r.angle,
    )
    .normalized()
}

/// Render a scene from `photos` (at least one).
pub fn render_prints(p: &PrintScene, photos: &[RgbImage]) -> Scene {
    let mut rng = Rng::new(p.seed);
    let laid = lay_out(p, &mut rng);
    let prints: Vec<Print> = laid
        .into_iter()
        .map(|(r, instant)| make_print(r, instant, p, photos, &mut rng))
        .collect();
    let bed = Bed::new(p, &mut rng);
    let ppm = p.dpi / 25.4;
    let (w, h) = (
        (p.bed_mm.0 * ppm).round() as u32,
        (p.bed_mm.1 * ppm).round() as u32,
    );
    let sample = |pm: Point| -> [f64; 3] {
        if pm.x < bed.frame_mm {
            return [70.0, 70.0, 72.0];
        }
        let mut shadow = 0.0f64;
        for pr in &prints {
            let (u, v, out, side) = pr.locate(pm);
            if out <= 0.0 {
                // The cut edge of the paper catches the light on the lit side.
                if (side == 1 || side == 0) && -out < bed.paper_edge {
                    return pr.paper.map(|c| c * 0.92);
                }
                return pr.color(u, v, ppm);
            }
            // Light comes from above and slightly left: shadow mainly below and to the right.
            if !bed.dark && out < bed.shadow_mm {
                let k = [0.35, 0.15, 0.6, 1.0][side];
                shadow = shadow.max(k * (1.0 - out / bed.shadow_mm));
            }
        }
        bed.color(pm, p.bed_mm).map(|c| c - shadow * bed.shadow)
    };
    let mut buf = vec![0f32; (w * h * 3) as usize];
    buf.par_chunks_mut(w as usize * 3)
        .enumerate()
        .for_each(|(y, row)| {
            for x in 0..w as usize {
                let mut acc = [0.0; 3];
                for (sx, sy) in [(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)] {
                    let c = sample(Point::new((x as f64 + sx) / ppm, (y as f64 + sy) / ppm));
                    for k in 0..3 {
                        acc[k] += c[k] / 4.0;
                    }
                }
                for k in 0..3 {
                    row[x * 3 + k] = acc[k] as f32;
                }
            }
        });
    for &(c, r, v) in &bed.specks {
        let rp = (r * ppm).max(0.6);
        for y in ((c.y * ppm - rp).max(0.0) as u32)..((c.y * ppm + rp + 1.0) as u32).min(h) {
            for x in ((c.x * ppm - rp).max(0.0) as u32)..((c.x * ppm + rp + 1.0) as u32).min(w) {
                let d = (x as f64 + 0.5 - c.x * ppm).hypot(y as f64 + 0.5 - c.y * ppm);
                if d <= rp {
                    for k in 0..3 {
                        buf[((y * w + x) * 3) as usize + k] = v as f32;
                    }
                }
            }
        }
    }
    let mut img = RgbImage::new(w, h);
    for (x, y, px) in img.enumerate_pixels_mut() {
        let i = ((y * w + x) * 3) as usize;
        *px = Rgb(std::array::from_fn(|k| {
            let n = (hash2(x as i64, y as i64, bed.seed ^ (k as u64 + 11)) - 0.5) * 2.0 * bed.noise;
            (buf[i + k] as f64 + n).round().clamp(0.0, 255.0) as u8
        }));
    }
    Scene {
        image: DynamicImage::ImageRgb8(img),
        dpi: p.dpi,
        truth: prints
            .iter()
            .map(|pr| visible(&pr.rect, p.bed_mm))
            .collect(),
    }
}
