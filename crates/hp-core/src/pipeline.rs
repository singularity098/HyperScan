//! Shared "scan → files" logic used by both the GUI and the CLI.

use crate::color::ColorPreset;
use crate::crop;
use crate::detect::ScanGeometry;
use crate::export::{self, ExportError, ExportOptions, ImageFormat};
use crate::geom::RotatedRect;
use crate::restore::{Defects, DustLevel, Planes};
use image::DynamicImage;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// One photo to extract from a scan.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PhotoRegion {
    /// Bed millimetres.
    pub rect: RotatedRect,
    /// Extra clockwise quarter turns applied after straightening.
    pub quarter_turns: i32,
    /// Cut exactly along `rect`, without [`PhotoOutput::inset_mm`].
    #[serde(default)]
    pub exact: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct PhotoOutput {
    pub color: ColorPreset,
    /// Trim this much from each edge (mm) so no background shows.
    pub inset_mm: f64,
    /// Dust and scratch removal.
    pub dust: DustLevel,
    /// Colourise black-and-white photos (needs an [`Enhancer`] that can).
    pub colorize: bool,
}

impl Default for PhotoOutput {
    fn default() -> Self {
        Self {
            color: ColorPreset::None,
            inset_mm: 0.4,
            dust: DustLevel::Off,
            colorize: false,
        }
    }
}

/// Optional neural steps, implemented outside hp-core (see the `hp-ml` crate).
pub trait Enhancer: Sync {
    /// Improve the fill of large defects in `planes`, which the healing brush has already
    /// filled. Only pixels under `defects.mask` may change.
    fn refill(&self, _planes: &mut Planes, _defects: &Defects, _dpi: f64) {}
    /// Colourise a black-and-white photo. `None` if not available.
    fn colorize(&self, _img: &DynamicImage) -> Option<DynamicImage> {
        None
    }
}

/// Clean up one extracted photo: dust removal, colour preset, colourisation.
pub fn enhance_photo(
    p: DynamicImage,
    dpi: f64,
    out: &PhotoOutput,
    enhancer: Option<&dyn Enhancer>,
) -> DynamicImage {
    let mut p = p;
    if let Some(dp) = out.dust.params() {
        let mut pl = Planes::from_image(&p);
        let defects = crate::restore::find_defects_planes(&pl, dpi, &dp);
        if !defects.is_empty() {
            crate::restore::heal_planes(&mut pl, &defects.mask);
            if let Some(e) = enhancer {
                e.refill(&mut pl, &defects, dpi);
            }
            p = pl.write_masked(&p, &defects.mask);
        }
    }
    if let Some(cp) = out.color.params() {
        p = crate::color::apply(&p, &cp);
    }
    if out.colorize
        && out.color != ColorPreset::Monochrome
        && crate::color::is_monochrome(&p)
        && let Some(c) = enhancer.and_then(|e| e.colorize(&p))
    {
        p = c;
    }
    p
}

/// Extract, straighten and colour-correct each region (in parallel).
pub fn extract_photos(
    img: &DynamicImage,
    geo: ScanGeometry,
    regions: &[PhotoRegion],
    out: &PhotoOutput,
) -> Vec<DynamicImage> {
    extract_photos_with(img, geo, regions, out, None)
}

/// [`extract_photos`] with optional neural steps.
pub fn extract_photos_with(
    img: &DynamicImage,
    geo: ScanGeometry,
    regions: &[PhotoRegion],
    out: &PhotoOutput,
    enhancer: Option<&dyn Enhancer>,
) -> Vec<DynamicImage> {
    regions
        .par_iter()
        .map(|r| {
            let inset = if r.exact { 0.0 } else { out.inset_mm };
            let p = crop::extract(img, geo, &r.rect, inset);
            let p = enhance_photo(p, geo.dpi, out, enhancer);
            crop::rotate_quarter(&p, r.quarter_turns)
        })
        .collect()
}

/// File naming. Tokens: `{date}` (YYYY-MM-DD), `{time}` (HHMMSS), `{n}` (4-digit counter),
/// `{name}` (a free label, e.g. album name).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Naming {
    pub pattern: String,
    pub label: String,
}

impl Default for Naming {
    fn default() -> Self {
        Self {
            pattern: "{date}_{n}".into(),
            label: "scan".into(),
        }
    }
}

/// Local date/time strings for naming, supplied by the caller (keeps hp-core clock-free).
#[derive(Debug, Clone)]
pub struct Stamp {
    pub date: String,
    pub time: String,
}

fn render_name(n: &Naming, stamp: &Stamp, counter: u32) -> String {
    let s = n
        .pattern
        .replace("{date}", &stamp.date)
        .replace("{time}", &stamp.time)
        .replace("{name}", &n.label)
        .replace("{n}", &format!("{counter:04}"));
    let s: String = s
        .chars()
        .map(|c| if c == '/' || c == '\0' { '_' } else { c })
        .collect();
    // An empty pattern would make a hidden file called ".jpg".
    if s.trim().is_empty() {
        "scan".into()
    } else {
        s
    }
}

/// Find the next path that doesn't exist yet, starting the counter at `start`.
/// Returns the path and the counter used.
pub fn next_free_path(
    dir: &Path,
    n: &Naming,
    stamp: &Stamp,
    ext: &str,
    start: u32,
) -> (PathBuf, u32) {
    let mut c = start.max(1);
    loop {
        let p = dir.join(format!("{}.{ext}", render_name(n, stamp, c)));
        // If the pattern has no counter, append one on collision.
        let p = if !n.pattern.contains("{n}") && c > 1 {
            dir.join(format!("{}_{c}.{ext}", render_name(n, stamp, c)))
        } else {
            p
        };
        if !p.exists() {
            return (p, c);
        }
        c += 1;
    }
}

/// Like [`next_free_path`], but also creates the (empty) file, so that nobody else working in
/// the same folder can get the same name.
pub fn reserve_path(
    dir: &Path,
    n: &Naming,
    stamp: &Stamp,
    ext: &str,
    start: u32,
) -> Result<(PathBuf, u32), ExportError> {
    let mut start = start;
    loop {
        let (p, c) = next_free_path(dir, n, stamp, ext, start);
        if let Some(d) = p.parent() {
            std::fs::create_dir_all(d)?;
        }
        match std::fs::File::create_new(&p) {
            Ok(_) => return Ok((p, c)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => start = c + 1,
            Err(e) => return Err(e.into()),
        }
    }
}

/// Save images with sequential names. Returns the written paths. If one cannot be written, no
/// empty files stay behind, but those that were saved do.
pub fn save_all(
    images: &[DynamicImage],
    dir: &Path,
    naming: &Naming,
    stamp: &Stamp,
    opts: &ExportOptions,
) -> Result<Vec<PathBuf>, ExportError> {
    let mut out = Vec::new();
    let mut counter = 1;
    let mut error = None;
    for img in images {
        // Reserving the names first keeps them in order, and the parallel encoders apart.
        match reserve_path(dir, naming, stamp, opts.format.extension(), counter) {
            Ok((path, c)) => {
                counter = c + 1;
                out.push((path, img));
            }
            Err(e) => {
                error = Some(e);
                break;
            }
        }
    }
    let results: Vec<Result<(), ExportError>> = match &error {
        None => out
            .par_iter()
            .map(|(p, img)| export::save(img, p, opts))
            .collect(),
        Some(_) => Vec::new(),
    };
    for (i, (path, _)) in out.iter().enumerate() {
        if !matches!(results.get(i), Some(Ok(()))) {
            let _ = std::fs::remove_file(path);
        }
    }
    if let Some(e) = error.or(results.into_iter().find_map(Result::err)) {
        return Err(e);
    }
    Ok(out.into_iter().map(|(p, _)| p).collect())
}

/// Recommended defaults for the user's hardware (CanoScan LiDE 400 class flatbed).
pub mod presets {
    use super::*;
    /// Photo prints: 600 DPI is beyond what consumer prints resolve; JPEG q95 keeps files
    /// small enough for thousands of photos while being visually lossless.
    pub fn photos() -> (f64, ExportOptions) {
        (
            600.0,
            ExportOptions {
                format: ImageFormat::Jpeg,
                jpeg_quality: 95,
                dpi: 600.0,
                metadata: None,
            },
        )
    }
    /// Archival: lossless 16-bit, larger files.
    pub fn archival() -> (f64, ExportOptions) {
        (
            1200.0,
            ExportOptions {
                format: ImageFormat::Tiff,
                jpeg_quality: 95,
                dpi: 1200.0,
                metadata: None,
            },
        )
    }
    /// Documents: 300 DPI searchable PDF.
    pub fn documents() -> (f64, ExportOptions) {
        (
            300.0,
            ExportOptions {
                format: ImageFormat::Pdf,
                jpeg_quality: 85,
                dpi: 300.0,
                metadata: None,
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_unique_and_failures_leave_nothing() {
        let dir = std::env::temp_dir().join(format!("hp-names-{}", std::process::id()));
        let naming = Naming {
            pattern: "{name}".into(),
            label: "scan".into(),
        };
        let stamp = Stamp {
            date: "2026-01-01".into(),
            time: "120000".into(),
        };
        let unnamed = Naming {
            pattern: " ".into(),
            ..naming.clone()
        };
        assert_eq!(render_name(&unnamed, &stamp, 1), "scan");
        let mut names: Vec<PathBuf> = (0..16)
            .into_par_iter()
            .map(|_| reserve_path(&dir, &naming, &stamp, "png", 1).unwrap().0)
            .collect();
        names.sort();
        names.dedup();
        assert_eq!(names.len(), 16);
        std::fs::remove_dir_all(&dir).unwrap();

        // An image without pixels cannot be encoded as JPEG.
        let images = [DynamicImage::new_rgb8(8, 8), DynamicImage::new_rgb8(0, 0)];
        let opts = ExportOptions {
            format: ImageFormat::Jpeg,
            ..presets::photos().1
        };
        assert!(save_all(&images, &dir, &naming, &stamp, &opts).is_err());
        let left: Vec<_> = std::fs::read_dir(&dir).unwrap().collect();
        assert_eq!(left.len(), 1, "{left:?}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Opened images can be any size and shape, and crops of them just a few pixels.
    #[test]
    fn tiny_and_thin_images_are_handled() {
        for (w, h) in [
            (1, 1),
            (2, 3),
            (7, 7),
            (17, 40),
            (1, 500),
            (3000, 2),
            (64, 64),
        ] {
            let img = DynamicImage::ImageRgb8(image::RgbImage::from_fn(w, h, |x, y| {
                image::Rgb([(x * 37) as u8, (y * 91) as u8, ((x + y) * 13) as u8])
            }));
            let side = w.max(h) as f64;
            for dpi in [side / 297.0 * 25.4, 72.0, 600.0] {
                let geo = ScanGeometry::new(dpi);
                crate::detect_photos(&img, geo, &Default::default());
                crate::document::process(&img, dpi, &Default::default());
                let whole =
                    RotatedRect::new(w as f64 / 2.0, h as f64 / 2.0, w as f64, h as f64, 0.0);
                let region = PhotoRegion {
                    rect: geo.px_to_mm(&whole),
                    quarter_turns: 0,
                    exact: true,
                };
                for color in ColorPreset::ALL {
                    let out = PhotoOutput {
                        color,
                        dust: DustLevel::Strong,
                        ..Default::default()
                    };
                    let got = extract_photos(&img, geo, std::slice::from_ref(&region), &out);
                    assert_eq!((got[0].width(), got[0].height()), (w, h));
                }
                let plain = extract_photos(&img, geo, &[region], &PhotoOutput::default());
                assert_eq!(plain[0], img, "whole image must be copied exactly");
            }
        }
    }

    #[test]
    fn naming_and_collisions() {
        let dir = std::env::temp_dir().join(format!("hp-naming-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let n = Naming::default();
        let st = Stamp {
            date: "2026-11-07".into(),
            time: "101500".into(),
        };
        let (p, c) = next_free_path(&dir, &n, &st, "jpg", 1);
        assert_eq!(p.file_name().unwrap(), "2026-11-07_0001.jpg");
        std::fs::write(&p, b"x").unwrap();
        let (p2, c2) = next_free_path(&dir, &n, &st, "jpg", c);
        assert_eq!(p2.file_name().unwrap(), "2026-11-07_0002.jpg");
        assert_eq!(c2, 2);
        let imgs = vec![DynamicImage::new_rgb8(4, 4), DynamicImage::new_rgb8(4, 4)];
        let saved = save_all(
            &imgs,
            &dir,
            &n,
            &st,
            &ExportOptions {
                format: ImageFormat::Png,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(saved.len(), 2);
        assert!(
            saved[0]
                .file_name()
                .unwrap()
                .to_str()
                .unwrap()
                .ends_with("0001.png")
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
