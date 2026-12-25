//! Opening image files the way the rest of the app expects a scan: upright, without
//! transparency, 8- or 16-bit, and with a usable physical scale.

use crate::detect::ScanGeometry;
use crate::metadata::Metadata;
use image::{DynamicImage, ImageDecoder, ImageReader, ImageResult, Luma, Rgb};
use std::path::Path;
use std::sync::Arc;

/// File extensions [`open_image`] can read.
pub const EXTENSIONS: [&str; 7] = ["jpg", "jpeg", "png", "tif", "tiff", "webp", "bmp"];

/// Largest side (mm) for which a file's resolution tag is believed: a little over A3.
const MAX_SIDE_MM: f64 = 450.0;
/// Size assumed for the longer side of an image without a believable tag: A4.
const ASSUMED_SIDE_MM: f64 = 297.0;

pub struct OpenedImage {
    pub image: DynamicImage,
    /// Resolution stored in the file, if any.
    pub dpi: Option<f64>,
    /// What to pass on to files made from it (see [`crate::export::ExportOptions`]).
    pub metadata: Option<Arc<Metadata>>,
}

impl OpenedImage {
    /// Geometry that puts the image on the scanner bed.
    ///
    /// Everything downstream (detector, dust removal, page clean-up) works in millimetres.
    /// Scans carry their true resolution, but cameras and screenshots have none, or a
    /// meaningless 72 dpi that would make a photo over a metre wide. Those are treated as if
    /// they were A4-sized.
    pub fn geometry(&self) -> ScanGeometry {
        let side = self.image.width().max(self.image.height()) as f64;
        ScanGeometry::new(
            self.believable_dpi()
                .unwrap_or(side / ASSUMED_SIDE_MM * 25.4),
        )
    }

    /// The resolution stored in the file, unless it makes the picture larger than any scan.
    pub fn believable_dpi(&self) -> Option<f64> {
        let side = self.image.width().max(self.image.height()) as f64;
        self.dpi.filter(|d| side / d * 25.4 <= MAX_SIDE_MM)
    }
}

/// Read an image file, applying its EXIF orientation and putting transparent images on white.
pub fn open_image(path: &Path) -> ImageResult<OpenedImage> {
    let mut reader = ImageReader::open(path)?.with_guessed_format()?;
    let is_tiff = reader.format() == Some(image::ImageFormat::Tiff);
    // The default limit (512 MB) is below a 16-bit A4 scan at 1200 dpi.
    reader.no_limits();
    let mut decoder = reader.into_decoder()?;
    let orientation = decoder.orientation()?;
    // Damaged metadata is no reason not to open the picture.
    let icc = decoder.icc_profile().unwrap_or(None);
    let exif = if is_tiff {
        std::fs::read(path).ok() // a TIFF file is its own EXIF block
    } else {
        decoder.exif_metadata().unwrap_or(None)
    };
    let metadata = Metadata::new(exif.as_deref(), icc).map(Arc::new);
    drop(exif);
    let mut image = DynamicImage::from_decoder(decoder)?;
    image.apply_orientation(orientation);
    Ok(OpenedImage {
        image: flatten(image),
        dpi: file_dpi(path),
        metadata,
    })
}

/// Reduce to the four layouts the pipeline keeps intact (grey/RGB, 8/16-bit).
fn flatten(img: DynamicImage) -> DynamicImage {
    fn over_white(v: u32, a: u32, max: u32) -> u32 {
        (v * a + max * (max - a) + max / 2) / max
    }
    let on8 = |v: u8, a: u8| over_white(v as u32, a as u32, 255) as u8;
    // 65535² × 1 plus rounding still fits: v·a + max·(max − a) ≤ max².
    let on16 = |v: u16, a: u16| over_white(v as u32, a as u32, 65535) as u16;
    match img {
        DynamicImage::ImageLumaA8(b) => {
            let mut out = image::GrayImage::new(b.width(), b.height());
            for (o, p) in out.pixels_mut().zip(b.pixels()) {
                *o = Luma([on8(p[0], p[1])]);
            }
            DynamicImage::ImageLuma8(out)
        }
        DynamicImage::ImageRgba8(b) => {
            let mut out = image::RgbImage::new(b.width(), b.height());
            for (o, p) in out.pixels_mut().zip(b.pixels()) {
                *o = Rgb([on8(p[0], p[3]), on8(p[1], p[3]), on8(p[2], p[3])]);
            }
            DynamicImage::ImageRgb8(out)
        }
        DynamicImage::ImageLumaA16(b) => {
            let mut out = image::ImageBuffer::new(b.width(), b.height());
            for (o, p) in out.pixels_mut().zip(b.pixels()) {
                *o = Luma([on16(p[0], p[1])]);
            }
            DynamicImage::ImageLuma16(out)
        }
        // Floating-point TIFFs have no 8-bit original to preserve.
        DynamicImage::ImageRgba16(_) | DynamicImage::ImageRgba32F(_) => {
            let b = img.to_rgba16();
            let mut out = image::ImageBuffer::new(b.width(), b.height());
            for (o, p) in out.pixels_mut().zip(b.pixels()) {
                *o = Rgb([on16(p[0], p[3]), on16(p[1], p[3]), on16(p[2], p[3])]);
            }
            DynamicImage::ImageRgb16(out)
        }
        DynamicImage::ImageRgb32F(_) => DynamicImage::ImageRgb16(img.to_rgb16()),
        other => other,
    }
}

/// Read the resolution from PNG pHYs, JPEG JFIF density or TIFF tags, if present.
pub fn file_dpi(path: &Path) -> Option<f64> {
    let bytes = std::fs::read(path).ok()?;
    if bytes.starts_with(b"\x89PNG") {
        let pos = bytes.windows(4).position(|w| w == b"pHYs")?;
        let d = bytes.get(pos + 4..pos + 13)?;
        let ppu = u32::from_be_bytes([d[0], d[1], d[2], d[3]]) as f64;
        return (d[8] == 1 && ppu > 0.0).then_some(ppu * 0.0254);
    }
    if bytes.starts_with(&[0xFF, 0xD8]) {
        let pos = bytes.windows(5).position(|w| w == b"JFIF\0")?;
        let d = bytes.get(pos + 5..pos + 12)?;
        let x = u16::from_be_bytes([d[3], d[4]]) as f64;
        return match d[2] {
            1 if x > 1.0 => Some(x),
            2 if x > 1.0 => Some(x * 2.54),
            _ => None,
        };
    }
    if bytes.starts_with(b"II") || bytes.starts_with(b"MM") {
        use tiff::decoder::{Decoder, ifd::Value};
        use tiff::tags::Tag;
        let mut dec = Decoder::new(std::io::Cursor::new(&bytes)).ok()?;
        let x = match dec.get_tag(Tag::XResolution).ok()? {
            Value::Rational(n, d) if d > 0 => n as f64 / d as f64,
            _ => return None,
        };
        // 1: no absolute unit, 2: inch (the default), 3: centimetre.
        let unit = dec.get_tag_u32(Tag::ResolutionUnit).unwrap_or(2);
        return match unit {
            2 if x > 1.0 => Some(x),
            3 if x > 1.0 => Some(x * 2.54),
            _ => None,
        };
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::export::{ExportOptions, ImageFormat, encode, encode_jpeg, save};
    use crate::metadata::tests::{DATE, SECRET, camera_exif, contains, icc};
    use image::{Rgba, RgbaImage};

    fn dir(name: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("hp-open-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn resolution_survives_export_and_open() {
        let d = dir("dpi");
        for format in [ImageFormat::Png, ImageFormat::Jpeg, ImageFormat::Tiff] {
            let p = d.join(format!("a.{}", format.extension()));
            let opts = ExportOptions {
                format,
                jpeg_quality: 90,
                dpi: 600.0,
                metadata: None,
            };
            save(&DynamicImage::new_rgb8(1200, 900), &p, &opts).unwrap();
            let o = open_image(&p).unwrap();
            assert!((o.dpi.unwrap() - 600.0).abs() < 0.1, "{format:?}");
            assert!((o.geometry().dpi - 600.0).abs() < 0.1, "{format:?}");
        }
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn unbelievable_resolution_becomes_a4() {
        let photo = |dpi| OpenedImage {
            image: DynamicImage::new_luma8(4000, 3000),
            dpi,
            metadata: None,
        };
        for dpi in [None, Some(72.0)] {
            let g = photo(dpi).geometry();
            assert!((4000.0 / g.px_per_mm() - 297.0).abs() < 1e-6);
        }
        assert_eq!(photo(Some(300.0)).geometry().dpi, 300.0);
    }

    #[test]
    fn exif_orientation_is_applied() {
        // A landscape JPEG whose EXIF says "rotate 90° clockwise to view" (orientation 6).
        let jpeg = encode_jpeg(&DynamicImage::new_rgb8(40, 20), 90, 300.0).unwrap();
        let mut exif = b"Exif\0\0II*\0\x08\0\0\0\x01\0".to_vec();
        exif.extend([0x12, 0x01, 3, 0, 1, 0, 0, 0, 6, 0, 0, 0, 0, 0, 0, 0]);
        let mut bytes = jpeg[..2].to_vec();
        bytes.extend([0xFF, 0xE1]);
        bytes.extend((exif.len() as u16 + 2).to_be_bytes());
        bytes.extend(&exif);
        bytes.extend(&jpeg[2..]);
        let d = dir("exif");
        let p = d.join("a.jpg");
        std::fs::write(&p, bytes).unwrap();
        let img = open_image(&p).unwrap().image;
        assert_eq!((img.width(), img.height()), (20, 40));
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn metadata_survives_every_format_that_can_hold_it() {
        let d = dir("meta");
        let exif = camera_exif();
        for format in [
            ImageFormat::Jpeg,
            ImageFormat::Png,
            ImageFormat::Tiff,
            ImageFormat::WebP,
        ] {
            for (img, space) in [
                (DynamicImage::new_rgb8(60, 40), b"RGB "),
                (DynamicImage::new_luma8(60, 40), b"GRAY"),
            ] {
                // WebP has no greyscale.
                if format == ImageFormat::WebP && space == b"GRAY" {
                    continue;
                }
                let metadata = Metadata::new(Some(&exif), Some(icc(space))).map(Arc::new);
                let opts = ExportOptions {
                    format,
                    jpeg_quality: 90,
                    dpi: 300.0,
                    metadata: metadata.clone(),
                };
                let p = d.join(format!("a.{}", format.extension()));
                save(&img, &p, &opts).unwrap();
                let bytes = std::fs::read(&p).unwrap();
                assert!(!contains(&bytes, SECRET), "{format:?}");
                let o = open_image(&p).unwrap();
                assert_eq!(o.metadata, metadata, "{format:?}");
                // Orientation 6 must not come back: the pixels are upright already.
                assert_eq!((o.image.width(), o.image.height()), (60, 40));
                if format != ImageFormat::WebP {
                    assert!((o.dpi.unwrap() - 300.0).abs() < 0.1, "{format:?}");
                }
                if format != ImageFormat::Jpeg {
                    assert_eq!(o.image, img, "{format:?}");
                }
            }
        }
        // Nothing here reads JPEG XL; its EXIF box is stored uncompressed.
        let opts = ExportOptions {
            format: ImageFormat::JpegXl,
            metadata: Metadata::new(Some(&exif), None).map(Arc::new),
            ..Default::default()
        };
        let bytes = encode(&DynamicImage::new_rgb8(60, 40), &opts).unwrap();
        assert!(contains(&bytes, DATE.as_bytes()));
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn transparency_goes_on_white() {
        let img = RgbaImage::from_fn(2, 1, |x, _| {
            Rgba([10, 20, 30, if x == 0 { 0 } else { 255 }])
        });
        let DynamicImage::ImageRgb8(b) = flatten(DynamicImage::ImageRgba8(img)) else {
            panic!("expected RGB8")
        };
        assert_eq!(b.as_raw(), &[255, 255, 255, 10, 20, 30]);
        let clear16 = image::ImageBuffer::from_pixel(1, 1, Rgba([0u16, 0, 0, 0]));
        let DynamicImage::ImageRgb16(b) = flatten(DynamicImage::ImageRgba16(clear16)) else {
            panic!("expected RGB16")
        };
        assert_eq!(b.as_raw(), &[65535; 3]);
    }
}
