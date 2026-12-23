//! Full-resolution cut-outs of the canvas image. The canvas itself shows a reduced copy
//! (`DISPLAY_MAX`); when it is magnified, a tile of the visible part goes on top of it.

use image::DynamicImage;
use image::imageops::FilterType;
use slint::{Rgb8Pixel, SharedPixelBuffer};

/// An area of an image, in pixels of that image.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Area {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

impl Area {
    /// Grow every side by the share `f` of the size.
    pub fn grown(self, f: f64) -> Self {
        Self {
            x: self.x - self.w * f,
            y: self.y - self.h * f,
            w: self.w * (1.0 + 2.0 * f),
            h: self.h * (1.0 + 2.0 * f),
        }
    }

    pub fn scaled(self, s: f64) -> Self {
        Self {
            x: self.x * s,
            y: self.y * s,
            w: self.w * s,
            h: self.h * s,
        }
    }
}

/// Cut `area` out of `img` for display, reduced if it has over `density` times the pixels
/// needed. `density` is in screen pixels per image pixel. Returns the pixels and the area
/// they cover, which is whole pixels inside the image; `None` if that is empty.
pub fn render(
    img: &DynamicImage,
    area: Area,
    density: f64,
) -> Option<(SharedPixelBuffer<Rgb8Pixel>, Area)> {
    let span = |a: f64, size: f64, max: u32| {
        let lo = a.floor().clamp(0.0, max as f64);
        let hi = (a + size).ceil().clamp(0.0, max as f64);
        (lo as u32, (hi - lo).max(0.0) as u32)
    };
    let (x, w) = span(area.x, area.w, img.width());
    let (y, h) = span(area.y, area.h, img.height());
    if w == 0 || h == 0 {
        return None;
    }
    let mut cut = img.crop_imm(x, y, w, h);
    if density < 1.0 {
        let size = |n: u32| ((n as f64 * density).round() as u32).max(1);
        cut = cut.resize_exact(size(w), size(h), FilterType::Triangle);
    }
    let rgb = cut.to_rgb8();
    Some((
        SharedPixelBuffer::clone_from_slice(rgb.as_raw(), rgb.width(), rgb.height()),
        Area {
            x: x as f64,
            y: y as f64,
            w: w as f64,
            h: h as f64,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn img() -> DynamicImage {
        DynamicImage::ImageRgb8(image::RgbImage::from_fn(200, 100, |x, y| {
            image::Rgb([x as u8, y as u8, 0])
        }))
    }

    fn area(x: f64, y: f64, w: f64, h: f64) -> Area {
        Area { x, y, w, h }
    }

    #[test]
    fn covers_whole_pixels_and_copies_them() {
        let (buf, a) = render(&img(), area(10.4, 20.6, 5.0, 3.0), 4.0).unwrap();
        assert_eq!(a, area(10.0, 20.0, 6.0, 4.0));
        assert_eq!((buf.width(), buf.height()), (6, 4));
        let p = buf.as_slice()[0];
        assert_eq!((p.r, p.g), (10, 20));
    }

    #[test]
    fn stays_inside_the_image() {
        let (_, a) = render(&img(), area(-50.0, 90.0, 100.0, 50.0), 1.0).unwrap();
        assert_eq!(a, area(0.0, 90.0, 50.0, 10.0));
        assert!(render(&img(), area(300.0, 0.0, 10.0, 10.0), 1.0).is_none());
        assert!(render(&img(), area(-30.0, 0.0, 10.0, 10.0), 1.0).is_none());
    }

    #[test]
    fn reduced_when_the_screen_has_fewer_pixels() {
        let (buf, a) = render(&img(), area(0.0, 0.0, 200.0, 100.0), 0.25).unwrap();
        assert_eq!((buf.width(), buf.height()), (50, 25));
        assert_eq!(a, area(0.0, 0.0, 200.0, 100.0));
    }
}
