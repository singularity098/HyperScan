//! Metadata an opened image passes on to the files made from it: EXIF (date taken, camera,
//! description, place) and the embedded colour profile.
//!
//! The EXIF block is parsed and written afresh instead of copied. The original describes the
//! original picture: its orientation (already applied to the pixels), its size, and a thumbnail
//! that would still show what a crop leaves out. So only known-good tags are kept; maker notes
//! go too, since they can hold previews and break when moved.

use image::DynamicImage;

/// Tags kept from the main directory: name, description, make, model, software, date, artist,
/// host, copyright, ratings and the Windows title/comment/author/keywords/subject.
const MAIN_TAGS: [u16; 16] = [
    0x010D, 0x010E, 0x010F, 0x0110, 0x0131, 0x0132, 0x013B, 0x013C, 0x4746, 0x4749, 0x8298, 0x9C9B,
    0x9C9C, 0x9C9D, 0x9C9E, 0x9C9F,
];
/// Tags dropped from the EXIF directory: maker note, subject areas (pixel positions in the
/// original), size, related sound file, and the pointer that is written separately.
const EXIF_DROP: [u16; 7] = [
    0x927C,
    0x9214,
    0xA214,
    PIXEL_WIDTH,
    PIXEL_HEIGHT,
    0xA004,
    INTEROP_IFD,
];
const EXIF_IFD: u16 = 0x8769;
const GPS_IFD: u16 = 0x8825;
const INTEROP_IFD: u16 = 0xA005;
const ORIENTATION: u16 = 0x0112;
const X_RESOLUTION: u16 = 0x011A;
const Y_RESOLUTION: u16 = 0x011B;
const RESOLUTION_UNIT: u16 = 0x0128;
const PIXEL_WIDTH: u16 = 0xA002;
const PIXEL_HEIGHT: u16 = 0xA003;
const USER_COMMENT: u16 = 0x9286;
const ICC_PROFILE: u16 = 0x8773;
/// Longer values are dropped, so that the block fits a JPEG segment (64 KB).
const MAX_VALUE: usize = 32 * 1024;

const SHORT: u16 = 3;
const LONG: u16 = 4;
const RATIONAL: u16 = 5;
const UNDEFINED: u16 = 7;

/// A tag of a TIFF directory, its value in little-endian order.
#[derive(Debug, Clone, PartialEq)]
struct Entry {
    tag: u16,
    kind: u16,
    count: u32,
    value: Vec<u8>,
}

impl Entry {
    fn short(tag: u16, v: u16) -> Self {
        Self {
            tag,
            kind: SHORT,
            count: 1,
            value: v.to_le_bytes().to_vec(),
        }
    }

    fn long(tag: u16, v: u32) -> Self {
        Self {
            tag,
            kind: LONG,
            count: 1,
            value: v.to_le_bytes().to_vec(),
        }
    }

    fn dpi(tag: u16, dpi: f64) -> Self {
        let mut value = ((dpi * 100.0).round() as u32).to_le_bytes().to_vec();
        value.extend(100u32.to_le_bytes());
        Self {
            tag,
            kind: RATIONAL,
            count: 1,
            value,
        }
    }
}

/// Reads the TIFF structure that EXIF blocks and TIFF files share.
struct Reader<'a> {
    data: &'a [u8],
    big_endian: bool,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Option<Self> {
        let big_endian = match data.get(..4)? {
            b"II*\0" => false,
            b"MM\0*" => true,
            _ => return None,
        };
        Some(Self { data, big_endian })
    }

    fn u16(&self, at: usize) -> Option<u16> {
        let b = self.data.get(at..at.checked_add(2)?)?.try_into().ok()?;
        Some(if self.big_endian {
            u16::from_be_bytes(b)
        } else {
            u16::from_le_bytes(b)
        })
    }

    fn u32(&self, at: usize) -> Option<u32> {
        let b = self.data.get(at..at.checked_add(4)?)?.try_into().ok()?;
        Some(if self.big_endian {
            u32::from_be_bytes(b)
        } else {
            u32::from_le_bytes(b)
        })
    }

    /// The tags `keep` accepts of the directory at `at`; damaged ones are left out.
    fn directory(&self, at: usize, keep: impl Fn(u16) -> bool) -> Vec<Entry> {
        let n = self.u16(at).unwrap_or(0) as usize;
        (0..n)
            .filter_map(|i| {
                let e = at + 2 + 12 * i;
                let tag = self.u16(e)?;
                keep(tag).then(|| self.entry(e, tag)).flatten()
            })
            .collect()
    }

    fn entry(&self, e: usize, tag: u16) -> Option<Entry> {
        let kind = self.u16(e + 2)?;
        let count = self.u32(e + 4)?;
        // Size of a value, and of the numbers in it.
        let (size, number) = match kind {
            1 | 2 | 6 | 7 => (1, 1),
            3 | 8 => (2, 2),
            4 | 9 | 11 => (4, 4),
            5 | 10 => (8, 4),
            12 => (8, 8),
            _ => return None,
        };
        let len = size * count as usize;
        let at = if len <= 4 {
            e + 8
        } else {
            self.u32(e + 8)? as usize
        };
        let mut value = self.data.get(at..at.checked_add(len)?)?.to_vec();
        if self.big_endian {
            value.chunks_exact_mut(number).for_each(<[u8]>::reverse);
            // UTF-16 text in the byte order of the block, inside a value declared as bytes.
            if tag == USER_COMMENT && value.starts_with(b"UNICODE\0") {
                value[8..].chunks_exact_mut(2).for_each(<[u8]>::reverse);
            }
        }
        Some(Entry {
            tag,
            kind,
            count,
            value,
        })
    }

    /// Follow a pointer to a sub-directory.
    fn sub(&self, parent: usize, tag: u16) -> Option<usize> {
        let e = self.directory(parent, |t| t == tag).pop()?;
        Some(u32::from_le_bytes(e.value.try_into().ok()?) as usize)
    }
}

/// Append a directory and its values to `out`; returns its offset.
fn write_directory(out: &mut Vec<u8>, mut entries: Vec<Entry>) -> u32 {
    entries.sort_by_key(|e| e.tag);
    entries.dedup_by_key(|e| e.tag);
    if out.len() % 2 == 1 {
        out.push(0);
    }
    let start = out.len();
    let mut values = Vec::new();
    let values_at = start + 2 + 12 * entries.len() + 4;
    out.extend((entries.len() as u16).to_le_bytes());
    for e in &entries {
        out.extend(e.tag.to_le_bytes());
        out.extend(e.kind.to_le_bytes());
        out.extend(e.count.to_le_bytes());
        if e.value.len() <= 4 {
            let mut inline = e.value.clone();
            inline.resize(4, 0);
            out.extend(inline);
        } else {
            out.extend(((values_at + values.len()) as u32).to_le_bytes());
            values.extend(&e.value);
            if values.len() % 2 == 1 {
                values.push(0);
            }
        }
    }
    out.extend([0; 4]); // no further directory
    out.extend(values);
    start as u32
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Metadata {
    main: Vec<Entry>,
    exif: Vec<Entry>,
    gps: Vec<Entry>,
    /// Says whether colours are Adobe RGB in camera files without a profile.
    interop: Vec<Entry>,
    icc: Option<Vec<u8>>,
}

impl Metadata {
    /// `tiff` is an EXIF block, or a whole TIFF file. `None` if there is nothing to pass on.
    pub fn new(tiff: Option<&[u8]>, icc: Option<Vec<u8>>) -> Option<Self> {
        let mut m = Self {
            icc,
            ..Self::default()
        };
        // Some WebP files repeat JPEG's marker in front of the block.
        let tiff = tiff.map(|t| t.strip_prefix(b"Exif\0\0").unwrap_or(t));
        if let Some(r) = tiff.and_then(Reader::new) {
            let main = r.u32(4).unwrap_or(0) as usize;
            let read = |at: Option<usize>, keep: &dyn Fn(u16) -> bool| {
                let mut d = at.map(|at| r.directory(at, keep)).unwrap_or_default();
                d.retain(|e| e.value.len() <= MAX_VALUE);
                d
            };
            m.main = read(Some(main), &|t| MAIN_TAGS.contains(&t));
            // The `image` crate does not find the profile of greyscale TIFF files.
            if m.icc.is_none() {
                let icc = r.directory(main, |t| t == ICC_PROFILE).pop();
                m.icc = icc.map(|e| e.value);
            }
            let exif = r.sub(main, EXIF_IFD);
            m.exif = read(exif, &|t| !EXIF_DROP.contains(&t));
            m.gps = read(r.sub(main, GPS_IFD), &|_| true);
            m.interop = read(exif.and_then(|e| r.sub(e, INTEROP_IFD)), &|t| t <= 2);
        }
        (m != Self::default()).then_some(m)
    }

    /// Whether it says where the photo was taken.
    pub fn has_location(&self) -> bool {
        !self.gps.is_empty()
    }

    /// Everything but the place. `None` if nothing else is left.
    pub fn without_location(&self) -> Option<Self> {
        let m = Self {
            gps: Vec::new(),
            ..self.clone()
        };
        (m != Self::default()).then_some(m)
    }

    fn has_exif(&self) -> bool {
        !(self.main.is_empty() && self.exif.is_empty() && self.gps.is_empty())
    }

    /// Append all directories to `out`, with `extra` in the main one; returns its offset.
    fn write(&self, out: &mut Vec<u8>, img: &DynamicImage, extra: Vec<Entry>) -> u32 {
        let mut main = extra;
        main.extend(self.main.iter().cloned());
        if !self.exif.is_empty() {
            let mut exif = self.exif.clone();
            exif.push(Entry::long(PIXEL_WIDTH, img.width()));
            exif.push(Entry::long(PIXEL_HEIGHT, img.height()));
            if !self.interop.is_empty() {
                let at = write_directory(out, self.interop.clone());
                exif.push(Entry::long(INTEROP_IFD, at));
            }
            let at = write_directory(out, exif);
            main.push(Entry::long(EXIF_IFD, at));
        }
        if !self.gps.is_empty() {
            let at = write_directory(out, self.gps.clone());
            main.push(Entry::long(GPS_IFD, at));
        }
        write_directory(out, main)
    }

    /// The EXIF block for `img`.
    pub fn exif(&self, img: &DynamicImage, dpi: f64) -> Option<Vec<u8>> {
        if !self.has_exif() {
            return None;
        }
        let mut out = b"II*\0\0\0\0\0".to_vec();
        let about = vec![
            Entry::short(ORIENTATION, 1),
            Entry::dpi(X_RESOLUTION, dpi),
            Entry::dpi(Y_RESOLUTION, dpi),
            Entry::short(RESOLUTION_UNIT, 2),
        ];
        let main = self.write(&mut out, img, about);
        out[4..8].copy_from_slice(&main.to_le_bytes());
        Some(out)
    }

    /// The colour profile, if it fits the image: a profile for RGB is no use for one that has
    /// become greyscale, nor is a CMYK one, whose pixels are converted on opening.
    pub fn icc(&self, img: &DynamicImage) -> Option<&[u8]> {
        let space: &[u8] = if img.color().has_color() {
            b"RGB "
        } else {
            b"GRAY"
        };
        let icc = self.icc.as_deref()?;
        (icc.len() > 128 && &icc[16..20] == space).then_some(icc)
    }

    /// Add everything to an encoded single-page TIFF file of `img`. The file is returned as it
    /// is if that is not possible (it is not a little-endian classic TIFF).
    pub fn add_to_tiff(&self, mut file: Vec<u8>, img: &DynamicImage) -> Vec<u8> {
        let mut entries = match Reader::new(&file) {
            Some(r) if !r.big_endian => match r.u32(4) {
                Some(at) => r.directory(at as usize, |_| true),
                None => return file,
            },
            _ => return file,
        };
        if let Some(icc) = self.icc(img) {
            entries.push(Entry {
                tag: ICC_PROFILE,
                kind: UNDEFINED,
                count: icc.len() as u32,
                value: icc.to_vec(),
            });
        }
        // A new main directory at the end replaces the old one; the pixels stay in place.
        let main = self.write(&mut file, img, entries);
        file[4..8].copy_from_slice(&main.to_le_bytes());
        file
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    fn text(tag: u16, s: &str) -> Entry {
        let value = [s.as_bytes(), b"\0"].concat();
        Entry {
            tag,
            kind: 2,
            count: value.len() as u32,
            value,
        }
    }

    pub(crate) const DATE: &str = "1987:06:21 14:30:00";
    pub(crate) const SECRET: &[u8] = b"thumbnail of the uncropped picture";

    /// A camera-like EXIF block: rotated, with a maker note and a thumbnail to get rid of.
    pub(crate) fn camera_exif() -> Vec<u8> {
        let secret = |tag| Entry {
            tag,
            kind: UNDEFINED,
            count: SECRET.len() as u32,
            value: SECRET.to_vec(),
        };
        let mut out = b"II*\0\0\0\0\0".to_vec();
        let exif = vec![
            text(0x9003, DATE),
            secret(0x927C),
            Entry::long(PIXEL_WIDTH, 4000),
            Entry::long(PIXEL_HEIGHT, 3000),
        ];
        let exif = write_directory(&mut out, exif);
        let gps = write_directory(&mut out, vec![text(1, "N")]);
        let thumbnail = write_directory(&mut out, vec![secret(0x0201)]);
        let main = vec![
            text(0x010F, "Canon"),
            Entry::short(ORIENTATION, 6),
            Entry::long(EXIF_IFD, exif),
            Entry::long(GPS_IFD, gps),
        ];
        let n = main.len();
        let main = write_directory(&mut out, main);
        let next = main as usize + 2 + 12 * n;
        out[next..next + 4].copy_from_slice(&thumbnail.to_le_bytes());
        out[4..8].copy_from_slice(&main.to_le_bytes());
        out
    }

    /// Just enough of a colour profile: the header names its colour space.
    pub(crate) fn icc(space: &[u8; 4]) -> Vec<u8> {
        let mut p = vec![7u8; 200];
        p[16..20].copy_from_slice(space);
        p
    }

    pub(crate) fn contains(hay: &[u8], needle: &[u8]) -> bool {
        hay.windows(needle.len()).any(|w| w == needle)
    }

    #[test]
    fn block_describes_the_new_image() {
        let img = DynamicImage::new_rgb8(40, 30);
        let source = camera_exif();
        assert!(contains(&source, SECRET));
        let m = Metadata::new(Some(&source), None).unwrap();
        let out = m.exif(&img, 300.0).unwrap();
        assert!(!contains(&out, SECRET), "maker note or thumbnail kept");
        let r = Reader::new(&out).unwrap();
        let main = r.u32(4).unwrap() as usize;
        let all = r.directory(main, |_| true);
        let get = |d: &[Entry], tag| d.iter().find(|e| e.tag == tag).cloned();
        assert_eq!(get(&all, 0x010F), Some(text(0x010F, "Canon")));
        assert_eq!(get(&all, ORIENTATION), Some(Entry::short(ORIENTATION, 1)));
        assert_eq!(
            get(&all, X_RESOLUTION),
            Some(Entry::dpi(X_RESOLUTION, 300.0))
        );
        let exif = r.directory(r.sub(main, EXIF_IFD).unwrap(), |_| true);
        assert_eq!(get(&exif, 0x9003), Some(text(0x9003, DATE)));
        assert_eq!(get(&exif, PIXEL_WIDTH), Some(Entry::long(PIXEL_WIDTH, 40)));
        assert_eq!(
            r.directory(r.sub(main, GPS_IFD).unwrap(), |_| true).len(),
            1
        );
        // Nothing gets lost the second time round.
        assert_eq!(Metadata::new(Some(&out), None).unwrap(), m);
    }

    #[test]
    fn location_can_be_removed() {
        let m = Metadata::new(Some(&camera_exif()), None).unwrap();
        assert!(m.has_location());
        let m = m.without_location().unwrap();
        let out = m.exif(&DynamicImage::new_rgb8(4, 4), 300.0).unwrap();
        let back = Metadata::new(Some(&out), None).unwrap();
        assert!(!back.has_location() && !back.exif.is_empty());
        let r = Reader::new(&out).unwrap();
        assert_eq!(r.sub(r.u32(4).unwrap() as usize, GPS_IFD), None);
        let only_place = Metadata {
            gps: vec![text(1, "N")],
            ..Default::default()
        };
        assert_eq!(only_place.without_location(), None);
    }

    #[test]
    fn big_endian_blocks_are_converted() {
        // MM, one directory: orientation-like short 0x4746 = 5, and a rational in EXIF.
        let mut b = b"MM\0*\0\0\0\x08".to_vec();
        b.extend([0, 2]);
        b.extend([0x47, 0x46, 0, 3, 0, 0, 0, 1, 0, 5, 0, 0]);
        b.extend([0x87, 0x69, 0, 4, 0, 0, 0, 1, 0, 0, 0, 38]);
        b.extend([0; 4]);
        assert_eq!(b.len(), 38);
        b.extend([0, 1]);
        b.extend([0x82, 0x9A, 0, 5, 0, 0, 0, 1, 0, 0, 0, 56]);
        b.extend([0; 4]);
        b.extend([0, 0, 0, 1, 0, 0, 0, 125]);
        let m = Metadata::new(Some(&b), None).unwrap();
        assert_eq!(m.main, [Entry::short(0x4746, 5)]);
        assert_eq!(m.exif[0].value, [1, 0, 0, 0, 125, 0, 0, 0]);
    }

    #[test]
    fn damaged_blocks_do_no_harm() {
        let good = camera_exif();
        for n in 0..good.len() {
            Metadata::new(Some(&good[..n]), None);
            for v in [0, 0x7F, 0xFF] {
                let mut bad = good.clone();
                bad[n] = v;
                if let Some(m) = Metadata::new(Some(&bad), None) {
                    m.exif(&DynamicImage::new_rgb8(2, 2), 300.0);
                }
            }
        }
        assert_eq!(Metadata::new(Some(b"nonsense"), None), None);
    }

    #[test]
    fn profile_must_match_the_pixels() {
        let (rgb, grey) = (DynamicImage::new_rgb8(2, 2), DynamicImage::new_luma16(2, 2));
        let m = Metadata::new(None, Some(icc(b"RGB "))).unwrap();
        assert!(m.icc(&rgb).is_some() && m.icc(&grey).is_none());
        let m = Metadata::new(None, Some(icc(b"GRAY"))).unwrap();
        assert!(m.icc(&rgb).is_none() && m.icc(&grey).is_some());
        let m = Metadata::new(None, Some(icc(b"CMYK"))).unwrap();
        assert!(m.icc(&rgb).is_none() && m.icc(&grey).is_none());
    }
}
