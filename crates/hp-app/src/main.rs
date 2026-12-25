//! HyperScan desktop application.

mod editor;
mod settings;
mod tile;
mod trash;
mod update;
mod window;
mod worker;

use editor::{CropBox, Editor, rotate_handle};
use hp_core::color::ColorPreset;
use hp_core::document::{DocColorMode, DocParams};
use hp_core::export::{ExportOptions, ImageFormat};
use hp_core::metadata::Metadata;
use hp_core::open::{EXTENSIONS, open_image};
use hp_core::pdf::TextWord;
use hp_core::pipeline::{
    Enhancer, Naming, PhotoOutput, PhotoRegion, Stamp, extract_photos_with, reserve_path, save_all,
};
use hp_core::restore::DustLevel;
use hp_core::{
    BackgroundHint, DetectParams, DetectReport, Point, RotatedRect, ScanGeometry, crop,
    detect_photos,
};
use hp_scan::{Capabilities, ColorMode, DeviceInfo, ScanResult, ScanSettings, is_feeder_source};
use image::DynamicImage;
use settings::{Mode, PhotoColor, Settings};
use slint::{
    ComponentHandle, Image, Model, ModelRc, Rgb8Pixel, SharedPixelBuffer, SharedString, VecModel,
};
use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tile::Area;
use worker::{Command, Event, Purpose, Worker};

slint::include_modules!();

const BACKGROUNDS: [(&str, BackgroundHint); 3] = [
    ("Auto-detect", BackgroundHint::Auto),
    ("Black sheet (best)", BackgroundHint::Dark),
    ("White lid", BackgroundHint::Light),
];
const PHOTO_COLORS: [(&str, PhotoColor); 2] = [
    ("Colour", PhotoColor::Color),
    ("Greyscale", PhotoColor::Gray),
];
/// Margin added around the photos when scanning only part of the bed (mm).
const AREA_MARGIN_MM: f64 = 4.0;
/// Distance of the rotation handle from its box on a scanner bed (mm).
const HANDLE_OFFSET_MM: f64 = 8.0;
/// Longest side of the image shown on the canvas.
const DISPLAY_MAX: u32 = 1800;

/// What the canvas shows: a preview scan, or an image file opened in its place.
struct Preview {
    image: Arc<DynamicImage>,
    geo: ScanGeometry,
    /// `image` reduced for display, and displayed pixels per image pixel.
    display: SharedPixelBuffer<Rgb8Pixel>,
    display_scale: f64,
    /// Set for an opened file: its crops are cut from `image` itself, without scanning.
    file: Option<OpenFile>,
}

#[derive(Clone)]
struct OpenFile {
    /// File name without extension, the `{name}` of its crops.
    stem: String,
    /// Resolution stored in the file, passed on to its crops.
    dpi: Option<f64>,
    /// Date taken, colour profile and so on, passed on too.
    metadata: Option<Arc<Metadata>>,
}

/// The part of the canvas image on screen.
#[derive(Clone, Copy)]
struct View {
    /// Magnification relative to the whole image fitting the canvas.
    zoom: f64,
    /// In displayed preview pixels; can reach beyond the image.
    area: Area,
    /// Screen pixels per displayed preview pixel.
    density: f64,
}

/// Share of the visible area added around a tile, so that small pans stay sharp.
const TILE_MARGIN: f64 = 0.15;

/// A cleaned-up page waiting for the PDF.
struct PdfPage {
    /// The same as in its [`ResultEntry`].
    id: u64,
    /// Image, OCR words, dpi.
    content: (DynamicImage, Vec<TextWord>, f64),
}

struct ResultEntry {
    path: PathBuf,
    thumb: SharedPixelBuffer<Rgb8Pixel>,
    dpi: f64,
    /// OCR text was saved beside it, as `.txt`.
    has_text: bool,
    /// Set while it is a page not saved in a PDF yet; `path` is empty then.
    page: Option<u64>,
}

fn result_item(r: &ResultEntry) -> ResultItem {
    ResultItem {
        image: Image::from_rgb8(r.thumb.clone()),
        label: r
            .path
            .file_name()
            .map(|f| f.to_string_lossy().to_string())
            .unwrap_or_else(|| "unsaved page".into())
            .into(),
        path: r.path.to_string_lossy().to_string().into(),
        can_rotate: r.page.is_some() || rotatable_format(&r.path).is_some(),
    }
}

/// The format of a saved picture that can be rotated: the app can read it back, and it is not a
/// PDF, which may hold several pages.
fn rotatable_format(path: &Path) -> Option<ImageFormat> {
    path.extension()
        .and_then(|e| e.to_str())
        .and_then(ImageFormat::from_extension)
        .filter(|f| !matches!(f, ImageFormat::Pdf | ImageFormat::JpegXl))
}

/// Turn a page a quarter clockwise, with the text recognised on it.
fn rotate_page(img: &mut DynamicImage, words: &mut [TextWord]) {
    let h = img.height() as f32;
    *img = img.rotate90();
    for w in words {
        (w.x, w.y, w.w, w.h) = (h - w.y - w.h, w.x, w.h, w.w);
    }
}

/// Neural models, loaded when first needed and kept. Loading takes seconds: not on the UI
/// thread.
#[derive(Default)]
struct Models {
    ocr: Mutex<Option<Arc<hp_ocr::Ocr>>>,
    ml: Mutex<Option<Arc<hp_ml::MlEnhancer>>>,
}

impl Models {
    /// The AI models for filling damage and colourising, those of them that are asked for.
    fn ml(&self, fill: bool, colorize: bool) -> Option<Arc<hp_ml::MlEnhancer>> {
        if !fill && !colorize {
            return None;
        }
        let mut ml = self.ml.lock().unwrap_or_else(|e| e.into_inner());
        let have = ml
            .as_ref()
            .map(|m| (m.inpainter.is_some(), m.colorizer.is_some()));
        if have.is_none_or(|(f, c)| (fill && !f) || (colorize && !c)) {
            *ml = Some(Arc::new(hp_ml::MlEnhancer::load(fill, colorize)));
        }
        ml.clone()
    }

    fn ocr(&self) -> Option<Arc<hp_ocr::Ocr>> {
        let mut ocr = self.ocr.lock().unwrap_or_else(|e| e.into_inner());
        if ocr.is_none() {
            match hp_ocr::Ocr::load_default() {
                Ok(o) => *ocr = Some(Arc::new(o)),
                Err(e) => log::warn!("OCR unavailable: {e}"),
            }
        }
        ocr.clone()
    }

    /// Load the AI models again when they are next needed (new ones were downloaded).
    fn forget_ml(&self) {
        *self.ml.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }
}

type Job = Box<dyn FnOnce() + Send>;

/// Runs jobs in the background one after the other, in the order they came.
struct Queue(std::sync::mpsc::Sender<Job>);

impl Queue {
    fn new(name: &str) -> Self {
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        std::thread::Builder::new()
            .name(name.into())
            .spawn(move || {
                for job in rx {
                    // A picture that makes one job panic must not stop the ones after it.
                    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job));
                }
            })
            .expect("spawn background thread");
        Self(tx)
    }

    fn run(&self, job: impl FnOnce() + Send + 'static) {
        let _ = self.0.send(Box::new(job));
    }
}

struct App {
    ui: slint::Weak<MainWindow>,
    settings: Settings,
    worker: Worker,
    devices: Vec<DeviceInfo>,
    caps: Capabilities,
    preview: Option<Preview>,
    view: View,
    /// Renders the tile once the view has come to rest.
    tile_timer: slint::Timer,
    /// Counts views, to drop tiles that are finished too late.
    tile_id: u64,
    editor: Editor,
    results: Vec<ResultEntry>,
    pages: Vec<PdfPage>,
    models: Arc<Models>,
    busy: bool,
    /// Boxes and mode captured when a final scan was started.
    scan_boxes: Vec<CropBox>,
    scan_mode: Mode,
    /// Photos are being looked for on the preview.
    detecting: bool,
    /// Pages are cleaned up one by one, so that they keep the order of the feeder.
    page_queue: Queue,
    /// Pages in it, and whether to save the PDF once they are done.
    pages_in_work: usize,
    save_when_done: bool,
    next_page: u64,
    /// Changes to saved files (rotating, deleting), in the order they were asked for.
    file_queue: Queue,
}

thread_local! {
    static APP: RefCell<Option<App>> = const { RefCell::new(None) };
}

fn with_app<R>(f: impl FnOnce(&mut App) -> R) -> Option<R> {
    APP.with(|a| a.borrow_mut().as_mut().map(f))
}

/// Run `f` on the UI thread with the app state.
fn post(f: impl FnOnce(&mut App) + Send + 'static) {
    let _ = slint::invoke_from_event_loop(move || {
        with_app(f);
    });
}

fn stamp() -> Stamp {
    let now = chrono::Local::now();
    Stamp {
        date: now.format("%Y-%m-%d").to_string(),
        time: now.format("%H%M%S").to_string(),
    }
}

fn thumb(img: &DynamicImage) -> SharedPixelBuffer<Rgb8Pixel> {
    let t = img.thumbnail(256, 192).to_rgb8();
    SharedPixelBuffer::clone_from_slice(t.as_raw(), t.width(), t.height())
}

fn to_buffer(img: &DynamicImage, max: u32) -> (SharedPixelBuffer<Rgb8Pixel>, f64) {
    let scale = (max as f64 / img.width().max(img.height()) as f64).min(1.0);
    let small = if scale < 1.0 {
        img.resize(
            (img.width() as f64 * scale) as u32,
            (img.height() as f64 * scale) as u32,
            image::imageops::FilterType::Triangle,
        )
    } else {
        img.clone()
    };
    let rgb = small.to_rgb8();
    let s = rgb.width() as f64 / img.width() as f64;
    (
        SharedPixelBuffer::clone_from_slice(rgb.as_raw(), rgb.width(), rgb.height()),
        s,
    )
}

/// A rendered tile for the UI. `k` is displayed preview pixels per image pixel.
fn tile_ui(tile: Option<(SharedPixelBuffer<Rgb8Pixel>, Area)>, k: f64) -> Tile {
    let Some((buf, area)) = tile else {
        return Tile::default();
    };
    let a = area.scaled(k);
    Tile {
        image: Image::from_rgb8(buf),
        x: a.x as f32,
        y: a.y as f32,
        w: a.w as f32,
        h: a.h as f32,
    }
}

/// The update check (see `update.rs`). The returned timer keeps an app left open checking.
fn start_update_check(ui: &MainWindow) -> Option<slint::Timer> {
    let dir = dirs::config_dir()?.join("hyperscan");
    let watch = Rc::new(RefCell::new(update::Watch::new(
        dir.join("update.json"),
        "singularity098/hyperscan",
        "HyperScan",
        env!("CARGO_PKG_VERSION"),
    )));
    let show = {
        let ui = ui.as_weak();
        let watch = watch.clone();
        Rc::new(move || {
            let Some(ui) = ui.upgrade() else { return };
            let shown = watch.borrow_mut().shown();
            ui.set_update_check(shown.check);
            ui.set_update_status(shown.status.clone().into());
            ui.set_update_newer(shown.newer);
            ui.set_update_dev(shown.dev);
            ui.set_update_notice(shown.notice.into());
        })
    };
    ui.on_set_update_check({
        let (watch, show) = (watch.clone(), show.clone());
        move |on| {
            watch.borrow_mut().set_enabled(on);
            show();
        }
    });
    ui.on_set_update_dev({
        let (watch, show) = (watch.clone(), show.clone());
        move |dev| {
            watch.borrow_mut().set_dev(dev);
            show();
        }
    });
    ui.on_check_update_now({
        let (watch, show) = (watch.clone(), show.clone());
        move || {
            watch.borrow_mut().check_now();
            show();
        }
    });
    ui.on_open_update({
        let watch = watch.clone();
        move || open_path(Path::new(&watch.borrow().page_url()))
    });
    ui.on_dismiss_update({
        let (watch, show) = (watch.clone(), show.clone());
        move || {
            watch.borrow_mut().dismiss();
            show();
        }
    });
    show();
    let timer = slint::Timer::default();
    timer.start(
        slint::TimerMode::Repeated,
        Duration::from_millis(500),
        move || {
            if watch.borrow_mut().tick() {
                show();
            }
        },
    );
    Some(timer)
}

fn open_path(p: &Path) {
    match std::process::Command::new("xdg-open").arg(p).spawn() {
        // Wait for it somewhere, or it stays around as a zombie process.
        Ok(mut child) => {
            std::thread::spawn(move || child.wait());
        }
        Err(e) => log::warn!("xdg-open failed: {e}"),
    }
}

fn strings(v: impl IntoIterator<Item = String>) -> ModelRc<SharedString> {
    ModelRc::new(VecModel::from(
        v.into_iter().map(SharedString::from).collect::<Vec<_>>(),
    ))
}

fn nearest_index(list: &[f64], want: f64) -> i32 {
    list.iter()
        .enumerate()
        .min_by(|a, b| (a.1 - want).abs().total_cmp(&(b.1 - want).abs()))
        .map(|(i, _)| i as i32)
        .unwrap_or(0)
}

impl App {
    fn ui(&self) -> MainWindow {
        self.ui.upgrade().expect("window alive")
    }

    fn set_status(&self, s: impl Into<SharedString>) {
        self.ui().set_status(s.into());
    }

    fn set_busy(&mut self, busy: bool) {
        self.busy = busy;
        let ui = self.ui();
        ui.set_busy(busy);
        // Only a scan can be cancelled; whoever starts one says so.
        ui.set_scanning(false);
        if !busy {
            ui.set_progress(0.0);
        }
    }

    fn mode(&self) -> Mode {
        self.settings.mode
    }

    // ---------------------------------------------------------------- settings <-> UI --
    fn push_settings(&self) {
        let ui = self.ui();
        let s = &self.settings;
        ui.set_mode(if s.mode == Mode::Photos { 0 } else { 1 });
        ui.set_color_modes(strings(PHOTO_COLORS.iter().map(|c| c.0.to_string())));
        ui.set_color_mode_index(
            PHOTO_COLORS
                .iter()
                .position(|c| c.1 == s.photo_color)
                .unwrap_or(0) as i32,
        );
        ui.set_backgrounds(strings(BACKGROUNDS.iter().map(|b| b.0.to_string())));
        ui.set_background_index(
            BACKGROUNDS
                .iter()
                .position(|b| b.1 == s.background)
                .unwrap_or(0) as i32,
        );
        ui.set_auto_detect(s.auto_detect);
        ui.set_color_presets(strings(
            ColorPreset::ALL.iter().map(|p| p.label().to_string()),
        ));
        ui.set_color_preset_index(
            ColorPreset::ALL
                .iter()
                .position(|p| *p == s.color_preset)
                .unwrap_or(0) as i32,
        );
        ui.set_dust_levels(strings(
            DustLevel::ALL.iter().map(|l| l.label().to_string()),
        ));
        ui.set_dust_index(
            DustLevel::ALL
                .iter()
                .position(|l| *l == s.dust)
                .unwrap_or(0) as i32,
        );
        ui.set_ai_fill(s.ai_fill);
        ui.set_colorize(s.colorize);
        ui.set_deskew(s.deskew);
        ui.set_whiten(s.whiten);
        ui.set_doc_modes(strings(
            DocColorMode::ALL.iter().map(|m| m.label().to_string()),
        ));
        ui.set_doc_mode_index(
            DocColorMode::ALL
                .iter()
                .position(|m| *m == s.doc_mode)
                .unwrap_or(0) as i32,
        );
        ui.set_ocr(s.ocr);
        ui.set_output_dir(s.output_dir.to_string_lossy().to_string().into());
        ui.set_formats(strings(
            ImageFormat::ALL.iter().map(|f| f.label().to_string()),
        ));
        ui.set_photo_format_index(
            ImageFormat::ALL
                .iter()
                .position(|f| *f == s.photo_format)
                .unwrap_or(0) as i32,
        );
        ui.set_doc_format_index(
            ImageFormat::ALL
                .iter()
                .position(|f| *f == s.doc_format)
                .unwrap_or(0) as i32,
        );
        ui.set_jpeg_quality(s.jpeg_quality as f32);
        ui.set_high_bit_depth(s.high_bit_depth);
        ui.set_magnifier(s.magnifier);
        ui.set_loupe_zoom(s.loupe_zoom.clamp(2.0, 16.0) as f32);
        ui.set_name_pattern(s.name_pattern.clone().into());
        ui.set_strip_location(s.strip_location);
        self.push_caps();
    }

    fn push_caps(&self) {
        let ui = self.ui();
        let res = &self.caps.resolutions;
        ui.set_resolutions(strings(res.iter().map(|r| format!("{r:.0} dpi"))));
        ui.set_photo_res_index(nearest_index(res, self.settings.photo_dpi));
        ui.set_doc_res_index(nearest_index(res, self.settings.doc_dpi));
        ui.set_sources(strings(self.caps.sources.clone()));
        ui.set_source_index(
            self.caps
                .sources
                .iter()
                .position(|s| *s == self.settings.source)
                .unwrap_or(0) as i32,
        );
    }

    fn pull_settings(&mut self) {
        let ui = self.ui();
        let s = &mut self.settings;
        let old_mode = s.mode;
        s.mode = if ui.get_mode() == 0 {
            Mode::Photos
        } else {
            Mode::Documents
        };
        let res = &self.caps.resolutions;
        if let Some(r) = res.get(ui.get_photo_res_index() as usize) {
            s.photo_dpi = *r;
        }
        if let Some(r) = res.get(ui.get_doc_res_index() as usize) {
            s.doc_dpi = *r;
        }
        s.photo_color = PHOTO_COLORS
            .get(ui.get_color_mode_index() as usize)
            .map(|c| c.1)
            .unwrap_or_default();
        s.background = BACKGROUNDS
            .get(ui.get_background_index() as usize)
            .map(|b| b.1)
            .unwrap_or_default();
        s.auto_detect = ui.get_auto_detect();
        s.color_preset = ColorPreset::ALL
            .get(ui.get_color_preset_index() as usize)
            .copied()
            .unwrap_or_default();
        s.dust = DustLevel::ALL
            .get(ui.get_dust_index() as usize)
            .copied()
            .unwrap_or_default();
        s.ai_fill = ui.get_ai_fill();
        s.colorize = ui.get_colorize();
        s.deskew = ui.get_deskew();
        s.whiten = ui.get_whiten();
        s.doc_mode = DocColorMode::ALL
            .get(ui.get_doc_mode_index() as usize)
            .copied()
            .unwrap_or_default();
        s.ocr = ui.get_ocr();
        s.output_dir = settings::folder(&ui.get_output_dir());
        s.photo_format = ImageFormat::ALL
            .get(ui.get_photo_format_index() as usize)
            .copied()
            .unwrap_or_default();
        s.doc_format = ImageFormat::ALL
            .get(ui.get_doc_format_index() as usize)
            .copied()
            .unwrap_or(ImageFormat::Pdf);
        s.jpeg_quality = ui.get_jpeg_quality().round().clamp(1.0, 100.0) as u8;
        s.high_bit_depth = ui.get_high_bit_depth();
        s.magnifier = ui.get_magnifier();
        s.loupe_zoom = ui.get_loupe_zoom() as f64;
        s.name_pattern = ui.get_name_pattern().to_string();
        s.strip_location = ui.get_strip_location();
        if let Some(src) = self.caps.sources.get(ui.get_source_index() as usize) {
            s.source = src.clone();
        }
        s.save();
        if old_mode != s.mode {
            self.update_hint();
            self.push_boxes();
        }
    }

    fn update_hint(&self) {
        let hint = match (self.mode(), &self.preview) {
            (_, None) => "",
            (Mode::Photos, Some(_)) => "Drag to add · R rotates output · Del removes · Wheel zooms",
            (Mode::Documents, Some(p)) if p.file.is_some() => "Drag to crop the page",
            (Mode::Documents, Some(_)) => "Drag to limit the scan area",
        };
        self.ui().set_hint(hint.into());
    }

    // ---------------------------------------------------------------- devices --
    fn on_devices(&mut self, list: Vec<DeviceInfo>, warning: Option<String>) {
        self.devices = list;
        let ui = self.ui();
        ui.set_devices(strings(self.devices.iter().map(|d| d.label())));
        if let Some(w) = warning {
            self.set_status(format!("SANE: {w}"));
        }
        if self.devices.is_empty() {
            self.set_status("No scanners found. Check the cable and press ⟳.");
            return;
        }
        let idx = self
            .devices
            .iter()
            .position(|d| d.name == self.settings.device)
            .unwrap_or(0);
        ui.set_device_index(idx as i32);
        self.open_device(idx);
    }

    fn open_device(&mut self, idx: usize) {
        let Some(d) = self.devices.get(idx).cloned() else {
            return;
        };
        self.set_status(format!("Opening {}…", d.label()));
        self.set_busy(true);
        self.worker.send(Command::Open(d.name.clone()));
    }

    fn on_opened(&mut self, name: String, caps: Capabilities) {
        self.set_busy(false);
        self.settings.device = name.clone();
        self.settings.save();
        if self.settings.source.is_empty() || !caps.sources.contains(&self.settings.source) {
            self.settings.source = caps.sources.first().cloned().unwrap_or_default();
        }
        self.caps = caps;
        self.push_caps();
        let label = self
            .devices
            .iter()
            .find(|d| d.name == name)
            .map(|d| d.label())
            .unwrap_or(name);
        self.set_status(format!("{label} ready"));
    }

    // ---------------------------------------------------------------- boxes --
    fn mm_to_display(&self, p: Point) -> Point {
        let Some(pv) = &self.preview else { return p };
        let ppm = pv.geo.px_per_mm() * pv.display_scale;
        Point::new(
            (p.x - pv.geo.origin_mm.0) * ppm,
            (p.y - pv.geo.origin_mm.1) * ppm,
        )
    }

    fn display_to_mm(&self, x: f64, y: f64) -> Point {
        let Some(pv) = &self.preview else {
            return Point::new(x, y);
        };
        let ppm = pv.geo.px_per_mm() * pv.display_scale;
        Point::new(x / ppm + pv.geo.origin_mm.0, y / ppm + pv.geo.origin_mm.1)
    }

    fn display_ppm(&self) -> f64 {
        self.preview
            .as_ref()
            .map(|pv| pv.geo.px_per_mm() * pv.display_scale)
            .unwrap_or(1.0)
    }

    /// Distance of the rotation handle from its box (mm). An opened image can have any
    /// physical size, so there it is the same share of the image as on an A4 bed. Zooming in
    /// keeps the distance on screen.
    fn handle_offset(&self) -> f64 {
        let offset = match &self.preview {
            Some(pv) if pv.file.is_some() => {
                let side = pv.image.width().max(pv.image.height()) as f64;
                HANDLE_OFFSET_MM / 297.0 * side / pv.geo.px_per_mm()
            }
            _ => HANDLE_OFFSET_MM,
        };
        offset / self.view.zoom
    }

    fn opened_file(&self) -> Option<&OpenFile> {
        self.preview.as_ref()?.file.as_ref()
    }

    fn on_view(&mut self, view: View) {
        let zoomed = view.zoom != self.view.zoom;
        self.view = view;
        if zoomed {
            self.push_boxes(); // the rotation handle moves
        }
        self.schedule_tile();
    }

    /// Sharpen the canvas once the view has not changed for a moment.
    fn schedule_tile(&mut self) {
        self.tile_id += 1;
        self.tile_timer.start(
            slint::TimerMode::SingleShot,
            Duration::from_millis(80),
            || {
                with_app(|a| a.render_tile());
            },
        );
    }

    fn render_tile(&mut self) {
        let Some(pv) = &self.preview else { return };
        let View { area, density, .. } = self.view;
        let k = pv.display_scale;
        if k >= 1.0 || density <= 1.0 {
            // The reduced copy has all the pixels the screen can show.
            self.ui().set_tile(Tile::default());
            return;
        }
        let (img, id) = (pv.image.clone(), self.tile_id);
        std::thread::spawn(move || {
            let area = area.grown(TILE_MARGIN).scaled(1.0 / k);
            let tile = tile::render(&img, area, density * k);
            post(move |app| {
                if app.tile_id == id {
                    app.ui().set_tile(tile_ui(tile, k));
                }
            });
        });
    }

    fn on_loupe(&self, x: f64, y: f64, reach: f64, density: f64) {
        let Some(pv) = &self.preview else { return };
        let k = pv.display_scale;
        if k >= 1.0 {
            return;
        }
        let area = Area {
            x: x - reach,
            y: y - reach,
            w: 2.0 * reach,
            h: 2.0 * reach,
        };
        let area = area.grown(TILE_MARGIN).scaled(1.0 / k);
        let tile = tile::render(&pv.image, area, density * k);
        self.ui().set_loupe_tile(tile_ui(tile, k));
    }

    /// Show `self.preview` (or the empty bed) on the canvas.
    fn push_preview(&mut self) {
        let ui = self.ui();
        ui.set_tile(Tile::default());
        ui.set_loupe_tile(Tile::default());
        self.schedule_tile();
        ui.set_file_open(self.opened_file().is_some());
        ui.set_file_has_location(
            self.opened_file()
                .and_then(|f| f.metadata.as_ref())
                .is_some_and(|m| m.has_location()),
        );
        match &self.preview {
            Some(pv) => {
                ui.set_preview_width(pv.display.width() as f32);
                ui.set_preview_height(pv.display.height() as f32);
                ui.set_preview_scale(pv.display_scale as f32);
                ui.set_preview(Image::from_rgb8(pv.display.clone()));
            }
            None => {
                ui.set_preview_width(0.0);
                ui.set_preview(Image::default());
            }
        }
        self.push_boxes();
        self.update_hint();
    }

    fn push_boxes(&self) {
        let ui = self.ui();
        let handle_offset = self.handle_offset();
        let doc = self.mode() == Mode::Documents;
        let items: Vec<CropBoxUi> = self
            .editor
            .boxes
            .iter()
            .enumerate()
            .map(|(i, b)| {
                let c = b.rect.corners().map(|p| self.mm_to_display(p));
                let h = self.mm_to_display(rotate_handle(&b.rect, handle_offset));
                // Edge that ends up on top of the output after quarter turns:
                // 0 → top (c0-c1), 1 → left (c3-c0), 2 → bottom (c2-c3), 3 → right (c1-c2).
                let (a, z) = match b.quarter_turns.rem_euclid(4) {
                    0 => (c[0], c[1]),
                    1 => (c[3], c[0]),
                    2 => (c[2], c[3]),
                    _ => (c[1], c[2]),
                };
                let centre = self.mm_to_display(Point::new(b.rect.cx, b.rect.cy));
                CropBoxUi {
                    x1: c[0].x as f32,
                    y1: c[0].y as f32,
                    x2: c[1].x as f32,
                    y2: c[1].y as f32,
                    x3: c[2].x as f32,
                    y3: c[2].y as f32,
                    x4: c[3].x as f32,
                    y4: c[3].y as f32,
                    hx: h.x as f32,
                    hy: h.y as f32,
                    tx: centre.x as f32,
                    ty: centre.y as f32,
                    ux: ((a.x + z.x) / 2.0) as f32,
                    uy: ((a.y + z.y) / 2.0) as f32,
                    selected: self.editor.selected == Some(b.id),
                    weak: b.confidence < 0.75,
                    label: if doc {
                        "".into()
                    } else {
                        (i + 1).to_string().into()
                    },
                }
            })
            .collect();
        ui.set_boxes(ModelRc::new(VecModel::from(items)));
        ui.set_has_selection(self.editor.selected.is_some());
    }

    fn detect_params(&self) -> DetectParams {
        DetectParams {
            background: self.settings.background,
            ..Default::default()
        }
    }

    fn detect_on_preview(&mut self) {
        if self.busy && !self.ui().get_scanning() {
            return;
        }
        let Some(pv) = &self.preview else { return };
        let (image, geo, params) = (pv.image.clone(), pv.geo, self.detect_params());
        self.set_busy(true);
        self.set_status("Finding photos…");
        self.detecting = true;
        std::thread::spawn(move || {
            let rep = std::panic::catch_unwind(|| detect_photos(&image, geo, &params));
            post(move |app| {
                app.detecting = false;
                app.set_busy(false);
                let Ok(rep) = rep else {
                    app.set_status("Finding photos failed — drag on the preview to mark them");
                    return;
                };
                app.on_detected(rep);
            });
        });
    }

    fn on_detected(&mut self, rep: DetectReport) {
        let n = rep.photos.len();
        self.editor
            .set_detections(rep.photos.into_iter().map(|d| (d.rect, d.confidence)));
        self.push_boxes();
        let bg = if rep.dark_background { "dark" } else { "light" };
        self.set_status(match n {
            0 => "No photos found — drag on the preview to mark them by hand".to_string(),
            1 => format!("Found 1 photo ({bg} background)"),
            n => format!("Found {n} photos ({bg} background)"),
        });
    }

    // ---------------------------------------------------------------- image files --
    /// Put an image file on the canvas in place of a preview scan.
    fn open_file(&mut self, path: PathBuf) {
        if self.busy {
            return;
        }
        if let Some(d) = path.parent() {
            self.settings.open_dir = d.to_path_buf();
        }
        self.pull_settings();
        let name = path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .to_string();
        self.set_busy(true);
        self.set_status(format!("Opening {name}…"));
        std::thread::spawn(move || {
            let opened = open_image(&path).map(|o| {
                let (display, display_scale) = to_buffer(&o.image, DISPLAY_MAX);
                Preview {
                    geo: o.geometry(),
                    image: Arc::new(o.image),
                    display,
                    display_scale,
                    file: Some(OpenFile {
                        stem: path
                            .file_stem()
                            .unwrap_or_default()
                            .to_string_lossy()
                            .to_string(),
                        dpi: o.dpi,
                        metadata: o.metadata,
                    }),
                }
            });
            post(move |app| {
                app.set_busy(false);
                match opened {
                    Ok(pv) => {
                        let (w, h) = (pv.image.width(), pv.image.height());
                        app.preview = Some(pv);
                        app.editor.clear();
                        app.ui().invoke_zoom_fit();
                        app.push_preview();
                        // No automatic detection here: in an ordinary picture the splitter
                        // finds "photos" that are not there.
                        let more = match app.mode() {
                            Mode::Photos => ", or press Detect photos if it is a scan of several",
                            Mode::Documents => "",
                        };
                        app.set_status(format!("{name} ({w} × {h}): drag to mark a crop{more}"));
                    }
                    Err(e) => app.set_status(format!("Could not open {name}: {e}")),
                }
            });
        });
    }

    fn close_file(&mut self) {
        if self.busy || self.opened_file().is_none() {
            return;
        }
        self.preview = None;
        self.editor.clear();
        self.push_preview();
        self.set_status("Image closed");
    }

    // ---------------------------------------------------------------- scanning --
    fn scan_settings(
        &self,
        dpi: f64,
        mode: ColorMode,
        area: Option<(f64, f64, f64, f64)>,
    ) -> ScanSettings {
        let fmt = if self.mode() == Mode::Photos {
            self.settings.photo_format
        } else {
            self.settings.doc_format
        };
        let depth = (self.settings.high_bit_depth
            && fmt.supports_16bit()
            && self.caps.depths.contains(&16))
        .then_some(16);
        let source = (!self.settings.source.is_empty()).then(|| self.settings.source.clone());
        ScanSettings {
            resolution: dpi,
            mode,
            depth,
            area_mm: area,
            source,
        }
    }

    fn start_preview(&mut self) {
        if self.busy {
            return;
        }
        self.pull_settings();
        // Previews always use the flatbed at low resolution.
        let mut s = self.scan_settings(self.settings.preview_dpi, ColorMode::Color, None);
        s.depth = None;
        if s.source.as_deref().is_some_and(is_feeder_source) {
            s.source = self
                .caps
                .sources
                .iter()
                .find(|x| !is_feeder_source(x))
                .cloned();
        }
        self.set_busy(true);
        self.ui().set_scanning(true);
        self.set_status("Scanning preview…");
        // The scan's frames appear on the canvas as they come in.
        let ui = self.ui();
        ui.invoke_zoom_fit();
        ui.set_tile(Tile::default());
        self.worker.send(Command::Scan {
            settings: s,
            purpose: Purpose::Preview,
            pages: false,
        });
    }

    fn start_final(&mut self) {
        if self.busy {
            return;
        }
        self.pull_settings();
        if self.opened_file().is_some() {
            self.process_file();
            return;
        }
        let bed = self.caps.bed_mm;
        let clamp_area = |x0: f64, y0: f64, x1: f64, y1: f64| {
            let (bw, bh) = bed.unwrap_or((1e4, 1e4));
            let (x0, y0) = (x0.max(0.0), y0.max(0.0));
            let (x1, y1) = (x1.min(bw), y1.min(bh));
            (x0, y0, (x1 - x0).max(1.0), (y1 - y0).max(1.0))
        };
        let bounds = |boxes: &[CropBox], margin: f64| {
            let pts: Vec<Point> = boxes.iter().flat_map(|b| b.rect.corners()).collect();
            let (mut x0, mut y0, mut x1, mut y1) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
            for p in pts {
                x0 = x0.min(p.x);
                y0 = y0.min(p.y);
                x1 = x1.max(p.x);
                y1 = y1.max(p.y);
            }
            clamp_area(x0 - margin, y0 - margin, x1 + margin, y1 + margin)
        };
        let (settings, pages) = match self.mode() {
            Mode::Photos => {
                let area = (!self.editor.boxes.is_empty())
                    .then(|| bounds(&self.editor.boxes, AREA_MARGIN_MM));
                let mode = if self.settings.photo_color == PhotoColor::Gray {
                    ColorMode::Gray
                } else {
                    ColorMode::Color
                };
                self.scan_boxes = self.editor.boxes.clone();
                (
                    self.scan_settings(self.settings.photo_dpi, mode, area),
                    false,
                )
            }
            Mode::Documents => {
                let area = (!self.editor.boxes.is_empty()).then(|| bounds(&self.editor.boxes, 0.0));
                let mode = if self.settings.doc_mode == DocColorMode::Color {
                    ColorMode::Color
                } else {
                    ColorMode::Gray
                };
                let s = self.scan_settings(self.settings.doc_dpi, mode, area);
                let feeder = s.source.as_deref().is_some_and(is_feeder_source);
                (s, feeder)
            }
        };
        self.scan_mode = self.mode();
        self.set_busy(true);
        self.ui().set_scanning(true);
        self.set_status(format!("Scanning at {:.0} dpi…", settings.resolution));
        self.worker.send(Command::Scan {
            settings,
            purpose: Purpose::Final,
            pages,
        });
    }

    fn on_progress(&mut self, fraction: f32, frame: Option<(SharedPixelBuffer<Rgb8Pixel>, f64)>) {
        let ui = self.ui();
        if fraction >= 0.0 {
            ui.set_progress(fraction);
        }
        if let Some((buf, _)) = frame {
            ui.set_preview_width(buf.width() as f32);
            ui.set_preview_height(buf.height() as f32);
            ui.set_preview(Image::from_rgb8(buf));
            ui.set_boxes(ModelRc::default());
        }
    }

    fn on_page(&mut self, r: ScanResult, purpose: Purpose) {
        match purpose {
            Purpose::Preview => {
                let geo = ScanGeometry {
                    dpi: r.dpi,
                    origin_mm: r.origin_mm,
                };
                let (display, display_scale) = to_buffer(&r.image, DISPLAY_MAX);
                self.preview = Some(Preview {
                    image: Arc::new(r.image),
                    geo,
                    display,
                    display_scale,
                    file: None,
                });
                self.editor.clear();
                self.push_preview();
                if self.mode() == Mode::Photos && self.settings.auto_detect {
                    self.detect_on_preview();
                } else {
                    self.set_status("Preview ready — drag to choose an area, or press Scan");
                }
            }
            Purpose::Final => match self.scan_mode {
                Mode::Photos => self.process_photos(r),
                Mode::Documents => {
                    let dpi = r.dpi;
                    self.process_page(dpi, "document".into(), None, false, move || r.image);
                }
            },
        }
    }

    fn process_photos(&mut self, r: ScanResult) {
        let geo = ScanGeometry {
            dpi: r.dpi,
            origin_mm: r.origin_mm,
        };
        let boxes = self.scan_boxes.clone();
        let auto = self.settings.auto_detect;
        let params = self.detect_params();
        self.set_status("Finding edges and saving photos…");
        let img = Arc::new(r.image);
        self.save_photos(img, geo, r.dpi, "photo".into(), None, move |img| {
            // Re-detect on the full-resolution scan to refine edges of untouched boxes.
            if !boxes.is_empty() {
                let rep = detect_photos(img, geo, &params);
                let det: Vec<RotatedRect> = rep.photos.iter().map(|d| d.rect).collect();
                editor::refine_boxes(&boxes, &det)
                    .into_iter()
                    .map(|b| PhotoRegion {
                        rect: b.rect,
                        quarter_turns: b.quarter_turns,
                        exact: false,
                    })
                    .collect()
            } else if auto {
                detect_photos(img, geo, &params)
                    .photos
                    .into_iter()
                    .map(|d| PhotoRegion {
                        rect: d.rect,
                        quarter_turns: 0,
                        exact: false,
                    })
                    .collect()
            } else {
                Vec::new()
            }
        });
    }

    /// Save the crops of an opened image file: what the boxes show, cut from the file's own
    /// pixels. Without boxes, the whole image.
    fn process_file(&mut self) {
        let Some(pv) = &self.preview else { return };
        let Some(mut file) = pv.file.clone() else {
            return;
        };
        if self.settings.strip_location {
            file.metadata = file
                .metadata
                .and_then(|m| m.without_location().map(Arc::new));
        }
        let (img, geo) = (pv.image.clone(), pv.geo);
        let (w, h) = (img.width() as f64, img.height() as f64);
        let mut regions: Vec<PhotoRegion> = self
            .editor
            .boxes
            .iter()
            .filter_map(|b| {
                Some(PhotoRegion {
                    rect: crop::clip_to_image(&img, geo, &b.rect)?,
                    quarter_turns: b.quarter_turns,
                    exact: b.edited,
                })
            })
            .collect();
        if self.editor.boxes.is_empty() {
            let whole = RotatedRect::new(w / 2.0, h / 2.0, w, h, 0.0);
            regions.push(PhotoRegion {
                rect: geo.px_to_mm(&whole),
                quarter_turns: 0,
                exact: true,
            });
        } else if regions.is_empty() {
            self.set_status("The boxes are outside the image");
            return;
        }
        self.set_busy(true);
        match self.mode() {
            Mode::Photos => {
                // A PDF's page size comes from the dpi, so it needs the believable one.
                let dpi = file
                    .dpi
                    .filter(|_| self.settings.photo_format != ImageFormat::Pdf)
                    .unwrap_or(geo.dpi);
                self.set_status("Saving…");
                self.save_photos(img, geo, dpi, file.stem, file.metadata, move |_| regions);
            }
            Mode::Documents => {
                let r = regions.swap_remove(0);
                self.process_page(geo.dpi, file.stem, file.metadata, true, move || {
                    crop::rotate_quarter(&crop::extract(&img, geo, &r.rect, 0.0), r.quarter_turns)
                });
            }
        }
    }

    /// Cut out, enhance and save photos on a background thread. `find_regions` runs there too;
    /// if it returns none, the image is saved as it is. `dpi` is written to the files, `label`
    /// is the `{name}` in their names.
    fn save_photos(
        &mut self,
        img: Arc<DynamicImage>,
        geo: ScanGeometry,
        dpi: f64,
        label: String,
        metadata: Option<Arc<Metadata>>,
        find_regions: impl FnOnce(&DynamicImage) -> Vec<PhotoRegion> + Send + 'static,
    ) {
        let out = PhotoOutput {
            color: self.settings.color_preset,
            inset_mm: self.settings.inset_mm,
            dust: self.settings.dust,
            colorize: self.settings.colorize,
        };
        let models = self.models.clone();
        let fill = self.settings.ai_fill && self.settings.dust != DustLevel::Off;
        let dir = self.settings.output_dir.clone();
        let naming = Naming {
            pattern: self.settings.name_pattern.clone(),
            label,
        };
        let opts = ExportOptions {
            format: self.settings.photo_format,
            jpeg_quality: self.settings.jpeg_quality,
            dpi,
            metadata,
        };
        self.set_busy(true);
        std::thread::spawn(move || {
            let regions = find_regions(&img);
            let photos = if regions.is_empty() {
                vec![DynamicImage::clone(&img)]
            } else {
                let ml = models.ml(fill, out.colorize);
                let enh = ml.as_deref().map(|m| m as &dyn Enhancer);
                extract_photos_with(&img, geo, &regions, &out, enh)
            };
            let saved = save_all(&photos, &dir, &naming, &stamp(), &opts);
            let thumbs: Vec<_> = photos.iter().map(thumb).collect();
            post(move |app| {
                app.set_busy(false);
                match saved {
                    Ok(paths) => {
                        let n = paths.len();
                        let batch: Vec<ResultEntry> = paths
                            .into_iter()
                            .zip(thumbs)
                            .map(|(path, thumb)| ResultEntry {
                                path,
                                thumb,
                                dpi,
                                has_text: false,
                                page: None,
                            })
                            .collect();
                        app.results.splice(0..0, batch);
                        app.push_results();
                        app.set_status(format!(
                            "Saved {n} {} to {}",
                            if n == 1 { "photo" } else { "photos" },
                            dir.display()
                        ));
                    }
                    Err(e) => app.set_status(format!("Saving failed: {e}")),
                }
            });
        });
    }

    /// Clean up a page on a background thread and save it (or queue it for the PDF). `load`
    /// supplies the image there. `idle_after`: this is the whole job, so the app is no longer
    /// busy once it is done (a scan's end is reported by the scanner thread instead).
    fn process_page(
        &mut self,
        dpi: f64,
        label: String,
        metadata: Option<Arc<Metadata>>,
        idle_after: bool,
        load: impl FnOnce() -> DynamicImage + Send + 'static,
    ) {
        let params = DocParams {
            deskew: self.settings.deskew,
            whiten: self.settings.whiten,
            mode: self.settings.doc_mode,
        };
        let (models, want_text) = (self.models.clone(), self.settings.ocr);
        let fmt = self.settings.doc_format;
        let dir = self.settings.output_dir.clone();
        let naming = Naming {
            pattern: self.settings.name_pattern.clone(),
            label,
        };
        let opts = ExportOptions {
            format: fmt,
            jpeg_quality: self.settings.jpeg_quality,
            dpi,
            metadata,
        };
        self.set_status("Cleaning up page…");
        let id = self.next_page;
        self.next_page += 1;
        self.pages_in_work += 1;
        self.page_queue.run(move || {
            // Counts the page as done even if something in here panics.
            let _done = PageDone { idle_after };
            let page = hp_core::document::process(&load(), dpi, &params);
            let ocr = want_text.then(|| models.ocr()).flatten();
            let words = ocr.as_ref().and_then(|o| o.recognize(&page).ok());
            let t = thumb(&page);
            if fmt == ImageFormat::Pdf {
                post(move |app| {
                    app.pages.push(PdfPage {
                        id,
                        content: (page, words.map(|w| w.words).unwrap_or_default(), dpi),
                    });
                    app.ui().set_pending_pages(app.pages.len() as i32);
                    app.results.insert(
                        0,
                        ResultEntry {
                            path: PathBuf::new(),
                            thumb: t,
                            dpi,
                            has_text: false,
                            page: Some(id),
                        },
                    );
                    app.push_results();
                    let more = if idle_after { "add" } else { "scan" };
                    app.set_status(format!(
                        "Page {} added — {more} more or press Save PDF",
                        app.pages.len()
                    ));
                });
            } else {
                let saved = save_all(std::slice::from_ref(&page), &dir, &naming, &stamp(), &opts);
                let mut has_text = false;
                if let (Ok(paths), Some(w)) = (&saved, &words)
                    && let Some(p) = paths.first()
                {
                    has_text = std::fs::write(p.with_extension("txt"), &w.text).is_ok();
                }
                post(move |app| match saved {
                    Ok(paths) => {
                        for p in paths {
                            app.set_status(format!("Saved {}", p.display()));
                            app.results.insert(
                                0,
                                ResultEntry {
                                    path: p,
                                    thumb: t.clone(),
                                    dpi,
                                    has_text,
                                    page: None,
                                },
                            );
                        }
                        app.push_results();
                    }
                    Err(e) => app.set_status(format!("Saving failed: {e}")),
                });
            }
        });
    }

    /// A page is through the queue (saved, added to the pages or failed).
    fn on_page_done(&mut self, idle_after: bool) {
        self.pages_in_work = self.pages_in_work.saturating_sub(1);
        if idle_after {
            self.set_busy(false);
        }
        if self.pages_in_work == 0 && std::mem::take(&mut self.save_when_done) {
            self.save_document();
        }
    }

    fn save_document(&mut self) {
        if self.pages_in_work > 0 {
            self.save_when_done = true;
            self.set_status("The PDF is saved once the last pages are cleaned up…");
            return;
        }
        if self.pages.is_empty() {
            return;
        }
        let pages = std::mem::take(&mut self.pages);
        self.ui().set_pending_pages(0);
        let dir = self.settings.output_dir.clone();
        let naming = Naming {
            pattern: self.settings.name_pattern.clone(),
            label: "document".into(),
        };
        let q = self.settings.jpeg_quality.min(90);
        self.set_busy(true);
        self.set_status("Writing PDF…");
        std::thread::spawn(move || {
            let (ids, pages): (Vec<u64>, Vec<_>) =
                pages.into_iter().map(|p| (p.id, p.content)).unzip();
            let dpi = pages.first().map(|p| p.2).unwrap_or(300.0);
            let res = hp_core::export::pdf_document(
                &pages,
                &ExportOptions {
                    format: ImageFormat::Pdf,
                    jpeg_quality: q,
                    dpi,
                    metadata: None,
                },
                "Scanned document",
            )
            .and_then(|b| {
                let (path, _) = reserve_path(&dir, &naming, &stamp(), "pdf", 1)?;
                hp_core::export::write_atomic(&path, &b).inspect_err(|_| {
                    let _ = std::fs::remove_file(&path);
                })?;
                Ok(path)
            });
            post(move |app| {
                app.set_busy(false);
                match res {
                    Ok(path) => {
                        // Point the page thumbnails at the PDF.
                        for r in &mut app.results {
                            if r.page.is_some_and(|p| ids.contains(&p)) {
                                r.path = path.clone();
                                r.page = None;
                            }
                        }
                        app.push_results();
                        app.set_status(format!("Saved {}", path.display()));
                    }
                    Err(e) => {
                        // Keep the pages (but those deleted meanwhile) for another try.
                        let mut back: Vec<PdfPage> = ids
                            .into_iter()
                            .zip(pages)
                            .map(|(id, content)| PdfPage { id, content })
                            .filter(|p| app.results.iter().any(|r| r.page == Some(p.id)))
                            .collect();
                        back.append(&mut app.pages);
                        app.pages = back;
                        app.ui().set_pending_pages(app.pages.len() as i32);
                        app.set_status(format!("Saving PDF failed: {e}"));
                    }
                }
            });
        });
    }

    fn push_results(&self) {
        let items: Vec<ResultItem> = self.results.iter().map(result_item).collect();
        self.ui().set_results(ModelRc::new(VecModel::from(items)));
    }

    /// Show a change to one result. A new list would take the button from under the pointer until
    /// its next move, and lose the next click.
    fn update_result(&self, i: usize) {
        self.ui()
            .get_results()
            .set_row_data(i, result_item(&self.results[i]));
    }

    fn rotate_result(&mut self, i: usize) {
        let Some(r) = self.results.get(i) else { return };
        if let Some(id) = r.page {
            if let Some(p) = self.pages.iter_mut().find(|p| p.id == id) {
                rotate_page(&mut p.content.0, &mut p.content.1);
                self.results[i].thumb = thumb(&p.content.0);
                self.update_result(i);
            }
            return;
        }
        let path = r.path.clone();
        let Some(fmt) = rotatable_format(&path) else {
            return;
        };
        let mut opts = ExportOptions {
            format: fmt,
            jpeg_quality: self.settings.jpeg_quality,
            dpi: r.dpi,
            metadata: None,
        };
        self.file_queue.run(move || {
            let res = open_image(&path).map_err(|e| e.to_string()).and_then(|o| {
                let rot = o.image.rotate90();
                opts.metadata = o.metadata;
                hp_core::export::save(&rot, &path, &opts).map_err(|e| e.to_string())?;
                Ok(thumb(&rot))
            });
            post(move |app| match res {
                Ok(t) => {
                    if let Some(i) = app.results.iter().position(|r| r.path == path) {
                        app.results[i].thumb = t;
                        app.update_result(i);
                    }
                }
                Err(e) => app.set_status(format!("Rotate failed: {e}")),
            });
        });
    }

    /// Take a result off the list. A page that is not saved yet will not be in the PDF; a saved
    /// image goes to the trash; a PDF stays where it is, since it may hold other pages.
    fn delete_result(&mut self, i: usize) {
        let Some(r) = self.results.get(i) else { return };
        let (path, has_text) = (r.path.clone(), r.has_text);
        if path.as_os_str().is_empty() || path.extension().is_some_and(|e| e == "pdf") {
            if let Some(id) = r.page {
                self.pages.retain(|p| p.id != id);
                self.ui().set_pending_pages(self.pages.len() as i32);
            }
            self.results.remove(i);
            self.push_results();
            return;
        }
        self.file_queue.run(move || {
            let res = trash::trash(&path);
            if res.is_ok() && has_text {
                let _ = trash::trash(&path.with_extension("txt"));
            }
            post(move |app| {
                let gone = match &res {
                    Ok(()) => {
                        app.set_status(format!("Moved {} to the trash", path.display()));
                        true
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                        app.set_status(format!("{} was gone already", path.display()));
                        true
                    }
                    Err(e) => {
                        app.set_status(format!("Could not move it to the trash: {e}"));
                        false
                    }
                };
                if gone {
                    app.results.retain(|r| r.path != path);
                    app.push_results();
                }
            });
        });
    }
}

/// Tells the app that a page has left the queue when dropped.
struct PageDone {
    idle_after: bool,
}

impl Drop for PageDone {
    fn drop(&mut self) {
        let idle_after = self.idle_after;
        post(move |app| app.on_page_done(idle_after));
    }
}

/// Window-frame actions for the app's own title bar (the window has `no-frame`). These use the
/// window directly, not `with_app`: moving or resizing can re-enter the UI synchronously.
fn wire_window_frame(ui: &MainWindow) {
    use slint::winit_030::WinitWindowAccessor;
    use slint::winit_030::winit::window::ResizeDirection;

    // The window manager consumes the button release that ends a move or resize, so Slint
    // never sees it and would keep routing every later click to the title bar. Send it one.
    fn end_grab(w: slint::Weak<MainWindow>) {
        let _ = slint::invoke_from_event_loop(move || {
            if let Some(ui) = w.upgrade() {
                let outside = slint::LogicalPosition::new(-1.0, -1.0);
                ui.window()
                    .dispatch_event(slint::platform::WindowEvent::PointerReleased {
                        position: outside,
                        button: slint::platform::PointerEventButton::Left,
                    });
                ui.window()
                    .dispatch_event(slint::platform::WindowEvent::PointerExited);
            }
        });
    }

    let w = ui.as_weak();
    ui.on_window_drag(move || {
        if let Some(ui) = w.upgrade() {
            ui.window().with_winit_window(|win| {
                if let Err(e) = win.drag_window() {
                    log::debug!("drag_window: {e}");
                }
            });
            end_grab(w.clone());
        }
    });
    let w = ui.as_weak();
    ui.on_window_resize(move |dir| {
        let dir = match dir {
            0 => ResizeDirection::North,
            1 => ResizeDirection::NorthEast,
            2 => ResizeDirection::East,
            3 => ResizeDirection::SouthEast,
            4 => ResizeDirection::South,
            5 => ResizeDirection::SouthWest,
            6 => ResizeDirection::West,
            _ => ResizeDirection::NorthWest,
        };
        if let Some(ui) = w.upgrade() {
            ui.window().with_winit_window(|win| {
                if let Err(e) = win.drag_resize_window(dir) {
                    log::debug!("drag_resize_window: {e}");
                }
            });
            end_grab(w.clone());
        }
    });
    let w = ui.as_weak();
    ui.on_window_minimize(move || {
        if let Some(ui) = w.upgrade() {
            ui.window().set_minimized(true);
        }
    });
    let w = ui.as_weak();
    ui.on_window_toggle_maximize(move || {
        if let Some(ui) = w.upgrade() {
            ui.window().set_maximized(!ui.window().is_maximized());
        }
    });
    let w = ui.as_weak();
    ui.on_window_close(move || {
        if let Some(ui) = w.upgrade() {
            let _ = ui.hide();
        }
    });
}

/// The returned timer has to be kept while the app runs.
fn wire(ui: &MainWindow) -> Option<slint::Timer> {
    wire_window_frame(ui);
    ui.on_refresh_devices(|| {
        with_app(|a| {
            a.set_status("Looking for scanners…");
            a.worker.send(Command::ListDevices);
        });
    });
    ui.on_device_selected(|i| {
        with_app(|a| a.open_device(i as usize));
    });
    ui.on_settings_changed(|| {
        with_app(|a| a.pull_settings());
    });
    ui.on_do_preview(|| {
        with_app(|a| a.start_preview());
    });
    ui.on_do_scan(|| {
        with_app(|a| a.start_final());
    });
    ui.on_cancel(|| {
        with_app(|a| {
            a.worker.cancel.store(true, Ordering::Relaxed);
            a.set_status("Cancelling…");
        });
    });
    ui.on_canvas_down(|x, y, scale| {
        with_app(|a| {
            let p = a.display_to_mm(x as f64, y as f64);
            let ppm = a.display_ppm() * scale as f64; // screen px per mm
            // On an opened image, any crop big enough to handle on screen is fine.
            a.editor.min_size = match &a.preview {
                Some(pv) if pv.file.is_some() => (6.0 / ppm).max(1.0 / pv.geo.px_per_mm()),
                _ => editor::MIN_SIZE_MM,
            };
            let handle = a.handle_offset();
            a.editor.pointer_down(p, 9.0 / ppm, handle);
            a.ui().set_loupe_active(a.editor.is_placing_point());
            a.push_boxes();
        });
    });
    ui.on_canvas_move(|x, y| {
        with_app(|a| {
            let p = a.display_to_mm(x as f64, y as f64);
            if a.editor.pointer_move(p) {
                if a.mode() == Mode::Documents && a.editor.boxes.len() > 1 {
                    // Documents use a single scan area: keep only the newest box.
                    let keep = a.editor.selected;
                    a.editor.boxes.retain(|b| Some(b.id) == keep);
                }
                a.push_boxes();
            }
        });
    });
    ui.on_canvas_hover(|x, y, scale| {
        with_app(|a| {
            if a.preview.is_none() {
                return;
            }
            let p = a.display_to_mm(x as f64, y as f64);
            let ppm = a.display_ppm() * scale as f64;
            let near = a.editor.is_placing_point() || a.editor.corner_near(p, 9.0 / ppm);
            if a.ui().get_loupe_active() != near {
                a.ui().set_loupe_active(near);
            }
        });
    });
    ui.on_view_changed(|zoom, x, y, w, h, density| {
        with_app(|a| {
            a.on_view(View {
                zoom: zoom as f64,
                area: Area {
                    x: x as f64,
                    y: y as f64,
                    w: w as f64,
                    h: h as f64,
                },
                density: density as f64,
            })
        });
    });
    ui.on_loupe_moved(|x, y, reach, density| {
        with_app(|a| a.on_loupe(x as f64, y as f64, reach as f64, density as f64));
    });
    ui.on_canvas_up(|| {
        with_app(|a| {
            a.ui().set_loupe_active(false);
            if a.editor.pointer_up() {
                a.push_boxes();
            }
        });
    });
    ui.on_delete_selected(|| {
        with_app(|a| {
            if a.editor.delete_selected() {
                a.push_boxes();
            }
        });
    });
    ui.on_turn_selected(|q| {
        with_app(|a| {
            if a.editor.turn_selected(q) {
                a.push_boxes();
            }
        });
    });
    ui.on_clear_boxes(|| {
        with_app(|a| {
            a.editor.clear();
            a.push_boxes();
        });
    });
    ui.on_detect_again(|| {
        with_app(|a| {
            if a.busy {
                return;
            }
            a.pull_settings();
            a.detect_on_preview();
        });
    });
    ui.on_open_image(|| {
        let start = with_app(|a| a.settings.open_dir.clone()).unwrap_or_default();
        // The dialog's filter is case-sensitive, and many cameras write .JPG.
        let extensions: Vec<String> = EXTENSIONS
            .iter()
            .flat_map(|e| [e.to_string(), e.to_uppercase()])
            .collect();
        std::thread::spawn(move || {
            if let Some(path) = rfd::FileDialog::new()
                .set_directory(&start)
                .set_title("Open image")
                .add_filter("Images", &extensions)
                .pick_file()
            {
                post(move |a| a.open_file(path));
            }
        });
    });
    ui.on_close_image(|| {
        with_app(|a| a.close_file());
    });
    ui.on_browse_output(|| {
        let start = with_app(|a| a.settings.output_dir.clone()).unwrap_or_default();
        std::thread::spawn(move || {
            if let Some(dir) = rfd::FileDialog::new()
                .set_directory(&start)
                .set_title("Output folder")
                .pick_folder()
            {
                post(move |a| {
                    a.ui()
                        .set_output_dir(dir.to_string_lossy().to_string().into());
                    a.pull_settings();
                });
            }
        });
    });
    ui.set_version(
        update::version_line(
            env!("CARGO_PKG_VERSION"),
            update::build(),
            update::channel(),
        )
        .into(),
    );
    let update_timer = start_update_check(ui);
    ui.on_open_page(|| open_path(Path::new("https://github.com/singularity098/HyperScan")));
    ui.on_open_output(|| {
        with_app(|a| {
            let _ = std::fs::create_dir_all(&a.settings.output_dir);
            open_path(&a.settings.output_dir);
        });
    });
    ui.on_save_document(|| {
        with_app(|a| a.save_document());
    });
    ui.on_clear_pages(|| {
        with_app(|a| {
            a.pages.clear();
            a.results.retain(|r| r.page.is_none());
            a.ui().set_pending_pages(0);
            a.push_results();
        });
    });
    ui.on_result_open(|i| {
        with_app(|a| {
            if let Some(r) = a.results.get(i as usize)
                && !r.path.as_os_str().is_empty()
            {
                open_path(&r.path);
            }
        });
    });
    ui.on_result_rotate(|i| {
        with_app(|a| a.rotate_result(i as usize));
    });
    ui.on_result_delete(|i| {
        with_app(|a| a.delete_result(i as usize));
    });
    ui.on_download_ai_models(|| {
        with_app(|a| {
            a.ui().set_downloading(true);
            a.set_status("Downloading AI models…");
        });
        std::thread::spawn(|| {
            let specs = [hp_ml::LAMA, hp_ml::DDCOLOR];
            let total: u64 = specs.iter().map(|s| s.download_size()).sum();
            let mut base = 0u64;
            let mut res = Ok(());
            for spec in specs {
                let mut last = 0u64;
                let r = hp_ml::models::download(&spec, &mut |d, _| {
                    if d.saturating_sub(last) > 2_000_000 {
                        last = d;
                        let done = base + d;
                        post(move |a| {
                            a.set_status(format!(
                                "Downloading AI models… {:.0} / {:.0} MB",
                                done as f64 / 1e6,
                                total as f64 / 1e6
                            ))
                        });
                    }
                });
                base += spec.download_size();
                if let Err(e) = r {
                    res = Err(e);
                    break;
                }
            }
            post(move |a| {
                a.ui().set_downloading(false);
                match res {
                    Ok(()) => {
                        a.models.forget_ml();
                        a.ui().set_ai_ready(ai_models_ready());
                        a.set_status("AI models installed");
                    }
                    Err(e) => a.set_status(format!("Download failed: {e}")),
                }
            });
        });
    });
    ui.on_download_models(|| {
        with_app(|a| {
            a.ui().set_downloading(true);
            a.set_status("Downloading OCR models…");
        });
        std::thread::spawn(|| {
            let mut last = 0u64;
            let res = hp_ocr::download_models(&mut |d, t| {
                if d < last || d - last > 500_000 {
                    last = d;
                    post(move |a| {
                        a.set_status(format!(
                            "Downloading OCR models… {:.1} / {:.1} MB",
                            d as f64 / 1e6,
                            t as f64 / 1e6
                        ))
                    });
                }
            });
            post(move |a| {
                a.ui().set_downloading(false);
                match res {
                    Ok(_) => {
                        a.ui().set_ocr_ready(true);
                        a.set_status("OCR models installed");
                    }
                    Err(e) => a.set_status(format!("Download failed: {e}")),
                }
            });
        });
    });
    update_timer
}

fn ai_models_ready() -> bool {
    hp_ml::LAMA.find().is_some() && hp_ml::DDCOLOR.find().is_some()
}

/// The highlight colour, `Theme.accent` in `app.slint` (the vivid orange midpoint of the
/// red → orange → amber accent gradient).
const ACCENT: slint::Color = slint::Color::from_rgb_u8(0xff, 0x6a, 0x1c);

/// Tint Slint's Fluent widgets (switches, sliders, focus rings) with [`ACCENT`] instead of
/// Fluent blue. Slint has no public API for this, and on Linux it applies the desktop's
/// accent colour once the XDG portal answers (and whenever it changes), so the colour is
/// re-asserted by a cheap timer. Uses Slint's private API: re-check on Slint upgrades.
fn keep_accent(ui: &MainWindow) -> slint::Timer {
    use slint::private_unstable_api::re_exports::WindowInner;
    let set = |ui: &MainWindow| {
        let ctx = WindowInner::from_pub(ui.window()).context();
        if ctx.accent_color() != ACCENT {
            ctx.set_accent_color(ACCENT);
        }
    };
    set(ui);
    let timer = slint::Timer::default();
    let weak = ui.as_weak();
    timer.start(
        slint::TimerMode::Repeated,
        std::time::Duration::from_millis(500),
        move || {
            if let Some(ui) = weak.upgrade() {
                set(&ui);
            }
        },
    );
    timer
}

fn main() -> Result<(), slint::PlatformError> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();
    hp_cli::migrate_legacy();
    // One binary: with arguments it is the command line, without them the app.
    if std::env::args_os().len() > 1 {
        if let Err(e) = hp_cli::run(std::env::args_os()) {
            eprintln!("Error: {e:?}");
            std::process::exit(1);
        }
        return Ok(());
    }
    let settings = Settings::load();
    window::select_backend(&settings);
    let ui = MainWindow::new()?;
    let weak = ui.as_weak();
    let worker = Worker::spawn(move |ev| {
        post(move |app| match ev {
            Event::Devices { list, warning } => app.on_devices(list, warning),
            Event::Opened { name, caps } => app.on_opened(name, caps),
            Event::Progress { fraction, frame } => app.on_progress(fraction, frame),
            Event::Page { result, purpose } => app.on_page(result, purpose),
            Event::Finished { purpose, pages } => {
                // Looking for photos on the preview, and saving them after the final scan, go on
                // after the scan is finished.
                let done = match purpose {
                    Purpose::Preview => !app.detecting,
                    Purpose::Final => app.scan_mode == Mode::Documents,
                };
                if done {
                    app.set_busy(false);
                }
                if purpose == Purpose::Final && pages > 1 {
                    app.set_status(format!("Scanned {pages} pages"));
                }
            }
            Event::Error(e) => {
                app.set_busy(false);
                app.set_status(e);
                // A cancelled preview scan has drawn over what was there.
                app.push_preview();
            }
        })
    });
    let app = App {
        ui: weak,
        settings,
        worker,
        devices: Vec::new(),
        caps: Capabilities::default(),
        preview: None,
        view: View {
            zoom: 1.0,
            area: Area::default(),
            density: 1.0,
        },
        tile_timer: slint::Timer::default(),
        tile_id: 0,
        editor: Editor::default(),
        results: Vec::new(),
        pages: Vec::new(),
        models: Arc::default(),
        busy: false,
        scan_boxes: Vec::new(),
        scan_mode: Mode::Photos,
        detecting: false,
        page_queue: Queue::new("pages"),
        pages_in_work: 0,
        save_when_done: false,
        next_page: 0,
        file_queue: Queue::new("files"),
    };
    APP.with(|a| *a.borrow_mut() = Some(app));
    with_app(|a| {
        a.push_settings();
        a.ui().set_ocr_ready(hp_ocr::models_available());
        a.ui().set_ai_ready(ai_models_ready());
        a.set_status("Looking for scanners…");
        a.worker.send(Command::ListDevices);
    });
    let _updates = wire(&ui);
    let _accent = keep_accent(&ui);
    window::restore(&ui);
    let r = ui.run();
    with_app(|a| {
        window::remember(&ui, &mut a.settings);
        a.settings.save();
    });
    APP.with(|a| *a.borrow_mut() = None);
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotating_a_page_takes_its_words_along() {
        // A word at the top left of a 100 × 60 page ends up at the top right of a 60 × 100 one.
        let mut img = DynamicImage::new_luma8(100, 60);
        let mut words = [TextWord {
            text: "word".into(),
            x: 5.0,
            y: 10.0,
            w: 30.0,
            h: 8.0,
        }];
        rotate_page(&mut img, &mut words);
        assert_eq!((img.width(), img.height()), (60, 100));
        let w = &words[0];
        assert_eq!((w.x, w.y, w.w, w.h), (42.0, 5.0, 8.0, 30.0));
    }
}
