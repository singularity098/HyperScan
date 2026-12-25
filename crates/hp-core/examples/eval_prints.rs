//! Benchmark on life-like scenes made from real photographs (any folder of JPEGs):
//! `cargo run --release -p hp-core --example eval_prints -- <folder> [n] [dpi] [layout|all] [dark|light|both]`
//!
//! `n` scenes per layout and background. A photo counts as found at IoU 0.9, and its crop as
//! good if no corner is more than 1 mm off. `HP_DUMP=<dir>` saves every scene that is not
//! perfect (truth green, detection red); `HP_FIRST=<seed>` moves on to other scenes;
//! `HP_CACHE=<dir>` keeps rendered scenes for the next run.
use hp_core::eval::{corner_error, match_rects};
use hp_core::synth::Scene;
use hp_core::synth_prints::{Layout, PrintScene, render_prints};
use hp_core::{DetectParams, ScanGeometry, detect_photos};
use rayon::prelude::*;

const GOOD_MM: f64 = 1.0;

fn main() {
    env_logger_lite();
    let a: Vec<String> = std::env::args().collect();
    let dir = a.get(1).expect("folder of photographs");
    let n: u64 = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(20);
    let dpi: f64 = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(150.0);
    let only = a.get(4).cloned().unwrap_or("all".into());
    let bg = a.get(5).cloned().unwrap_or("both".into());
    let first: u64 = std::env::var("HP_FIRST")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let dump = std::env::var("HP_DUMP").ok();

    let mut files: Vec<_> = std::fs::read_dir(dir)
        .expect("readable folder")
        .filter_map(|e| Some(e.ok()?.path()))
        .collect();
    files.sort();
    let photos: Vec<image::RgbImage> = files
        .par_iter()
        .filter_map(|f| Some(image::open(f).ok()?.to_rgb8()))
        .filter(|i| i.width().min(i.height()) >= 200)
        .collect();
    assert!(!photos.is_empty(), "no photographs in {dir}");

    println!(
        "{:<10}{:<7}{:>8}{:>7}{:>7}{:>7}{:>7}{:>7}{:>9}{:>8}{:>8}",
        "layout",
        "bg",
        "perfect",
        "photos",
        "found",
        "good",
        "missed",
        "extra",
        "mean mm",
        "max mm",
        "ms"
    );
    let mut total = [0usize; 7];
    for layout in Layout::ALL {
        let name = format!("{layout:?}").to_lowercase();
        if only != "all" && !only.split(',').any(|o| o == name) {
            continue;
        }
        for dark in [true, false] {
            if (bg == "dark" && !dark) || (bg == "light" && dark) {
                continue;
            }
            let rows: Vec<_> = (first..first + n)
                .into_par_iter()
                .map(|i| {
                    let scene = cached(
                        &PrintScene {
                            seed: i * 2 + dark as u64 + layout as u64 * 100_000,
                            dpi,
                            bed_mm: (216.0, 297.0),
                            dark_background: dark,
                            layout,
                        },
                        &photos,
                    );
                    let t0 = std::time::Instant::now();
                    let rep = detect_photos(
                        &scene.image,
                        ScanGeometry::new(dpi),
                        &DetectParams::default(),
                    );
                    let ms = t0.elapsed().as_secs_f64() * 1000.0;
                    let det: Vec<_> = rep.photos.iter().map(|d| d.rect).collect();
                    let errs: Vec<f64> = match_rects(&scene.truth, &det)
                        .into_iter()
                        .filter(|m| m.2 >= 0.9)
                        .map(|m| corner_error(&scene.truth[m.0], &det[m.1]))
                        .collect();
                    let good = errs.iter().filter(|e| **e <= GOOD_MM).count();
                    let perfect = good == scene.truth.len() && det.len() == good;
                    if let (Some(dir), false) = (&dump, perfect) {
                        let g = ScanGeometry::new(dpi);
                        let mut im = scene.image.to_rgb8();
                        let px = |v: &[hp_core::RotatedRect]| -> Vec<_> {
                            v.iter().map(|r| g.mm_to_px(r)).collect()
                        };
                        let bg = if dark { "dark" } else { "light" };
                        let _ = im.save(format!("{dir}/{name}_{bg}_{i}_raw.png"));
                        hp_core::raster::draw_rects(&mut im, &px(&scene.truth), [0, 255, 0], 1);
                        hp_core::raster::draw_rects(&mut im, &px(&det), [255, 0, 0], 1);
                        let _ = im.save(format!("{dir}/{name}_{bg}_{i}.png"));
                        eprintln!(
                            "{name} {bg} {i}: truth {} det {} errors {errs:.2?}",
                            scene.truth.len(),
                            det.len()
                        );
                    }
                    (scene.truth.len(), det.len(), errs, good, perfect, ms)
                })
                .collect();
            let truth: usize = rows.iter().map(|r| r.0).sum();
            let det: usize = rows.iter().map(|r| r.1).sum();
            let errs: Vec<f64> = rows.iter().flat_map(|r| r.2.clone()).collect();
            let good: usize = rows.iter().map(|r| r.3).sum();
            let perfect = rows.iter().filter(|r| r.4).count();
            let ms = rows.iter().map(|r| r.5).sum::<f64>() / n as f64;
            println!(
                "{:<10}{:<7}{:>8}{:>7}{:>7}{:>7}{:>7}{:>7}{:>9.2}{:>8.2}{:>8.0}",
                name,
                if dark { "dark" } else { "light" },
                format!("{perfect}/{n}"),
                truth,
                errs.len(),
                good,
                truth - errs.len(),
                det - errs.len(),
                errs.iter().sum::<f64>() / errs.len().max(1) as f64,
                errs.iter().cloned().fold(0.0, f64::max),
                ms
            );
            for (t, v) in total.iter_mut().zip([
                perfect,
                n as usize,
                truth,
                errs.len(),
                good,
                truth - errs.len(),
                det - errs.len(),
            ]) {
                *t += v;
            }
        }
    }
    println!(
        "total: {}/{} scenes perfect, {} photos: {} found, {} good crops, {} missed, {} extra",
        total[0], total[1], total[2], total[3], total[4], total[5], total[6]
    );
}

/// Render a scene, or take it from the folder `HP_CACHE` if it is there from an earlier run.
fn cached(p: &PrintScene, photos: &[image::RgbImage]) -> Scene {
    let Ok(dir) = std::env::var("HP_CACHE") else {
        return render_prints(p, photos);
    };
    let base = format!("{dir}/{:?}_{}_{}", p.layout, p.seed, p.dpi);
    let (img, json) = (format!("{base}.bmp"), format!("{base}.json"));
    if let (Ok(image), Ok(truth)) = (image::open(&img), std::fs::read_to_string(&json)) {
        return Scene {
            image,
            dpi: p.dpi,
            truth: serde_json::from_str(&truth).expect("cached truth"),
        };
    }
    let scene = render_prints(p, photos);
    let _ = scene.image.save(&img);
    let _ = std::fs::write(&json, serde_json::to_string(&scene.truth).unwrap());
    scene
}

/// `RUST_LOG` support without a dependency: any value prints the detector's log.
fn env_logger_lite() {
    struct L;
    impl log::Log for L {
        fn enabled(&self, _: &log::Metadata) -> bool {
            true
        }
        fn log(&self, r: &log::Record) {
            if r.target().starts_with("hp_core") {
                eprintln!("[{}] {}", r.level(), r.args());
            }
        }
        fn flush(&self) {}
    }
    if let Ok(v) = std::env::var("RUST_LOG") {
        let _ = log::set_logger(&L);
        log::set_max_level(if v.contains("trace") {
            log::LevelFilter::Trace
        } else {
            log::LevelFilter::Debug
        });
    }
}
