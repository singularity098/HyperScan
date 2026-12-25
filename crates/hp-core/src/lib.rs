//! Core image processing for HyperScan. No GUI or scanner dependencies, so everything
//! here is testable headless.

pub mod color;
pub mod crop;
pub mod detect;
pub mod document;
pub mod eval;
pub mod export;
pub mod geom;
pub mod metadata;
pub mod open;
pub mod pdf;
pub mod pipeline;
pub mod raster;
pub mod restore;
pub mod synth;
pub mod synth_dust;
pub mod synth_prints;

pub use detect::{
    BackgroundHint, DetectParams, DetectReport, Detection, ScanGeometry, detect_photos,
};
pub use geom::{Point, RotatedRect};
