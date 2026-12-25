# HyperScan — notes for Claude

Desktop scanner app for Linux, written in Rust with a Slint UI. MIT.
Owner's scanner: **Canon CanoScan LiDE 400** (SANE `pixma` backend, A4 bed 216×297 mm,
up to 4800 dpi). Defaults are tuned for it.

## Workflow rules
- **Commit and push directly to `main`.** Don't create feature branches or open pull requests
  unless the owner asks for one.
- Claude Code setups (the web version especially) may create their own working branch for the
  session. Even then, don't use that branch: commit on `main` and push `main`
  (`git push origin HEAD:main`). Don't push the session branch.
- This is a solo project: branches and PRs add very little here and create unwanted overhead.
- Keep this file current: update it whenever architecture, conventions or milestones change.
- Toolchain is pinned in `rust-toolchain.toml`; bump it deliberately (and fix new lints).
- Before pushing: `cargo fmt --all`, `cargo clippy --workspace --all-targets -- -D warnings`,
  `cargo test --workspace --release`.
- **Pure Rust dependencies only** (owner's choice): no C/C++ libraries linked at build time.
  libsane is loaded at runtime with `libloading`. It is never linked or bundled, because the
  host's drivers and `/etc/sane.d` config must be used.
- The photo splitter is the most important feature. Any change to `hp-core/src/detect.rs`
  must keep or improve the benchmark numbers (see below).

## Layout
| Crate | Purpose |
|---|---|
| `crates/hp-core` | All image processing, no GUI or scanner deps. `detect` (photo splitter), `crop` (rotated extraction, keeps 8/16-bit), `color` (presets, `is_monochrome`), `restore` (dust & scratch removal), `document` (deskew/whiten/Sauvola), `export` (all formats), `pdf` (minimal writer + invisible OCR text layer), `pipeline` (shared extract/enhance/name/save, `Enhancer` hook for neural steps), `synth` (synthetic scenes with ground truth), `synth_prints` (life-like scenes from real photographs), `synth_dust` (synthetic dusty prints + scoring), `eval` (scoring), `open` (image files as input: EXIF orientation, transparency, dpi), `metadata` (EXIF and ICC profile from input to output files), `geom`, `raster`. |
| `crates/hp-scan` | `Backend`/`Device` traits; `sane` (FFI via libloading), `mock` (demo scanners `mock:photos`, `mock:documents`). |
| `crates/hp-ocr` | `ocrs`/`rten` wrapper, model lookup (`$HYPERSCAN_MODELS`, `<exe>/../share/hyperscan/models`, XDG data dir, then models embedded at build time when `HYPERSCAN_BUNDLE_OCR=<dir>` is set; see `build.rs`) and download. |
| `crates/hp-ml` | CPU neural models via `rten`: `inpaint` (LaMa, 512² windows), `colorize` (DDColor), `models` (registry, download with SHA-256 check, streaming zip extraction), `MlEnhancer` (implements `pipeline::Enhancer`). |
| `crates/hp-cli` | Library: the command line (`hp_cli::run`), linked into the `hyperscan` binary. `split`, `restore`, `ocr`, `eval`, `eval-synth`, `fetch-models [ocr\|ai\|all]`, `devices`, `install-desktop [--remove]`. |
| `crates/hp-app` | The `hyperscan` binary, the only one shipped: with arguments it runs `hp_cli::run`, without them the GUI. `ui/app.slint` (fluent-dark style), `main.rs` (state + wiring, app state in a thread_local `App`), `worker.rs` (scanner thread: SANE must stay on one thread), `editor.rs` (crop-box interaction, unit-tested), `tile.rs` (sharp cut-outs for the zoomed canvas), `trash.rs` (freedesktop trash; own code, since the `trash` crate is unmaintained), `settings.rs` (persisted JSON in `~/.config/hyperscan`). |

## Key conventions
- Detections and crop boxes are `RotatedRect`s in **bed millimetres** (`ScanGeometry`
  maps between pixels and mm using dpi and origin). This lets preview boxes map onto
  final scans of any resolution or sub-area.
- Final photo scans only scan the union of the boxes plus 4 mm. Boxes the user has not
  edited are re-fitted on the full-resolution scan (`editor::refine_boxes`), by at most 3 mm:
  the user saw the preview box and left it. If the final scan finds several photos that together
  fill one untouched box, the box is split into them.
- Nothing slow on the UI thread: detection, saving and loading models (`Models` in `main.rs`) run
  on background threads and come back through `post`. Document pages go through `page_queue`
  one by one (feeder order), rotating and deleting saved files through `file_queue` (a rotation
  must not bring a deleted file back). Unsaved PDF pages and their thumbnails share an id.
- 16-bit scans: most SANE backends have a `depth` option, but `pixma` (the LiDE 400) has modes
  instead, "48 bits color" and "16 bits gray" (`find_mode` in `sane.rs`; the names are from
  Ubuntu 24.04's libsane-pixma, not tried on the scanner yet).
- `pipeline::reserve_path` creates the output file at once, so parallel jobs never share a name.
- `RotatedRect` angles are in degrees, clockwise on screen (y points down), and
  normalised to (-45, 45].
- Opened image files (`Preview.file` in `main.rs`): the file takes the preview scan's place, and
  Save cuts the crops from its full-resolution pixels (`process_file`), no scan involved.
  `OpenedImage::geometry` gives it a mm scale: the file's dpi if that makes it at most 450 mm
  long, else as if it were A4 (cameras write a meaningless 72 dpi). Hand-edited boxes are cut
  exactly (`PhotoRegion.exact`, no inset), unrotated ones without resampling
  (`crop::snap_to_pixels`). The splitter never runs by itself on opened files, because it finds
  photos that are not there in ordinary pictures; "Detect photos" runs it.
- Metadata of opened files goes to their crops through `ExportOptions.metadata` (scans have none).
  `metadata.rs` rebuilds the EXIF block from an allowlist instead of copying it: orientation is
  already applied, and the thumbnail and maker notes could show what was cropped away. New
  allowed tags must not describe the original's pixels. A profile is only written if its colour
  space matches the output (RGB/grey). TIFF gets a new main directory appended, JPEG XL a
  container with an EXIF box (`zune-jpegxl` cannot write profiles).
- Dropped files arrive as winit events in `window.rs` (X11/XWayland only; winit 0.30 has no
  drag and drop on native Wayland).
- Canvas zoom: `view-zoom` (relative to fitting the canvas) and `view-cx/cy` in `app.slint`;
  boxes and pointer positions stay in preview-image pixels, so the editor knows nothing about it.
  The canvas shows a copy of at most 1800 px (`DISPLAY_MAX`); when magnified beyond that,
  `render_tile` (`src/tile.rs`) puts a full-resolution cut-out of the visible part on top once
  the view rests for 80 ms, and the loupe gets its own on every move. Tiles are placed in image
  coordinates, so a late one is never in the wrong place.
- In Slint, a binding from the window or canvas size to anything in a layout (even a label's text)
  is a binding loop that may panic. Set such values in `changed` callbacks (`compact`,
  `zoom-label`).
- Controls shown on hover go inside the `TouchArea` whose `has-hover` shows them. Beside it, they
  end the hover, and vanish, as soon as the pointer reaches them.
- Debug builds compile dependencies with opt-level 3 so image code stays usable.
- Corner magnifier: the canvas shows a loupe (`Loupe` in `app.slint`) beside the pointer when it
  is on a box corner, while dragging a corner or drawing a box (`Editor::is_placing_point`), or
  while Shift is held. The mouse wheel sets its zoom (2–16×). Both settings are persisted.
- Name: **HyperScan** (formerly Hyper Pixel). Binary, config/data dirs and `.desktop` id are
  `hyperscan`, env vars `HYPERSCAN_*`. `hp_cli::migrate_legacy` (run at every start) renames old
  `hyper-pixel` config/data dirs and replaces an old `hyper-pixel` menu entry.
- Highlight: a red → orange → amber gradient (`#ff3d1f` → `#ff6a1c` → `#ffa21e`, `Theme.accent-fill`
  plus hover/pressed variants) on filled surfaces (active segments, primary buttons, the selected
  box badge, the progress bar), echoing the icon's red laser. Strokes, handles and small marks use
  the solid midpoint `#ff6a1c` (`Theme.accent`). Fluent widgets
  (switches, sliders) take Slint's context accent instead; `keep_accent` in `main.rs` sets it via
  Slint's private API and re-asserts it on a 500 ms timer, because on Linux the XDG portal
  pushes the desktop accent. Keep the two in sync; re-check after Slint upgrades.
- Custom window frame: `MainWindow` has `no-frame: true`. The toolbar's empty space and the
  sidebar logo header are `DragArea`s (drag moves via winit `drag_window`, double click maximises).
  Minimise/maximise/close are `WindowButton`s at the right of the toolbar (close is red only on
  hover). `ResizeEdge` strips call `drag_resize_window`. This needs slint's `unstable-winit-030`
  feature. After a WM move or resize, `end_grab` sends Slint the release the WM swallowed;
  without it, later clicks all go to the drag area. While maximised, an invisible `corner`
  TouchArea extends the close button to the top-right screen pixel (it lights the button via
  `WindowButton.hot`).
- Window state (`src/window.rs`): place, size and maximised are saved in the settings at exit
  and restored at start (a saved place on no screen is moved to the primary one). A Wayland
  client cannot place its window, so on a Wayland desktop the app runs through XWayland like
  Tabby and Chippy; `HYPERSCAN_WAYLAND=1` asks for native Wayland (no place restored then).
- Sidebar padding (18 px) is set per row, not on the outer layout, so the `ScrollView` spans the
  panel and its scrollbar sits in the right gutter instead of over the controls.
- The sidebar logo is the SVG (`assets/hyperscan.svg`), rasterised at its displayed size.
  Shrinking the 512 px PNG aliases.
- Preview default is 150 dpi (thin seams between touching prints vanish at 75 dpi). A saved
  75 from older versions is migrated on load.

## Detector (`hp-core/src/detect.rs`)
Two resolutions: a 100 dpi *working* level for masks and components, and a *fine* level
(300 dpi, capped at the scan dpi) for seams and edges. Key ideas, each fixing a real-scan
failure:
- Background = the ring colour mode (found in gamma RGB, where noise is even) that appears
  most widely around the border. Photos running off the bed can cover most of the border.
- Background *surface* (`background_surface`): grown from the border over 3 mm cells through
  smooth neighbours, interpolated under the prints, since lids are unevenly lit. The mask uses
  the distance from it, so the threshold can be low (`MIN_THRESHOLD`). `border_shading` measures
  the lid-edge shadow and frame strip along each border and adds them. On a white lid, a piece
  closed in by prints counts as background if it is as smooth and of the same tint (`pocket`).
- A 1.2 mm band along the scan border is replaced by its inside neighbour (`replicate_border`;
  0.8 mm at the fine level).
- Seam splitting: `find_seams` proposes lines (strongest gap/paper-ridge/colour-edge evidence,
  steps in the outline, the middle, half-way between two white borders); `seam_split` accepts
  and ranks them by evidence plus how much better two boxes fit than one (`joint_fit`). Two
  equal print-shaped halves count for a cut if the seam runs the whole length and two boxes fit no
  worse (else a post in the middle of a picture cuts it); a cut through something that already is one
  print-shaped box needs more proof. Each half keeps the seam as a `Limit` that refinement may
  not cross; without background there, the edge is the colour change at the seam (`at_seam`).
- Edge refinement takes the strongest rise of background distance that has background just
  outside it and photo inside. Two passes (±3 mm, then ±1 mm), from up to three starting boxes
  (`robust_extents`, min-area rect, `trim_blank`); the best supported by edges and mask wins.
- White lid only: `out_of_shadow` takes a print's shadow off its box again; `grow_to_paper`
  looks for the faint outer edge of a white paper border.
- `HP_DETECT_DEBUG=<dir>` dumps masks and seam evidence; `RUST_LOG=hp_core=trace` logs the
  decisions.

## Detector benchmark
Three yardsticks. Run the first two after every change to the detector.

**Life-like** (`hp-core/src/synth_prints.rs`): real photographs rendered as prints on foam or an
unevenly lit lid, with paper edges, white borders, shadows, faded and dark prints.
`cargo run --release -p hp-core --example eval_prints -- <folder of photos> <n> <dpi> <layout|all> <dark|light|both>`
(`HP_DUMP=<dir>` saves failures, `HP_FIRST=<seed>` other scenes, `HP_CROP=1` only the area of a
final scan, `HP_CACHE=<dir>` keeps rendered
scenes, `RUST_LOG=trace` logs decisions). It needs any few hundred JPEGs; none are in the
repository. Layout `real` has the arrangements of the owner's scans in `samples/lide400/`.
"Good" = no corner more than 1 mm off. With 330 photos from Open Images, at 150 dpi:

| Scenes | Perfect | Photos found | Good crops | Extra boxes |
|---|---|---|---|---|
| 8 per layout and background, without `real` | 117/128 | 274/277 | 264 | 4 |
| `real`, 10 per background | 12/20 | 79/80 | 69 | 1 |

(The detector before December 2026: 81/128 and 221/277; 1/20 and 53/80.) On scenes it was never
tuned on (`HP_FIRST=300`, 6 per layout and background, `all`): 90/108 perfect, 255/258 found,
4 extra boxes (before: 57/108, 185/258, 48). Use a new `HP_FIRST` for the next such check. What is
left: white borders on the white lid beside a neighbour or the bed edge, black pictures on black,
pictures with black lines across them.

**Procedural**: `cargo run --release -p hp-core --example eval_synth -- <n> <dpi> <dark|light|mix> <gap_mm>`
(with `HP_DUMP=<dir>`, it writes overlays of the failures; `HP_SCENES=<dir>` saves every
scene with its truth, for `hyperscan eval`) or `cargo run --release -p hp-app -- eval-synth`.
Baseline at 75 dpi with a 5 mm gap, 200 scenes:
- Dark background: 200/200 scenes perfect, mean corner error 0.10 mm.
- Light background: 200/200 perfect, mean corner error 0.27 mm (a bias from the synthetic
  shadow, absorbed by the 0.4 mm inset).
- Touching photos (`mix`, gap 0): 198/200 perfect, mean 0.21 mm.

Real scans (the main yardstick): `samples/lide400/` holds ground truth for three of the
owner's LiDE 400 scans (white lid and black foam, touching prints, photos running off the
bed). The PNGs are private and gitignored; see the README there. `hyperscan eval
samples/lide400` (add `--at-dpi 150` to simulate a preview). Baseline (measured with the
detector before December 2026, and not repeated with the present one; run it again when the scans are at hand): at 600 and 300 dpi,
12/12 photos, mean worst-corner error 0.18 mm, max 0.70 mm. At 150 dpi, 12/12, mean
0.50 mm. At 75 dpi, the white-lid top pairs merge, which is why the preview default is
150 dpi.

New corpus scans: put `name.png` and `name.json` (`{"dpi":..,"photos":[RotatedRect mm]}`)
in a `samples/` folder and run `hyperscan eval <folder>`. `split --write-truth` creates
a starting JSON (it never overwrites one). Private scans go in `samples/private/`
(gitignored).

## Restoration
Per photo, `pipeline::enhance_photo` runs: dust removal → colour preset → colourisation (only
if `color::is_monochrome`; toned prints count as mono; skipped with the Monochrome preset).

Dust & scratches (`hp-core/src/restore.rs`), all at full resolution, sizes in mm via dpi:
- Background = `close(open(Y))` with a square a bit larger than the biggest speck; bright and
  dark top-hats against that one background (separate open/close gave opposite-polarity
  halos next to every defect).
- Threshold = max(min contrast, k × local texture energy over 0.5 mm). Hysteresis at 60%.
- Each candidate is refined against a plane fitted to its surrounding ring (keeps pixels with
  ≥40% of peak deviation; drops plateaus the square opening leaves in texture).
- **Edge sharpness is the key discriminator**: dust sits on the print surface and is crisp,
  print detail is softened by the print. Median over the boundary of (largest 1-px step /
  change over a 4-px walk across the edge) must exceed `min_sharpness` (0.5 Normal; ×1.15 at
  ~300 dpi; off below 250 dpi, where print detail is as crisp as dust).
- Then size/shape (speck diameter or line mean width), and colour (a defect must not add
  chroma over its surroundings). Accepted hairs/scratches are followed from their ends into
  fainter stretches (≤2 mm, must stay thin).
- Filling: healing brush (texture from the best-matching offset by ring SSD + harmonic
  correction, long defects in chunks); thin (<2.5 px) regions get plain harmonic fill.
  Pixels outside the mask stay bit-identical.
- `RUST_LOG=hp_core::restore=trace` logs each accept/reject with its reason.

AI (`hp-ml`, optional download ~410 MB, both Apache-2.0):
- LaMa (Carve ONNX, fixed 512²): ~3 s per window on 4 cores. The export does **not** blank
  the hole itself (masked pixels must be zeroed) and continues whatever borders the hole, so
  the hole is grown by a pixel. On dust-sized defects it scored *worse* than the healing
  brush (`hp-ml/examples/eval_dust_ml.rs`), so it only redoes defects ≥0.4 mm wide or
  ≥0.4 mm² (`InpaintParams`). It shines on genuinely large holes.
- DDColor (Qualcomm AI Hub ONNX of `ddcolor_paper_tiny`, 256² input, external `.data` file):
  feed the L channel as grey RGB, get CIE Lab a/b, upsample bilinearly, recombine with the
  full-resolution L. ~0.4 s per photo. Keeps 16-bit.
- Model URLs/hashes live in `hp-ml/src/models.rs`. `examples/ml_demo.rs` (`fetch`,
  `inpaint`, `raw`, `colorize`) is the quickest way to try them.

Colour correction: a density-space dye-fade model (`D = k·D₀ + stain` per channel) was tried
and measured worse than the existing Restore faded preset on synthetic fades, so not shipped.

## Dust benchmark
`cargo run --release -p hp-core --example eval_dust -- <n> <dpi> <light|normal|strong>`
(`HP_DUMP`, `HP_MISSED=<dir>` for crops of misses, `HP_TRUTH_MASK=1` to score filling alone,
`HP_VERBOSE=1`). 50×35 mm hostile synthetic prints with 40 defects each. Baseline, 50 scenes:
- 600 dpi Normal: 92.9% of visible defects found, defect-pixel error 69.9 → 5.3 (0..255),
  global error 0.418 → 0.051, ~4 small false regions per patch. ~0.2 s per patch (≈1.8 s for
  a 6×4" print).
- Light: 83.6%, 0.7 false regions per patch. Strong: ~92%, ~5 per patch (meant for larger
  defects than the synthetic set has).
- 300 dpi Normal: 89.1%, ~6 false regions per patch.
Real dusty scans would be the better yardstick; none are in the corpus yet.

## Running without hardware
`HYPERSCAN_MOCK=1 cargo run --release -p hp-app`. Demo scanners also appear
automatically when SANE finds no devices. For CI, SANE's `test` backend is enabled in
`/etc/sane.d/dll.conf`.

## Packaging
Distributed as **one binary** (owner's choice; no AppImage). `packaging/build-release.sh`
builds `dist/HyperScan-<version>-linux-<arch>.tar.gz` (+ `.sha256`; release files are named
`<App>-<version>-<platform>-<architecture>`, and hold the binary as plain lowercase `hyperscan`) with the OCR models embedded via
`HYPERSCAN_BUNDLE_OCR`. It must stay a dynamically linked glibc binary (libsane and the
GL/windowing libraries are `dlopen`ed), so the build host's glibc is the minimum (CI:
ubuntu-24.04, glibc 2.39). `hyperscan install-desktop` writes a `.desktop` entry (from
`packaging/hyperscan.desktop`, `Exec` set to the binary's path) and the SVG icon into
`~/.local/share`. The `.github/workflows/ci.yml` workflow runs fmt, clippy, tests and the
benchmarks and builds the binary. Its release job then publishes (`.github/scripts/publish-release.sh`):
every push to main replaces the files of the rolling `dev` pre-release, a `v*` tag matching the
version makes a release, both with `build.json`. It uploads no Actions artifact (GitHub always zips
those, wrapping the tar.gz in a zip).

Versions and updates (owner, 2026-12-23): the version is in `Cargo.toml`, the build is the `ci.yml`
run number (never rename the file: that restarts the count), the channel release, dev or local
(`APP_BUILD`/`APP_CHANNEL` at compile time). `crates/hp-app/src/update.rs` has the About line and the
daily update check of the chosen channel's `build.json` (off by default in local builds; choices in
`update.json` beside the settings). It only notifies and links: never download or install. The same
file is in the owner's other Rust apps. Never create a version tag or release without asking.

(owner, 2026-12-25) Everything about the update check (on/off, Releases/Dev builds, Check Now
with its answer, Get it) is in the About dialog, not in the settings, in every one of the owner's
desktop apps. Check Now checks at once, whatever the daily limit and the on/off say.

Icon: `assets/hyperscan.svg` is the source ("Midnight Flatbed" v2: a dark flatbed on a dark
rounded tile, lid raised with foam lines and hinge tabs, mm ruler ticks on the glass edge, two small
landscape prints on the glass, a front panel with a progress slot, knobs, vents and a green LED, and a
red-orange laser line `#ff4520` near the front edge, matching the red end of the UI accent gradient).
`assets/icon-concepts/` holds the 30 alternative studies from the redesign (01 was chosen); they are
not used by the app. It is
deliberately static: KDE and most launchers cannot animate icons, so it is one chosen frame of an
animated concept, with the laser at 80% of the way from hinge to front (the lid then barely shows
the red cast, which keeps the outline clean at 16–22 px). It uses gradients and a Gaussian-blur
glow, both of which Slint's renderer handles. `assets/hyperscan.png` (512) and `hyperscan-128.png`
are rendered from it with headless Chromium, not drawn by hand; re-render them after editing the SVG.
Wordmark: "HyperScan" semibold with the tagline "SCAN · SPLIT · RESTORE" letter-spaced below.

## Roadmap / ideas
- Grow the real-scan corpus (`samples/lide400/` has 3 scans): white-bordered prints on the
  white lid, overlapping prints with no gap, near-black photos on black.
- Real dusty scans in the corpus, to tune `restore` beyond the synthetic set.
- A manual repair brush in the GUI (paint damage, fill with LaMa); a glass-dust map from a
  blank-bed scan (dust on the glass sits at fixed bed positions).
- Larger DDColor variant (needs our own ONNX export; the hosted one is the tiny 256² model).
- Opened images: XMP/IPTC in the crops; convert to sRGB for formats that cannot
  hold a profile (JPEG XL, PDF, BMP).
- Automatic photo orientation (faces/horizon) to set `quarter_turns`.
- Scanner hardware buttons (SANE sensor options) to trigger scans.
- EXIF date-taken / description editing for archives.

## Lunar Magma, About and the license

- Lunar Magma is the name the owner publishes this software under (owner, 2026-12-21). The About dialog (`AboutDialog` in `ui/app.slint`, opened at the end of the sidebar) shows its logo: three white layers in `assets/lunar-magma/` that `LunarMagmaLogo` colours with the highlight's gradient; the README uses the two SVGs beside them.
- HyperScan is MIT. It uses Slint under its Royalty-free license, which asks for attribution: keep the "Made with Slint" badge in the README and the line in the About dialog.
