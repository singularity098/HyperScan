# HyperScan

A fast, dark-themed scanner app for Linux. HyperScan's main feature is **rapid photo scanning**:
lay several prints on the flatbed, press one button, and get each photo cropped, straightened
and saved as its own file.

![HyperScan: three photos found on a black sheet, ready to scan](docs/screenshot.webp)

- **Automatic multi-photo splitting** in pure Rust. Edges are located to a fraction of a
  pixel and straightened with bicubic resampling.
- **Live crop preview.** The preview scan shows exactly what will be cut out. You can drag
  boxes to move them, drag corners to resize, use the handle to rotate, or draw a new box.
  A magnifier appears beside the pointer at box corners (or while `Shift` is held) for
  precise placement. Untouched boxes are re-fitted on the full-resolution scan for maximum
  precision.
- **Crop any image file.** Open a picture in place of a preview scan and use the same boxes
  to cut, straighten and restore parts of it. No scanner needed.
- **Only the needed area is scanned** at high resolution, which saves time.
- **Colour correction:** Auto, Restore faded (per-channel recovery of colour-shifted
  prints), Vivid and Monochrome, or none.
- **Dust and scratch removal** (Light / Normal / Strong). Specks, hairs and scratches are
  found by their size, shape, colourlessness and crisp edges, then filled from the
  surrounding texture. Only defect pixels change.
- **AI restoration on the CPU** (optional, ~410 MB download): colourise black-and-white
  (and sepia-toned) photos with DDColor, and fill large damage with LaMa (used together with
  dust removal). Both run in pure Rust (`rten`), so
  no GPU is needed.
- **Documents:** deskew, paper whitening, black & white, multi-page scanning through the
  document feeder, and **OCR** into searchable PDFs (pure-Rust `ocrs` engine, models
  bundled).
- **Formats:** JPEG, PNG, TIFF, JPEG XL (lossless), WebP (lossless), BMP and PDF. PNG, TIFF
  and JXL support 16-bit, and DPI metadata is written where the format supports it.
- **Works with any SANE scanner.** The system's SANE library and drivers are loaded at
  runtime. Defaults are tuned for the Canon CanoScan LiDE 400.
- **Remembers your setup:** all settings, plus the window's position, size and maximised
  state, are restored at the next start.

## Install

HyperScan is a single binary, `hyperscan`. Download `HyperScan-*-linux-x86_64.tar.gz` (no
GitHub account needed) from the
[latest release](https://github.com/singularity098/HyperScan/releases/latest), or the
[development build](https://github.com/singularity098/HyperScan/releases/tag/dev) of the newest
code, and extract it somewhere permanent, for example `~/.local/bin`:

```bash
tar -xzf HyperScan-*-linux-x86_64.tar.gz -C ~/.local/bin
```

```bash
hyperscan install-desktop   # optional: add it to the application menu
```

Run `hyperscan` without arguments to open the app. It needs glibc 2.39 or newer
(Ubuntu 24.04, Fedora 40, Debian 13 or later). The OCR models are built in. The AI models
are not: when you turn on an AI option, the app offers a **Download** button (or run
`hyperscan fetch-models ai`).

On a Wayland desktop the app runs through XWayland, so it can restore its window position.
Set `HYPERSCAN_WAYLAND=1` to run it as a native Wayland client instead.

You need your distribution's SANE package (`sane`, `sane-backends` or `libsane1`). Check
that your scanner shows up with `scanimage -L`.

Once a day the app looks whether there's a newer build and shows a notice linking to its
release page; turn that off, include development builds or check at once with **Check Now** in About.
It never downloads or installs anything.

## Tips for photo scanning

- **Put a black sheet of paper or card behind the photos**, under the lid. It gives the most
  reliable edge detection, especially for photos with white borders.
- Leave a few millimetres between prints. HyperScan can split photos that touch, but gaps
  are more reliable.
- Pick the background you used under **Background behind photos** (or leave it on
  Auto-detect).
- **Preview** scans the whole bed at 150 dpi (lower previews merge prints that sit close
  together). **Scan photos** then scans only the area around the boxes at full resolution.
- 600 dpi (the default) captures everything a typical print holds. Use 1200 dpi with 16-bit
  TIFF for archival masters or small prints you want to enlarge.
- **Zoom** with the mouse wheel (around the pointer), the toolbar or `+` / `-`; `0` fits the
  whole image, `1` shows it at 100%. Drag with the middle or right button, or with `Space` held,
  to move around.
- On the canvas: drag on empty space to add a box, `Del` or `Backspace` removes the selected
  box, `r` / `R` rotate its output clockwise / anticlockwise, and holding `Shift` shows the
  magnifier anywhere. While the magnifier is shown, the mouse wheel changes its zoom (2–16×);
  `Ctrl` + wheel still zooms the canvas.

## Cropping an image file

**Open image…** in the toolbar puts a JPEG, PNG, TIFF, WebP or BMP file on the canvas. So does
dropping one on the window (except with `HYPERSCAN_WAYLAND=1`).

- Draw as many boxes as you like and press **Save crops**. Each box becomes its own file in the
  output folder; without boxes, the whole image is saved. The original is never changed.
- Boxes that are not rotated copy the original pixels exactly (choose PNG or TIFF to keep them
  that way in the file). Colour correction and restoration apply as they do to scans.
- For an existing scan with several prints in it, press **Detect photos**.
- In **Documents** mode the image (or the part inside the box) is cleaned up like a scanned
  page, with OCR, and can be combined with other pages in one PDF.
- `{name}` in the file name pattern is the name of the opened file (`document` for PDFs of
  several pages).
- Crops keep the photo's EXIF data (date taken, camera, description, **and the GPS location**
  if there is one, unless **Remove location** is on) and its colour profile. Orientation and size are updated; the thumbnail and
  maker notes are left out, since they can show what you cropped away. PDF and BMP files cannot
  hold any of this, and JPEG XL files get the EXIF data but no profile. XMP and IPTC data is not
  carried over.
- Transparent areas become white.

**Preview** or **Close image** goes back to the scanner.

- Under a saved result, ⟳ rotates the file and ✕ moves it to the trash.

## Command line

Given arguments, the same binary works as a command-line tool (`hyperscan --help`):

```bash
hyperscan split scans/*.png -o photos --color restore          # split existing scans
hyperscan restore old/*.jpg -o clean --dust normal --colorize  # restore photos
hyperscan fetch-models ai                                      # AI models (~410 MB)
hyperscan ocr page1.png page2.png --pdf doc.pdf                # OCR to searchable PDF
hyperscan devices                                              # list scanners
hyperscan install-desktop --remove                             # remove the menu entry
```

`split` and `restore` keep EXIF data and colour profiles, as described above.
`--strip-location` leaves the GPS location out. They also take `--dust
off|light|normal|strong`, `--ai-fill`, `--colorize`, `--format jpg|png|tif|jxl|webp|bmp` and
`--quality`. `split --overlay` writes an image of what it found, and `restore
--show-defects` marks the defects it removed in red.

## Building

```bash
cargo build --release          # target/release/hyperscan (OCR models downloaded on first use)
HYPERSCAN_MOCK=1 cargo run --release -p hp-app   # run with demo scanners, no hardware needed
./packaging/build-release.sh   # dist/HyperScan-<version>-linux-<arch>.tar.gz, OCR models embedded
```

## License

[MIT](LICENSE). Slint is used under its Royalty-free license. The optional AI models are downloaded separately and are Apache-2.0:
[LaMa](https://github.com/advimman/lama) (ONNX export by
[Carve](https://huggingface.co/Carve/LaMa-ONNX)) and
[DDColor](https://github.com/piddnad/DDColor) (ONNX export by
[Qualcomm AI Hub](https://huggingface.co/qualcomm/DDColor)).

<a href="https://slint.dev"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/slint-ui/slint/master/logo/MadeWithSlint-logo-dark.svg">
  <img src="https://raw.githubusercontent.com/slint-ui/slint/master/logo/MadeWithSlint-logo-light.svg" alt="Made with Slint" width="130">
</picture></a>

<p align="center">
  <sub>HyperScan is free software by</sub><br><br>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/lunar-magma/lunar-magma-dark.svg">
    <img src="assets/lunar-magma/lunar-magma-light.svg" alt="Lunar Magma" width="200">
  </picture>
</p>
