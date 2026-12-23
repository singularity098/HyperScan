//! The window's place, size and maximised state: put back at start, noted while the app runs
//! and saved at exit.
//!
//! A Wayland client cannot place its window (or learn where it is), so on a Wayland desktop
//! the app runs through XWayland, like its siblings Tabby and Chippy. `HYPERSCAN_WAYLAND=1`
//! asks for native Wayland instead; then only the size and maximised state come back.

use crate::settings::{Settings, WindowPlace};
use slint::ComponentHandle;
use slint::winit_030::winit;
use std::cell::Cell;

/// The id the window gives the window manager (Wayland app id, X11 `WM_CLASS`); it matches
/// `hyperscan.desktop`, so taskbars show the right icon.
const APP_ID: &str = "hyperscan";

/// The smallest size `MainWindow` allows, in logical pixels.
const MIN_SIZE: (f32, f32) = (1000.0, 640.0);

thread_local! {
    /// The place and size the window had when last neither maximised nor minimised, and
    /// whether it is maximised. Kept here, not in the app state: window events can arrive
    /// while the app state is borrowed.
    static STATE: Cell<(Option<WindowPlace>, bool)> = const { Cell::new((None, false)) };
    /// Set once the window has been put back and has settled: the resizes of opening it are
    /// not the user's.
    static SETTLED: Cell<bool> = const { Cell::new(false) };
}

/// Where the window opens: read by the window-attributes hook as winit creates it.
static OPENING: std::sync::OnceLock<(Option<WindowPlace>, bool)> = std::sync::OnceLock::new();

/// Picks the winit backend (XWayland on a Wayland desktop unless `HYPERSCAN_WAYLAND=1`) and
/// has the window open where it was last time. Call before the window is created.
pub fn select_backend(settings: &Settings) {
    let place = settings
        .window
        .filter(|p| p.width > 100.0 && p.height > 100.0);
    let _ = OPENING.set((place, settings.maximized));
    STATE.with(|s| s.set((place, settings.maximized)));
    let native_wayland = matches!(
        std::env::var("HYPERSCAN_WAYLAND").as_deref(),
        Ok("1") | Ok("true")
    );
    let mut selector = slint::BackendSelector::new()
        .backend_name("winit".into())
        .with_winit_window_attributes_hook(window_attributes);
    let on_wayland = std::env::var_os("WAYLAND_DISPLAY").is_some();
    let has_x11 = std::env::var_os("DISPLAY").is_some();
    if on_wayland && has_x11 && !native_wayland {
        use winit::platform::x11::EventLoopBuilderExtX11;
        let mut b = winit::event_loop::EventLoop::<slint::winit_030::SlintEvent>::with_user_event();
        b.with_x11();
        selector = selector.with_winit_event_loop_builder(b);
        log::info!(
            "using XWayland, so the window's place can be restored (HYPERSCAN_WAYLAND=1 for native Wayland)"
        );
    }
    if let Err(e) = selector.select() {
        log::warn!("could not set up the window system as asked: {e}");
    }
}

fn window_attributes(a: winit::window::WindowAttributes) -> winit::window::WindowAttributes {
    use winit::platform::{wayland, x11};
    let a = wayland::WindowAttributesExtWayland::with_name(a, APP_ID, APP_ID);
    let mut a = x11::WindowAttributesExtX11::with_name(a, APP_ID, "HyperScan");
    if let Some(&(place, maximized)) = OPENING.get() {
        if let Some(WindowPlace {
            x: Some(x),
            y: Some(y),
            ..
        }) = place
        {
            a = a.with_position(winit::dpi::PhysicalPosition::new(x, y));
        }
        a = a.with_maximized(maximized);
    }
    a
}

/// Sizes the window as it was and, once winit has made it, maximises it again or moves it
/// onto a screen if its saved place is on none (a screen unplugged since). Also starts
/// noting how the user leaves the window. Call before `run`.
pub fn restore(ui: &crate::MainWindow) {
    use slint::winit_030::WinitWindowAccessor;
    let (place, maximized) = STATE.with(|s| s.get());
    let size =
        place.map(|p| slint::LogicalSize::new(p.width.max(MIN_SIZE.0), p.height.max(MIN_SIZE.1)));
    if let Some(size) = size {
        ui.window().set_size(size);
    }
    if maximized {
        ui.window().set_maximized(true);
    }
    let weak = ui.as_weak();
    let _ = slint::spawn_local(async move {
        let Some(ui) = weak.upgrade() else { return };
        if ui.window().winit_window().await.is_err() {
            return;
        }
        if maximized {
            // To winit directly: Slint already takes the window as maximised, and a window
            // manager can miss a maximise asked for before the window was mapped.
            ui.window().with_winit_window(|w| w.set_maximized(true));
        } else {
            // Showing the window can reset it to its preferred size.
            if let Some(size) = size {
                ui.window().set_size(size);
            }
            ui.window().with_winit_window(keep_on_screen);
        }
        slint::Timer::single_shot(std::time::Duration::from_secs(1), || {
            SETTLED.with(|s| s.set(true));
        });
    });

    let weak = ui.as_weak();
    ui.window().on_winit_window_event(move |w, e| {
        use slint::winit_030::EventResult;
        use winit::event::WindowEvent;
        if matches!(e, WindowEvent::Moved(_) | WindowEvent::Resized(_)) {
            let scale = w.scale_factor();
            w.with_winit_window(|w| note(w, scale));
        }
        // Files dragged in from a file manager (X11 and XWayland; winit has no support for
        // it on native Wayland). Several files come as one event each.
        let hover = match e {
            WindowEvent::HoveredFile(_) => Some(true),
            WindowEvent::HoveredFileCancelled => Some(false),
            WindowEvent::DroppedFile(path) => {
                let path = path.clone();
                crate::post(move |a| a.open_file(path));
                Some(false)
            }
            _ => None,
        };
        if let (Some(hover), Some(ui)) = (hover, weak.upgrade()) {
            ui.set_drop_hover(hover);
        }
        EventResult::Propagate
    });
}

/// Notes whether the window is maximised, and its place and size while it is neither
/// maximised nor minimised (that is what un-maximising goes back to).
fn note(w: &winit::window::Window, scale: f32) {
    if !SETTLED.with(|s| s.get()) || w.is_minimized() == Some(true) {
        return;
    }
    let maximized = w.is_maximized();
    STATE.with(|s| {
        let (mut place, _) = s.get();
        if !maximized && w.fullscreen().is_none() {
            let size = w.inner_size();
            if size.width > 0 && size.height > 0 {
                let pos = w.outer_position().ok();
                place = Some(WindowPlace {
                    x: pos.map(|p| p.x),
                    y: pos.map(|p| p.y),
                    width: size.width as f32 / scale,
                    height: size.height as f32 / scale,
                });
            }
        }
        s.set((place, maximized));
    });
}

/// Copies the window's state into `settings` (to be saved).
pub fn remember(ui: &crate::MainWindow, settings: &mut Settings) {
    use slint::winit_030::WinitWindowAccessor;
    let scale = ui.window().scale_factor();
    ui.window().with_winit_window(|w| note(w, scale));
    let (place, maximized) = STATE.with(|s| s.get());
    settings.window = place;
    settings.maximized = maximized;
}

/// Moves the window to the middle of the primary screen when the corner of its title bar is
/// on no screen.
fn keep_on_screen(w: &winit::window::Window) {
    let Ok(pos) = w.outer_position() else { return };
    let (x, y) = (pos.x + 40, pos.y + 20);
    let mut monitors = w.available_monitors().peekable();
    if monitors.peek().is_none() {
        return;
    }
    let visible = monitors.any(|m| {
        let (mp, ms) = (m.position(), m.size());
        x >= mp.x && y >= mp.y && x < mp.x + ms.width as i32 && y < mp.y + ms.height as i32
    });
    if visible {
        return;
    }
    let Some(m) = w
        .primary_monitor()
        .or_else(|| w.available_monitors().next())
    else {
        return;
    };
    let (mp, ms) = (m.position(), m.size());
    let size = w.outer_size();
    let cx = mp.x + (ms.width as i32 - size.width as i32).max(0) / 2;
    let cy = mp.y + (ms.height as i32 - size.height as i32).max(0) / 2;
    w.set_outer_position(winit::dpi::PhysicalPosition::new(cx, cy));
}
