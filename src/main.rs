//! Standalone tilt & center-of-rotation tool.
//!
//! Usage: `tilt_center_of_rotation [checkpoint.h5] [--called-from-app]`
//! With a path the stack loads immediately; without one the window opens
//! empty and the stack is loaded from the 📂 button.

use tilt_center_of_rotation::app::TiltCorApp;

fn main() -> eframe::Result<()> {
    tilt_center_of_rotation::logger::init();
    let path = std::env::args()
        .skip(1)
        .find(|a| !a.starts_with("--"))
        .map(std::path::PathBuf::from);
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1280.0, 860.0])
            .with_title("Tilt & Center of Rotation"),
        ..Default::default()
    };
    eframe::run_native(
        "tilt_center_of_rotation",
        options,
        Box::new(move |cc| {
            install_fonts(&cc.egui_ctx);
            cc.egui_ctx.set_theme(tilt_center_of_rotation::theme::load());
            cc.egui_ctx.set_zoom_factor(tilt_center_of_rotation::zoom::load());
            Ok(Box::new(TiltCorApp::new(path)))
        }),
    )
}

/// egui's proportional family (Ubuntu-Light + the emoji fonts) has no glyph
/// for the arrows (→ ← ↑ ↓), bullets and similar symbols used in the labels,
/// which then show up as squares; the bundled monospace font Hack has them,
/// so it is appended as the last fallback of the proportional family.
fn install_fonts(ctx: &eframe::egui::Context) {
    let mut fonts = eframe::egui::FontDefinitions::default();
    if let Some(family) = fonts.families.get_mut(&eframe::egui::FontFamily::Proportional) {
        if !family.iter().any(|f| f == "Hack") {
            family.push("Hack".to_owned());
        }
    }
    ctx.set_fonts(fonts);
}
