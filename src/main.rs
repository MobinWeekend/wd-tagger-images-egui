#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod backend;
mod categories;
mod metadata;
mod original_files;
mod tags;
mod worker;

#[cfg(windows)]
mod windows_metadata;


fn main() -> eframe::Result {
    let native_options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_title("WaifuDiffusion Tagger — Rust")
            .with_inner_size([1440.0, 920.0])
            .with_min_inner_size([960.0, 680.0]),
        ..Default::default()
    };

    eframe::run_native(
        "WaifuDiffusion Tagger — Rust",
        native_options,
        Box::new(|cc| Ok(Box::new(app::WdTaggerApp::new(cc)))),
    )
}
