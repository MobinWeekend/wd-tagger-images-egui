use std::{
    collections::{HashMap, HashSet},
    path::{Path, PathBuf},
};

use eframe::egui::{self, ColorImage, TextureHandle, TextureOptions};

const PREVIEW_MAX_DIMENSION: u32 = 256;

use crate::{
    backend::{default_model, model_directory, ImageTagResult, MODEL_REPOSITORIES, TaggerSettings},
    categories::classify_tags,
    original_files::{FileSignature, collect_image_files, is_supported_image},
    tags::{TagSeparator, format_tags, parse_tags},
    worker::{WorkerCommand, WorkerEvent, WorkerHandle},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Images,
    Text,
}

struct ImageEntry {
    path: PathBuf,
    signature: Option<FileSignature>,
    result: Option<ImageTagResult>,
}

struct TextEntry {
    path: PathBuf,
    output: Option<String>,
}

pub struct WdTaggerApp {
    worker: WorkerHandle,
    mode: Mode,
    images: Vec<ImageEntry>,
    texts: Vec<TextEntry>,
    selected_images: HashSet<PathBuf>,
    selected_texts: HashSet<PathBuf>,
    active_image: Option<PathBuf>,
    active_text: Option<PathBuf>,
    preview: Option<(PathBuf, TextureHandle)>,

    model_repo: String,
    settings: TaggerSettings,
    tag_editor: String,
    text_editor: String,
    batch_editor: String,
    batch_remove: bool,

    busy: bool,
    progress: f32,
    status: String,
    inference_backend: String,
    last_errors: Vec<String>,
    show_overwrite_dialog: bool,
    overwrite_acknowledged: bool,
}

fn open_directory(path: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(path)?;

    #[cfg(target_os = "windows")]
    {
        // Use the Windows Shell's explicit `explore` verb instead of starting
        // explorer.exe directly. Explorer is a single-instance shell process;
        // launching it as a child process can succeed while the shell ignores
        // the supplied argument and leaves the user at its default location.
        use std::os::windows::ffi::OsStrExt;
        use windows_sys::Win32::{
            UI::{
                Shell::ShellExecuteW,
                WindowsAndMessaging::SW_SHOWNORMAL,
            },
        };

        let operation: Vec<u16> = "explore".encode_utf16().chain(std::iter::once(0)).collect();
        let target: Vec<u16> = path.as_os_str().encode_wide().chain(std::iter::once(0)).collect();

        // ShellExecuteW returns an HINSTANCE-compatible value. Values <= 32
        // are documented Win32/Shell error codes, not successful launches.
        let result = unsafe {
            ShellExecuteW(
                std::ptr::null_mut(),
                operation.as_ptr(),
                target.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                SW_SHOWNORMAL,
            )
        };
        if (result as isize) <= 32 {
            return Err(std::io::Error::other(format!(
                "Windows could not open the model folder (ShellExecuteW code {})",
                result as isize
            )));
        }
    }

    #[cfg(target_os = "macos")]
    {
        std::process::Command::new("open").arg(path).spawn()?;
    }

    #[cfg(all(unix, not(target_os = "macos")))]
    {
        std::process::Command::new("xdg-open").arg(path).spawn()?;
    }

    #[cfg(not(any(windows, unix)))]
    {
        let _ = path;
        return Err(std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            "opening folders is not supported on this platform",
        ));
    }

    Ok(())
}

impl WdTaggerApp {
    pub fn new(_cc: &eframe::CreationContext<'_>) -> Self {
        Self {
            worker: WorkerHandle::spawn(),
            mode: Mode::Images,
            images: Vec::new(),
            texts: Vec::new(),
            selected_images: HashSet::new(),
            selected_texts: HashSet::new(),
            active_image: None,
            active_text: None,
            preview: None,
            model_repo: default_model().to_owned(),
            settings: TaggerSettings::default(),
            tag_editor: String::new(),
            text_editor: String::new(),
            batch_editor: String::new(),
            batch_remove: false,
            busy: false,
            progress: 0.0,
            status: "Add images or text files to begin".into(),
            inference_backend: "Not initialized".into(),
            last_errors: Vec::new(),
            show_overwrite_dialog: false,
            overwrite_acknowledged: false,
        }
    }

    fn poll_worker(&mut self, ctx: &egui::Context) {
        // Drain the receiver before mutating `self`; iterating directly over the
        // receiver keeps an immutable borrow of `self.worker` alive for the loop.
        let events = self.worker.events.try_iter().collect::<Vec<_>>();
        for event in events {
            match event {
                WorkerEvent::Progress(message) => {
                    self.status = message;
                    self.progress = 0.0;
                }
                WorkerEvent::InferenceBackend(backend) => {
                    self.inference_backend = backend;
                }
                WorkerEvent::DownloadProgress { message, fraction } => {
                    self.status = message;
                    self.progress = fraction.clamp(0.0, 1.0);
                }
                WorkerEvent::ImageProgress { index, total, path } => {
                    self.status = format!("Tagging image {index}/{total}: {}", path.file_name().unwrap_or_default().to_string_lossy());
                    self.progress = index as f32 / total.max(1) as f32;
                }
                WorkerEvent::SignaturesDone(signatures) => {
                    let mut unavailable = 0;
                    for (path, signature) in signatures {
                        if let Some(entry) = self.images.iter_mut().find(|entry| entry.path == path) {
                            if signature.is_none() { unavailable += 1; }
                            entry.signature = signature;
                        }
                    }
                    if unavailable > 0 {
                        self.status = format!("Could not capture a safety fingerprint for {unavailable} file(s); those files cannot be overwritten.");
                    }
                }
                WorkerEvent::ImagesDone { results, errors } => {
                    for (path, result) in results {
                        if let Some(entry) = self.images.iter_mut().find(|entry| entry.path == path) {
                            entry.result = Some(result);
                        }
                    }
                    self.last_errors = errors;
                    self.busy = false;
                    self.progress = 1.0;
                    let count = self.images.iter().filter(|entry| entry.result.is_some()).count();
                    self.status = format!("Tag generation finished. {count} image(s) have results.");
                    if let Some(path) = self.active_image.clone() {
                        self.sync_image_editor(&path);
                    } else if let Some(path) = self.images.iter().find(|entry| entry.result.is_some()).map(|entry| entry.path.clone()) {
                        self.activate_image(path);
                    }
                }
                WorkerEvent::TextsDone { results, errors } => {
                    for (path, output) in results {
                        if let Some(entry) = self.texts.iter_mut().find(|entry| entry.path == path) {
                            entry.output = Some(output);
                        }
                    }
                    self.last_errors = errors;
                    self.busy = false;
                    self.progress = 1.0;
                    let count = self.texts.iter().filter(|entry| entry.output.is_some()).count();
                    self.status = format!("Text processing finished. {count} file(s) processed.");
                    if let Some(path) = self.active_text.clone() {
                        self.sync_text_editor(&path);
                    } else if let Some(path) = self.texts.iter().find(|entry| entry.output.is_some()).map(|entry| entry.path.clone()) {
                        self.activate_text(path);
                    }
                }
                WorkerEvent::OverwriteDone { results, preflight_error } => {
                    self.busy = false;
                    if let Some(error) = preflight_error {
                        self.status = error;
                    } else {
                        let mut updated = 0;
                        let mut errors = Vec::new();
                        for (path, result) in results {
                            match result {
                                Ok(signature) => {
                                    if let Some(entry) = self.images.iter_mut().find(|entry| entry.path == path) {
                                        entry.signature = Some(signature);
                                    }
                                    updated += 1;
                                }
                                Err(error) => errors.push(format!("{}: {error}", path.display())),
                            }
                        }
                        self.status = format!("Overwrote metadata in {updated} file(s). {} error(s).", errors.len());
                        self.last_errors = errors;
                    }
                    self.progress = 1.0;
                }
                WorkerEvent::ExportDone(result) => {
                    self.busy = false;
                    self.progress = 1.0;
                    match result {
                        Ok(path) => self.status = format!("Exported: {}", path.display()),
                        Err(error) => self.status = format!("Export failed: {error}"),
                    }
                }
                WorkerEvent::Failed(error) => {
                    self.busy = false;
                    self.progress = 0.0;
                    self.status = format!("Operation failed: {error}");
                }
            }
        }
        if self.busy {
            ctx.request_repaint_after(std::time::Duration::from_millis(80));
        }
    }

    fn activate_image(&mut self, path: PathBuf) {
        self.active_image = Some(path.clone());
        self.preview = None;
        self.sync_image_editor(&path);
    }

    fn sync_image_editor(&mut self, path: &Path) {
        self.tag_editor = self.images.iter()
            .find(|entry| entry.path == path)
            .and_then(|entry| entry.result.as_ref())
            .map(|result| format_tags(&result.tags, self.settings.tag_separator))
            .unwrap_or_default();
    }

    fn activate_text(&mut self, path: PathBuf) {
        self.active_text = Some(path.clone());
        self.sync_text_editor(&path);
    }

    fn sync_text_editor(&mut self, path: &Path) {
        self.text_editor = self.texts.iter()
            .find(|entry| entry.path == path)
            .and_then(|entry| entry.output.clone())
            .unwrap_or_else(|| std::fs::read_to_string(path).unwrap_or_default());
    }

    fn add_image_paths(&mut self, paths: Vec<PathBuf>) {
        if self.busy { return; }
        let mut added = Vec::new();
        for input in paths {
            let candidates = if input.is_dir() {
                match collect_image_files(&input) {
                    Ok(paths) => paths,
                    Err(error) => {
                        self.last_errors.push(format!("{}: {error}", input.display()));
                        Vec::new()
                    }
                }
            } else if is_supported_image(&input) {
                vec![input]
            } else {
                Vec::new()
            };
            for path in candidates {
                let canonical = std::fs::canonicalize(&path).unwrap_or(path);
                if !self.images.iter().any(|entry| entry.path == canonical) {
                    self.images.push(ImageEntry { path: canonical.clone(), signature: None, result: None });
                    added.push(canonical);
                }
            }
        }
        if !added.is_empty() {
            if self.active_image.is_none() {
                self.activate_image(added[0].clone());
            }
            let count = added.len();
            let _ = self.worker.commands.send(WorkerCommand::CaptureSignatures { files: added });
            self.status = format!("Added {count} image(s). Capturing file fingerprints…");
        } else {
            self.status = "No new supported image files were found.".into();
        }
    }

    fn add_text_paths(&mut self, paths: Vec<PathBuf>) {
        if self.busy { return; }
        let mut added = Vec::new();
        for input in paths {
            let candidates = if input.is_dir() {
                walkdir::WalkDir::new(&input).follow_links(false).into_iter()
                    .filter_map(Result::ok)
                    .filter(|entry| entry.file_type().is_file() && entry.path().extension().is_some_and(|ext| ext.eq_ignore_ascii_case("txt")))
                    .map(|entry| entry.path().to_path_buf())
                    .collect::<Vec<_>>()
            } else if input.extension().is_some_and(|ext| ext.eq_ignore_ascii_case("txt")) {
                vec![input]
            } else {
                Vec::new()
            };
            for path in candidates {
                let canonical = std::fs::canonicalize(&path).unwrap_or(path);
                if !self.texts.iter().any(|entry| entry.path == canonical) {
                    self.texts.push(TextEntry { path: canonical.clone(), output: None });
                    added.push(canonical);
                }
            }
        }
        if !added.is_empty() {
            if self.active_text.is_none() { self.activate_text(added[0].clone()); }
            self.status = format!("Added {} text file(s).", added.len());
        } else {
            self.status = "No new TXT files were found.".into();
        }
    }

    fn handle_dropped_files(&mut self, ctx: &egui::Context) {
        let dropped = ctx.input(|input| input.raw.dropped_files.clone());
        if dropped.is_empty() { return; }
        let paths = dropped.into_iter().map(|file| file.path().to_path_buf()).collect::<Vec<_>>();
        match self.mode {
            Mode::Images => self.add_image_paths(paths),
            Mode::Text => self.add_text_paths(paths),
        }
    }

    fn generate(&mut self) {
        if self.busy { return; }
        let files = self.images.iter().map(|entry| entry.path.clone()).collect::<Vec<_>>();
        if files.is_empty() {
            self.status = "Add images before generating tags.".into();
            return;
        }
        self.last_errors.clear();
        self.busy = true;
        self.progress = 0.0;
        self.status = "Starting image tagging…".into();
        if self.worker.commands.send(WorkerCommand::GenerateImages {
            files,
            model_repo: self.model_repo.clone(),
            settings: self.settings.clone(),
        }).is_err() {
            self.busy = false;
            self.status = "The background worker is not available.".into();
        }
    }

    fn process_texts(&mut self) {
        if self.busy { return; }
        let files = self.texts.iter().map(|entry| entry.path.clone()).collect::<Vec<_>>();
        if files.is_empty() {
            self.status = "Add TXT files before processing.".into();
            return;
        }
        self.last_errors.clear();
        self.busy = true;
        self.progress = 0.0;
        if self.worker.commands.send(WorkerCommand::ProcessTexts { files, settings: self.settings.clone() }).is_err() {
            self.busy = false;
            self.status = "The background worker is not available.".into();
        } else {
            self.status = "Processing text files…".into();
        }
    }

    fn active_image_index(&self) -> Option<usize> {
        self.active_image.as_ref().and_then(|path| self.images.iter().position(|entry| &entry.path == path))
    }

    fn active_text_index(&self) -> Option<usize> {
        self.active_text.as_ref().and_then(|path| self.texts.iter().position(|entry| &entry.path == path))
    }

    fn selected_or_all_tagged_images(&self) -> Vec<usize> {
        self.images.iter().enumerate()
            .filter(|(_, entry)| entry.result.is_some())
            .filter(|(_, entry)| self.selected_images.is_empty() || self.selected_images.contains(&entry.path))
            .map(|(index, _)| index)
            .collect()
    }

    fn apply_editor(&mut self) {
        if let Some(index) = self.active_image_index() {
            let filename = self.images[index].path.file_name().unwrap_or_default().to_string_lossy().into_owned();
            let tags = parse_tags(&self.tag_editor);
            let result = self.images[index].result.get_or_insert_with(ImageTagResult::default);
            result.tags = tags;
            self.status = format!("Updated tags for {filename}.");
        }
    }

    fn apply_batch_edit(&mut self) {
        let indexes = self.selected_or_all_tagged_images();
        if indexes.is_empty() {
            self.status = "No tagged images in the target selection.".into();
            return;
        }
        let changes = parse_tags(&self.batch_editor);
        if changes.is_empty() {
            self.status = "Enter one or more tags for the batch edit.".into();
            return;
        }
        for index in &indexes {
            if let Some(result) = self.images[*index].result.as_mut() {
                if self.batch_remove {
                    let remove = changes.iter().map(String::as_str).collect::<HashSet<_>>();
                    result.tags.retain(|tag| !remove.contains(tag.as_str()));
                } else {
                    let mut seen = result.tags.iter().cloned().collect::<HashSet<_>>();
                    for tag in &changes {
                        if seen.insert(tag.clone()) { result.tags.push(tag.clone()); }
                    }
                }
            }
        }
        if let Some(index) = self.active_image_index() {
            if let Some(result) = &self.images[index].result {
                self.tag_editor = format_tags(&result.tags, self.settings.tag_separator);
            }
        }
        self.status = format!("Batch edit applied to {} image(s).", indexes.len());
    }

    fn remove_images(&mut self) {
        let remove = if self.selected_images.is_empty() {
            self.active_image.iter().cloned().collect::<HashSet<_>>()
        } else {
            self.selected_images.clone()
        };
        self.images.retain(|entry| !remove.contains(&entry.path));
        self.selected_images.clear();
        if self.active_image.as_ref().is_some_and(|path| remove.contains(path)) {
            self.active_image = self.images.first().map(|entry| entry.path.clone());
            self.preview = None;
            self.tag_editor.clear();
            if let Some(path) = self.active_image.clone() { self.sync_image_editor(&path); }
        }
        self.status = format!("Removed {} image(s) from the batch.", remove.len());
    }

    fn remove_texts(&mut self) {
        let remove = if self.selected_texts.is_empty() {
            self.active_text.iter().cloned().collect::<HashSet<_>>()
        } else {
            self.selected_texts.clone()
        };
        self.texts.retain(|entry| !remove.contains(&entry.path));
        self.selected_texts.clear();
        if self.active_text.as_ref().is_some_and(|path| remove.contains(path)) {
            self.active_text = self.texts.first().map(|entry| entry.path.clone());
            self.text_editor.clear();
            if let Some(path) = self.active_text.clone() { self.sync_text_editor(&path); }
        }
        self.status = format!("Removed {} text file(s) from the batch.", remove.len());
    }

    fn move_selected(&mut self, direction: isize) {
        if direction < 0 {
            for index in 1..self.images.len() {
                if self.selected_images.contains(&self.images[index].path)
                    && !self.selected_images.contains(&self.images[index - 1].path)
                {
                    self.images.swap(index, index - 1);
                }
            }
        } else {
            for index in (0..self.images.len().saturating_sub(1)).rev() {
                if self.selected_images.contains(&self.images[index].path)
                    && !self.selected_images.contains(&self.images[index + 1].path)
                {
                    self.images.swap(index, index + 1);
                }
            }
        }
    }

    fn show_settings(&mut self, ui: &mut egui::Ui) {
        let previous_separator = self.settings.tag_separator;
        let rule_hint = match self.settings.tag_separator {
            TagSeparator::Semicolon => "tag; another tag",
            TagSeparator::CommaSpace => "tag, another tag",
        };
        egui::CollapsingHeader::new("Model and tagging settings")
            .default_open(false)
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label("Model");
                    egui::ComboBox::from_id_salt("wd-model-repository")
                        .selected_text(self.model_repo.as_str())
                        .width(ui.available_width())
                        .show_ui(ui, |ui| {
                            for repo in MODEL_REPOSITORIES {
                                ui.selectable_value(&mut self.model_repo, (*repo).to_owned(), *repo);
                            }
                        });
                });
                let model_folder = model_directory(&self.model_repo);
                ui.horizontal_wrapped(|ui| {
                    if ui.button("Open model folder").clicked() {
                        match open_directory(&model_folder) {
                            Ok(()) => {
                                self.status = format!("Opened model folder: {}", model_folder.display());
                            }
                            Err(error) => {
                                self.status = format!("Could not open model folder: {error}");
                            }
                        }
                    }
                    ui.label(
                        egui::RichText::new(model_folder.display().to_string())
                            .small()
                            .weak(),
                    );
                });
                ui.columns(2, |columns| {
                    columns[0].add(egui::Slider::new(&mut self.settings.general_threshold, 0.0..=1.0).text("General threshold"));
                    columns[1].add(egui::Slider::new(&mut self.settings.character_threshold, 0.0..=1.0).text("Character threshold"));
                });
                ui.horizontal_wrapped(|ui| {
                    ui.checkbox(&mut self.settings.general_mcut, "MCut: general tags");
                    ui.checkbox(&mut self.settings.character_mcut, "MCut: character tags");
                    ui.checkbox(&mut self.settings.merge_characters, "Merge character tags into output");
                });
                ui.horizontal(|ui| {
                    ui.label("Prepend");
                    ui.add(egui::TextEdit::singleline(&mut self.settings.prepend).hint_text(rule_hint).desired_width(ui.available_width()));
                });
                ui.horizontal(|ui| {
                    ui.label("Append");
                    ui.add(egui::TextEdit::singleline(&mut self.settings.append).hint_text(rule_hint).desired_width(ui.available_width()));
                });
                ui.horizontal(|ui| {
                    ui.label("Remove");
                    ui.add(egui::TextEdit::singleline(&mut self.settings.remove).hint_text(rule_hint).desired_width(ui.available_width()));
                });
                ui.horizontal(|ui| {
                    ui.label("Tag separator");
                    egui::ComboBox::from_id_salt("wd-tag-separator")
                        .selected_text(self.settings.tag_separator.label())
                        .show_ui(ui, |ui| {
                            ui.selectable_value(
                                &mut self.settings.tag_separator,
                                TagSeparator::Semicolon,
                                TagSeparator::Semicolon.label(),
                            );
                            ui.selectable_value(
                                &mut self.settings.tag_separator,
                                TagSeparator::CommaSpace,
                                TagSeparator::CommaSpace.label(),
                            );
                        });
                });
                ui.label(egui::RichText::new("Controls editor text, TXT exports, and the PNG Tags text field. XMP keywords remain separate values; Windows XPKeywords retains its standard semicolon delimiter.").small().weak());
                ui.label(egui::RichText::new("The first run downloads the ONNX model and label CSV into your user cache.").small().weak());
            });

        if previous_separator != self.settings.tag_separator {
            let separator = self.settings.tag_separator;
            self.tag_editor = format_tags(&parse_tags(&self.tag_editor), separator);
            self.batch_editor = format_tags(&parse_tags(&self.batch_editor), separator);
            self.text_editor = format_tags(&parse_tags(&self.text_editor), separator);
            for entry in &mut self.texts {
                if let Some(output) = &mut entry.output {
                    *output = format_tags(&parse_tags(output), separator);
                }
            }
        }
    }

    fn show_image_queue(&mut self, root_ui: &mut egui::Ui) {
        egui::Panel::left("wd-batch-list")
            .resizable(true)
            .default_size(300.0)
            .min_size(220.0)
            .show(root_ui, |ui| {
                ui.heading("Image batch");
                ui.horizontal(|ui| {
                    if ui.add_enabled(!self.busy, egui::Button::new("Add images…")).clicked() {
                        if let Some(files) = egui_file_dialog_images() { self.add_image_paths(files); }
                    }
                    if ui.add_enabled(!self.busy, egui::Button::new("Add folder…")).clicked() {
                        if let Some(folder) = rfd::FileDialog::new().pick_folder() { self.add_image_paths(vec![folder]); }
                    }
                });
                ui.horizontal(|ui| {
                    if ui.button("Select all").clicked() { self.selected_images = self.images.iter().map(|entry| entry.path.clone()).collect(); }
                    if ui.button("None").clicked() { self.selected_images.clear(); }
                    if ui.add_enabled(!self.busy, egui::Button::new("Remove")).clicked() { self.remove_images(); }
                });
                ui.horizontal(|ui| {
                    if ui.add_enabled(!self.busy, egui::Button::new("↑ Move up")).clicked() { self.move_selected(-1); }
                    if ui.add_enabled(!self.busy, egui::Button::new("↓ Move down")).clicked() { self.move_selected(1); }
                    if ui.add_enabled(!self.busy, egui::Button::new("Clear")).clicked() {
                        self.images.clear(); self.selected_images.clear(); self.active_image = None; self.preview = None; self.tag_editor.clear();
                        self.status = "Image batch cleared.".into();
                    }
                });
                ui.separator();
                ui.label(format!("{} image(s) · {} selected", self.images.len(), self.selected_images.len()));
                egui::ScrollArea::vertical()
                    .id_salt("wd-image-queue-scroll")
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        for index in 0..self.images.len() {
                            let path = self.images[index].path.clone();
                            let selected = self.selected_images.contains(&path);
                            let active = self.active_image.as_ref() == Some(&path);
                            let tagged = self.images[index].result.is_some();
                            let signature_ok = self.images[index].signature.is_some();
                            ui.horizontal(|ui| {
                                let mut checked = selected;
                                if ui.checkbox(&mut checked, "").changed() {
                                    if checked { self.selected_images.insert(path.clone()); }
                                    else { self.selected_images.remove(&path); }
                                }
                                let label = path.file_name().unwrap_or_default().to_string_lossy();
                                let prefix = if tagged { "● " } else if signature_ok { "○ " } else { "◌ " };
                                if ui.selectable_label(active, format!("{prefix}{label}")).clicked() {
                                    self.activate_image(path.clone());
                                }
                            });
                        }
                    });
                ui.separator();
                ui.label(egui::RichText::new("Drop image files or folders anywhere in this window to add them.").small().weak());
            });
    }

    fn show_text_queue(&mut self, root_ui: &mut egui::Ui) {
        egui::Panel::left("wd-text-list")
            .resizable(true)
            .default_size(300.0)
            .min_size(220.0)
            .show(root_ui, |ui| {
                ui.heading("TXT batch");
                ui.horizontal(|ui| {
                    if ui.add_enabled(!self.busy, egui::Button::new("Add TXT…")).clicked() {
                        if let Some(files) = rfd::FileDialog::new().add_filter("Text files", &["txt"]).pick_files() { self.add_text_paths(files); }
                    }
                    if ui.add_enabled(!self.busy, egui::Button::new("Add folder…")).clicked() {
                        if let Some(folder) = rfd::FileDialog::new().pick_folder() { self.add_text_paths(vec![folder]); }
                    }
                });
                ui.horizontal(|ui| {
                    if ui.button("Select all").clicked() { self.selected_texts = self.texts.iter().map(|entry| entry.path.clone()).collect(); }
                    if ui.button("None").clicked() { self.selected_texts.clear(); }
                    if ui.add_enabled(!self.busy, egui::Button::new("Remove")).clicked() { self.remove_texts(); }
                });
                if ui.add_enabled(!self.busy, egui::Button::new("Clear batch")).clicked() {
                    self.texts.clear(); self.selected_texts.clear(); self.active_text = None; self.text_editor.clear();
                }
                ui.separator();
                ui.label(format!("{} text file(s) · {} selected", self.texts.len(), self.selected_texts.len()));
                egui::ScrollArea::vertical()
                    .id_salt("wd-text-queue-scroll")
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        for index in 0..self.texts.len() {
                            let path = self.texts[index].path.clone();
                            let selected = self.selected_texts.contains(&path);
                            let active = self.active_text.as_ref() == Some(&path);
                            let processed = self.texts[index].output.is_some();
                            ui.horizontal(|ui| {
                                let mut checked = selected;
                                if ui.checkbox(&mut checked, "").changed() {
                                    if checked { self.selected_texts.insert(path.clone()); }
                                    else { self.selected_texts.remove(&path); }
                                }
                                let prefix = if processed { "● " } else { "○ " };
                                if ui.selectable_label(active, format!("{prefix}{}", path.file_name().unwrap_or_default().to_string_lossy())).clicked() {
                                    self.activate_text(path.clone());
                                }
                            });
                        }
                    });
                ui.separator();
                ui.label(egui::RichText::new("Drop TXT files or folders anywhere in this window.").small().weak());
            });
    }

    fn ensure_preview(&mut self, ctx: &egui::Context, path: &Path) {
        if self.preview.as_ref().is_some_and(|(cached_path, _)| cached_path == path) { return; }
        match image::open(path) {
            Ok(image) => {
                // Keep the preview texture small: this affects only the UI preview,
                // not the original image used by the tagger or metadata writer.
                let thumbnail = create_preview_thumbnail(&image);
                let size = [thumbnail.width() as usize, thumbnail.height() as usize];
                let color = ColorImage::from_rgb(size, thumbnail.as_raw());
                let texture = ctx.load_texture(format!("wd-preview:{}", path.display()), color, TextureOptions::LINEAR);
                self.preview = Some((path.to_path_buf(), texture));
            }
            Err(error) => {
                self.status = format!("Could not load preview: {error}");
                self.preview = None;
            }
        }
    }

    fn show_image_workspace(&mut self, ctx: &egui::Context, ui: &mut egui::Ui) {
        self.show_settings(ui);
        ui.add_space(6.0);
        ui.horizontal(|ui| {
            ui.heading("Image preview");
            if let Some(path) = &self.active_image {
                ui.label(egui::RichText::new(path.display().to_string()).small().weak());
            }
        });
        ui.separator();
        let columns = ui.available_width() > 900.0;
        if columns {
            ui.columns(2, |columns| {
                self.show_preview(ctx, &mut columns[0]);
                self.show_image_inspector(&mut columns[1]);
            });
        } else {
            egui::ScrollArea::vertical()
                .id_salt("wd-image-workspace-scroll")
                .show(ui, |ui| {
                    self.show_preview(ctx, ui);
                    ui.separator();
                    self.show_image_inspector(ui);
                });
        }
    }

    fn show_preview(&mut self, ctx: &egui::Context, ui: &mut egui::Ui) {
        if let Some(path) = self.active_image.clone() {
            self.ensure_preview(ctx, &path);
            if let Some((_, texture)) = &self.preview {
                egui::ScrollArea::both()
                    .id_salt("wd-image-preview-scroll")
                    .auto_shrink([true, true])
                    .show(ui, |ui| {
                        ui.image((texture.id(), texture.resolution_vec2()));
                    });
            }
        } else {
            ui.centered_and_justified(|ui| {
                ui.label("Add images to the batch. Select a file to preview it.");
            });
        }
    }

    fn show_image_inspector(&mut self, ui: &mut egui::Ui) {
        ui.heading("Generated tags");
        if let Some(index) = self.active_image_index() {
            if let Some(result) = &self.images[index].result {
                if let Some((rating, score)) = &result.rating {
                    ui.label(format!("Rating: {rating} ({:.1}%)", score * 100.0));
                }
                egui::CollapsingHeader::new("Model confidence scores")
                    .default_open(false)
                    .show(ui, |ui| {
                        for (label, scores) in [
                            ("General", &result.general_scores),
                            ("Character", &result.character_scores),
                        ] {
                            let mut ranked = scores.iter().collect::<Vec<_>>();
                            ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
                            egui::CollapsingHeader::new(format!("{label} ({})", ranked.len()))
                                .default_open(false)
                                .show(ui, |ui| {
                                    for (tag, score) in ranked.into_iter().take(30) {
                                        ui.label(format!("{tag}: {:.1}%", score * 100.0));
                                    }
                                });
                        }
                    });
                let (groups, unclassified) = classify_tags(&result.tags);
                egui::ScrollArea::vertical()
                    .id_salt("wd-generated-tag-groups-scroll")
                    .max_height(210.0)
                    .show(ui, |ui| {
                        for group in groups {
                            egui::CollapsingHeader::new(format!("{} ({})", group.name, group.tags.len()))
                                .default_open(false)
                                .show(ui, |ui| { ui.label(format_tags(&group.tags, self.settings.tag_separator)); });
                        }
                        if !unclassified.is_empty() {
                            egui::CollapsingHeader::new(format!("Unclassified ({})", unclassified.len()))
                                .default_open(false)
                                .show(ui, |ui| { ui.label(format_tags(&unclassified, self.settings.tag_separator)); });
                        }
                    });
            } else {
                ui.label("No generated tags for the active image yet.");
            }
        } else {
            ui.label("Select an image from the batch.");
        }

        ui.separator();
        ui.label("Edit tags");
        let tag_hint = match self.settings.tag_separator {
            TagSeparator::Semicolon => "tag; another tag; 1girl; blue hair",
            TagSeparator::CommaSpace => "tag, another tag, 1girl, blue hair",
        };
        ui.add(egui::TextEdit::multiline(&mut self.tag_editor)
            .desired_rows(5)
            .desired_width(f32::INFINITY)
            .hint_text(tag_hint));
        if ui.button("Apply edits to active image").clicked() { self.apply_editor(); }

        ui.separator();
        egui::CollapsingHeader::new("Batch tag editing").default_open(false).show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.selectable_value(&mut self.batch_remove, false, "Add tags");
                ui.selectable_value(&mut self.batch_remove, true, "Remove tags");
            });
            ui.add(egui::TextEdit::singleline(&mut self.batch_editor)
                .desired_width(f32::INFINITY)
                .hint_text(match self.settings.tag_separator {
                    TagSeparator::Semicolon => "tag; another tag",
                    TagSeparator::CommaSpace => "tag, another tag",
                }));
            let target = if self.selected_images.is_empty() { "all tagged images" } else { "selected tagged images" };
            ui.label(format!("Target: {target}"));
            if ui.button("Apply batch edit").clicked() { self.apply_batch_edit(); }
        });

        ui.separator();
        egui::CollapsingHeader::new("Tag statistics").default_open(false).show(ui, |ui| {
            let mut counts: HashMap<String, usize> = HashMap::new();
            for entry in &self.images {
                if let Some(result) = &entry.result {
                    for tag in &result.tags { *counts.entry(tag.clone()).or_default() += 1; }
                }
            }
            let mut counts = counts.into_iter().collect::<Vec<_>>();
            counts.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            ui.label(format!("{} unique tags across {} tagged images", counts.len(), self.images.iter().filter(|entry| entry.result.is_some()).count()));
            for (tag, count) in counts.into_iter().take(30) {
                ui.label(format!("{tag}  × {count}"));
            }
        });

        if !self.last_errors.is_empty() {
            egui::CollapsingHeader::new(format!("Warnings / errors ({})", self.last_errors.len()))
                .default_open(false)
                .show(ui, |ui| {
                    for error in &self.last_errors { ui.label(egui::RichText::new(error).color(egui::Color32::LIGHT_RED)); }
                });
        }
    }

    fn show_text_workspace(&mut self, ui: &mut egui::Ui) {
        ui.heading("Text file processing");
        ui.label("Existing TXT tags are normalized and updated using the prepend, append and remove settings above.");
        ui.separator();
        if let Some(path) = self.active_text.clone() {
            ui.label(path.display().to_string());
            ui.add(egui::TextEdit::multiline(&mut self.text_editor)
                .desired_rows(22)
                .desired_width(f32::INFINITY));
            ui.horizontal(|ui| {
                if ui.button("Apply edits to active TXT").clicked() {
                    if let Some(index) = self.active_text_index() {
                        self.texts[index].output = Some(self.text_editor.clone());
                        self.status = "Updated the active TXT output.".into();
                    }
                }
                if ui.button("Export TXT ZIP…").clicked() { self.export_texts(); }
            });
        } else {
            ui.centered_and_justified(|ui| { ui.label("Add TXT files, select one, and process the batch."); });
        }
        if !self.last_errors.is_empty() {
            ui.separator();
            egui::CollapsingHeader::new(format!("Warnings / errors ({})", self.last_errors.len())).show(ui, |ui| {
                for error in &self.last_errors { ui.label(error); }
            });
        }
    }

    fn overwrite_targets(&self) -> Result<Vec<(PathBuf, Vec<String>, FileSignature)>, String> {
        let indexes = self.selected_or_all_tagged_images();
        if indexes.is_empty() { return Err("There are no tagged images to overwrite.".into()); }
        let mut items = Vec::new();
        for index in indexes {
            let entry = &self.images[index];
            let result = entry.result.as_ref().expect("filtered tagged entry");
            let signature = entry.signature.clone().ok_or_else(|| format!("No import fingerprint is available for {}. Remove and add this file again.", entry.path.display()))?;
            items.push((entry.path.clone(), result.tags.clone(), signature));
        }
        Ok(items)
    }

    fn start_overwrite(&mut self) {
        match self.overwrite_targets() {
            Ok(items) => {
                self.busy = true;
                self.progress = 0.0;
                self.status = "Verifying and overwriting original files…".into();
                if self.worker.commands.send(WorkerCommand::OverwriteOriginals {
                    items,
                    separator: self.settings.tag_separator,
                }).is_err() {
                    self.busy = false;
                    self.status = "The background worker is not available.".into();
                }
            }
            Err(error) => self.status = error,
        }
    }

    fn export_image_copies(&mut self) {
        let indexes = self.selected_or_all_tagged_images();
        if indexes.is_empty() {
            self.status = "There are no tagged images to export.".into();
            return;
        }
        let mut items = Vec::new();
        for index in indexes {
            let entry = &self.images[index];
            let Some(signature) = entry.signature.clone() else {
                self.status = format!("No import fingerprint is available for {}. Remove and add this file again.", entry.path.display());
                return;
            };
            let tags = entry.result.as_ref().expect("filtered tagged entry").tags.clone();
            items.push((entry.path.clone(), tags, signature));
        }
        let Some(destination) = rfd::FileDialog::new().set_file_name("tagged-images.zip").add_filter("ZIP archive", &["zip"]).save_file() else { return; };
        self.busy = true;
        self.progress = 0.0;
        self.status = "Creating updated image copies ZIP…".into();
        if self.worker.commands.send(WorkerCommand::ExportImagesZip {
            items,
            destination,
            separator: self.settings.tag_separator,
        }).is_err() {
            self.busy = false;
            self.status = "The background worker is not available.".into();
        }
    }

    fn export_image_tag_texts(&mut self) {
        let indexes = self.selected_or_all_tagged_images();
        if indexes.is_empty() {
            self.status = "There are no generated image tags to export.".into();
            return;
        }
        let items = indexes.into_iter().map(|index| {
            let entry = &self.images[index];
            let output_path = entry.path.with_extension("txt");
            let output = entry.result.as_ref()
                .map(|result| format_tags(&result.tags, self.settings.tag_separator))
                .unwrap_or_default();
            (output_path, output)
        }).collect::<Vec<_>>();
        let Some(destination) = rfd::FileDialog::new().set_file_name("image-tags.zip").add_filter("ZIP archive", &["zip"]).save_file() else { return; };
        self.busy = true;
        self.status = "Creating image tag TXT ZIP…".into();
        if self.worker.commands.send(WorkerCommand::ExportTextsZip { items, destination }).is_err() {
            self.busy = false;
            self.status = "The background worker is not available.".into();
        }
    }

    fn export_texts(&mut self) {
        let items = self.texts.iter().filter_map(|entry| entry.output.as_ref().map(|output| (entry.path.clone(), output.clone()))).collect::<Vec<_>>();
        if items.is_empty() {
            self.status = "Process at least one TXT file before exporting.".into();
            return;
        }
        let Some(destination) = rfd::FileDialog::new().set_file_name("tagged-text-files.zip").add_filter("ZIP archive", &["zip"]).save_file() else { return; };
        self.busy = true;
        self.status = "Creating TXT ZIP…".into();
        if self.worker.commands.send(WorkerCommand::ExportTextsZip { items, destination }).is_err() {
            self.busy = false;
            self.status = "The background worker is not available.".into();
        }
    }

    fn show_overwrite_confirmation(&mut self, ctx: &egui::Context) {
        if !self.show_overwrite_dialog { return; }
        let mut open = self.show_overwrite_dialog;
        egui::Window::new("Overwrite original image files")
            .collapsible(false)
            .resizable(false)
            .open(&mut open)
            .show(ctx, |ui| {
                ui.label("This writes the generated tags into the metadata of the exact image files you imported.");
                ui.label("The image pixel data is not re-encoded. Each file is replaced atomically, and all files are fingerprint-checked before the batch begins.");
                let warning_color = if ui.visuals().dark_mode {
                    egui::Color32::from_rgb(255, 190, 75)
                } else {
                    egui::Color32::from_rgb(145, 75, 0)
                };
                ui.label(
                    egui::RichText::new("This changes files on disk. Keep a backup of important images.")
                        .color(warning_color)
                        .strong(),
                );
                ui.checkbox(&mut self.overwrite_acknowledged, "I understand that the original files will be modified.");
                ui.horizontal(|ui| {
                    if ui.add_enabled(self.overwrite_acknowledged && !self.busy, egui::Button::new("Overwrite originals")).clicked() {
                        self.start_overwrite();
                        self.show_overwrite_dialog = false;
                        self.overwrite_acknowledged = false;
                    }
                    if ui.button("Cancel").clicked() { self.show_overwrite_dialog = false; self.overwrite_acknowledged = false; }
                });
            });
        self.show_overwrite_dialog = open && !self.busy;
    }
}

impl eframe::App for WdTaggerApp {
    fn ui(&mut self, root_ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        // In egui/eframe 0.38 the app is built inside the root Ui. Panels are
        // therefore shown inside this Ui instead of on a Context.
        let ctx = root_ui.ctx().clone();
        self.poll_worker(&ctx);
        self.handle_dropped_files(&ctx);

        egui::Panel::top("wd-toolbar").show(root_ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.heading("WaifuDiffusion Tagger");
                ui.separator();
                ui.selectable_value(&mut self.mode, Mode::Images, "Images");
                ui.selectable_value(&mut self.mode, Mode::Text, "TXT files");
                ui.separator();
                if self.mode == Mode::Images {
                    if ui.add_enabled(!self.busy && !self.images.is_empty(), egui::Button::new("Generate tags")).clicked() { self.generate(); }
                    if ui.add_enabled(!self.busy && !self.selected_or_all_tagged_images().is_empty(), egui::Button::new("Create updated copies ZIP…")).clicked() { self.export_image_copies(); }
                    if ui.add_enabled(!self.busy && !self.selected_or_all_tagged_images().is_empty(), egui::Button::new("Export tag TXT ZIP…")).clicked() { self.export_image_tag_texts(); }
                    if ui.add_enabled(!self.busy && !self.selected_or_all_tagged_images().is_empty(), egui::Button::new("Overwrite original metadata…")).clicked() { self.show_overwrite_dialog = true; }
                } else {
                    if ui.add_enabled(!self.busy && !self.texts.is_empty(), egui::Button::new("Process TXT files")).clicked() { self.process_texts(); }
                    if ui.add_enabled(!self.busy && self.texts.iter().any(|entry| entry.output.is_some()), egui::Button::new("Export TXT ZIP…")).clicked() { self.export_texts(); }
                }
                if self.busy { ui.spinner(); }
            });
        });

        if self.mode == Mode::Images { self.show_image_queue(root_ui); }
        else { self.show_text_queue(root_ui); }

        egui::Panel::bottom("wd-status").show(root_ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(&self.status);
                if self.busy { ui.add(egui::ProgressBar::new(self.progress).desired_width(140.0)); }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let (label, color) = if self.inference_backend.starts_with("DirectML") {
                        ("● DirectML GPU", egui::Color32::from_rgb(105, 220, 145))
                    } else if self.inference_backend.starts_with("CPU") {
                        ("● CPU", egui::Color32::from_rgb(175, 185, 200))
                    } else {
                        ("● Inference not initialized", egui::Color32::GRAY)
                    };
                    ui.label(egui::RichText::new(label).color(color).strong())
                        .on_hover_text(self.inference_backend.as_str());
                });
            });
        });

        egui::CentralPanel::default().show(root_ui, |ui| {
            if self.mode == Mode::Images {
                self.show_image_workspace(&ctx, ui);
            } else {
                self.show_settings(ui);
                self.show_text_workspace(ui);
            }
        });

        self.show_overwrite_confirmation(&ctx);
    }
}

fn create_preview_thumbnail(image: &image::DynamicImage) -> image::RgbImage {
    image
        .thumbnail(PREVIEW_MAX_DIMENSION, PREVIEW_MAX_DIMENSION)
        .to_rgb8()
}

fn egui_file_dialog_images() -> Option<Vec<PathBuf>> {
    rfd::FileDialog::new()
        .add_filter("Supported images", &["jpg", "jpeg", "jpe", "png", "tif", "tiff", "webp"])
        .pick_files()
}


#[cfg(test)]
mod preview_tests {
    use super::create_preview_thumbnail;
    use image::{DynamicImage, RgbImage};

    #[test]
    fn preview_is_capped_at_256_pixels_without_changing_aspect_ratio() {
        let source = DynamicImage::ImageRgb8(RgbImage::new(2048, 1024));
        let preview = create_preview_thumbnail(&source);
        assert_eq!(preview.width(), 256);
        assert_eq!(preview.height(), 128);
    }

    #[test]
    fn preview_does_not_upscale_small_images() {
        let source = DynamicImage::ImageRgb8(RgbImage::new(120, 80));
        let preview = create_preview_thumbnail(&source);
        assert_eq!(preview.width(), 120);
        assert_eq!(preview.height(), 80);
    }
}
