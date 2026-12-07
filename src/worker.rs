//! Serial worker for ONNX inference, fingerprints, metadata writes and archive exports.

use std::{
    fs,
    path::PathBuf,
    sync::mpsc::{self, Receiver, Sender},
    thread::{self, JoinHandle},
};

use anyhow::{Context, Result};

use crate::{
    backend::{ImageTagResult, TaggerModel, TaggerSettings},
    tags::{TagSeparator, apply_prepend_append_remove, format_tags, parse_tags},
};

#[derive(Debug)]
pub enum WorkerCommand {
    GenerateImages {
        files: Vec<PathBuf>,
        model_repo: String,
        settings: TaggerSettings,
    },
    ProcessTexts {
        files: Vec<PathBuf>,
        settings: TaggerSettings,
    },
    CaptureSignatures { files: Vec<PathBuf> },
    OverwriteOriginals {
        items: Vec<(PathBuf, Vec<String>, crate::original_files::FileSignature)>,
        separator: TagSeparator,
    },
    ExportImagesZip {
        items: Vec<(PathBuf, Vec<String>, crate::original_files::FileSignature)>,
        destination: PathBuf,
        separator: TagSeparator,
    },
    ExportTextsZip { items: Vec<(PathBuf, String)>, destination: PathBuf },
    Shutdown,
}

#[derive(Debug)]
pub enum WorkerEvent {
    Progress(String),
    InferenceBackend(String),
    DownloadProgress { message: String, fraction: f32 },
    ImageProgress { index: usize, total: usize, path: PathBuf },
    SignaturesDone(Vec<(PathBuf, Option<crate::original_files::FileSignature>)>),
    OverwriteDone { results: Vec<(PathBuf, std::result::Result<(crate::original_files::FileSignature, Option<String>), String>)>, preflight_error: Option<String> },
    ExportDone(std::result::Result<PathBuf, String>),
    ImagesDone { results: Vec<(PathBuf, ImageTagResult)>, errors: Vec<String> },
    TextsDone { results: Vec<(PathBuf, String)>, errors: Vec<String> },
    Failed(String),
}

pub struct WorkerHandle {
    pub commands: Sender<WorkerCommand>,
    pub events: Receiver<WorkerEvent>,
    join: Option<JoinHandle<()>>,
}

impl WorkerHandle {
    pub fn spawn() -> Self {
        let (command_tx, command_rx) = mpsc::channel();
        let (event_tx, event_rx) = mpsc::channel();
        let join = thread::Builder::new()
            .name("wd-tagger-worker".into())
            .spawn(move || worker_loop(command_rx, event_tx))
            .expect("could not start tagger worker thread");
        Self { commands: command_tx, events: event_rx, join: Some(join) }
    }
}

impl Drop for WorkerHandle {
    fn drop(&mut self) {
        let _ = self.commands.send(WorkerCommand::Shutdown);
        if let Some(join) = self.join.take() {
            // Avoid blocking application shutdown indefinitely during a large model download.
            let _ = thread::Builder::new().name("wd-tagger-worker-join".into()).spawn(move || { let _ = join.join(); });
        }
    }
}

fn worker_loop(commands: Receiver<WorkerCommand>, events: Sender<WorkerEvent>) {
    let mut environment = None;
    let mut loaded_repo: Option<String> = None;
    let mut model: Option<TaggerModel> = None;

    while let Ok(command) = commands.recv() {
        match command {
            WorkerCommand::Shutdown => break,
            WorkerCommand::CaptureSignatures { files } => {
                let signatures = files.into_iter().map(|path| {
                    let signature = crate::original_files::file_signature(&path).ok();
                    (path, signature)
                }).collect();
                let _ = events.send(WorkerEvent::SignaturesDone(signatures));
            }
            WorkerCommand::OverwriteOriginals { items, separator } => {
                let _ = events.send(WorkerEvent::Progress("Checking original files before overwrite…".into()));
                let mut stale = Vec::new();
                for (path, _, expected) in &items {
                    if !crate::original_files::signature_matches(path, expected) {
                        stale.push(path.display().to_string());
                    }
                }
                if !stale.is_empty() {
                    let message = format!("Overwrite cancelled: these files changed or disappeared after import:\n{}", stale.join("\n"));
                    let _ = events.send(WorkerEvent::OverwriteDone { results: Vec::new(), preflight_error: Some(message) });
                    continue;
                }
                let mut results = Vec::new();
                for (path, tags, expected) in items {
                    // Recheck immediately before each replacement as well as during
                    // the all-files preflight above to reduce the time-of-check window.
                    let result = if !crate::original_files::signature_matches(&path, &expected) {
                        Err(anyhow::anyhow!("File changed after batch verification; left untouched"))
                    } else {
                        crate::metadata::write_image_tags_if_unchanged(&path, &tags, &expected, separator)
                            .and_then(|warning| {
                                crate::original_files::file_signature(&path)
                                    .map(|signature| (signature, warning))
                                    .map_err(anyhow::Error::from)
                            })
                    }.map_err(|error| format!("{error:#}"));
                    results.push((path, result));
                }
                let _ = events.send(WorkerEvent::OverwriteDone { results, preflight_error: None });
            }
            WorkerCommand::ExportImagesZip { items, destination, separator } => {
                let result = export_images_zip(items, &destination, separator).map_err(|error| format!("{error:#}"));
                let _ = events.send(WorkerEvent::ExportDone(result));
            }
            WorkerCommand::ExportTextsZip { items, destination } => {
                let result = export_texts_zip(items, &destination).map_err(|error| format!("{error:#}"));
                let _ = events.send(WorkerEvent::ExportDone(result));
            }
            WorkerCommand::GenerateImages { files, model_repo, settings } => {
                let result = (|| -> Result<(Vec<(PathBuf, ImageTagResult)>, Vec<String>)> {
                    if environment.is_none() {
                        let _ = events.send(WorkerEvent::Progress("Starting ONNX Runtime…".into()));
                        environment = Some(ort::init().with_name("WaifuDiffusion Tagger").with_telemetry(false).build()
                            .context("Could not initialize ONNX Runtime")?);
                    }
                    if loaded_repo.as_deref() != Some(model_repo.as_str()) {
                        model = Some(TaggerModel::load(&model_repo, &events, environment.as_ref().expect("environment initialized"))?);
                        loaded_repo = Some(model_repo.clone());
                    }
                    let runtime = environment.as_ref().context("ONNX Runtime environment was not initialized")?;
                    let tagger = model.as_mut().context("Tagger model was not initialized")?;
                    let total = files.len();
                    let mut results = Vec::new();
                    let mut errors = Vec::new();
                    for (index, path) in files.into_iter().enumerate() {
                        let _ = events.send(WorkerEvent::ImageProgress { index: index + 1, total, path: path.clone() });
                        match tagger.predict(&path, &settings, runtime, &events) {
                            Ok(tags) => results.push((path, tags)),
                            Err(error) => errors.push(format!("{}: {error:#}", path.display())),
                        }
                    }
                    Ok((results, errors))
                })();
                match result {
                    Ok((results, errors)) => { let _ = events.send(WorkerEvent::ImagesDone { results, errors }); }
                    Err(error) => { let _ = events.send(WorkerEvent::Failed(format!("{error:#}"))); }
                }
            }
            WorkerCommand::ProcessTexts { files, settings } => {
                let result = process_texts(files, &settings);
                match result {
                    Ok((results, errors)) => { let _ = events.send(WorkerEvent::TextsDone { results, errors }); }
                    Err(error) => { let _ = events.send(WorkerEvent::Failed(format!("{error:#}"))); }
                }
            }
        }
    }
}

fn process_texts(files: Vec<PathBuf>, settings: &TaggerSettings) -> Result<(Vec<(PathBuf, String)>, Vec<String>)> {
    let prepend = parse_tags(&settings.prepend);
    let append = parse_tags(&settings.append);
    let remove = parse_tags(&settings.remove);
    let mut results = Vec::new();
    let mut errors = Vec::new();
    for path in files {
        match fs::read_to_string(&path).with_context(|| format!("Could not read {}", path.display())) {
            Ok(text) => {
                let tags = apply_prepend_append_remove(&parse_tags(&text), &prepend, &append, &remove);
                results.push((path, format_tags(&tags, settings.tag_separator)));
            }
            Err(error) => errors.push(format!("{}: {error:#}", path.display())),
        }
    }
    Ok((results, errors))
}


fn unique_archive_name(path: &PathBuf, index: usize) -> String {
    let file_name = path.file_name().and_then(|name| name.to_str()).unwrap_or("tagged-file");
    format!("{:04}-{}", index + 1, file_name)
}

fn export_images_zip(
    items: Vec<(PathBuf, Vec<String>, crate::original_files::FileSignature)>,
    destination: &PathBuf,
    separator: TagSeparator,
) -> Result<PathBuf> {
    use zip::write::SimpleFileOptions;
    let stale = items.iter().filter(|(path, _, expected)| !crate::original_files::signature_matches(path, expected))
        .map(|(path, _, _)| path.display().to_string()).collect::<Vec<_>>();
    if !stale.is_empty() {
        anyhow::bail!("Export cancelled because source files changed after tagging:\n{}", stale.join("\n"));
    }
    let temp = tempfile::tempdir().context("Could not create temporary export folder")?;
    let temporary_archive = temporary_archive_path(destination);
    let result = (|| -> Result<PathBuf> {
        let file = fs::File::create(&temporary_archive).with_context(|| format!("Could not create {}", temporary_archive.display()))?;
        let mut archive = zip::ZipWriter::new(file);
        let options = SimpleFileOptions::default().compression_method(zip::CompressionMethod::Deflated);
        for (index, (original, tags, expected)) in items.iter().enumerate() {
            let file_name = original.file_name().context("Image path has no file name")?;
            let staged = temp.path().join(format!("{:04}-{}", index + 1, file_name.to_string_lossy()));
            fs::copy(original, &staged).with_context(|| format!("Could not copy {}", original.display()))?;
            let copied_signature = crate::original_files::file_signature(&staged)?;
            if copied_signature.size != expected.size || copied_signature.sha256 != expected.sha256 {
                anyhow::bail!("Source changed while it was being copied: {}", original.display());
            }
            crate::metadata::write_image_tags(&staged, tags, separator).with_context(|| format!("Could not tag {}", original.display()))?;
            archive.start_file(unique_archive_name(original, index), options)?;
            let mut input = fs::File::open(&staged)?;
            std::io::copy(&mut input, &mut archive)?;
        }
        archive.finish()?.sync_all()?;
        replace_archive(&temporary_archive, destination)?;
        Ok(destination.clone())
    })();
    if result.is_err() { let _ = fs::remove_file(&temporary_archive); }
    result
}

fn export_texts_zip(items: Vec<(PathBuf, String)>, destination: &PathBuf) -> Result<PathBuf> {
    use std::io::Write;
    use zip::write::SimpleFileOptions;
    let temporary_archive = temporary_archive_path(destination);
    let result = (|| -> Result<PathBuf> {
        let file = fs::File::create(&temporary_archive).with_context(|| format!("Could not create {}", temporary_archive.display()))?;
        let mut archive = zip::ZipWriter::new(file);
        let options = SimpleFileOptions::default().compression_method(zip::CompressionMethod::Deflated);
        for (index, (original, text)) in items.iter().enumerate() {
            archive.start_file(unique_archive_name(original, index), options)?;
            archive.write_all(text.as_bytes())?;
        }
        archive.finish()?.sync_all()?;
        replace_archive(&temporary_archive, destination)?;
        Ok(destination.clone())
    })();
    if result.is_err() { let _ = fs::remove_file(&temporary_archive); }
    result
}

fn temporary_archive_path(destination: &PathBuf) -> PathBuf {
    let name = destination.file_name().and_then(|name| name.to_str()).unwrap_or("tagged-archive.zip");
    destination.with_file_name(format!(".{name}.{}.partial", std::process::id()))
}

#[cfg(not(windows))]
fn replace_archive(temporary: &PathBuf, destination: &PathBuf) -> Result<()> {
    fs::rename(temporary, destination).with_context(|| format!("Could not replace {}", destination.display()))?;
    Ok(())
}

#[cfg(windows)]
fn replace_archive(temporary: &PathBuf, destination: &PathBuf) -> Result<()> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Storage::FileSystem::{MoveFileExW, MOVEFILE_REPLACE_EXISTING, MOVEFILE_WRITE_THROUGH};
    let from: Vec<u16> = temporary.as_os_str().encode_wide().chain(Some(0)).collect();
    let to: Vec<u16> = destination.as_os_str().encode_wide().chain(Some(0)).collect();
    // SAFETY: both paths are NUL-terminated UTF-16 buffers that remain alive for the call.
    let result = unsafe { MoveFileExW(from.as_ptr(), to.as_ptr(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) };
    if result == 0 {
        return Err(std::io::Error::last_os_error()).with_context(|| format!("Could not replace {}", destination.display()));
    }
    Ok(())
}
