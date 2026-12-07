//! WaifuDiffusion ONNX inference backend.
//!
//! The model/session is created on the worker thread and kept alive across a batch.

use std::{
    fs::{self, File},
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::mpsc::Sender,
};

use anyhow::{Context, Result, bail};
use csv::StringRecord;
use image::{DynamicImage, Rgb, RgbImage, imageops::FilterType};
use ndarray::Array4;
use ort::{
    environment::Environment,
    session::{Session, builder::GraphOptimizationLevel},
    value::TensorRef,
};
use reqwest::blocking::Client;

use crate::tags::{TagSeparator, ensure_classification_tag_first, parse_tag_input};
use crate::worker::WorkerEvent;

pub const MODEL_REPOSITORIES: &[&str] = &[
    "SmilingWolf/wd-eva02-large-tagger-v3",
    "SmilingWolf/wd-swinv2-tagger-v3",
    "SmilingWolf/wd-convnext-tagger-v3",
    "SmilingWolf/wd-vit-tagger-v3",
    "SmilingWolf/wd-vit-large-tagger-v3",
    "SmilingWolf/wd-v1-4-moat-tagger-v2",
    "SmilingWolf/wd-v1-4-swinv2-tagger-v2",
    "SmilingWolf/wd-v1-4-convnext-tagger-v2",
    "SmilingWolf/wd-v1-4-convnextv2-tagger-v2",
    "SmilingWolf/wd-v1-4-vit-tagger-v2",
    "deepghs/idolsankaku-swinv2-tagger-v1",
    "deepghs/idolsankaku-eva02-large-tagger-v1",
];

const DEFAULT_MODEL: &str = "SmilingWolf/wd-eva02-large-tagger-v3";
const MODEL_FILE: &str = "model.onnx";
const LABEL_FILE: &str = "selected_tags.csv";
const SAFETY_MODEL_REPOSITORY: &str = "OwenElliott/image-safety-classifier-s";
const SAFETY_MODEL_RELATIVE_PATH: &str = "onnx/image-safety-classifier-s.onnx";
const SAFETY_MODEL_INPUT_SIZE: u32 = 224;
const KAOMOJIS: &[&str] = &[
    "0_0", "(o)_(o)", "+_+", "+_-", "._.", "<o>_<o>", "<|>_<|>", "=_=", ">_<",
    "3_3", "6_9", ">_o", "@_@", "^_^", "o_o", "u_u", "x_x", "|_|", "||_||",
];

#[derive(Debug, Clone)]
pub struct TaggerSettings {
    pub general_threshold: f32,
    pub character_threshold: f32,
    pub general_mcut: bool,
    pub character_mcut: bool,
    pub merge_characters: bool,
    pub prepend: String,
    pub append: String,
    pub remove: String,
    pub tag_separator: TagSeparator,
    pub safety_nsfw_threshold: f32,
    pub safety_extreme_threshold: f32,
    pub safety_sfw_threshold: f32,
}

impl Default for TaggerSettings {
    fn default() -> Self {
        Self {
            general_threshold: 0.35,
            character_threshold: 0.85,
            general_mcut: false,
            character_mcut: false,
            merge_characters: true,
            prepend: String::new(),
            append: String::new(),
            remove: String::new(),
            tag_separator: TagSeparator::Semicolon,
            safety_nsfw_threshold: 0.62,
            safety_extreme_threshold: 0.35,
            safety_sfw_threshold: 0.70,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SafetyCategory {
    Sfw,
    Sketchy,
    Nsfw,
    Extreme,
}

impl SafetyCategory {
    pub fn label(self) -> &'static str {
        match self {
            Self::Sfw => "SFW",
            Self::Sketchy => "Sketchy",
            Self::Nsfw => "NSFW",
            Self::Extreme => "Extreme (gore)",
        }
    }

    /// Canonical tag stored first for non-SFW classifications. SFW is omitted.
    pub const fn tag(self) -> Option<&'static str> {
        match self {
            Self::Sfw => None,
            Self::Sketchy => Some("sketchy"),
            Self::Nsfw => Some("nsfw"),
            Self::Extreme => Some("extreme_gore"),
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct SafetyScores {
    /// Probability of non-sexual graphic violence / gore (NSFL).
    pub nsfl: f32,
    /// Probability of sexually explicit or highly suggestive content.
    pub nsfw: f32,
    /// Probability of safe content.
    pub sfw: f32,
}

#[derive(Debug, Clone)]
pub struct SafetyAssessment {
    pub category: SafetyCategory,
    pub scores: SafetyScores,
}

#[derive(Debug, Clone, Default)]
pub struct ImageTagResult {
    pub tags: Vec<String>,
    pub rating: Option<(String, f32)>,
    pub safety: Option<SafetyAssessment>,
    pub safety_error: Option<String>,
    pub general_scores: Vec<(String, f32)>,
    pub character_scores: Vec<(String, f32)>,
}

#[derive(Debug)]
struct LabelIndex {
    name: String,
    category: u8,
}

pub struct TaggerModel {
    // Session holds an internal environment reference too, but keeping the environment here
    // makes its lifetime and ownership explicit.
    session: Session,
    labels: Vec<LabelIndex>,
    ratings: Vec<usize>,
    general: Vec<usize>,
    characters: Vec<usize>,
    input_size: usize,
    model_path: PathBuf,
    uses_directml: bool,
    safety_model: Option<SafetyModel>,
    safety_model_error: Option<String>,
}

struct SafetyModel {
    session: Session,
    model_path: PathBuf,
    uses_directml: bool,
}

fn cache_root() -> PathBuf {
    dirs::cache_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join("wd-tagger-rust")
        .join("models")
}

/// Returns the on-disk directory used to cache a model repository.
///
/// Model repository names are selected from `MODEL_REPOSITORIES` in the UI,
/// and are also used by `TaggerModel::load` when constructing download paths.
pub fn model_directory(repo: &str) -> PathBuf {
    cache_root().join(repo)
}

/// Cache directory for the independent SFW / NSFW / NSFL classifier.
pub fn safety_model_directory() -> PathBuf {
    model_directory(SAFETY_MODEL_REPOSITORY)
}

/// Full path of the cached ONNX content-safety classifier.
pub fn safety_model_path() -> PathBuf {
    safety_model_directory().join(SAFETY_MODEL_RELATIVE_PATH)
}

fn download_file(repo: &str, filename: &str, destination: &Path, tx: &Sender<WorkerEvent>) -> Result<()> {
    if destination.is_file() && fs::metadata(destination).map(|m| m.len() > 0).unwrap_or(false) {
        return Ok(());
    }
    if let Some(parent) = destination.parent() {
        fs::create_dir_all(parent)?;
    }
    let url = format!("https://huggingface.co/{repo}/resolve/main/{filename}?download=true");
    let client = Client::builder()
        .user_agent(concat!("wd-tagger-rust/", env!("CARGO_PKG_VERSION")))
        .connect_timeout(std::time::Duration::from_secs(30))
        .timeout(std::time::Duration::from_secs(60 * 60))
        .build()?;
    let mut response = client.get(&url).send().with_context(|| format!("Downloading {filename} from {repo}"))?;
    if !response.status().is_success() {
        bail!("Hugging Face returned {} for {url}", response.status());
    }
    let total = response.content_length();
    let temporary = destination.with_extension(format!("{}.part", destination.extension().and_then(|v| v.to_str()).unwrap_or("bin")));
    let mut output = File::create(&temporary)?;
    let mut buffer = vec![0_u8; 1024 * 1024];
    let mut downloaded = 0_u64;
    loop {
        let count = response.read(&mut buffer)?;
        if count == 0 { break; }
        output.write_all(&buffer[..count])?;
        downloaded += count as u64;
        let progress = total.map(|n| if n == 0 { 0.0 } else { downloaded as f32 / n as f32 }).unwrap_or(0.0);
        let suffix = total.map(|n| format!("{} / {} MB", downloaded / 1_000_000, n / 1_000_000))
            .unwrap_or_else(|| format!("{} MB", downloaded / 1_000_000));
        let _ = tx.send(WorkerEvent::DownloadProgress { message: format!("Downloading {filename}: {suffix}"), fraction: progress });
    }
    output.sync_all()?;
    if downloaded == 0 {
        let _ = fs::remove_file(&temporary);
        bail!("Hugging Face returned an empty {filename}");
    }
    fs::rename(&temporary, destination).or_else(|_| {
        if destination.exists() { fs::remove_file(destination)?; }
        fs::rename(&temporary, destination)
    })?;
    Ok(())
}

fn parse_label(record: &StringRecord, name_index: usize, category_index: usize) -> Result<LabelIndex> {
    let name = record.get(name_index).context("Missing tag name in selected_tags.csv")?.trim();
    if name.is_empty() {
        bail!("Empty tag name in selected_tags.csv");
    }
    let category_text = record.get(category_index).context("Missing tag category in selected_tags.csv")?.trim();
    let category = category_text.parse::<u8>().with_context(|| {
        format!("Invalid tag category '{category_text}' in selected_tags.csv (expected an integer category ID)")
    })?;
    let clean_name = if KAOMOJIS.contains(&name) { name.to_owned() } else { name.replace('_', " ") };
    Ok(LabelIndex { name: clean_name, category })
}

fn label_column_indices(headers: &StringRecord) -> Result<(usize, usize)> {
    let header_index = |column: &str| {
        headers.iter().position(|header| {
            header.trim().trim_start_matches('\u{feff}').eq_ignore_ascii_case(column)
        })
    };
    let name_index = header_index("name")
        .or_else(|| header_index("tag"))
        .context("selected_tags.csv is missing a 'name' column")?;
    let category_index = header_index("category")
        .context("selected_tags.csv is missing a 'category' column")?;
    Ok((name_index, category_index))
}

// DirectML is used on Windows. The standard CPU execution provider remains
// available for graph nodes DirectML cannot execute. If DirectML cannot be
// registered or the model cannot be loaded by it, the entire session is retried
// with the CPU provider.
#[cfg(windows)]
fn create_inference_session(
    model_path: &Path,
    environment: &Environment,
    tx: &Sender<WorkerEvent>,
) -> Result<(Session, bool)> {
    let directml_attempt = (|| -> Result<Session> {
        let mut builder = Session::builder(environment)
            .map_err(|error| anyhow::anyhow!("Could not create ONNX session builder: {error}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|error| anyhow::anyhow!("Could not set ONNX graph optimization level: {error}"))?
            // DirectML requires sequential execution and memory-pattern
            // optimization to be disabled.
            .with_parallel_execution(false)
            .map_err(|error| anyhow::anyhow!("Could not configure sequential DirectML execution: {error}"))?
            .with_memory_pattern(false)
            .map_err(|error| anyhow::anyhow!("Could not disable the DirectML memory pattern: {error}"))?
            .with_intra_threads(
                std::thread::available_parallelism()
                    .map(|count| count.get())
                    .unwrap_or(4)
                    .clamp(1, 8),
            )
            .map_err(|error| anyhow::anyhow!("Could not set ONNX intra-op thread count: {error}"))?
            .with_execution_providers([ort::ep::DirectML::default()
                .with_performance_preference(ort::ep::directml::PerformancePreference::HighPerformance)
                .build()])
            .map_err(|error| anyhow::anyhow!("Could not register the DirectML execution provider: {error}"))?;

        builder.commit_from_file(model_path).map_err(|error| {
            anyhow::anyhow!("DirectML could not load model {}: {error}", model_path.display())
        })
    })();

    match directml_attempt {
        Ok(session) => {
            Ok((session, true))
        }
        Err(directml_error) => {
            let _ = tx.send(WorkerEvent::Progress(format!(
                "DirectML unavailable; switching to CPU inference. Reason: {directml_error:#}"
            )));
            let session = create_cpu_session(model_path, environment)?;
            Ok((session, false))
        }
    }
}

// Non-Windows targets use the portable ONNX Runtime CPU execution provider.
#[cfg(not(windows))]
fn create_inference_session(
    model_path: &Path,
    environment: &Environment,
    tx: &Sender<WorkerEvent>,
) -> Result<(Session, bool)> {
    let _ = tx.send(WorkerEvent::Progress(
        "DirectML is only available on Windows; using CPU inference on this platform.".into(),
    ));
    let session = create_cpu_session(model_path, environment)?;
    Ok((session, false))
}

fn create_cpu_session(model_path: &Path, environment: &Environment) -> Result<Session> {
    let mut builder = Session::builder(environment)
        .map_err(|error| anyhow::anyhow!("Could not create ONNX CPU session builder: {error}"))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|error| anyhow::anyhow!("Could not set ONNX graph optimization level: {error}"))?
        .with_intra_threads(
            std::thread::available_parallelism()
                .map(|count| count.get())
                .unwrap_or(4)
                .clamp(1, 8),
        )
        .map_err(|error| anyhow::anyhow!("Could not set ONNX intra-op thread count: {error}"))?;

    builder.commit_from_file(model_path).map_err(|error| {
        anyhow::anyhow!("Could not load ONNX CPU model {}: {error}", model_path.display())
    })
}

impl SafetyModel {
    fn load(tx: &Sender<WorkerEvent>, environment: &Environment) -> Result<Self> {
        let model_path = safety_model_path();
        let _ = tx.send(WorkerEvent::Progress(
            "Preparing content-safety classifier (SFW / NSFW / gore)…".into(),
        ));
        download_file(
            SAFETY_MODEL_REPOSITORY,
            SAFETY_MODEL_RELATIVE_PATH,
            &model_path,
            tx,
        )?;
        let (session, uses_directml) = create_inference_session(&model_path, environment, tx)
            .context("Could not initialize the content-safety ONNX model")?;

        let input = session.inputs().first().context("Safety classifier has no input tensor")?;
        let shape = input.dtype().tensor_shape().context("Safety classifier input is not a tensor")?;
        if shape.len() != 4 {
            bail!("Safety classifier expects a 4D NCHW input, got {shape:?}");
        }
        if shape[1] > 0 && shape[1] != 3 {
            bail!("Safety classifier expects 3 RGB channels, got input shape {shape:?}");
        }
        if shape[2] > 0 && shape[2] != SAFETY_MODEL_INPUT_SIZE as i64
            || shape[3] > 0 && shape[3] != SAFETY_MODEL_INPUT_SIZE as i64
        {
            bail!(
                "Safety classifier expects {}x{} input, got {shape:?}",
                SAFETY_MODEL_INPUT_SIZE,
                SAFETY_MODEL_INPUT_SIZE
            );
        }

        Ok(Self { session, model_path, uses_directml })
    }

    fn run_scores(&mut self, input: &Array4<f32>) -> Result<SafetyScores> {
        let input_tensor = TensorRef::from_array_view(input.view())?;
        let outputs = self.session.run(ort::inputs![input_tensor])?;
        if outputs.len() == 0 {
            bail!("Safety classifier returned no output tensor");
        }
        let output = &outputs[0];
        let values = output.try_extract_array::<f32>()?;
        let values = values.iter().copied().collect::<Vec<_>>();
        if values.len() != 3 {
            bail!("Safety classifier returned {} scores; expected NSFL, NSFW and SFW", values.len());
        }
        if values.iter().any(|value| !value.is_finite()) {
            bail!("Safety classifier returned a non-finite score");
        }
        let probability_sum = values.iter().sum::<f32>();
        if !(0.95..=1.05).contains(&probability_sum) {
            bail!("Safety classifier output does not look like the documented softmax probabilities (sum: {probability_sum:.4})");
        }

        // The model card documents the ONNX output order as [NSFL, NSFW, SFW].
        Ok(SafetyScores {
            nsfl: values[0].clamp(0.0, 1.0),
            nsfw: values[1].clamp(0.0, 1.0),
            sfw: values[2].clamp(0.0, 1.0),
        })
    }

    fn predict(&mut self, image: &RgbImage, environment: &Environment) -> Result<SafetyScores> {
        let input = prepare_safety_input(image)?;
        match self.run_scores(&input) {
            Ok(scores) => Ok(scores),
            Err(directml_error) if self.uses_directml => {
                self.session = create_cpu_session(&self.model_path, environment)
                    .context("DirectML safety inference failed and the CPU safety session could not be initialized")?;
                self.uses_directml = false;
                self.run_scores(&input).with_context(|| {
                    format!("DirectML safety inference failed ({directml_error:#}); CPU retry also failed")
                })
            }
            Err(error) => Err(error),
        }
    }
}

fn prepare_safety_input(image: &RgbImage) -> Result<Array4<f32>> {
    // This classifier's published ONNX graph includes normalization and softmax.
    // It expects a direct 224x224 RGB resize and float pixels in the 0..255 range.
    let resized = image::imageops::resize(
        image,
        SAFETY_MODEL_INPUT_SIZE,
        SAFETY_MODEL_INPUT_SIZE,
        FilterType::Triangle,
    );
    let plane_size = (SAFETY_MODEL_INPUT_SIZE * SAFETY_MODEL_INPUT_SIZE) as usize;
    let mut data = Vec::with_capacity(3 * plane_size);
    for channel in 0..3 {
        for pixel in resized.pixels() {
            data.push(pixel[channel] as f32);
        }
    }
    Array4::from_shape_vec(
        (1, 3, SAFETY_MODEL_INPUT_SIZE as usize, SAFETY_MODEL_INPUT_SIZE as usize),
        data,
    )
    .context("Could not construct content-safety model input tensor")
}

fn classify_safety(
    rating: Option<&(String, f32)>,
    scores: SafetyScores,
    settings: &TaggerSettings,
) -> SafetyCategory {
    let (rating_name, rating_score) = rating
        .map(|(name, score)| (name.to_ascii_lowercase(), *score))
        .unwrap_or_default();

    // NSFL takes precedence over sexual-content ratings: gore should not be
    // hidden just because the same image also contains sexual content.
    if scores.nsfl >= settings.safety_extreme_threshold {
        return SafetyCategory::Extreme;
    }

    // The WD rating model is useful for anime / illustration content; the
    // independent classifier helps generalize to photos, memes and other art.
    if scores.nsfw >= settings.safety_nsfw_threshold
        || (rating_name == "explicit" && rating_score >= 0.45)
    {
        return SafetyCategory::Nsfw;
    }

    if (matches!(rating_name.as_str(), "sensitive" | "questionable") && rating_score >= 0.25)
        || rating_name == "explicit"
        || scores.nsfw >= 0.25
        || scores.nsfl >= 0.15
        || scores.sfw < settings.safety_sfw_threshold
    {
        return SafetyCategory::Sketchy;
    }

    SafetyCategory::Sfw
}

fn combined_backend_label(tagger_directml: bool, safety_directml: Option<bool>) -> String {
    match (tagger_directml, safety_directml) {
        (true, Some(true)) => "DirectML GPU (tagging + safety classification)".into(),
        (true, Some(false)) => "Mixed: DirectML tagging + CPU safety classification".into(),
        (false, Some(true)) => "Mixed: CPU tagging + DirectML safety classification".into(),
        (false, Some(false)) => "CPU (tagging + safety classification)".into(),
        (true, None) => "DirectML GPU (safety classifier unavailable)".into(),
        (false, None) => "CPU (safety classifier unavailable)".into(),
    }
}

impl TaggerModel {
    pub fn load(repo: &str, tx: &Sender<WorkerEvent>, environment: &Environment) -> Result<Self> {
        let repo = if repo.trim().is_empty() { DEFAULT_MODEL } else { repo };
        let repo_dir = model_directory(repo);
        let model_path = repo_dir.join(MODEL_FILE);
        let labels_path = repo_dir.join(LABEL_FILE);
        let _ = tx.send(WorkerEvent::Progress(format!("Preparing model: {repo}")));
        download_file(repo, LABEL_FILE, &labels_path, tx)?;
        download_file(repo, MODEL_FILE, &model_path, tx)?;

        let mut reader = csv::ReaderBuilder::new().has_headers(true).from_path(&labels_path)
            .with_context(|| format!("Could not read labels file {}", labels_path.display()))?;
        let headers = reader.headers()
            .with_context(|| format!("Could not read the header in {}", labels_path.display()))?
            .clone();
        // Current WaifuDiffusion label files use `tag_id,name,category,count`.
        // Resolve columns by their header rather than assuming that name/category
        // are the first two fields (the first field is normally a numeric tag ID).
        let (name_index, category_index) = label_column_indices(&headers)?;
        let mut labels = Vec::new();
        for (row_index, record) in reader.records().enumerate() {
            let record = record.with_context(|| format!("Could not read selected_tags.csv row {}", row_index + 2))?;
            labels.push(parse_label(&record, name_index, category_index)
                .with_context(|| format!("Invalid selected_tags.csv row {}", row_index + 2))?);
        }
        if labels.is_empty() { bail!("The model labels file is empty"); }

        let ratings = labels.iter().enumerate().filter_map(|(i, label)| (label.category == 9).then_some(i)).collect::<Vec<_>>();
        let general = labels.iter().enumerate().filter_map(|(i, label)| (label.category == 0).then_some(i)).collect::<Vec<_>>();
        let characters = labels.iter().enumerate().filter_map(|(i, label)| (label.category == 4).then_some(i)).collect::<Vec<_>>();

        let _ = tx.send(WorkerEvent::Progress("Loading ONNX model into memory…".into()));
        let (session, uses_directml) = create_inference_session(&model_path, environment, tx)?;
        let shape = session.inputs().first().context("ONNX model has no input tensor")?.dtype().tensor_shape()
            .context("Model input is not a tensor")?;
        if shape.len() != 4 { bail!("Expected a 4D NHWC image input, got shape {shape:?}"); }
        // WD models conventionally use 448x448 inputs. A model with dynamic
        // spatial dimensions may report -1 in its ONNX input shape.
        let input_height = shape.get(1).copied().filter(|value| *value > 0).unwrap_or(448);
        let input_width = shape.get(2).copied().filter(|value| *value > 0).unwrap_or(448);
        if input_height != input_width {
            bail!("Expected a square model input, got {input_height}x{input_width}");
        }
        let input_size = input_height as usize;

        // Safety classification is deliberately optional at runtime: if its
        // download or initialization fails, descriptive tagging still works,
        // and each image result clearly reports that safety classification is
        // unavailable instead of silently treating the image as safe.
        let (safety_model, safety_model_error) = match SafetyModel::load(tx, environment) {
            Ok(model) => (Some(model), None),
            Err(error) => {
                let message = format!("Content-safety classifier unavailable: {error:#}");
                let _ = tx.send(WorkerEvent::Progress(message.clone()));
                (None, Some(message))
            }
        };

        let _ = tx.send(WorkerEvent::InferenceBackend(combined_backend_label(
            uses_directml,
            safety_model.as_ref().map(|model| model.uses_directml),
        )));

        Ok(Self {
            session,
            labels,
            ratings,
            general,
            characters,
            input_size,
            model_path,
            uses_directml,
            safety_model,
            safety_model_error,
        })
    }

    fn run_scores(&mut self, input: &Array4<f32>) -> Result<Vec<f32>> {
        let input_tensor = TensorRef::from_array_view(input.view())?;
        let outputs = self.session.run(ort::inputs![input_tensor])?;
        if outputs.len() == 0 {
            bail!("ONNX model returned no output");
        }
        let output = &outputs[0];
        let scores = output.try_extract_array::<f32>()?;
        Ok(scores.iter().copied().collect())
    }

    fn prepare_input(&self, rgb: &RgbImage) -> Result<Array4<f32>> {
        let (width, height) = rgb.dimensions();
        let max_side = width.max(height).max(1);
        let mut square = RgbImage::from_pixel(max_side, max_side, Rgb([255, 255, 255]));
        let x = (max_side - width) / 2;
        let y = (max_side - height) / 2;
        image::imageops::replace(&mut square, rgb, i64::from(x), i64::from(y));
        let resized = image::imageops::resize(&square, self.input_size as u32, self.input_size as u32, FilterType::CatmullRom);

        // The upstream model consumes NHWC float32, RGB converted to BGR, range 0..255.
        let mut data = Vec::with_capacity(self.input_size * self.input_size * 3);
        for pixel in resized.pixels() {
            data.push(pixel[2] as f32);
            data.push(pixel[1] as f32);
            data.push(pixel[0] as f32);
        }
        Array4::from_shape_vec((1, self.input_size, self.input_size, 3), data)
            .context("Could not construct model input tensor")
    }

    pub fn predict(
        &mut self,
        path: &Path,
        settings: &TaggerSettings,
        environment: &Environment,
        tx: &Sender<WorkerEvent>,
    ) -> Result<ImageTagResult> {
        let decoded = image::open(path).with_context(|| format!("Could not decode {}", path.display()))?;
        let rgb = composite_on_white(&decoded);
        drop(decoded);
        let input = self.prepare_input(&rgb)?;
        let scores = match self.run_scores(&input) {
            Ok(scores) => scores,
            Err(directml_error) if self.uses_directml => {
                let _ = tx.send(WorkerEvent::Progress(format!(
                    "DirectML inference failed; retrying with CPU. Reason: {directml_error:#}"
                )));
                self.session = create_cpu_session(&self.model_path, environment)?;
                self.uses_directml = false;
                self.run_scores(&input).with_context(|| {
                    format!("DirectML inference failed ({directml_error:#}); CPU retry also failed")
                })?
            }
            Err(error) => return Err(error),
        };
        if scores.len() < self.labels.len() {
            bail!("Model returned {} scores but the labels file contains {} labels", scores.len(), self.labels.len());
        }
        let score_for = |indices: &[usize]| indices.iter().filter_map(|&i| self.labels.get(i).map(|label| (label.name.clone(), scores[i]))).collect::<Vec<_>>();

        let rating = score_for(&self.ratings).into_iter().max_by(|a, b| a.1.total_cmp(&b.1));

        let (safety, safety_error) = if let Some(safety_model) = self.safety_model.as_mut() {
            match safety_model.predict(&rgb, environment) {
                Ok(safety_scores) => (
                    Some(SafetyAssessment {
                        category: classify_safety(rating.as_ref(), safety_scores, settings),
                        scores: safety_scores,
                    }),
                    None,
                ),
                Err(error) => (
                    None,
                    Some(format!("Safety classifier inference failed: {error:#}")),
                ),
            }
        } else {
            (None, self.safety_model_error.clone())
        };

        let _ = tx.send(WorkerEvent::InferenceBackend(combined_backend_label(
            self.uses_directml,
            self.safety_model.as_ref().map(|model| model.uses_directml),
        )));

        let general_scores = score_for(&self.general);
        let character_scores = score_for(&self.characters);
        let mut general_threshold = settings.general_threshold;
        let mut character_threshold = settings.character_threshold;
        if settings.general_mcut {
            general_threshold = mcut_threshold(&general_scores.iter().map(|(_, score)| *score).collect::<Vec<_>>()).unwrap_or(general_threshold);
        }
        if settings.character_mcut {
            character_threshold = mcut_threshold(&character_scores.iter().map(|(_, score)| *score).collect::<Vec<_>>()).unwrap_or(character_threshold).max(0.15);
        }

        let mut sorted_general = general_scores.iter()
            .filter(|(_, score)| *score > general_threshold)
            .cloned()
            .collect::<Vec<_>>();
        sorted_general.sort_by(|a, b| b.1.total_cmp(&a.1));
        // The reference app preserves CSV order for character names, while general
        // tags are sorted by descending confidence.
        let mut selected_characters = character_scores.iter()
            .filter(|(_, score)| *score > character_threshold)
            .map(|(name, _)| name.clone())
            .collect::<Vec<_>>();

        let prepend = parse_tag_input(&settings.prepend);
        let mut append = parse_tag_input(&settings.append);
        let remove = parse_tag_input(&settings.remove);
        if !prepend.is_empty() {
            let prepend_set = prepend.iter().map(String::as_str).collect::<std::collections::HashSet<_>>();
            append.retain(|tag| !prepend_set.contains(tag.as_str()));
        }
        let prepend_set = prepend.iter().map(String::as_str).collect::<std::collections::HashSet<_>>();
        let append_set = append.iter().map(String::as_str).collect::<std::collections::HashSet<_>>();
        let general_tags = sorted_general.iter().map(|(name, _)| name.clone()).collect::<Vec<_>>();
        let general_set = general_tags.iter().map(String::as_str).collect::<std::collections::HashSet<_>>();
        selected_characters.retain(|name| !general_set.contains(name.as_str()));
        sorted_general.retain(|(name, _)| !prepend_set.contains(name.as_str()) && !append_set.contains(name.as_str()));

        // Upstream ordering is: characters (when enabled), prepended tags,
        // confidence-sorted general tags, appended tags; removals are last.
        let remove_set = remove.iter().map(String::as_str).collect::<std::collections::HashSet<_>>();
        let mut tags = Vec::new();
        let mut seen = std::collections::HashSet::new();
        let mut push_tag = |tag: &str| {
            if !remove_set.contains(tag) && seen.insert(tag.to_owned()) {
                tags.push(tag.to_owned());
            }
        };
        if settings.merge_characters {
            for tag in &selected_characters { push_tag(tag); }
        }
        for tag in &prepend { push_tag(tag); }
        for (tag, _) in &sorted_general { push_tag(tag); }
        for tag in &append { push_tag(tag); }
        drop(push_tag);

        // The safety condition is a machine-readable tag and must remain first,
        // ahead of characters, user-prepended tags, and model-generated tags.
        let classification_tag = safety
            .as_ref()
            .and_then(|assessment| assessment.category.tag());
        ensure_classification_tag_first(&mut tags, classification_tag);

        Ok(ImageTagResult {
            tags,
            rating,
            safety,
            safety_error,
            general_scores,
            character_scores,
        })
    }
}

fn composite_on_white(image: &DynamicImage) -> RgbImage {
    let rgba = image.to_rgba8();
    let mut rgb = RgbImage::new(rgba.width(), rgba.height());
    for (x, y, pixel) in rgba.enumerate_pixels() {
        let alpha = pixel[3] as u32;
        let inverse = 255 - alpha;
        let channel = |c: u8| ((c as u32 * alpha + 255 * inverse + 127) / 255) as u8;
        rgb.put_pixel(x, y, Rgb([channel(pixel[0]), channel(pixel[1]), channel(pixel[2])]));
    }
    rgb
}

fn mcut_threshold(values: &[f32]) -> Option<f32> {
    if values.len() < 2 { return None; }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| b.total_cmp(a));
    let (index, _) = sorted.windows(2).enumerate()
        .map(|(i, pair)| (i, pair[0] - pair[1]))
        .max_by(|a, b| a.1.total_cmp(&b.1))?;
    Some((sorted[index] + sorted[index + 1]) / 2.0)
}

pub fn default_model() -> &'static str { DEFAULT_MODEL }

#[cfg(test)]
mod label_csv_tests {
    use super::{label_column_indices, parse_label};
    use csv::StringRecord;

    fn record(fields: &[&str]) -> StringRecord {
        let mut record = StringRecord::new();
        for field in fields {
            record.push_field(*field);
        }
        record
    }

    #[test]
    fn parses_standard_waifu_diffusion_selected_tags_header() {
        let headers = record(&["tag_id", "name", "category", "count"]);
        let row = record(&["123", "blue_hair", "0", "456"]);
        let (name_index, category_index) = label_column_indices(&headers).unwrap();
        let label = parse_label(&row, name_index, category_index).unwrap();
        assert_eq!(label.name, "blue hair");
        assert_eq!(label.category, 0);
    }

    #[test]
    fn finds_name_and_category_even_when_columns_are_reordered_or_case_varies() {
        let headers = record(&["COUNT", "Category", "Name", "tag_id"]);
        let row = record(&["4", "4", "1girl", "99"]);
        let (name_index, category_index) = label_column_indices(&headers).unwrap();
        let label = parse_label(&row, name_index, category_index).unwrap();
        assert_eq!(label.name, "1girl");
        assert_eq!(label.category, 4);
    }

    #[test]
    fn reports_the_actual_invalid_category_value() {
        let row = record(&["99", "1girl", "not-a-number", "4"]);
        let error = parse_label(&row, 1, 2).unwrap_err().to_string();
        assert!(error.contains("not-a-number"));
        assert!(error.contains("integer category ID"));
    }
}

#[cfg(test)]
mod safety_classification_tests {
    use super::{
        SafetyCategory, SafetyScores, TaggerSettings, classify_safety,
    };

    fn rating(name: &str, score: f32) -> Option<(String, f32)> {
        Some((name.to_owned(), score))
    }

    #[test]
    fn non_sfw_categories_have_stable_first_tags_and_sfw_has_none() {
        assert_eq!(SafetyCategory::Sfw.tag(), None);
        assert_eq!(SafetyCategory::Sketchy.tag(), Some("sketchy"));
        assert_eq!(SafetyCategory::Nsfw.tag(), Some("nsfw"));
        assert_eq!(SafetyCategory::Extreme.tag(), Some("extreme_gore"));
    }

    #[test]
    fn strong_nsfl_signal_is_extreme_even_when_rating_is_explicit() {
        let settings = TaggerSettings::default();
        let result = classify_safety(
            rating("explicit", 0.95).as_ref(),
            SafetyScores { nsfl: 0.82, nsfw: 0.12, sfw: 0.06 },
            &settings,
        );
        assert_eq!(result, SafetyCategory::Extreme);
    }

    #[test]
    fn strong_nsfw_signal_is_nsfw() {
        let settings = TaggerSettings::default();
        let result = classify_safety(
            rating("general", 0.95).as_ref(),
            SafetyScores { nsfl: 0.01, nsfw: 0.88, sfw: 0.11 },
            &settings,
        );
        assert_eq!(result, SafetyCategory::Nsfw);
    }

    #[test]
    fn sensitive_or_questionable_rating_is_sketchy() {
        let settings = TaggerSettings::default();
        let result = classify_safety(
            rating("questionable", 0.82).as_ref(),
            SafetyScores { nsfl: 0.01, nsfw: 0.10, sfw: 0.89 },
            &settings,
        );
        assert_eq!(result, SafetyCategory::Sketchy);
    }

    #[test]
    fn only_clear_safe_predictions_are_sfw() {
        let settings = TaggerSettings::default();
        let result = classify_safety(
            rating("general", 0.96).as_ref(),
            SafetyScores { nsfl: 0.01, nsfw: 0.03, sfw: 0.96 },
            &settings,
        );
        assert_eq!(result, SafetyCategory::Sfw);
    }

    #[test]
    fn ambiguous_predictions_are_not_promoted_to_sfw() {
        let settings = TaggerSettings::default();
        let result = classify_safety(
            rating("general", 0.62).as_ref(),
            SafetyScores { nsfl: 0.10, nsfw: 0.34, sfw: 0.56 },
            &settings,
        );
        assert_eq!(result, SafetyCategory::Sketchy);
    }

    #[test]
    fn safety_input_uses_documented_rgb_nchw_float_layout() {
        use image::{Rgb, RgbImage};

        let image = RgbImage::from_pixel(1, 1, Rgb([12, 34, 56]));
        let input = super::prepare_safety_input(&image).unwrap();

        assert_eq!(input.shape(), &[1, 3, 224, 224]);
        assert_eq!(input[[0, 0, 0, 0]], 12.0);
        assert_eq!(input[[0, 1, 0, 0]], 34.0);
        assert_eq!(input[[0, 2, 0, 0]], 56.0);
        assert!(input.iter().all(|value| (0.0..=255.0).contains(value)));
    }
}
