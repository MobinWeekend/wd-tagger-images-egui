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

use crate::tags::{TagSeparator, parse_tag_input};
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
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct ImageTagResult {
    pub tags: Vec<String>,
    pub rating: Option<(String, f32)>,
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
            let _ = tx.send(WorkerEvent::InferenceBackend(
                "DirectML GPU (CPU fallback enabled)".into(),
            ));
            Ok((session, true))
        }
        Err(directml_error) => {
            let _ = tx.send(WorkerEvent::Progress(format!(
                "DirectML unavailable; switching to CPU inference. Reason: {directml_error:#}"
            )));
            let session = create_cpu_session(model_path, environment)?;
            let _ = tx.send(WorkerEvent::InferenceBackend(
                "CPU (DirectML initialization failed)".into(),
            ));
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
    let _ = tx.send(WorkerEvent::InferenceBackend(
        "CPU (DirectML unsupported on this platform)".into(),
    ));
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

        Ok(Self {
            session,
            labels,
            ratings,
            general,
            characters,
            input_size,
            model_path,
            uses_directml,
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

    fn prepare_input(&self, path: &Path) -> Result<Array4<f32>> {
        let decoded = image::open(path).with_context(|| format!("Could not decode {}", path.display()))?;
        let rgb = composite_on_white(decoded);
        let (width, height) = rgb.dimensions();
        let max_side = width.max(height).max(1);
        let mut square = RgbImage::from_pixel(max_side, max_side, Rgb([255, 255, 255]));
        let x = (max_side - width) / 2;
        let y = (max_side - height) / 2;
        image::imageops::replace(&mut square, &rgb, i64::from(x), i64::from(y));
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
        let input = self.prepare_input(path)?;
        let scores = match self.run_scores(&input) {
            Ok(scores) => scores,
            Err(directml_error) if self.uses_directml => {
                let _ = tx.send(WorkerEvent::Progress(format!(
                    "DirectML inference failed; retrying with CPU. Reason: {directml_error:#}"
                )));
                self.session = create_cpu_session(&self.model_path, environment)?;
                self.uses_directml = false;
                let _ = tx.send(WorkerEvent::InferenceBackend(
                    "CPU (DirectML inference failed; CPU fallback active)".into(),
                ));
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

        Ok(ImageTagResult {
            tags,
            rating,
            general_scores,
            character_scores,
        })
    }
}

fn composite_on_white(image: DynamicImage) -> RgbImage {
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
