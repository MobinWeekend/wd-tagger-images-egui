# This is a fork of https://github.com/avan06/wd-tagger-images
But using rust and directml (for windows)
With several changes to be useful for Jpeg viewer: github.com/MobinWeekend/Jpeg-Viewer 

# WaifuDiffusion Tagger — Rust / egui

A native desktop port of the uploaded batch WaifuDiffusion tagger. The interface is built with **egui/eframe 0.38.0** and image inference runs with ONNX Runtime on a background worker thread.

## Features

- Batch image import using file pickers, recursive folder scanning, and drag-and-drop.
- Reorder, select, deselect, remove, and clear images in the queue.
- WaifuDiffusion ONNX models from SmilingWolf and DeepGHS, with the EVA02 Large v3 model selected by default.
- Download progress and model caching in the current user's cache directory.
- Configurable general and character thresholds, independent MCut options, and optional character-tag merging.
- Prepend, append, and remove rules; generated tags can be edited per image or batch-edited across selected images.
- General/character confidence scores, rating prediction, tag categories, and batch tag statistics.
- Preview textures are limited to 256×256 pixels; full-resolution originals remain unchanged for inference and metadata operations.
- Windows uses the ONNX Runtime DirectML execution provider on compatible DirectX 12 hardware, with automatic CPU fallback. Other operating systems use CPU execution.
- Batch TXT processing with comma-separated input compatibility and semicolon-delimited output.
- Export generated image tags as a TXT ZIP.
- Create a ZIP containing image copies with updated metadata.
- Explicitly overwrite metadata in the exact original files imported into the application.

## Build and run

Rust **1.95.0 or later** is required by egui 0.38.0. The first Cargo build downloads the prebuilt ONNX Runtime binaries. The first image-tagging run separately downloads the selected Hugging Face model's `model.onnx` and `selected_tags.csv`; these are cached under the operating system's user cache directory in `wd-tagger-rust/models/`. Model files can be large. Later runs reuse the cached files.

```bash
cargo check
cargo test
cargo run --release
```

On Windows, the build enables ONNX Runtime's DirectML execution provider. DirectML requires a compatible DirectX 12 device and driver. The session runs sequentially with memory-pattern optimization disabled, as required by DirectML. Operators not assigned to DirectML can execute on the ONNX Runtime CPU provider. If DirectML cannot register or load the model, the application retries the session using CPU execution. If a DirectML inference call fails after initialization, the app switches the session to CPU and retries that image. The active inference backend is shown in the status bar. On Linux, macOS, and other non-Windows targets, CPU execution is used directly.

The Windows ONNX Runtime build includes the DirectML provider helper library. Keep `DirectML.dll` from Cargo's `target/<profile>/` output beside the application executable when packaging a Windows release; do not assume that copying only the executable is sufficient.

## Metadata and original-file safety

Unlike the Gradio app, this is a native application. It imports the actual file paths, so there is no temporary browser-upload copy and no manual filename/hash matching step.

Before enabling an overwrite operation, the background worker captures each imported image's file size, modification timestamp, and SHA-256 hash. Before an overwrite batch begins, it verifies all targets against those fingerprints. It rechecks each file immediately before replacing it. Files that changed or disappeared are refused rather than silently overwritten.

Metadata is updated without decoding and re-encoding the image pixels. On Windows, the replacement uses `ReplaceFileW`, which preserves important existing-file properties including the DACL, creation time, encryption/compression state, and named streams. On Unix-like systems, the writer uses an atomic same-directory rename; filesystem ACLs and extended attributes are not explicitly copied by this initial port.

- **JPEG:** XMP `dc:subject`, Microsoft `LastKeywordXMP`, and EXIF `XPKeywords`.
- **PNG:** XMP metadata and a semicolon-delimited `Tags` text field.
- **Classic TIFF:** XMP metadata and EXIF `XPKeywords`.
- **WebP:** XMP metadata.

BigTIFF and other image formats are not supported for metadata writing. The app can only guarantee an atomic replacement per file; a multi-file overwrite is not a single all-or-nothing transaction. Check the result/error list after an overwrite operation and keep backups of important files.

The updated-copies ZIP action leaves source files unchanged. It fingerprints the source files and verifies the copied bytes before embedding metadata in the staged copies.

## Differences from the uploaded Gradio version

This first native port focuses on the batch tagging, editing, text-file, and metadata workflows. The optional Llama 3 / CTranslate2 tag-reorganization pipeline from the Python app is not included.

## Source and model attribution

The project was adapted from the user-supplied WaifuDiffusion Tagger Gradio application. Its supported model repositories are listed in `src/backend.rs`; model weights and label files are downloaded directly from their Hugging Face repositories at runtime.

The uploaded source archive did not include a license file. This Rust port therefore does not declare an upstream or project license. Review the original source and model repository terms before redistributing either the source or downloaded model files.
