# WaifuDiffusion Tagger — Rust / egui

A native desktop port of the uploaded batch WaifuDiffusion tagger. The interface is built with **egui/eframe 0.38.0** and image inference runs with ONNX Runtime on a background worker thread.

## Features

- Batch image import using file pickers, recursive folder scanning, and drag-and-drop.
- Reorder, select, deselect, remove, and clear images in the queue.
- WaifuDiffusion ONNX models from SmilingWolf and DeepGHS, with the EVA02 Large v3 model selected by default.
- Reads `selected_tags.csv` columns by header name, including the standard `tag_id,name,category,count` layout.
- Download progress and model caching in the current user's cache directory.
- Configurable general and character thresholds, independent MCut options, and optional character-tag merging.
- Prepend, append, and remove rules; generated tags can be edited per image or batch-edited across selected images.
- Configurable tag text separator: semicolon (`;`) by default, or comma followed by a space (`, `).
- General/character confidence scores, rating prediction, tag categories, and batch tag statistics.
- Per-image content-safety classification: **SFW**, **Sketchy** (borderline or conflicting signals), **NSFW**, or **Extreme (gore)**. It combines the selected WaifuDiffusion model's `general / sensitive / questionable / explicit` rating with an independent SFW/NSFW/NSFL ONNX classifier. The category appears in the image queue and the image inspector shows the three classifier probabilities.
- Preview textures are limited to 512×512 pixels; full-resolution originals remain unchanged for inference and metadata operations.
- Windows uses the ONNX Runtime DirectML execution provider on compatible DirectX 12 hardware, with automatic CPU fallback and an active-provider indicator in the status bar. Other operating systems use CPU execution.
- Batch TXT processing with comma-separated input compatibility and configurable output separators (`;` by default, or `, `).
- Export generated image tags as a TXT ZIP.
- Create a ZIP containing image copies with updated metadata.
- Explicitly overwrite metadata in the exact original files imported into the application.

## Build and run

Rust **1.95.0 or later** is required by egui 0.38.0. The first Cargo build downloads the prebuilt ONNX Runtime binaries. The first image-tagging run separately downloads the selected Hugging Face tagger's `model.onnx` and `selected_tags.csv`, plus `OwenElliott/image-safety-classifier-s` (`onnx/image-safety-classifier-s.onnx`, 23.7 MB). All models are cached under the operating system's user cache directory in `wd-tagger-rust/models/`; later runs reuse the cached files. The Model and tagging settings include a model-location button that uses the exact cache path shared by model downloads and inference. On Windows, it resolves the absolute directory, removes the extended-length path prefix for Explorer compatibility, and runs `%WINDIR%\explorer.exe /select,<model.onnx>` when the model exists. If it has not been downloaded yet, it opens the model's cache directory instead (creating that directory first).

```bash
cargo check
cargo test
cargo run --release
```

On Windows, the build enables ONNX Runtime's DirectML execution provider. DirectML requires a compatible DirectX 12 device and driver. The session runs sequentially with memory-pattern optimization disabled, as required by DirectML. Operators not assigned to DirectML can execute on the ONNX Runtime CPU provider. If DirectML cannot register or load the model, the application retries the session using CPU execution. If a DirectML inference call fails after initialization, the app switches the session to CPU and retries that image. The active inference backend is shown as a colored status-bar indicator. The tag separator setting affects tag editor text, tag-list display, TXT output, and the PNG Tags/Keywords iTXt fields. XMP metadata continues to store each keyword as an individual value; Windows XPKeywords retains its conventional semicolon delimiter. On Linux, macOS, and other non-Windows targets, CPU execution is used directly.

The Windows ONNX Runtime build includes the DirectML provider helper library. Keep `DirectML.dll` from Cargo's `target/<profile>/` output beside the application executable when packaging a Windows release; do not assume that copying only the executable is sufficient.

## Content safety classification

The app uses two independent signals:

- The selected WaifuDiffusion tagger's rating output (`general`, `sensitive`, `questionable`, `explicit`), which is trained on Danbooru illustrations.
- [`OwenElliott/image-safety-classifier-s`](https://huggingface.co/OwenElliott/image-safety-classifier-s), an MIT-licensed ONNX classifier whose output order is `NSFL`, `NSFW`, `SFW`. Its published ONNX model accepts a 224×224 RGB image as NCHW float32 in the 0–255 range; normalization and softmax are built into the graph.

Classification priority is: **Extreme** when the NSFL/gore score reaches its threshold; otherwise **NSFW** when the independent NSFW score reaches its threshold or the WaifuDiffusion rating strongly predicts `explicit`; **Sketchy** for `sensitive` / `questionable` ratings, borderline NSFW/NSFL scores, or insufficient safe confidence; otherwise **SFW**. The thresholds can be adjusted in Model and tagging settings. The tagger and safety classifier share the same decoded source image, but use their respective preprocessing pipelines.

The classifier's model card warns that its NSFL class is underrepresented in its training data, so gore detection can miss images. The `Sketchy` category is intentionally conservative and is not a definitive judgment that an image is explicit. These scores are automated estimates, not a substitute for human review. If the safety model cannot be downloaded or initialized, ordinary tag generation continues but the app displays safety classification as unavailable; it does not silently mark the image SFW.

## Metadata and original-file safety

Unlike the Gradio app, this is a native application. It imports the actual file paths, so there is no temporary browser-upload copy and no manual filename/hash matching step.

Before enabling an overwrite operation, the background worker captures each imported image's file size, modification timestamp, and SHA-256 hash. Before an overwrite batch begins, it verifies all targets against those fingerprints. It rechecks each file immediately before replacing it. Files that changed or disappeared are refused rather than silently overwritten.

Metadata is updated without decoding or re-encoding the image pixels. On Windows, TIFF first uses the registered property handler directly on the original file when possible. JPEG writes are staged on a same-directory temporary file: Windows' property handler writes and reads back `System.Keywords` on that copy before it can replace the original. If WIC reports `WINCODEC_ERR_BADMETADATAHEADER`, the JPEG repair pipeline progressively removes malformed/unknown APP metadata markers (including markers between progressive scans and trailing data after EOI) while preserving the compressed scan bytes. `ReplaceFileW` moves the previous file to a recovery sidecar as part of the replacement; the backup is deleted only after final-path keyword verification succeeds when no cleanup was needed, and is retained whenever metadata cleanup was required or final verification failed. Windows sharing/lock violations are retried with progressive backoff for approximately 6.4 seconds. If another process continues to deny delete sharing, the error identifies common lock sources (Properties dialog, Explorer Preview pane, Photos/image editors, sync/backup tools). The preview is decoded fully into a GPU texture and does not retain a source file handle. Updated-copy ZIP exports use the portable embedded writer and do not call the Shell property handler. On Unix-like systems, the writer uses an atomic same-directory rename; filesystem ACLs and extended attributes are not explicitly copied by this initial port.

- **JPEG:** XMP `dc:subject`, Microsoft `LastKeywordXMP` / `LastKeywordIPTC`, Photoshop APP13 IPTC-IIM keyword records (including the mandatory IPTC Record Version DataSet 2:00), and both Windows photo-policy Unicode IFD keyword fields (18247 and 40094). These are the embedded paths Windows documents for its `System.Keywords` / Explorer Details > Tags property.
- **PNG:** XMP metadata plus UTF-8 `Tags` and `Keywords` iTXt fields using the selected tag separator. These chunks are placed before image data (`IDAT`) for compatibility with metadata readers that ignore text/XMP chunks placed after image data. XMP keyword arrays remain individual structured values.
- **Classic TIFF:** XMP `dc:subject`, IPTC tag 33723 stored as a byte-counted UNDEFINED payload, IPTC inside Photoshop image resources in tag 34377 (preserving other resources), Microsoft `LastKeywordXMP` / `LastKeywordIPTC` / `LastKeywordIPTC_TIFF_IRB`, and both Windows photo-policy Unicode IFD keyword fields (18247 and 40094).
- **WebP:** XMP metadata.

BigTIFF and other image formats are not supported for metadata writing. The app can only guarantee an atomic replacement per file; a multi-file overwrite is not a single all-or-nothing transaction. Check the result/error list after an overwrite operation and keep backups of important files. Each successful overwrite is read back from disk and the app reports the filename and tag count it verified.

After either an overwrite or updated-copy operation, embedded metadata is validated before replacement and read back from the final file. On Windows, original-file overwrites additionally report whether `System.Keywords` was successfully committed and read back through the Shell property store. A Shell warning means embedded metadata was saved but Explorer visibility was not verified. The updated-copies ZIP action leaves source files unchanged. It fingerprints the source files and verifies the copied bytes before embedding metadata in the staged copies.

**Windows Explorer visibility:** For direct JPEG/TIFF overwrites, the app prefers the registered Shell property handler on the original file: it opens `SHGetPropertyStoreFromParsingName(..., GPS_READWRITE)`, writes `PKEY_Keywords` as `VT_VECTOR | VT_LPWSTR` (one string per tag), calls `IPropertyStore::Commit`, then reopens the default property store with `GPS_DEFAULT` and reads `PKEY_Keywords` back. This follows Microsoft's JPEG property-system pattern and avoids `ReplaceFileW` when Windows can update the original through its handler. If an existing image contains malformed legacy IPTC that prevents WIC from opening it, the app repairs the embedded metadata in a verified staged copy and then retries the Windows handler. The path is normalized from Rust's extended `\?\` canonical form to a regular drive/UNC path before calling Shell APIs. Flushed `SHCNE_UPDATEITEM` notifications are sent before property writes and after commit, before independent read-back. The app does not invoke the Shell property handler for updated-copy ZIP exports; those use the portable embedded metadata writer.


### Model location in File Explorer

The model-location button and the model downloader use the same `model_directory()` path. On Windows, the app resolves that directory to an absolute path and launches `%WINDIR%\explorer.exe` with `/select,<absolute model.onnx path>` when the model exists. If it has not been downloaded yet, Explorer opens the exact repository cache directory instead. The settings page displays the resolved cache path and whether `model.onnx` and `selected_tags.csv` are present.

## Differences from the uploaded Gradio version

This first native port focuses on the batch tagging, editing, text-file, and metadata workflows. The optional Llama 3 / CTranslate2 tag-reorganization pipeline from the Python app is not included.

## Source and model attribution

The project was adapted from the user-supplied WaifuDiffusion Tagger Gradio application. Its supported model repositories are listed in `src/backend.rs`; model weights and label files are downloaded directly from their Hugging Face repositories at runtime.

The uploaded source archive did not include a license file. This Rust port therefore does not declare an upstream or project license. Review the original source and model repository terms before redistributing either the source or downloaded model files.


## Windows JPEG metadata-header recovery

For JPEG files whose registered Windows Imaging Component (WIC) property handler returns `WINCODEC_ERR_BADMETADATAHEADER` (`0x88982F63`), the app does not continue rewriting the original file with the portable metadata writer. It stages same-directory JPEG copies and asks Windows to write/read back `System.Keywords` on each staged copy. If WIC rejects the header, it progressively removes (1) APP13 Photoshop/IPTC metadata, (2) APP1 EXIF/XMP plus APP13, (3) unknown APP metadata markers while retaining structurally valid JFIF, complete ICC profiles, and Adobe APP14 markers, and finally (4) all application and comment markers. The marker scanner also processes metadata between progressive scans and strips trailing bytes after EOI. Compressed scan data is copied byte-for-byte; no decode or recompression occurs during this repair.

Because deeper repair stages may remove metadata that Windows cannot parse, the app uses `ReplaceFileW`'s native backup-name parameter to move the original file byte-for-byte to a sidecar named with the suffix `.wd-tagger-original-backup` (the suffix is deliberately placed after the image extension so the image scanner will not treat the backup as another photo). The backup remains when a cleanup stage was required. For a preserve-all write, the backup is deleted only after the final path is independently verified by the Windows property handler. If final-path verification fails, the backup is retained and its exact path is included in the error. Remove the suffix to restore the backup. The overwrite is refused if the original file fingerprint changed during processing or if Windows cannot verify the tags on the staged image.

### Safety classification tags

Images classified as anything other than SFW receive a machine-readable classification tag at the very beginning of their tag list: `sketchy`, `nsfw`, or `extreme_gore`. SFW images do not receive an extra classification tag. The classification marker is kept first when applying manual edits, batch additions/removals, original-file metadata writes, and tag exports.
