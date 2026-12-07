use std::{
    fs::{self, File},
    io::{self, Read},
    path::{Path, PathBuf},
    time::UNIX_EPOCH,
};

use sha2::{Digest, Sha256};
use walkdir::WalkDir;

pub const SUPPORTED_IMAGE_SUFFIXES: &[&str] = &[
    "jpg", "jpeg", "jpe", "png", "tif", "tiff", "webp",
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileSignature {
    pub size: u64,
    pub modified_ns: u128,
    pub sha256: String,
}

pub fn is_supported_image(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .map(|ext| SUPPORTED_IMAGE_SUFFIXES.iter().any(|supported| ext.eq_ignore_ascii_case(supported)))
        .unwrap_or(false)
}

pub fn sha256_file(path: &Path) -> io::Result<String> {
    let mut file = File::open(path)?;
    let mut digest = Sha256::new();
    let mut buffer = vec![0_u8; 1024 * 1024];
    loop {
        let count = file.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        digest.update(&buffer[..count]);
    }
    Ok(format!("{:x}", digest.finalize()))
}

pub fn file_signature(path: &Path) -> io::Result<FileSignature> {
    let canonical = fs::canonicalize(path)?;
    let metadata = fs::metadata(&canonical)?;
    let modified_ns = metadata
        .modified()?
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    Ok(FileSignature {
        size: metadata.len(),
        modified_ns,
        sha256: sha256_file(&canonical)?,
    })
}

pub fn signature_matches(path: &Path, expected: &FileSignature) -> bool {
    file_signature(path).map(|current| current == *expected).unwrap_or(false)
}

pub fn collect_image_files(folder: &Path) -> io::Result<Vec<PathBuf>> {
    let root = fs::canonicalize(folder)?;
    if !root.is_dir() {
        return Err(io::Error::new(io::ErrorKind::NotADirectory, "Selected path is not a folder"));
    }

    let mut found = Vec::new();
    for entry in WalkDir::new(root).follow_links(false).into_iter().filter_map(Result::ok) {
        let path = entry.path();
        if entry.file_type().is_file() && is_supported_image(path) {
            found.push(path.to_path_buf());
        }
    }
    found.sort();
    Ok(found)
}
