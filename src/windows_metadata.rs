//! Windows Property System integration for Explorer-visible image keywords.
//!
//! Windows Explorer does not infer `System.Keywords` from arbitrary metadata
//! fields for every file format. The registered property handler is the
//! authority for the file extension. This module writes the canonical
//! `System.Keywords` vector through that handler, commits it, then reopens the
//! default Shell property store (the same read path used by Explorer) and
//! verifies the value.

use std::{
    ffi::c_void,
    os::windows::ffi::OsStrExt,
    path::{Path, PathBuf},
    ptr::null_mut,
    slice,
    thread,
};

use anyhow::{Context, Result, bail};
use windows::core::{PCWSTR, PWSTR};
use windows::Win32::{
    Storage::EnhancedStorage::PKEY_Keywords,
    System::Com::{
        CoInitializeEx, CoTaskMemFree, CoUninitialize, IBindCtx, COINIT_APARTMENTTHREADED,
    },
    System::Com::StructuredStorage::{
        InitPropVariantFromStringVector, PropVariantClear, PropVariantToStringVectorAlloc,
        PROPVARIANT,
    },
    UI::Shell::PropertiesSystem::{
        GPS_DEFAULT, GPS_READWRITE, IPropertyStore, SHGetPropertyStoreFromParsingName,
    },
};

struct ComUninitialize;

impl Drop for ComUninitialize {
    fn drop(&mut self) {
        // SAFETY: this guard is only created after successful CoInitializeEx
        // on this same short-lived worker thread.
        unsafe { CoUninitialize() };
    }
}

/// Normalize Windows extended-length paths before passing them to Shell APIs.
/// Shell parsing APIs are not consistently compatible with the `\\?\` prefix.
fn normalize_shell_path_text(text: &str) -> String {
    if let Some(unc) = text.strip_prefix(r"\\?\UNC\") {
        format!(r"\\{unc}")
    } else if let Some(local) = text.strip_prefix(r"\\?\") {
        // Only strip the prefix for a normal drive path. Keep volume-GUID and
        // other device paths intact because they are not ordinary DOS paths.
        let bytes = local.as_bytes();
        if bytes.len() >= 3 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' && (bytes[2] == b'\\' || bytes[2] == b'/') {
            local.to_owned()
        } else {
            text.to_owned()
        }
    } else {
        text.to_owned()
    }
}

/// Resolve a real image path and normalize it for SHGetPropertyStoreFromParsingName.
fn shell_compatible_path(path: &Path) -> Result<PathBuf> {
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::fs::canonicalize(path)
            .with_context(|| format!("Could not resolve image path {}", path.display()))?
    };
    let text = absolute.as_os_str().to_string_lossy();
    let normalized = normalize_shell_path_text(&text);
    let resolved = PathBuf::from(normalized);
    if !resolved.is_file() {
        bail!("Windows property handler path does not identify an existing file: {}", resolved.display());
    }
    Ok(resolved)
}

/// Write System.Keywords as VT_VECTOR | VT_LPWSTR, commit it, and verify it by
/// reopening the file's default Shell property store. Each tag remains a
/// separate value; the application's configurable text separator is ignored.
pub(crate) fn write_system_keywords(path: &Path, tags: &[String]) -> Result<()> {
    let path = path.to_path_buf();
    let tags = tags.to_vec();
    thread::Builder::new()
        .name("wd-tagger-windows-properties".to_owned())
        .spawn(move || write_system_keywords_on_thread(&path, &tags))
        .context("Could not start the Windows property-handler worker")?
        .join()
        .map_err(|_| anyhow::anyhow!("Windows property-handler worker panicked"))?
}

/// Verify the Windows Explorer keyword vector without modifying the image.
pub(crate) fn verify_system_keywords(path: &Path, tags: &[String]) -> Result<()> {
    let path = path.to_path_buf();
    let tags = tags.to_vec();
    thread::Builder::new()
        .name("wd-tagger-windows-property-verify".to_owned())
        .spawn(move || verify_system_keywords_on_thread(&path, &tags))
        .context("Could not start the Windows property-verification worker")?
        .join()
        .map_err(|_| anyhow::anyhow!("Windows property-verification worker panicked"))?
}

fn verify_system_keywords_on_thread(path: &Path, tags: &[String]) -> Result<()> {
    let init = unsafe { CoInitializeEx(None, COINIT_APARTMENTTHREADED) };
    if init.0 < 0 {
        bail!(
            "Could not initialize the Windows COM apartment for metadata verification (HRESULT 0x{:08X})",
            init.0 as u32
        );
    }
    let _com = ComUninitialize;

    let shell_path = shell_compatible_path(path)?;
    let wide_path = shell_path
        .as_os_str()
        .encode_wide()
        .chain(Some(0))
        .collect::<Vec<_>>();
    notify_shell_item_changed(&wide_path, true);

    let store: IPropertyStore = unsafe {
        SHGetPropertyStoreFromParsingName(
            PCWSTR(wide_path.as_ptr()),
            None::<&IBindCtx>,
            GPS_DEFAULT,
        )
    }
    .with_context(|| {
        format!(
            "Windows could not open the final System.Keywords property for {}",
            shell_path.display()
        )
    })?;

    let mut readback = unsafe { store.GetValue(&PKEY_Keywords) }
        .with_context(|| format!("Windows could not read System.Keywords from {}", shell_path.display()))?;
    let actual_result = unsafe { propvariant_string_vector(&readback) };
    let clear_result = unsafe { PropVariantClear(&mut readback) };
    let mut actual = actual_result
        .with_context(|| format!("Windows returned an invalid System.Keywords value for {}", shell_path.display()))?;
    clear_result.context("Could not release the Windows System.Keywords verification value")?;

    let mut expected = tags.to_vec();
    expected.sort_unstable();
    expected.dedup();
    actual.sort_unstable();
    actual.dedup();
    if actual != expected {
        bail!(
            "Final Windows System.Keywords verification failed for {}: expected {} tag(s), Windows returned {} tag(s)",
            shell_path.display(),
            expected.len(),
            actual.len()
        );
    }
    Ok(())
}

fn write_system_keywords_on_thread(path: &Path, tags: &[String]) -> Result<()> {
    // Shell metadata handlers are COM components. Use a dedicated STA so all
    // property-store interfaces are created, used, and released in one
    // apartment, separate from egui and ONNX Runtime.
    let init = unsafe { CoInitializeEx(None, COINIT_APARTMENTTHREADED) };
    if init.0 < 0 {
        bail!(
            "Could not initialize the Windows COM apartment (HRESULT 0x{:08X})",
            init.0 as u32
        );
    }
    let _com = ComUninitialize;

    let shell_path = shell_compatible_path(path)?;
    let wide_path = shell_path.as_os_str().encode_wide().chain(Some(0)).collect::<Vec<_>>();

    // Do not notify Explorer before the write: a preview/details refresh can
    // acquire its own reader on the target just as the metadata handler is about
    // to commit. GPS_READWRITE opens the registered handler directly by path.

    let store: IPropertyStore = unsafe {
        SHGetPropertyStoreFromParsingName(
            PCWSTR(wide_path.as_ptr()),
            None::<&IBindCtx>,
            GPS_READWRITE,
        )
    }
    .with_context(|| {
        format!(
            "Windows has no writable property handler for {}",
            shell_path.display()
        )
    })?;

    // System.Keywords is a multi-value property. Do not join the tags with
    // ';' or ', ': Windows expects one UTF-16 string per tag.
    let wide_tags = tags
        .iter()
        .map(|tag| tag.encode_utf16().chain(Some(0)).collect::<Vec<_>>())
        .collect::<Vec<_>>();
    let tag_pointers = wide_tags
        .iter()
        .map(|tag| PCWSTR(tag.as_ptr()))
        .collect::<Vec<_>>();
    let mut property_value = unsafe { InitPropVariantFromStringVector(Some(&tag_pointers)) }
        .context("Could not construct the Windows System.Keywords string vector")?;

    // SetValue only stages the property in memory; Commit is what persists it
    // to the image. Keep the two HRESULTs distinct in the returned diagnostic.
    let write_result = (|| -> windows::core::Result<()> {
        unsafe { store.SetValue(&PKEY_Keywords, &property_value) }?;
        unsafe { store.Commit() }?;
        Ok(())
    })();
    let clear_result = unsafe { PropVariantClear(&mut property_value) };
    write_result.with_context(|| format!(
        "Windows could not write/commit System.Keywords for {}",
        shell_path.display()
    ))?;
    clear_result.context("Could not release the Windows System.Keywords value")?;
    drop(store);

    // Force the Shell property cache to observe the handler's committed write
    // before independently reopening the default property store for read-back.
    notify_shell_item_changed(&wide_path, true);

    // Reopen the same default property store that Explorer queries. Microsoft’s
    // documented JPEG tag sample reads PKEY_Keywords with GPS_DEFAULT.
    let verify_store: IPropertyStore = unsafe {
        SHGetPropertyStoreFromParsingName(
            PCWSTR(wide_path.as_ptr()),
            None::<&IBindCtx>,
            GPS_DEFAULT,
        )
    }
    .with_context(|| {
        format!(
            "Windows could not reopen the committed metadata handler for {}",
            shell_path.display()
        )
    })?;

    let mut readback = unsafe { verify_store.GetValue(&PKEY_Keywords) }
        .with_context(|| format!("Windows could not read System.Keywords from {}", shell_path.display()))?;
    let actual_result = unsafe { propvariant_string_vector(&readback) };
    let clear_readback = unsafe { PropVariantClear(&mut readback) };
    let mut actual = actual_result
        .with_context(|| format!("Windows returned an invalid System.Keywords value for {}", shell_path.display()))?;
    clear_readback.context("Could not release the Windows System.Keywords read-back value")?;

    let mut expected = tags.to_vec();
    expected.sort_unstable();
    expected.dedup();
    actual.sort_unstable();
    actual.dedup();
    if actual != expected {
        bail!(
            "Windows System.Keywords read-back mismatch for {}: expected {} tag(s), Windows returned {} tag(s). The image file's embedded metadata may have been written, but Explorer's Tags property was not verified",
            shell_path.display(), expected.len(), actual.len()
        );
    }

    // A final notification refreshes Explorer's Details pane and columns.
    notify_shell_item_changed(&wide_path, true);
    Ok(())
}

/// Notify Explorer that a file's property values have changed. SHCNF_FLUSH
/// waits for Shell listeners to process the invalidation before we reopen the
/// property store; the path is a NUL-terminated UTF-16 string.
fn notify_shell_item_changed(wide_path: &[u16], flush: bool) {
    // SHCNE_UPDATEITEM = 0x00002000, SHCNF_PATHW = 0x0005,
    // SHCNF_FLUSH = 0x1000. SHChangeNotify returns no status.
    let flags = 0x0000_0005 | if flush { 0x0000_1000 } else { 0 };
    // SAFETY: wide_path is NUL-terminated, lives through the call, and dwItem2
    // is unused for SHCNE_UPDATEITEM.
    unsafe {
        windows_sys::Win32::UI::Shell::SHChangeNotify(
            0x0000_2000,
            flags,
            wide_path.as_ptr().cast(),
            std::ptr::null(),
        );
    }
}

unsafe fn propvariant_string_vector(value: &PROPVARIANT) -> Result<Vec<String>> {
    let mut allocated: *mut PWSTR = null_mut();
    let mut count = 0u32;
    let conversion = unsafe { PropVariantToStringVectorAlloc(value, &mut allocated, &mut count) };
    if let Err(error) = conversion {
        // Free any partially allocated output the API may have returned.
        unsafe { free_string_vector(allocated, count) };
        return Err(error).context("System.Keywords is not stored as a Windows string vector");
    }

    let mut strings = Vec::with_capacity(count as usize);
    let mut invalid_pointer = count > 0 && allocated.is_null();
    if !invalid_pointer {
        for index in 0..count as usize {
            let item = unsafe { *allocated.add(index) };
            if item.0.is_null() {
                invalid_pointer = true;
                break;
            }
            let mut length = 0usize;
            // SAFETY: PropVariantToStringVectorAlloc returns NUL-terminated
            // CoTaskMem strings valid until free_string_vector is called.
            while unsafe { *item.0.add(length) } != 0 {
                length += 1;
            }
            let units = unsafe { slice::from_raw_parts(item.0, length) };
            strings.push(String::from_utf16_lossy(units));
        }
    }
    unsafe { free_string_vector(allocated, count) };
    if invalid_pointer {
        bail!("Windows returned an invalid System.Keywords string-vector allocation");
    }
    Ok(strings)
}

unsafe fn free_string_vector(values: *mut PWSTR, count: u32) {
    if values.is_null() {
        return;
    }
    for index in 0..count as usize {
        let value = unsafe { *values.add(index) };
        if !value.0.is_null() {
            unsafe { CoTaskMemFree(Some(value.0 as *const c_void)) };
        }
    }
    unsafe { CoTaskMemFree(Some(values as *const c_void)) };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_extended_drive_paths_for_shell_apis() {
        assert_eq!(
            normalize_shell_path_text(r"\\?\C:\Users\Mobin\Pictures\sample.jpg"),
            r"C:\Users\Mobin\Pictures\sample.jpg"
        );
    }

    #[test]
    fn normalizes_extended_unc_paths_for_shell_apis() {
        assert_eq!(
            normalize_shell_path_text(r"\\?\UNC\server\share\sample.jpg"),
            r"\\server\share\sample.jpg"
        );
    }

    #[test]
    fn windows_shell_property_handler_round_trips_supported_image_keywords() {
        let directory = tempfile::tempdir().unwrap();
        let tags = vec!["1girl".to_owned(), "blue hair".to_owned(), "猫".to_owned()];

        for (filename, format) in [
            ("keywords.jpg", image::ImageFormat::Jpeg),
            ("keywords.tiff", image::ImageFormat::Tiff),
        ] {
            let path = directory.path().join(filename);
            image::RgbImage::from_pixel(16, 16, image::Rgb([30, 80, 120]))
                .save_with_format(&path, format)
                .unwrap();
            // The application stores canonicalized paths; on Windows this
            // normally exercises the `\\?\` prefix normalization too.
            let canonical = std::fs::canonicalize(&path).unwrap();
            write_system_keywords(&canonical, &tags)
                .unwrap_or_else(|error| panic!("{filename}: {error:#}"));
        }
    }

    #[test]
    fn reports_if_png_or_webp_have_no_writable_windows_keywords_handler() {
        let directory = tempfile::tempdir().unwrap();
        let tags = vec!["1girl".to_owned(), "blue hair".to_owned()];

        for (filename, format) in [
            ("keywords.png", image::ImageFormat::Png),
            ("keywords.webp", image::ImageFormat::WebP),
        ] {
            let path = directory.path().join(filename);
            image::RgbImage::from_pixel(16, 16, image::Rgb([30, 80, 120]))
                .save_with_format(&path, format)
                .unwrap();
            let canonical = std::fs::canonicalize(&path).unwrap();
            match write_system_keywords(&canonical, &tags) {
                Ok(()) => eprintln!("Windows property handler exposes System.Keywords for {filename}"),
                Err(error) => eprintln!("Windows property handler does not expose writable System.Keywords for {filename}: {error:#}"),
            }
        }
    }
}
