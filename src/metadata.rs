//! Lossless metadata embedding for JPEG, PNG, classic TIFF and WebP.
//!
//! Compressed image payloads are copied byte-for-byte. The writer updates XMP
//! keywords and, where supported, the Windows XPKeywords field.

use std::{
    fs::{self, OpenOptions},
    io::{self, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

use anyhow::{Context, Result, bail};
use sha2::{Digest, Sha256};
use xmltree::{Element, Namespace, XMLNode};

use crate::original_files::FileSignature;
use crate::tags::TagSeparator;

const XMP_HEADER: &[u8] = b"http://ns.adobe.com/xap/1.0/\0";
const XMP_NS: &str = "adobe:ns:meta/";
const RDF_NS: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#";
const DC_NS: &str = "http://purl.org/dc/elements/1.1/";
const MICROSOFT_PHOTO_NS: &str = "http://ns.microsoft.com/photo/1.2/";

#[derive(Debug, thiserror::Error)]
#[error("{0} is not supported for lossless metadata writing. Supported formats: JPEG, PNG, classic TIFF and WebP.")]
pub struct UnsupportedImageMetadataError(pub String);

fn clean_tags(tags: &[String]) -> Vec<String> {
    let mut result = Vec::new();
    for tag in tags {
        let value = tag.trim();
        if !value.is_empty() && !result.iter().any(|existing| existing == value) {
            result.push(value.to_owned());
        }
    }
    result
}

fn ns_element(name: &str, namespace: &str, prefix: &str) -> Element {
    let mut element = Element::new(name);
    element.namespace = Some(namespace.to_owned());
    element.prefix = Some(prefix.to_owned());
    element
}

fn ensure_root_namespaces(root: &mut Element) {
    let namespaces = root.namespaces.get_or_insert_with(Namespace::empty);
    namespaces.force_put("x", XMP_NS);
    namespaces.force_put("rdf", RDF_NS);
    namespaces.force_put("dc", DC_NS);
    namespaces.force_put("MicrosoftPhoto", MICROSOFT_PHOTO_NS);
}

fn replace_keyword_property(
    description: &mut Element,
    property: &str,
    namespace: &str,
    prefix: &str,
    tags: &[String],
) {
    description.children.retain(|node| match node {
        XMLNode::Element(element) => !(element.name == property && element.namespace.as_deref() == Some(namespace)),
        _ => true,
    });

    let mut property_element = ns_element(property, namespace, prefix);
    let mut bag = ns_element("Bag", RDF_NS, "rdf");
    for tag in tags {
        let mut item = ns_element("li", RDF_NS, "rdf");
        item.children.push(XMLNode::Text(tag.clone()));
        bag.children.push(XMLNode::Element(item));
    }
    property_element.children.push(XMLNode::Element(bag));
    description.children.push(XMLNode::Element(property_element));
}

fn xmp_packet(tags: &[String], existing: Option<&[u8]>) -> Vec<u8> {
    let parsed = existing.and_then(|payload| {
        let payload = payload.strip_prefix(XMP_HEADER).unwrap_or(payload);
        let start = payload.iter().position(|byte| *byte == b'<')?;
        let end = payload.iter().rposition(|byte| *byte == b'>')?;
        Element::parse(&payload[start..=end]).ok()
    });

    let mut root = parsed.unwrap_or_else(|| ns_element("xmpmeta", XMP_NS, "x"));
    ensure_root_namespaces(&mut root);

    let rdf_index = root.children.iter().position(|node| matches!(node,
        XMLNode::Element(element) if element.name == "RDF" && element.namespace.as_deref() == Some(RDF_NS)
    ));
    let rdf_index = if let Some(index) = rdf_index {
        index
    } else {
        root.children.push(XMLNode::Element(ns_element("RDF", RDF_NS, "rdf")));
        root.children.len() - 1
    };

    let rdf = match &mut root.children[rdf_index] {
        XMLNode::Element(element) => element,
        _ => unreachable!("RDF child index always points to an element"),
    };

    let description_index = rdf.children.iter().position(|node| matches!(node,
        XMLNode::Element(element) if element.name == "Description" && element.namespace.as_deref() == Some(RDF_NS)
    ));
    let description_index = if let Some(index) = description_index {
        index
    } else {
        let mut description = ns_element("Description", RDF_NS, "rdf");
        description.attributes.insert("rdf:about".to_owned(), String::new());
        rdf.children.push(XMLNode::Element(description));
        rdf.children.len() - 1
    };
    let description = match &mut rdf.children[description_index] {
        XMLNode::Element(element) => element,
        _ => unreachable!("Description child index always points to an element"),
    };

    replace_keyword_property(description, "subject", DC_NS, "dc", tags);
    replace_keyword_property(
        description,
        "LastKeywordXMP",
        MICROSOFT_PHOTO_NS,
        "MicrosoftPhoto",
        tags,
    );

    let mut output = Vec::new();
    if root.write(&mut output).is_err() {
        return fresh_xmp_packet(tags);
    }
    output
}

fn fresh_xmp_packet(tags: &[String]) -> Vec<u8> {
    let mut root = ns_element("xmpmeta", XMP_NS, "x");
    ensure_root_namespaces(&mut root);
    let mut rdf = ns_element("RDF", RDF_NS, "rdf");
    let mut description = ns_element("Description", RDF_NS, "rdf");
    description.attributes.insert("rdf:about".to_owned(), String::new());
    replace_keyword_property(&mut description, "subject", DC_NS, "dc", tags);
    replace_keyword_property(
        &mut description,
        "LastKeywordXMP",
        MICROSOFT_PHOTO_NS,
        "MicrosoftPhoto",
        tags,
    );
    rdf.children.push(XMLNode::Element(description));
    root.children.push(XMLNode::Element(rdf));
    let mut output = Vec::new();
    let _ = root.write(&mut output);
    output
}

fn xpkeywords_value(tags: &[String]) -> Vec<u8> {
    let value = tags.join(";");
    let mut output = Vec::with_capacity(value.len() * 2 + 2);
    for unit in value.encode_utf16() {
        output.extend_from_slice(&unit.to_le_bytes());
    }
    output.extend_from_slice(&[0, 0]);
    output
}

#[derive(Clone, Copy)]
enum Endian {
    Little,
    Big,
}

impl Endian {
    fn read_u16(self, data: &[u8], offset: usize) -> Result<u16> {
        let bytes: [u8; 2] = data.get(offset..offset + 2)
            .context("Truncated 16-bit metadata value")?.try_into()?;
        Ok(match self { Self::Little => u16::from_le_bytes(bytes), Self::Big => u16::from_be_bytes(bytes) })
    }
    fn read_u32(self, data: &[u8], offset: usize) -> Result<u32> {
        let bytes: [u8; 4] = data.get(offset..offset + 4)
            .context("Truncated 32-bit metadata value")?.try_into()?;
        Ok(match self { Self::Little => u32::from_le_bytes(bytes), Self::Big => u32::from_be_bytes(bytes) })
    }
    fn write_u16(self, value: u16) -> [u8; 2] {
        match self { Self::Little => value.to_le_bytes(), Self::Big => value.to_be_bytes() }
    }
    fn write_u32(self, value: u32) -> [u8; 4] {
        match self { Self::Little => value.to_le_bytes(), Self::Big => value.to_be_bytes() }
    }
    fn write_ifd_entry(self, tag: u16, field_type: u16, count: u32, value_field: [u8; 4]) -> Vec<u8> {
        let mut entry = Vec::with_capacity(12);
        entry.extend_from_slice(&self.write_u16(tag));
        entry.extend_from_slice(&self.write_u16(field_type));
        entry.extend_from_slice(&self.write_u32(count));
        entry.extend_from_slice(&value_field);
        entry
    }
}

fn tiff_endian(data: &[u8]) -> Result<Endian> {
    let byte_order = data.get(0..2).context("Invalid TIFF byte-order header")?;
    if byte_order == b"II" {
        Ok(Endian::Little)
    } else if byte_order == b"MM" {
        Ok(Endian::Big)
    } else {
        bail!("Invalid TIFF byte-order header")
    }
}

fn append_tiff_ifd0_entries(data: &[u8], added: &[(u16, u16, Vec<u8>)]) -> Result<Vec<u8>> {
    if data.len() < 8 { bail!("Invalid TIFF header"); }
    let endian = tiff_endian(data)?;
    let magic = endian.read_u16(data, 2)?;
    if magic == 43 { bail!("BigTIFF is not supported for lossless metadata writing"); }
    if magic != 42 { bail!("Invalid TIFF magic value"); }

    let first_ifd_offset = endian.read_u32(data, 4)? as usize;
    if first_ifd_offset < 8 || first_ifd_offset + 2 > data.len() {
        bail!("Invalid TIFF first-IFD offset");
    }
    let entry_count = endian.read_u16(data, first_ifd_offset)? as usize;
    let entries_start = first_ifd_offset + 2;
    let entries_end = entries_start.checked_add(entry_count * 12).context("TIFF IFD size overflow")?;
    if entries_end + 4 > data.len() { bail!("Truncated TIFF IFD"); }

    let replaced: Vec<u16> = added.iter().map(|(tag, _, _)| *tag).collect();
    let mut entries: Vec<Vec<u8>> = Vec::new();
    for index in 0..entry_count {
        let start = entries_start + index * 12;
        let entry = &data[start..start + 12];
        let tag = endian.read_u16(entry, 0)?;
        if !replaced.contains(&tag) { entries.push(entry.to_vec()); }
    }
    let next_ifd_offset = endian.read_u32(data, entries_end)?;
    let mut output = data.to_vec();

    for (tag, field_type, value) in added {
        if value.len() > u32::MAX as usize { bail!("TIFF metadata value is too large"); }
        let value_field = if value.len() <= 4 {
            let mut field = [0_u8; 4];
            field[..value.len()].copy_from_slice(value);
            field
        } else {
            if output.len() & 1 != 0 { output.push(0); }
            let offset = output.len();
            if offset > u32::MAX as usize { bail!("TIFF metadata exceeds classic TIFF offset limits"); }
            output.extend_from_slice(value);
            endian.write_u32(offset as u32)
        };
        entries.push(endian.write_ifd_entry(*tag, *field_type, value.len() as u32, value_field));
    }

    entries.sort_by_key(|entry| endian.read_u16(entry, 0).unwrap_or(u16::MAX));
    if entries.len() > u16::MAX as usize { bail!("TIFF IFD contains too many metadata entries"); }
    if output.len() & 1 != 0 { output.push(0); }
    let new_ifd_offset = output.len();
    if new_ifd_offset > u32::MAX as usize { bail!("TIFF metadata exceeds classic TIFF offset limits"); }
    output.extend_from_slice(&endian.write_u16(entries.len() as u16));
    for entry in entries { output.extend_from_slice(&entry); }
    output.extend_from_slice(&endian.write_u32(next_ifd_offset));
    output[4..8].copy_from_slice(&endian.write_u32(new_ifd_offset as u32));
    Ok(output)
}

fn tiff_field_value<'a>(data: &'a [u8], endian: Endian, wanted_tag: u16) -> Result<Option<&'a [u8]>> {
    if data.len() < 8 { return Ok(None); }
    let first_ifd = endian.read_u32(data, 4)? as usize;
    if first_ifd + 2 > data.len() { bail!("Invalid TIFF first-IFD offset"); }
    let count = endian.read_u16(data, first_ifd)? as usize;
    let start = first_ifd + 2;
    let end = start.checked_add(count * 12).context("TIFF IFD size overflow")?;
    if end + 4 > data.len() { bail!("Truncated TIFF IFD"); }
    for index in 0..count {
        let entry = start + index * 12;
        let tag = endian.read_u16(data, entry)?;
        let field_type = endian.read_u16(data, entry + 2)?;
        let value_count = endian.read_u32(data, entry + 4)? as usize;
        if tag != wanted_tag || ![1, 2, 7].contains(&field_type) { continue; }
        if value_count <= 4 { return Ok(Some(&data[entry + 8..entry + 8 + value_count])); }
        let offset = endian.read_u32(data, entry + 8)? as usize;
        let value_end = offset.checked_add(value_count).context("TIFF value size overflow")?;
        if value_end > data.len() { bail!("TIFF XMP value extends beyond the file"); }
        return Ok(Some(&data[offset..value_end]));
    }
    Ok(None)
}

fn write_tiff_xpkeywords(exif_tiff: &[u8], tags: &[String]) -> Result<Vec<u8>> {
    let header = if exif_tiff.is_empty() {
        vec![b'I', b'I', 42, 0, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    } else {
        exif_tiff.to_vec()
    };
    append_tiff_ifd0_entries(&header, &[(0x9C9E, 1, xpkeywords_value(tags))])
}

fn jpeg_app1(payload: &[u8]) -> Result<Vec<u8>> {
    if payload.len() + 2 > u16::MAX as usize { bail!("The image metadata is too large for a JPEG APP1 segment"); }
    let mut segment = vec![0xFF, 0xE1];
    segment.extend_from_slice(&((payload.len() + 2) as u16).to_be_bytes());
    segment.extend_from_slice(payload);
    Ok(segment)
}

fn write_jpeg(data: &[u8], tags: &[String]) -> Result<Vec<u8>> {
    if !data.starts_with(&[0xFF, 0xD8]) { bail!("Invalid JPEG file: missing SOI marker"); }
    let mut output = data[..2].to_vec();
    let mut offset = 2;
    let mut found_xmp = false;
    let mut found_exif = false;

    while offset < data.len() {
        if data[offset] != 0xFF { bail!("Invalid JPEG marker structure"); }
        let marker_start = offset;
        while offset < data.len() && data[offset] == 0xFF { offset += 1; }
        if offset >= data.len() { bail!("Truncated JPEG marker"); }
        let marker = data[offset];
        offset += 1;

        if marker == 0xDA {
            if offset + 2 > data.len() { bail!("Truncated JPEG SOS segment"); }
            let segment_length = u16::from_be_bytes([data[offset], data[offset + 1]]) as usize;
            if offset + segment_length > data.len() { bail!("Invalid JPEG SOS segment length"); }
            if !found_xmp {
                let mut payload = XMP_HEADER.to_vec();
                payload.extend_from_slice(&xmp_packet(tags, None));
                output.extend_from_slice(&jpeg_app1(&payload)?);
            }
            if !found_exif {
                let mut payload = b"Exif\0\0".to_vec();
                payload.extend_from_slice(&write_tiff_xpkeywords(&[], tags)?);
                output.extend_from_slice(&jpeg_app1(&payload)?);
            }
            output.extend_from_slice(&data[marker_start..]);
            return Ok(output);
        }

        if marker == 0xD8 || marker == 0xD9 || (0xD0..=0xD7).contains(&marker) || marker == 0x01 {
            output.extend_from_slice(&data[marker_start..offset]);
            continue;
        }

        if offset + 2 > data.len() { bail!("Truncated JPEG segment"); }
        let segment_length = u16::from_be_bytes([data[offset], data[offset + 1]]) as usize;
        if segment_length < 2 { bail!("Invalid JPEG segment length"); }
        let segment_end = offset.checked_add(segment_length).context("JPEG segment size overflow")?;
        if segment_end > data.len() { bail!("Truncated JPEG segment data"); }
        let payload = &data[offset + 2..segment_end];

        if marker == 0xE1 && payload.starts_with(XMP_HEADER) {
            if !found_xmp {
                let mut new_payload = XMP_HEADER.to_vec();
                new_payload.extend_from_slice(&xmp_packet(tags, Some(&payload[XMP_HEADER.len()..])));
                output.extend_from_slice(&jpeg_app1(&new_payload)?);
                found_xmp = true;
            }
        } else if marker == 0xE1 && payload.starts_with(b"Exif\0\0") {
            let mut new_payload = b"Exif\0\0".to_vec();
            new_payload.extend_from_slice(&write_tiff_xpkeywords(&payload[6..], tags)?);
            output.extend_from_slice(&jpeg_app1(&new_payload)?);
            found_exif = true;
        } else {
            output.extend_from_slice(&data[marker_start..segment_end]);
        }
        offset = segment_end;
    }
    bail!("JPEG file has no image scan")
}

fn png_chunk(kind: &[u8; 4], payload: &[u8]) -> Result<Vec<u8>> {
    if payload.len() > u32::MAX as usize { bail!("PNG metadata chunk is too large"); }
    let mut output = Vec::with_capacity(payload.len() + 12);
    output.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    output.extend_from_slice(kind);
    output.extend_from_slice(payload);
    let mut hasher = crc32fast::Hasher::new();
    hasher.update(kind);
    hasher.update(payload);
    output.extend_from_slice(&hasher.finalize().to_be_bytes());
    Ok(output)
}

fn write_png(data: &[u8], tags: &[String], separator: TagSeparator) -> Result<Vec<u8>> {
    const SIGNATURE: &[u8] = b"\x89PNG\r\n\x1a\n";
    if !data.starts_with(SIGNATURE) { bail!("Invalid PNG file signature"); }
    let mut chunks: Vec<([u8; 4], Vec<u8>)> = Vec::new();
    let mut offset = SIGNATURE.len();
    let mut found_iend = false;
    while offset + 12 <= data.len() {
        let length = u32::from_be_bytes(data[offset..offset + 4].try_into()?) as usize;
        let kind: [u8; 4] = data[offset + 4..offset + 8].try_into()?;
        let end = offset.checked_add(12 + length).context("PNG chunk size overflow")?;
        if end > data.len() { bail!("Truncated PNG chunk"); }
        let payload = &data[offset + 8..offset + 8 + length];
        let is_previous_tags = (kind == *b"iTXt" && payload.starts_with(b"XML:com.adobe.xmp\0"))
            || (kind == *b"tEXt" && payload.starts_with(b"Tags\0"));
        if !is_previous_tags { chunks.push((kind, payload.to_vec())); }
        if kind == *b"IEND" {
            if length != 0 { bail!("Invalid PNG IEND chunk"); }
            found_iend = true;
            break;
        }
        offset = end;
    }
    if !found_iend { bail!("PNG file is missing its IEND chunk"); }

    let xmp = xmp_packet(tags, None);
    let mut xmp_payload = b"XML:com.adobe.xmp\0\0\0\0\0".to_vec();
    xmp_payload.extend_from_slice(&xmp);
    let text_payload = format!("Tags\0{}", tags.join(separator.as_str()));

    let mut output = SIGNATURE.to_vec();
    for (kind, payload) in chunks {
        if kind == *b"IEND" {
            output.extend_from_slice(&png_chunk(b"iTXt", &xmp_payload)?);
            output.extend_from_slice(&png_chunk(b"tEXt", text_payload.as_bytes())?);
        }
        output.extend_from_slice(&png_chunk(&kind, &payload)?);
    }
    Ok(output)
}

fn read_tiff_xmp(data: &[u8]) -> Result<Option<Vec<u8>>> {
    let endian = tiff_endian(data)?;
    Ok(tiff_field_value(data, endian, 700)?.map(ToOwned::to_owned))
}

fn write_tiff(data: &[u8], tags: &[String]) -> Result<Vec<u8>> {
    if data.len() < 8 { bail!("Invalid TIFF byte-order header"); }
    let endian = tiff_endian(data)?;
    let magic = endian.read_u16(data, 2)?;
    if magic == 43 { bail!("BigTIFF is not supported for lossless metadata writing"); }
    if magic != 42 { bail!("Invalid TIFF magic value"); }
    let existing_xmp = read_tiff_xmp(data)?;
    let packet = xmp_packet(tags, existing_xmp.as_deref());
    append_tiff_ifd0_entries(data, &[(700, 1, packet), (0x9C9E, 1, xpkeywords_value(tags))])
}

fn webp_chunk(kind: &[u8; 4], payload: &[u8]) -> Result<Vec<u8>> {
    if payload.len() > u32::MAX as usize { bail!("WebP metadata chunk is too large"); }
    let mut output = Vec::with_capacity(payload.len() + 9);
    output.extend_from_slice(kind);
    output.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    output.extend_from_slice(payload);
    if payload.len() & 1 != 0 { output.push(0); }
    Ok(output)
}

fn webp_canvas(chunks: &[([u8; 4], Vec<u8>)]) -> Result<(u32, u32, bool)> {
    for (kind, payload) in chunks {
        if kind == b"VP8 " && payload.len() >= 10 && payload[3..6] == [0x9D, 0x01, 0x2A] {
            let width = u16::from_le_bytes([payload[6], payload[7]]) as u32 & 0x3FFF;
            let height = u16::from_le_bytes([payload[8], payload[9]]) as u32 & 0x3FFF;
            if width > 0 && height > 0 { return Ok((width, height, false)); }
        }
        if kind == b"VP8L" && payload.len() >= 5 && payload[0] == 0x2F {
            let bits = u32::from_le_bytes(payload[1..5].try_into()?);
            return Ok((1 + (bits & 0x3FFF), 1 + ((bits >> 14) & 0x3FFF), (bits >> 28) & 1 != 0));
        }
    }
    bail!("WebP image dimensions could not be read")
}

fn write_webp(data: &[u8], tags: &[String]) -> Result<Vec<u8>> {
    if data.len() < 12 || &data[..4] != b"RIFF" || &data[8..12] != b"WEBP" {
        bail!("Invalid WebP RIFF header");
    }
    let declared_size = u32::from_le_bytes(data[4..8].try_into()?) as usize;
    if declared_size + 8 != data.len() { bail!("Invalid WebP RIFF size"); }

    let mut chunks: Vec<([u8; 4], Vec<u8>)> = Vec::new();
    let mut offset = 12;
    while offset + 8 <= declared_size + 8 {
        let kind: [u8; 4] = data[offset..offset + 4].try_into()?;
        let size = u32::from_le_bytes(data[offset + 4..offset + 8].try_into()?) as usize;
        let end = offset.checked_add(8 + size + (size & 1)).context("WebP chunk size overflow")?;
        if end > declared_size + 8 { bail!("Truncated WebP chunk"); }
        let payload = data[offset + 8..offset + 8 + size].to_vec();
        if &kind != b"XMP " { chunks.push((kind, payload)); }
        offset = end;
    }
    if offset != declared_size + 8 { bail!("Invalid WebP chunk alignment"); }

    if let Some((_, header)) = chunks.iter_mut().find(|(kind, _)| kind == b"VP8X") {
        if header.len() != 10 { bail!("Invalid WebP VP8X header"); }
        header[0] |= 0x04;
    } else {
        let (width, height, has_alpha) = webp_canvas(&chunks)?;
        if !(1..=0x1000000).contains(&width) || !(1..=0x1000000).contains(&height) {
            bail!("WebP dimensions are outside the VP8X range");
        }
        let flags = 0x04 | if has_alpha { 0x10 } else { 0 };
        let mut header = vec![flags, 0, 0, 0];
        let width_minus_one = width - 1;
        let height_minus_one = height - 1;
        header.extend_from_slice(&[
            (width_minus_one & 0xFF) as u8,
            ((width_minus_one >> 8) & 0xFF) as u8,
            ((width_minus_one >> 16) & 0xFF) as u8,
            (height_minus_one & 0xFF) as u8,
            ((height_minus_one >> 8) & 0xFF) as u8,
            ((height_minus_one >> 16) & 0xFF) as u8,
        ]);
        chunks.insert(0, (*b"VP8X", header));
    }

    chunks.push((*b"XMP ", xmp_packet(tags, None)));
    let mut body = b"WEBP".to_vec();
    for (kind, payload) in chunks { body.extend_from_slice(&webp_chunk(&kind, &payload)?); }
    if body.len() > u32::MAX as usize { bail!("WebP output exceeds RIFF size limits"); }
    let mut output = b"RIFF".to_vec();
    output.extend_from_slice(&(body.len() as u32).to_le_bytes());
    output.extend_from_slice(&body);
    Ok(output)
}

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn temporary_sibling(path: &Path) -> PathBuf {
    let n = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(format!(".wd-tagger-{}-{}.tmp", std::process::id(), n));
    path.with_file_name(name)
}

#[cfg(not(windows))]
fn atomic_replace(temp: &Path, destination: &Path) -> io::Result<()> {
    fs::rename(temp, destination)
}

#[cfg(windows)]
fn atomic_replace(temp: &Path, destination: &Path) -> io::Result<()> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Storage::FileSystem::ReplaceFileW;
    let replacement: Vec<u16> = temp.as_os_str().encode_wide().chain(Some(0)).collect();
    let original: Vec<u16> = destination.as_os_str().encode_wide().chain(Some(0)).collect();
    // ReplaceFileW preserves important existing-file properties such as the DACL,
    // creation time, encryption/compression state, and named streams.
    // SAFETY: both paths are NUL-terminated UTF-16 buffers that remain alive for the call.
    let result = unsafe {
        ReplaceFileW(
            original.as_ptr(),
            replacement.as_ptr(),
            std::ptr::null(),
            0,
            std::ptr::null(),
            std::ptr::null(),
        )
    };
    if result == 0 { Err(io::Error::last_os_error()) } else { Ok(()) }
}

pub fn write_image_tags(path: &Path, tags: &[String], separator: TagSeparator) -> Result<()> {
    write_image_tags_inner(path, tags, None, separator)
}

pub fn write_image_tags_if_unchanged(
    path: &Path,
    tags: &[String],
    expected: &FileSignature,
    separator: TagSeparator,
) -> Result<()> {
    write_image_tags_inner(path, tags, Some(expected), separator)
}

fn write_image_tags_inner(
    path: &Path,
    tags: &[String],
    expected: Option<&FileSignature>,
    separator: TagSeparator,
) -> Result<()> {
    if !path.is_file() { bail!("Image file does not exist: {}", path.display()); }
    let extension = path.extension().and_then(|ext| ext.to_str()).unwrap_or("").to_ascii_lowercase();
    let clean = clean_tags(tags);
    let original = fs::read(path).with_context(|| format!("Could not read {}", path.display()))?;
    if let Some(expected) = expected {
        let actual_hash = format!("{:x}", Sha256::digest(&original));
        if original.len() as u64 != expected.size || actual_hash != expected.sha256 {
            bail!("File contents changed before metadata was written; left untouched");
        }
    }
    let updated = match extension.as_str() {
        "jpg" | "jpeg" | "jpe" => write_jpeg(&original, &clean)?,
        "png" => write_png(&original, &clean, separator)?,
        "tif" | "tiff" => write_tiff(&original, &clean)?,
        "webp" => write_webp(&original, &clean)?,
        _ => return Err(UnsupportedImageMetadataError(if extension.is_empty() { "Unknown format".into() } else { format!(".{extension}") }).into()),
    };

    let temp = temporary_sibling(path);
    let result = (|| -> Result<()> {
        let mut file = OpenOptions::new().write(true).create_new(true).open(&temp)?;
        file.write_all(&updated)?;
        file.sync_all()?;
        // ReplaceFileW opens the replacement file without sharing permissions.
        // Close our own writer before asking Windows to replace the original;
        // otherwise this process causes ERROR_SHARING_VIOLATION (os error 32).
        drop(file);
        if let Ok(metadata) = fs::metadata(path) {
            fs::set_permissions(&temp, metadata.permissions())?;
        }
        atomic_replace(&temp, path).with_context(|| format!("Could not replace {}", path.display()))?;
        Ok(())
    })();
    if temp.exists() { let _ = fs::remove_file(&temp); }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xmp_packet_contains_standard_and_windows_keyword_lists() {
        let tags = vec!["blue hair".to_owned(), "1girl".to_owned()];
        let packet = xmp_packet(&tags, None);
        let root = Element::parse(packet.as_slice()).unwrap();
        fn find<'a>(element: &'a Element, name: &str, ns: &str) -> Option<&'a Element> {
            if element.name == name && element.namespace.as_deref() == Some(ns) { return Some(element); }
            element.children.iter().find_map(|node| match node {
                XMLNode::Element(child) => find(child, name, ns),
                _ => None,
            })
        }
        let subject = find(&root, "subject", DC_NS).unwrap();
        let bag = subject.get_child(("Bag", RDF_NS)).unwrap();
        let items: Vec<String> = bag.children.iter().filter_map(|node| match node {
            XMLNode::Element(item) => item.get_text().map(|value| value.to_string()),
            _ => None,
        }).collect();
        assert_eq!(items, tags);
        assert!(find(&root, "LastKeywordXMP", MICROSOFT_PHOTO_NS).is_some());
    }

    #[test]
    fn xpkeywords_is_utf16le_semicolon_separated() {
        let value = xpkeywords_value(&["blue hair".into(), "1girl".into()]);
        assert_eq!(String::from_utf16(&value.chunks_exact(2).take(value.len() / 2 - 1).map(|p| u16::from_le_bytes([p[0], p[1]])).collect::<Vec<_>>()).unwrap(), "blue hair;1girl");
    }

    // ReplaceFileW opens its replacement file without sharing permissions.
    // Keep this integration test Windows-only so it catches regressions where
    // write_image_tags tries to replace the original before closing its temp writer.
    #[cfg(windows)]
    #[test]
    fn overwriting_jpeg_closes_temporary_file_before_replacement() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("minimal.jpg");
        // Minimal JPEG marker sequence that reaches the SOS insertion path.
        std::fs::write(&path, [0xFF, 0xD8, 0xFF, 0xDA, 0x00, 0x02]).unwrap();

        write_image_tags(&path, &["1girl".to_owned()], TagSeparator::Semicolon).unwrap();

        let updated = std::fs::read(path).unwrap();
        assert!(updated.windows(XMP_HEADER.len()).any(|window| window == XMP_HEADER));
    }
}
