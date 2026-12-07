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
const PHOTOSHOP_APP13_HEADER: &[u8] = b"Photoshop 3.0\0";
const IPTC_RESOURCE_ID: u16 = 0x0404;
const TIFF_IPTC_TAG: u16 = 33723;
const TIFF_PHOTOSHOP_IRB_TAG: u16 = 34377;
const WINDOWS_LEGACY_KEYWORDS_TAG: u16 = 18247;
const WINDOWS_XPKEYWORDS_TAG: u16 = 40094;

#[derive(Debug, thiserror::Error)]
#[error(
    "{0} is not supported for lossless metadata writing. Supported formats: JPEG, PNG, classic TIFF and WebP."
)]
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
        XMLNode::Element(element) => {
            !(element.name == property && element.namespace.as_deref() == Some(namespace))
        }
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
    description
        .children
        .push(XMLNode::Element(property_element));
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
        root.children
            .push(XMLNode::Element(ns_element("RDF", RDF_NS, "rdf")));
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
        description
            .attributes
            .insert("rdf:about".to_owned(), String::new());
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
    replace_keyword_property(
        description,
        "LastKeywordIPTC",
        MICROSOFT_PHOTO_NS,
        "MicrosoftPhoto",
        tags,
    );
    replace_keyword_property(
        description,
        "LastKeywordIPTC_TIFF_IRB",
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
    description
        .attributes
        .insert("rdf:about".to_owned(), String::new());
    replace_keyword_property(&mut description, "subject", DC_NS, "dc", tags);
    replace_keyword_property(
        &mut description,
        "LastKeywordXMP",
        MICROSOFT_PHOTO_NS,
        "MicrosoftPhoto",
        tags,
    );
    replace_keyword_property(
        &mut description,
        "LastKeywordIPTC",
        MICROSOFT_PHOTO_NS,
        "MicrosoftPhoto",
        tags,
    );
    replace_keyword_property(
        &mut description,
        "LastKeywordIPTC_TIFF_IRB",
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

/// Encode Windows-compatible IPTC-IIM keyword records. Dataset 1:90 declares
/// UTF-8 so non-ASCII tags survive round-trips through metadata-aware apps.
fn iptc_iim_keywords(tags: &[String]) -> Result<Vec<u8>> {
    fn push_record(output: &mut Vec<u8>, record: u8, dataset: u8, value: &[u8]) -> Result<()> {
        if value.len() > 0x7fff {
            bail!("An IPTC keyword exceeds the 32767-byte dataset limit");
        }
        output.extend_from_slice(&[0x1c, record, dataset]);
        output.extend_from_slice(&(value.len() as u16).to_be_bytes());
        output.extend_from_slice(value);
        Ok(())
    }

    let mut output = Vec::new();
    // IPTC-IIM DataSet 1:90 declares UTF-8. Because this block also contains
    // Application Record (Record 2) data, the IPTC-IIM specification requires
    // the mandatory Record Version DataSet 2:00 before the other Record 2
    // datasets. Without it, Windows WIC rejects the Photoshop APP13 metadata
    // block with WINCODEC_ERR_BADMETADATAHEADER (0x88982F63).
    push_record(&mut output, 1, 90, b"\x1b%G")?;
    push_record(&mut output, 2, 0, &[0x00, 0x04])?; // Record Version 4
    for tag in tags {
        push_record(&mut output, 2, 25, tag.as_bytes())?;
    }
    Ok(output)
}

fn photoshop_iptc_resource(iptc: &[u8]) -> Result<Vec<u8>> {
    if iptc.len() > u32::MAX as usize {
        bail!("IPTC metadata is too large for a Photoshop resource");
    }
    let mut output = Vec::with_capacity(PHOTOSHOP_APP13_HEADER.len() + iptc.len() + 16);
    output.extend_from_slice(PHOTOSHOP_APP13_HEADER);
    output.extend_from_slice(b"8BIM");
    output.extend_from_slice(&IPTC_RESOURCE_ID.to_be_bytes());
    output.extend_from_slice(&[0, 0]); // empty even-sized Pascal name
    output.extend_from_slice(&(iptc.len() as u32).to_be_bytes());
    output.extend_from_slice(iptc);
    if iptc.len() & 1 != 0 {
        output.push(0);
    }
    Ok(output)
}

/// Replace every old IPTC resource, retaining all other Photoshop APP13
/// resources unchanged. A malformed APP13 block is rejected rather than lost.
fn replace_photoshop_iptc_resource(
    payload: &[u8],
    replacement: Option<&[u8]>,
) -> Result<Option<Vec<u8>>> {
    if !payload.starts_with(PHOTOSHOP_APP13_HEADER) {
        return Ok(None);
    }
    let mut output = PHOTOSHOP_APP13_HEADER.to_vec();
    let mut offset = PHOTOSHOP_APP13_HEADER.len();
    while offset < payload.len() {
        let start = offset;
        if payload.len() - offset < 7 || &payload[offset..offset + 4] != b"8BIM" {
            bail!(
                "Malformed Photoshop APP13 image-resource block; refusing to discard existing metadata"
            );
        }
        let resource_id = u16::from_be_bytes([payload[offset + 4], payload[offset + 5]]);
        offset += 6;
        let name_len = payload[offset] as usize;
        offset += 1 + name_len;
        if offset > payload.len() {
            bail!("Truncated Photoshop resource name");
        }
        if (1 + name_len) & 1 != 0 {
            offset += 1;
        }
        if offset + 4 > payload.len() {
            bail!("Truncated Photoshop resource size");
        }
        let data_len = u32::from_be_bytes(payload[offset..offset + 4].try_into()?) as usize;
        offset += 4;
        let data_end = offset
            .checked_add(data_len)
            .context("Photoshop resource data overflow")?;
        if data_end > payload.len() {
            bail!("Truncated Photoshop resource data");
        }
        offset = data_end + (data_len & 1);
        if offset > payload.len() {
            bail!("Truncated Photoshop resource padding");
        }
        if resource_id != IPTC_RESOURCE_ID {
            output.extend_from_slice(&payload[start..offset]);
        }
    }
    if let Some(iptc) = replacement {
        let resource = photoshop_iptc_resource(iptc)?;
        output.extend_from_slice(&resource[PHOTOSHOP_APP13_HEADER.len()..]);
    }
    if output.len() == PHOTOSHOP_APP13_HEADER.len() {
        Ok(Some(Vec::new()))
    } else {
        Ok(Some(output))
    }
}

fn parse_iptc_iim_keywords(data: &[u8]) -> Result<Vec<String>> {
    let mut offset = 0usize;
    let mut utf8 = false;
    let mut tags = Vec::new();
    while offset < data.len() && data[offset] == 0x1c {
        if offset + 5 > data.len() {
            bail!("Truncated IPTC-IIM dataset header");
        }
        let record = data[offset + 1];
        let dataset = data[offset + 2];
        let length_field = u16::from_be_bytes([data[offset + 3], data[offset + 4]]);
        offset += 5;
        let length = if length_field & 0x8000 == 0 {
            length_field as usize
        } else {
            let length_bytes = (length_field & 0x7fff) as usize;
            if length_bytes == 0 || length_bytes > 4 || offset + length_bytes > data.len() {
                bail!("Invalid extended IPTC-IIM dataset length");
            }
            let mut value = 0usize;
            for byte in &data[offset..offset + length_bytes] {
                value = value
                    .checked_shl(8)
                    .and_then(|v| v.checked_add(*byte as usize))
                    .context("IPTC-IIM dataset length overflow")?;
            }
            offset += length_bytes;
            value
        };
        let end = offset
            .checked_add(length)
            .context("IPTC-IIM data length overflow")?;
        if end > data.len() {
            bail!("Truncated IPTC-IIM dataset");
        }
        let value = &data[offset..end];
        if record == 1 && dataset == 90 && value == b"\x1b%G" {
            utf8 = true;
        }
        if record == 2 && dataset == 25 {
            tags.push(if utf8 {
                String::from_utf8(value.to_vec()).context("IPTC keyword is not valid UTF-8")?
            } else {
                value.iter().map(|byte| char::from(*byte)).collect()
            });
        }
        offset = end;
    }
    Ok(tags)
}

fn iptc_iim_consumed_length(data: &[u8]) -> Result<usize> {
    let mut offset = 0usize;
    while offset < data.len() && data[offset] == 0x1c {
        if offset + 5 > data.len() {
            bail!("Truncated IPTC-IIM dataset header");
        }
        let length_field = u16::from_be_bytes([data[offset + 3], data[offset + 4]]);
        offset += 5;
        let length = if length_field & 0x8000 == 0 {
            length_field as usize
        } else {
            let count = (length_field & 0x7fff) as usize;
            if count == 0 || count > 4 || offset + count > data.len() {
                bail!("Invalid extended IPTC-IIM dataset length");
            }
            let mut size = 0usize;
            for byte in &data[offset..offset + count] {
                size = size
                    .checked_shl(8)
                    .and_then(|v| v.checked_add(*byte as usize))
                    .context("IPTC-IIM dataset length overflow")?;
            }
            offset += count;
            size
        };
        offset = offset
            .checked_add(length)
            .context("IPTC-IIM data length overflow")?;
        if offset > data.len() {
            bail!("Truncated IPTC-IIM dataset");
        }
    }
    if offset == 0 {
        bail!("TIFF IPTC block contains no IPTC-IIM datasets");
    }
    Ok(offset)
}

fn parse_photoshop_iptc_keywords(payload: &[u8]) -> Result<Option<Vec<String>>> {
    if !payload.starts_with(PHOTOSHOP_APP13_HEADER) {
        return Ok(None);
    }
    let mut offset = PHOTOSHOP_APP13_HEADER.len();
    let mut result = Vec::new();
    while offset < payload.len() {
        if payload.len() - offset < 7 || &payload[offset..offset + 4] != b"8BIM" {
            bail!("Malformed Photoshop APP13 image-resource block");
        }
        let resource_id = u16::from_be_bytes([payload[offset + 4], payload[offset + 5]]);
        offset += 6;
        let name_len = payload[offset] as usize;
        offset += 1 + name_len;
        if offset > payload.len() {
            bail!("Truncated Photoshop resource name");
        }
        if (1 + name_len) & 1 != 0 {
            offset += 1;
        }
        if offset + 4 > payload.len() {
            bail!("Truncated Photoshop resource size");
        }
        let data_len = u32::from_be_bytes(payload[offset..offset + 4].try_into()?) as usize;
        offset += 4;
        let end = offset
            .checked_add(data_len)
            .context("Photoshop resource data overflow")?;
        if end > payload.len() {
            bail!("Truncated Photoshop resource data");
        }
        if resource_id == IPTC_RESOURCE_ID {
            result.extend(parse_iptc_iim_keywords(&payload[offset..end])?);
        }
        offset = end + (data_len & 1);
        if offset > payload.len() {
            bail!("Truncated Photoshop resource padding");
        }
    }
    Ok(Some(result))
}

/// TIFF tag 34377 stores Photoshop image-resource blocks without the JPEG
/// "Photoshop 3.0\0" APP13 prefix. Reuse the same resource parser/writer by
/// adding/removing that wrapper at the boundary.
fn update_tiff_photoshop_resources(existing: Option<&[u8]>, iptc: &[u8]) -> Result<Vec<u8>> {
    let mut wrapped = PHOTOSHOP_APP13_HEADER.to_vec();
    if let Some(existing) = existing {
        wrapped.extend_from_slice(existing);
    }
    let updated = replace_photoshop_iptc_resource(&wrapped, Some(iptc))?
        .context("TIFF Photoshop image-resource block could not be updated")?;
    Ok(updated[PHOTOSHOP_APP13_HEADER.len()..].to_vec())
}

fn tiff_photoshop_iptc_keywords(data: &[u8], endian: Endian) -> Result<Option<Vec<String>>> {
    let Some(resources) = tiff_field_value(data, endian, TIFF_PHOTOSHOP_IRB_TAG)? else {
        return Ok(None);
    };
    let mut wrapped = PHOTOSHOP_APP13_HEADER.to_vec();
    wrapped.extend_from_slice(resources);
    Ok(parse_photoshop_iptc_keywords(&wrapped)?)
}

#[derive(Clone, Copy)]
enum Endian {
    Little,
    Big,
}

impl Endian {
    fn read_u16(self, data: &[u8], offset: usize) -> Result<u16> {
        let bytes: [u8; 2] = data
            .get(offset..offset + 2)
            .context("Truncated 16-bit metadata value")?
            .try_into()?;
        Ok(match self {
            Self::Little => u16::from_le_bytes(bytes),
            Self::Big => u16::from_be_bytes(bytes),
        })
    }
    fn read_u32(self, data: &[u8], offset: usize) -> Result<u32> {
        let bytes: [u8; 4] = data
            .get(offset..offset + 4)
            .context("Truncated 32-bit metadata value")?
            .try_into()?;
        Ok(match self {
            Self::Little => u32::from_le_bytes(bytes),
            Self::Big => u32::from_be_bytes(bytes),
        })
    }
    fn write_u16(self, value: u16) -> [u8; 2] {
        match self {
            Self::Little => value.to_le_bytes(),
            Self::Big => value.to_be_bytes(),
        }
    }
    fn write_u32(self, value: u32) -> [u8; 4] {
        match self {
            Self::Little => value.to_le_bytes(),
            Self::Big => value.to_be_bytes(),
        }
    }
    fn write_ifd_entry(
        self,
        tag: u16,
        field_type: u16,
        count: u32,
        value_field: [u8; 4],
    ) -> Vec<u8> {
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

fn append_tiff_ifd0_entries(data: &[u8], added: &[(u16, u16, u32, Vec<u8>)]) -> Result<Vec<u8>> {
    if data.len() < 8 {
        bail!("Invalid TIFF header");
    }
    let endian = tiff_endian(data)?;
    let magic = endian.read_u16(data, 2)?;
    if magic == 43 {
        bail!("BigTIFF is not supported for lossless metadata writing");
    }
    if magic != 42 {
        bail!("Invalid TIFF magic value");
    }

    let first_ifd_offset = endian.read_u32(data, 4)? as usize;
    if first_ifd_offset < 8 || first_ifd_offset + 2 > data.len() {
        bail!("Invalid TIFF first-IFD offset");
    }
    let entry_count = endian.read_u16(data, first_ifd_offset)? as usize;
    let entries_start = first_ifd_offset + 2;
    let entries_end = entries_start
        .checked_add(entry_count * 12)
        .context("TIFF IFD size overflow")?;
    if entries_end + 4 > data.len() {
        bail!("Truncated TIFF IFD");
    }

    let replaced: Vec<u16> = added.iter().map(|(tag, _, _, _)| *tag).collect();
    let mut entries: Vec<Vec<u8>> = Vec::new();
    for index in 0..entry_count {
        let start = entries_start + index * 12;
        let entry = &data[start..start + 12];
        let tag = endian.read_u16(entry, 0)?;
        if !replaced.contains(&tag) {
            entries.push(entry.to_vec());
        }
    }
    let next_ifd_offset = endian.read_u32(data, entries_end)?;
    let mut output = data.to_vec();

    for (tag, field_type, count, value) in added {
        if value.len() > u32::MAX as usize {
            bail!("TIFF metadata value is too large");
        }
        let value_field = if value.len() <= 4 {
            let mut field = [0_u8; 4];
            field[..value.len()].copy_from_slice(value);
            field
        } else {
            if output.len() & 1 != 0 {
                output.push(0);
            }
            let offset = output.len();
            if offset > u32::MAX as usize {
                bail!("TIFF metadata exceeds classic TIFF offset limits");
            }
            output.extend_from_slice(value);
            endian.write_u32(offset as u32)
        };
        entries.push(endian.write_ifd_entry(*tag, *field_type, *count, value_field));
    }

    entries.sort_by_key(|entry| endian.read_u16(entry, 0).unwrap_or(u16::MAX));
    if entries.len() > u16::MAX as usize {
        bail!("TIFF IFD contains too many metadata entries");
    }
    if output.len() & 1 != 0 {
        output.push(0);
    }
    let new_ifd_offset = output.len();
    if new_ifd_offset > u32::MAX as usize {
        bail!("TIFF metadata exceeds classic TIFF offset limits");
    }
    output.extend_from_slice(&endian.write_u16(entries.len() as u16));
    for entry in entries {
        output.extend_from_slice(&entry);
    }
    output.extend_from_slice(&endian.write_u32(next_ifd_offset));
    output[4..8].copy_from_slice(&endian.write_u32(new_ifd_offset as u32));
    Ok(output)
}

fn tiff_field_value<'a>(
    data: &'a [u8],
    endian: Endian,
    wanted_tag: u16,
) -> Result<Option<&'a [u8]>> {
    if data.len() < 8 {
        return Ok(None);
    }
    let first_ifd = endian.read_u32(data, 4)? as usize;
    if first_ifd + 2 > data.len() {
        bail!("Invalid TIFF first-IFD offset");
    }
    let count = endian.read_u16(data, first_ifd)? as usize;
    let start = first_ifd + 2;
    let end = start
        .checked_add(count * 12)
        .context("TIFF IFD size overflow")?;
    if end + 4 > data.len() {
        bail!("Truncated TIFF IFD");
    }
    for index in 0..count {
        let entry = start + index * 12;
        let tag = endian.read_u16(data, entry)?;
        let field_type = endian.read_u16(data, entry + 2)?;
        let value_count = endian.read_u32(data, entry + 4)? as usize;
        if tag != wanted_tag || ![1, 2, 7].contains(&field_type) {
            continue;
        }
        if value_count <= 4 {
            return Ok(Some(&data[entry + 8..entry + 8 + value_count]));
        }
        let offset = endian.read_u32(data, entry + 8)? as usize;
        let value_end = offset
            .checked_add(value_count)
            .context("TIFF value size overflow")?;
        if value_end > data.len() {
            bail!("TIFF XMP value extends beyond the file");
        }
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
    let value = xpkeywords_value(tags);
    // Microsoft's System.Keywords photo policy reads both legacy Unicode IFD
    // fields (18247 and 40094). Write both instead of relying on only XPKeywords.
    append_tiff_ifd0_entries(
        &header,
        &[
            (
                WINDOWS_LEGACY_KEYWORDS_TAG,
                1,
                value.len() as u32,
                value.clone(),
            ),
            (WINDOWS_XPKEYWORDS_TAG, 1, value.len() as u32, value),
        ],
    )
}

fn jpeg_app1(payload: &[u8]) -> Result<Vec<u8>> {
    if payload.len() + 2 > u16::MAX as usize {
        bail!("The image metadata is too large for a JPEG APP1 segment");
    }
    let mut segment = vec![0xFF, 0xE1];
    segment.extend_from_slice(&((payload.len() + 2) as u16).to_be_bytes());
    segment.extend_from_slice(payload);
    Ok(segment)
}

fn jpeg_app13(payload: &[u8]) -> Result<Vec<u8>> {
    if payload.len() + 2 > u16::MAX as usize {
        bail!("The IPTC metadata is too large for a JPEG APP13 segment");
    }
    let mut segment = vec![0xFF, 0xED];
    segment.extend_from_slice(&((payload.len() + 2) as u16).to_be_bytes());
    segment.extend_from_slice(payload);
    Ok(segment)
}

fn write_jpeg(data: &[u8], tags: &[String]) -> Result<Vec<u8>> {
    if !data.starts_with(&[0xFF, 0xD8]) {
        bail!("Invalid JPEG file: missing SOI marker");
    }
    let mut output = data[..2].to_vec();
    let mut offset = 2;
    let mut found_xmp = false;
    let mut found_exif = false;
    let iptc = iptc_iim_keywords(tags)?;
    let mut saw_photoshop_app13 = false;

    while offset < data.len() {
        if data[offset] != 0xFF {
            bail!("Invalid JPEG marker structure");
        }
        let marker_start = offset;
        while offset < data.len() && data[offset] == 0xFF {
            offset += 1;
        }
        if offset >= data.len() {
            bail!("Truncated JPEG marker");
        }
        let marker = data[offset];
        offset += 1;

        if marker == 0xDA {
            if offset + 2 > data.len() {
                bail!("Truncated JPEG SOS segment");
            }
            let segment_length = u16::from_be_bytes([data[offset], data[offset + 1]]) as usize;
            if offset + segment_length > data.len() {
                bail!("Invalid JPEG SOS segment length");
            }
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
            if !saw_photoshop_app13 {
                let payload = photoshop_iptc_resource(&iptc)?;
                output.extend_from_slice(&jpeg_app13(&payload)?);
            }
            output.extend_from_slice(&data[marker_start..]);
            return Ok(output);
        }

        if marker == 0xD8 || marker == 0xD9 || (0xD0..=0xD7).contains(&marker) || marker == 0x01 {
            output.extend_from_slice(&data[marker_start..offset]);
            continue;
        }

        if offset + 2 > data.len() {
            bail!("Truncated JPEG segment");
        }
        let segment_length = u16::from_be_bytes([data[offset], data[offset + 1]]) as usize;
        if segment_length < 2 {
            bail!("Invalid JPEG segment length");
        }
        let segment_end = offset
            .checked_add(segment_length)
            .context("JPEG segment size overflow")?;
        if segment_end > data.len() {
            bail!("Truncated JPEG segment data");
        }
        let payload = &data[offset + 2..segment_end];

        if marker == 0xE1 && payload.starts_with(XMP_HEADER) {
            if !found_xmp {
                let mut new_payload = XMP_HEADER.to_vec();
                new_payload
                    .extend_from_slice(&xmp_packet(tags, Some(&payload[XMP_HEADER.len()..])));
                output.extend_from_slice(&jpeg_app1(&new_payload)?);
                found_xmp = true;
            }
        } else if marker == 0xE1 && payload.starts_with(b"Exif\0\0") {
            let mut new_payload = b"Exif\0\0".to_vec();
            new_payload.extend_from_slice(&write_tiff_xpkeywords(&payload[6..], tags)?);
            output.extend_from_slice(&jpeg_app1(&new_payload)?);
            found_exif = true;
        } else if marker == 0xED && payload.starts_with(PHOTOSHOP_APP13_HEADER) {
            let replacement = if !saw_photoshop_app13 {
                Some(iptc.as_slice())
            } else {
                None
            };
            let updated_payload = replace_photoshop_iptc_resource(payload, replacement)?
                .context("Photoshop APP13 marker was not recognized")?;
            saw_photoshop_app13 = true;
            if !updated_payload.is_empty() {
                output.extend_from_slice(&jpeg_app13(&updated_payload)?);
            }
        } else {
            output.extend_from_slice(&data[marker_start..segment_end]);
        }
        offset = segment_end;
    }
    bail!("JPEG file has no image scan")
}

fn png_chunk(kind: &[u8; 4], payload: &[u8]) -> Result<Vec<u8>> {
    if payload.len() > u32::MAX as usize {
        bail!("PNG metadata chunk is too large");
    }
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

fn png_itxt_payload(keyword: &str, value: &str) -> Vec<u8> {
    // PNG iTXt layout: keyword\0, compression flag, compression method,
    // language tag\0, translated keyword\0, UTF-8 text.
    let mut payload = Vec::with_capacity(keyword.len() + value.len() + 5);
    payload.extend_from_slice(keyword.as_bytes());
    payload.push(0); // keyword terminator
    payload.push(0); // uncompressed
    payload.push(0); // compression method
    payload.push(0); // empty language tag
    payload.push(0); // empty translated keyword
    payload.extend_from_slice(value.as_bytes());
    payload
}

fn write_png(data: &[u8], tags: &[String], separator: TagSeparator) -> Result<Vec<u8>> {
    const SIGNATURE: &[u8] = b"\x89PNG\r\n\x1a\n";
    if !data.starts_with(SIGNATURE) {
        bail!("Invalid PNG file signature");
    }
    let mut chunks: Vec<([u8; 4], Vec<u8>)> = Vec::new();
    let mut offset = SIGNATURE.len();
    let mut found_iend = false;
    let mut found_idat = false;
    while offset + 12 <= data.len() {
        let length = u32::from_be_bytes(data[offset..offset + 4].try_into()?) as usize;
        let kind: [u8; 4] = data[offset + 4..offset + 8].try_into()?;
        let end = offset
            .checked_add(12 + length)
            .context("PNG chunk size overflow")?;
        if end > data.len() {
            bail!("Truncated PNG chunk");
        }
        let payload = &data[offset + 8..offset + 8 + length];
        let is_text_chunk = kind == *b"iTXt" || kind == *b"tEXt" || kind == *b"zTXt";
        let is_previous_tags = is_text_chunk
            && (payload.starts_with(b"XML:com.adobe.xmp\0")
                || payload.starts_with(b"Tags\0")
                || payload.starts_with(b"Keywords\0"));
        if !is_previous_tags {
            chunks.push((kind, payload.to_vec()));
        }
        if kind == *b"IDAT" {
            found_idat = true;
        }
        if kind == *b"IEND" {
            if length != 0 {
                bail!("Invalid PNG IEND chunk");
            }
            found_iend = true;
            break;
        }
        offset = end;
    }
    if !found_iend {
        bail!("PNG file is missing its IEND chunk");
    }
    if !found_idat {
        bail!("PNG file is missing its IDAT image-data chunk");
    }

    let xmp = xmp_packet(tags, None);
    let mut xmp_payload = b"XML:com.adobe.xmp\0\0\0\0\0".to_vec();
    xmp_payload.extend_from_slice(&xmp);
    let separated_tags = tags.join(separator.as_str());
    let tags_payload = png_itxt_payload("Tags", &separated_tags);
    let keywords_payload = png_itxt_payload("Keywords", &separated_tags);

    // Put all newly written metadata before IDAT. Although PNG permits text
    // chunks after image data, a number of widely used readers ignore XMP or
    // textual metadata placed after IDAT.
    let mut output = SIGNATURE.to_vec();
    let mut wrote_metadata = false;
    for (kind, payload) in chunks {
        if kind == *b"IDAT" && !wrote_metadata {
            output.extend_from_slice(&png_chunk(b"iTXt", &xmp_payload)?);
            output.extend_from_slice(&png_chunk(b"iTXt", &tags_payload)?);
            output.extend_from_slice(&png_chunk(b"iTXt", &keywords_payload)?);
            wrote_metadata = true;
        }
        output.extend_from_slice(&png_chunk(&kind, &payload)?);
    }
    if !wrote_metadata {
        bail!("PNG metadata could not be inserted before IDAT");
    }
    Ok(output)
}

fn read_tiff_xmp(data: &[u8]) -> Result<Option<Vec<u8>>> {
    let endian = tiff_endian(data)?;
    Ok(tiff_field_value(data, endian, 700)?.map(ToOwned::to_owned))
}

fn write_tiff(data: &[u8], tags: &[String]) -> Result<Vec<u8>> {
    if data.len() < 8 {
        bail!("Invalid TIFF byte-order header");
    }
    let endian = tiff_endian(data)?;
    let magic = endian.read_u16(data, 2)?;
    if magic == 43 {
        bail!("BigTIFF is not supported for lossless metadata writing");
    }
    if magic != 42 {
        bail!("Invalid TIFF magic value");
    }
    let existing_xmp = read_tiff_xmp(data)?;
    let packet = xmp_packet(tags, existing_xmp.as_deref());
    let xpkeywords = xpkeywords_value(tags);
    let iptc_iim = iptc_iim_keywords(tags)?;
    // TIFF tag 33723 contains the raw IPTC-IIM byte stream. Store it as an
    // UNDEFINED byte array with its actual byte count. The previous LONG/count=1
    // entry incorrectly treated the 4-byte IFD value slot as an offset while
    // declaring only one LONG; WIC/other readers consequently could not parse
    // the IPTC block reliably.
    // Microsoft's TIFF photo policy also reads IPTC nested in Photoshop image
    // resources, held by TIFF tag 34377. Preserve unrelated resource blocks.
    let existing_irb = tiff_field_value(data, endian, TIFF_PHOTOSHOP_IRB_TAG)?;
    let irb = update_tiff_photoshop_resources(existing_irb, &iptc_iim)?;
    append_tiff_ifd0_entries(
        data,
        &[
            (700, 1, packet.len() as u32, packet),
            (
                WINDOWS_LEGACY_KEYWORDS_TAG,
                1,
                xpkeywords.len() as u32,
                xpkeywords.clone(),
            ),
            (
                WINDOWS_XPKEYWORDS_TAG,
                1,
                xpkeywords.len() as u32,
                xpkeywords,
            ),
            (TIFF_IPTC_TAG, 7, iptc_iim.len() as u32, iptc_iim),
            (TIFF_PHOTOSHOP_IRB_TAG, 7, irb.len() as u32, irb),
        ],
    )
}

fn webp_chunk(kind: &[u8; 4], payload: &[u8]) -> Result<Vec<u8>> {
    if payload.len() > u32::MAX as usize {
        bail!("WebP metadata chunk is too large");
    }
    let mut output = Vec::with_capacity(payload.len() + 9);
    output.extend_from_slice(kind);
    output.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    output.extend_from_slice(payload);
    if payload.len() & 1 != 0 {
        output.push(0);
    }
    Ok(output)
}

fn webp_canvas(chunks: &[([u8; 4], Vec<u8>)]) -> Result<(u32, u32, bool)> {
    for (kind, payload) in chunks {
        if kind == b"VP8 " && payload.len() >= 10 && payload[3..6] == [0x9D, 0x01, 0x2A] {
            let width = u16::from_le_bytes([payload[6], payload[7]]) as u32 & 0x3FFF;
            let height = u16::from_le_bytes([payload[8], payload[9]]) as u32 & 0x3FFF;
            if width > 0 && height > 0 {
                return Ok((width, height, false));
            }
        }
        if kind == b"VP8L" && payload.len() >= 5 && payload[0] == 0x2F {
            let bits = u32::from_le_bytes(payload[1..5].try_into()?);
            return Ok((
                1 + (bits & 0x3FFF),
                1 + ((bits >> 14) & 0x3FFF),
                (bits >> 28) & 1 != 0,
            ));
        }
    }
    bail!("WebP image dimensions could not be read")
}

fn write_webp(data: &[u8], tags: &[String]) -> Result<Vec<u8>> {
    if data.len() < 12 || &data[..4] != b"RIFF" || &data[8..12] != b"WEBP" {
        bail!("Invalid WebP RIFF header");
    }
    let declared_size = u32::from_le_bytes(data[4..8].try_into()?) as usize;
    if declared_size + 8 != data.len() {
        bail!("Invalid WebP RIFF size");
    }

    let mut chunks: Vec<([u8; 4], Vec<u8>)> = Vec::new();
    let mut offset = 12;
    while offset + 8 <= declared_size + 8 {
        let kind: [u8; 4] = data[offset..offset + 4].try_into()?;
        let size = u32::from_le_bytes(data[offset + 4..offset + 8].try_into()?) as usize;
        let end = offset
            .checked_add(8 + size + (size & 1))
            .context("WebP chunk size overflow")?;
        if end > declared_size + 8 {
            bail!("Truncated WebP chunk");
        }
        let payload = data[offset + 8..offset + 8 + size].to_vec();
        if &kind != b"XMP " {
            chunks.push((kind, payload));
        }
        offset = end;
    }
    if offset != declared_size + 8 {
        bail!("Invalid WebP chunk alignment");
    }

    if let Some((_, header)) = chunks.iter_mut().find(|(kind, _)| kind == b"VP8X") {
        if header.len() != 10 {
            bail!("Invalid WebP VP8X header");
        }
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
    for (kind, payload) in chunks {
        body.extend_from_slice(&webp_chunk(&kind, &payload)?);
    }
    if body.len() > u32::MAX as usize {
        bail!("WebP output exceeds RIFF size limits");
    }
    let mut output = b"RIFF".to_vec();
    output.extend_from_slice(&(body.len() as u32).to_le_bytes());
    output.extend_from_slice(&body);
    Ok(output)
}

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn temporary_sibling(path: &Path) -> PathBuf {
    let n = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let mut name = path.file_stem().unwrap_or_default().to_os_string();
    name.push(format!(".wd-tagger-{}-{}", std::process::id(), n));
    if let Some(extension) = path.extension() {
        name.push(".");
        name.push(extension);
    }
    path.with_file_name(name)
}

#[cfg(not(windows))]
fn atomic_replace(temp: &Path, destination: &Path) -> io::Result<()> {
    fs::rename(temp, destination)
}

#[cfg(windows)]
fn atomic_replace(temp: &Path, destination: &Path) -> io::Result<()> {
    atomic_replace_windows(temp, destination, None)
}

#[cfg(windows)]
fn atomic_replace_with_backup(temp: &Path, destination: &Path, backup: &Path) -> io::Result<()> {
    atomic_replace_windows(temp, destination, Some(backup))
}

#[cfg(windows)]
fn atomic_replace_windows(
    temp: &Path,
    destination: &Path,
    backup: Option<&Path>,
) -> io::Result<()> {
    use std::{os::windows::ffi::OsStrExt, thread, time::Duration};
    use windows_sys::Win32::Storage::FileSystem::ReplaceFileW;

    let replacement: Vec<u16> = temp.as_os_str().encode_wide().chain(Some(0)).collect();
    let original: Vec<u16> = destination
        .as_os_str()
        .encode_wide()
        .chain(Some(0))
        .collect();
    let backup_wide = backup.map(|path| {
        path.as_os_str()
            .encode_wide()
            .chain(Some(0))
            .collect::<Vec<_>>()
    });
    let backup_pointer = backup_wide
        .as_ref()
        .map_or(std::ptr::null(), |wide| wide.as_ptr());

    // ReplaceFileW needs DELETE sharing on the original file. Explorer's preview/
    // details handlers, Photos, editors, antivirus scanners and cloud-sync clients
    // can briefly hold a handle that denies delete sharing. Retry transient sharing
    // violations instead of immediately failing the entire batch. All of our own
    // file reads and the temporary writer are closed before this function is called.
    const RETRY_DELAYS: [Duration; 8] = [
        Duration::from_millis(100),
        Duration::from_millis(200),
        Duration::from_millis(350),
        Duration::from_millis(500),
        Duration::from_millis(750),
        Duration::from_millis(1_000),
        Duration::from_millis(1_500),
        Duration::from_millis(2_000),
    ];

    for attempt in 0..=RETRY_DELAYS.len() {
        // ReplaceFileW preserves important existing-file properties such as the
        // DACL, creation time, encryption/compression state, and named streams.
        // SAFETY: both paths are NUL-terminated UTF-16 buffers that remain alive.
        let result = unsafe {
            ReplaceFileW(
                original.as_ptr(),
                replacement.as_ptr(),
                backup_pointer,
                0,
                std::ptr::null(),
                std::ptr::null(),
            )
        };
        if result != 0 {
            return Ok(());
        }

        let error = io::Error::last_os_error();
        let code = error.raw_os_error();
        let is_transient_lock = matches!(code, Some(32) | Some(33)); // sharing / lock violation
        if !is_transient_lock {
            return Err(error);
        }

        if attempt == RETRY_DELAYS.len() {
            return Err(io::Error::new(
                error.kind(),
                format!(
                    "{error}; Windows kept the image locked after {} retries. Close this image's Properties dialog, File Explorer Preview pane, Photos/image editors, and any sync/backup tools, then retry. The original file was left unchanged",
                    RETRY_DELAYS.len()
                ),
            ));
        }
        thread::sleep(RETRY_DELAYS[attempt]);
    }

    unreachable!("the replacement retry loop always returns")
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WindowsJpegRepairStage {
    /// First attempt: preserve every original metadata segment and write to a copy.
    PreserveAll,
    /// Second attempt: remove Photoshop/IPTC APP13 blocks only.
    RemoveApp13,
    /// Third attempt: remove all EXIF/XMP APP1 and Photoshop/IPTC APP13 blocks.
    RemoveApp1AndApp13,
    /// Fourth attempt: retain only structurally valid JFIF, ICC and Adobe APP markers.
    KeepOnlyKnownAppMarkers,
    /// Final attempt: remove every APP marker and JPEG comment before WIC writes fresh metadata.
    DropAllApplicationMarkers,
}

#[derive(Clone, Copy, Debug)]
struct JpegSegmentRange {
    marker: u8,
    payload_start: usize,
    payload_end: usize,
}

fn parse_jpeg_header_segments(data: &[u8]) -> Result<(Vec<JpegSegmentRange>, usize)> {
    if !data.starts_with(&[0xFF, 0xD8]) {
        bail!("Invalid JPEG file: missing SOI marker");
    }

    let mut segments = Vec::new();
    let mut offset = 2usize;

    while offset < data.len() {
        let marker_start = offset;
        if data[offset] != 0xFF {
            bail!("Invalid JPEG marker structure before the image scan");
        }
        while offset < data.len() && data[offset] == 0xFF {
            offset += 1;
        }
        if offset >= data.len() {
            bail!("Truncated JPEG marker before the image scan");
        }

        let marker = data[offset];
        offset += 1;

        if marker == 0xDA {
            if offset + 2 > data.len() {
                bail!("Truncated JPEG SOS segment");
            }
            let segment_length = u16::from_be_bytes([data[offset], data[offset + 1]]) as usize;
            if segment_length < 2 || offset + segment_length > data.len() {
                bail!("Invalid JPEG SOS segment length");
            }
            return Ok((segments, marker_start));
        }

        if marker == 0xD8 || marker == 0xD9 || (0xD0..=0xD7).contains(&marker) || marker == 0x01 {
            segments.push(JpegSegmentRange {
                marker,
                payload_start: offset,
                payload_end: offset,
            });
            continue;
        }

        if offset + 2 > data.len() {
            bail!("Truncated JPEG segment length");
        }
        let segment_length = u16::from_be_bytes([data[offset], data[offset + 1]]) as usize;
        if segment_length < 2 {
            bail!("Invalid JPEG segment length");
        }
        let segment_end = offset
            .checked_add(segment_length)
            .context("JPEG segment length overflow")?;
        if segment_end > data.len() {
            bail!("Truncated JPEG segment payload");
        }
        segments.push(JpegSegmentRange {
            marker,
            payload_start: offset + 2,
            payload_end: segment_end,
        });
        offset = segment_end;
    }

    bail!("JPEG file has no Start Of Scan marker")
}

fn jpeg_has_complete_icc_profile(data: &[u8], segments: &[JpegSegmentRange]) -> bool {
    const ICC_SIGNATURE: &[u8] = b"ICC_PROFILE\0";
    let mut chunks = Vec::new();

    for segment in segments.iter().filter(|segment| segment.marker == 0xE2) {
        let payload = &data[segment.payload_start..segment.payload_end];
        if payload.starts_with(ICC_SIGNATURE) {
            if payload.len() < 14 {
                return false;
            }
            chunks.push((payload[12], payload[13]));
        }
    }

    if chunks.is_empty() {
        return false;
    }
    let declared_count = chunks[0].1;
    if declared_count == 0 || chunks.len() != declared_count as usize {
        return false;
    }

    let mut seen = vec![false; declared_count as usize];
    for (sequence, count) in chunks {
        if count != declared_count || sequence == 0 || sequence > declared_count {
            return false;
        }
        let slot = &mut seen[sequence as usize - 1];
        if *slot {
            return false;
        }
        *slot = true;
    }
    seen.into_iter().all(|present| present)
}

fn jpeg_payload_is_valid_jfif(payload: &[u8]) -> bool {
    if !payload.starts_with(b"JFIF\0") || payload.len() < 14 {
        return false;
    }
    let thumbnail_bytes = (payload[12] as usize)
        .checked_mul(payload[13] as usize)
        .and_then(|pixels| pixels.checked_mul(3));
    thumbnail_bytes
        .and_then(|size| size.checked_add(14))
        .is_some_and(|expected| expected == payload.len())
}

fn sanitize_jpeg_for_windows_wic(data: &[u8], stage: WindowsJpegRepairStage) -> Result<Vec<u8>> {
    let (header_segments, _) = parse_jpeg_header_segments(data)?;
    let icc_is_complete = jpeg_has_complete_icc_profile(data, &header_segments);
    let mut output = data[..2].to_vec();
    let mut offset = 2usize;
    let mut inside_entropy_scan = false;
    let mut marker_was_found_inside_scan = false;

    while offset < data.len() {
        if inside_entropy_scan {
            // Entropy-coded bytes may contain FF00 byte stuffing and restart
            // markers. Those are image data, not metadata segments. Any other
            // unstuffed marker ends this scan and is parsed below; this also
            // catches APP/COM blocks placed between progressive JPEG scans.
            let scan_start = offset;
            let mut cursor = offset;
            let mut next_marker_start = None;

            while cursor < data.len() {
                if data[cursor] != 0xFF {
                    cursor += 1;
                    continue;
                }

                let marker_start = cursor;
                cursor += 1;
                while cursor < data.len() && data[cursor] == 0xFF {
                    cursor += 1;
                }
                if cursor >= data.len() {
                    break;
                }

                let marker = data[cursor];
                cursor += 1;
                if marker == 0x00 || (0xD0..=0xD7).contains(&marker) {
                    continue;
                }

                next_marker_start = Some(marker_start);
                break;
            }

            if let Some(marker_start) = next_marker_start {
                output.extend_from_slice(&data[scan_start..marker_start]);
                offset = marker_start;
                inside_entropy_scan = false;
                marker_was_found_inside_scan = true;
                continue;
            }

            // A truncated scan cannot be safely repaired by editing markers.
            // Preserve its remaining bytes; WIC will reject it and the original
            // remains untouched rather than silently truncating image data.
            output.extend_from_slice(&data[scan_start..]);
            break;
        }

        let marker_start = offset;
        if data[offset] != 0xFF {
            bail!("Invalid JPEG marker structure while sanitizing metadata");
        }
        offset += 1;
        while offset < data.len() && data[offset] == 0xFF {
            offset += 1;
        }
        if offset >= data.len() {
            bail!("Truncated JPEG marker while sanitizing metadata");
        }

        let marker = data[offset];
        offset += 1;
        if marker == 0xD9 {
            // Do not copy arbitrary trailing bytes after EOI. Some JPEG files
            // have appended metadata/junk outside the image codestream; WIC's
            // property handler may otherwise keep trying to parse it.
            output.extend_from_slice(&data[marker_start..offset]);
            break;
        }

        if marker == 0xD8 || (0xD0..=0xD7).contains(&marker) || marker == 0x01 {
            output.extend_from_slice(&data[marker_start..offset]);
            marker_was_found_inside_scan = false;
            continue;
        }

        if offset + 2 > data.len() {
            bail!("Truncated JPEG segment length while sanitizing metadata");
        }
        let segment_length = u16::from_be_bytes([data[offset], data[offset + 1]]) as usize;
        if segment_length < 2 {
            bail!("Invalid JPEG segment length while sanitizing metadata");
        }
        let segment_end = offset
            .checked_add(segment_length)
            .context("JPEG segment length overflow while sanitizing metadata")?;
        if segment_end > data.len() {
            bail!("Truncated JPEG segment while sanitizing metadata");
        }
        let payload = &data[offset + 2..segment_end];

        let keep = match stage {
            WindowsJpegRepairStage::PreserveAll => true,
            WindowsJpegRepairStage::RemoveApp13 => marker != 0xED,
            WindowsJpegRepairStage::RemoveApp1AndApp13 => marker != 0xE1 && marker != 0xED,
            WindowsJpegRepairStage::KeepOnlyKnownAppMarkers => {
                if (0xE0..=0xEF).contains(&marker) {
                    match marker {
                        // Preserve the standard JFIF header only when its optional
                        // RGB thumbnail length is internally consistent.
                        0xE0 => jpeg_payload_is_valid_jfif(payload),
                        // Retain a complete ICC profile as a group; discard other
                        // APP2 payloads such as malformed or unknown application data.
                        0xE2 => icc_is_complete && payload.starts_with(b"ICC_PROFILE\0"),
                        // The standard Adobe APP14 transform marker is 12 bytes.
                        0xEE => payload.len() == 12 && payload.starts_with(b"Adobe"),
                        _ => false,
                    }
                } else {
                    marker != 0xFE
                }
            }
            WindowsJpegRepairStage::DropAllApplicationMarkers => {
                !(0xE0..=0xEF).contains(&marker) && marker != 0xFE
            }
        };

        if keep {
            output.extend_from_slice(&data[marker_start..segment_end]);
        }
        offset = segment_end;

        // SOS begins a new entropy-coded scan. DNL (if present in a scan) is
        // the one length-bearing marker that resumes the current entropy scan.
        if marker == 0xDA || (marker == 0xDC && marker_was_found_inside_scan) {
            inside_entropy_scan = true;
        }
        marker_was_found_inside_scan = false;
    }

    if !output.starts_with(&[0xFF, 0xD8]) {
        bail!("JPEG sanitizer produced an invalid SOI header");
    }

    // Preserve the original compressed scan bytes; no image decode or
    // recompression occurs in this repair path.
    Ok(output)
}

#[cfg(windows)]
fn available_metadata_backup_path(path: &Path) -> Result<PathBuf> {
    let original_name = path.file_name().unwrap_or_default().to_string_lossy();

    for index in 0u32..10_000 {
        // Keep the backup's final extension non-image so recursive image scans
        // do not accidentally import it as another photo. ReplaceFileW moves the
        // original file here atomically as part of the final replacement.
        let filename = if index == 0 {
            format!("{original_name}.wd-tagger-original-backup")
        } else {
            format!("{original_name}.wd-tagger-original-backup-{index}")
        };
        let backup_path = path.with_file_name(filename);
        if !backup_path.exists() {
            return Ok(backup_path);
        }
    }

    bail!("Could not allocate a unique original-image backup filename")
}

#[cfg(windows)]
fn write_windows_jpeg_keywords_with_repair(
    path: &Path,
    original: &[u8],
    tags: &[String],
    expected: &FileSignature,
) -> Result<Option<String>> {
    // Never let a failing WIC Commit touch the user's original. Every attempt,
    // including the no-cleanup attempt, is performed on a same-directory JPEG
    // copy. The original is replaced only after Windows has written and read
    // back the requested System.Keywords on that staged copy.
    let stages = [
        (WindowsJpegRepairStage::PreserveAll, None),
        (
            WindowsJpegRepairStage::RemoveApp13,
            Some("Photoshop/IPTC APP13 metadata"),
        ),
        (
            WindowsJpegRepairStage::RemoveApp1AndApp13,
            Some("EXIF/XMP APP1 and Photoshop/IPTC APP13 metadata"),
        ),
        (
            WindowsJpegRepairStage::KeepOnlyKnownAppMarkers,
            Some("unrecognized application metadata markers"),
        ),
        (
            WindowsJpegRepairStage::DropAllApplicationMarkers,
            Some("all JPEG APP0–APP15 and comment markers"),
        ),
    ];
    let mut stage_errors = Vec::new();

    for (stage, removed_description) in stages {
        let staged_bytes = match stage {
            WindowsJpegRepairStage::PreserveAll => original.to_vec(),
            _ => sanitize_jpeg_for_windows_wic(original, stage)
                .with_context(|| format!("Could not prepare JPEG repair stage {stage:?}"))?,
        };
        if stage != WindowsJpegRepairStage::PreserveAll && staged_bytes == original {
            stage_errors.push(format!(
                "{stage:?}: no removable metadata markers were present"
            ));
            continue;
        }

        let temp = temporary_sibling(path);
        let mut backup_path_for_error: Option<PathBuf> = None;
        let staged_write = (|| -> Result<Option<PathBuf>> {
            let mut file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&temp)
                .with_context(|| format!("Could not create temporary JPEG {}", temp.display()))?;
            file.write_all(&staged_bytes)
                .with_context(|| format!("Could not write temporary JPEG {}", temp.display()))?;
            file.sync_all()
                .with_context(|| format!("Could not flush temporary JPEG {}", temp.display()))?;
            drop(file);

            // Ask Windows' own photo property handler to create its own valid
            // metadata structures and read them back on the temporary JPEG.
            crate::windows_metadata::write_system_keywords(&temp, tags).with_context(|| {
                format!(
                    "Windows could not write/verify System.Keywords on temporary JPEG {}",
                    temp.display()
                )
            })?;

            // Protect against an external change between import and commit.
            let current = fs::read(path)
                .with_context(|| format!("Could not recheck original image {}", path.display()))?;
            let current_hash = format!("{:x}", Sha256::digest(&current));
            if current.len() as u64 != expected.size || current_hash != expected.sha256 {
                bail!("Original image changed during metadata repair; it was left untouched");
            }

            // Keep the previous file available until the final-path Shell
            // read-back succeeds. ReplaceFileW moves the original to this backup
            // atomically; this protects even the preserve-all attempt if the
            // destination path behaves differently from the temporary path.
            let backup_path = available_metadata_backup_path(path)?;
            backup_path_for_error = Some(backup_path.clone());

            if let Ok(source_metadata) = fs::metadata(path) {
                fs::set_permissions(&temp, source_metadata.permissions()).with_context(|| {
                    format!("Could not preserve file permissions for {}", path.display())
                })?;
            }

            atomic_replace_with_backup(&temp, path, &backup_path).with_context(|| {
                format!(
                    "Could not replace {} after Windows metadata write",
                    path.display()
                )
            })?;

            if let Err(error) = crate::windows_metadata::verify_system_keywords(path, tags) {
                bail!(
                    "The staged JPEG was written and verified, but final Windows System.Keywords read-back failed: {error:#}. The original image was preserved at: {}",
                    backup_path.display()
                );
            }

            if removed_description.is_none() {
                // No legacy metadata had to be removed; discard the temporary
                // recovery copy only after the final path is independently
                // verified by the Windows property handler.
                let _ = fs::remove_file(&backup_path);
                Ok(None)
            } else {
                Ok(Some(backup_path))
            }
        })();

        match staged_write {
            Ok(None) => return Ok(None),
            Ok(Some(backup_path)) => {
                let description = removed_description.unwrap_or("legacy metadata");
                return Ok(Some(format!(
                    "Windows Explorer tags were written and verified. To repair an invalid Windows image-metadata header, the app removed {description}. A byte-for-byte backup of the original image was saved to: {} (remove the `.wd-tagger-original-backup` suffix to restore it)",
                    backup_path.display()
                )));
            }
            Err(error) => {
                let mut details = format!("{error:#}");
                if let Some(backup_path) = backup_path_for_error
                    .as_ref()
                    .filter(|value| value.exists())
                {
                    details.push_str(&format!(
                        "; Windows created an original-image recovery file at {}",
                        backup_path.display()
                    ));
                }
                stage_errors.push(format!("{stage:?}: {details}"));
                if temp.exists() {
                    let _ = fs::remove_file(&temp);
                }
                if details.contains(
                    "The staged JPEG was written and verified, but final Windows System.Keywords read-back failed",
                ) {
                    return Err(error).context(
                        "Windows installed the staged JPEG but final Explorer metadata verification failed. The original image was preserved at the backup path printed in the error; restore that file if you want to roll back",
                    );
                }
                if let Some(backup_path) = backup_path_for_error
                    .as_ref()
                    .filter(|value| value.exists())
                {
                    return Err(error).context(format!(
                        "Windows created an original-image recovery file at {} while replacing the image. Check the destination and retain this backup before retrying",
                        backup_path.display()
                    ));
                }
                if !details.to_ascii_lowercase().contains("0x88982f63") {
                    return Err(error).context(
                        "Windows JPEG metadata repair stopped without replacing the original",
                    );
                }
            }
        }
    }

    bail!(
        "Windows WIC rejected the JPEG's metadata header even after progressively removing malformed metadata blocks. The original image was left unchanged. Repair attempts: {}",
        stage_errors.join(" | ")
    )
}

fn parse_xmp_subject_tags(packet: &[u8]) -> Result<Vec<String>> {
    fn find_element<'a>(element: &'a Element, name: &str, namespace: &str) -> Option<&'a Element> {
        if element.name == name && element.namespace.as_deref() == Some(namespace) {
            return Some(element);
        }
        element.children.iter().find_map(|node| match node {
            XMLNode::Element(child) => find_element(child, name, namespace),
            _ => None,
        })
    }

    let packet = packet.strip_prefix(XMP_HEADER).unwrap_or(packet);
    let start = packet
        .iter()
        .position(|byte| *byte == b'<')
        .context("XMP packet does not contain an XML element")?;
    let end = packet
        .iter()
        .rposition(|byte| *byte == b'>')
        .context("XMP packet does not contain an XML closing delimiter")?;
    if end < start {
        bail!("XMP packet contains invalid XML boundaries");
    }
    let root =
        Element::parse(&packet[start..=end]).context("Could not parse embedded XMP metadata")?;
    let subject = find_element(&root, "subject", DC_NS)
        .context("Embedded XMP does not contain dc:subject")?;
    let bag = find_element(subject, "Bag", RDF_NS)
        .context("Embedded XMP dc:subject does not contain an RDF Bag")?;
    let tags = bag
        .children
        .iter()
        .filter_map(|node| match node {
            XMLNode::Element(item)
                if item.name == "li" && item.namespace.as_deref() == Some(RDF_NS) =>
            {
                item.get_text().map(|value| value.to_string())
            }
            _ => None,
        })
        .collect();
    Ok(tags)
}

fn parse_separated_tags(value: &str, separator: TagSeparator) -> Vec<String> {
    value
        .split(separator.as_str())
        .map(str::trim)
        .filter(|tag| !tag.is_empty())
        .map(ToOwned::to_owned)
        .collect()
}

fn parse_xpkeywords(value: &[u8]) -> Result<Vec<String>> {
    if value.len() % 2 != 0 {
        bail!("EXIF XPKeywords contains an odd number of UTF-16 bytes");
    }
    let units = value
        .chunks_exact(2)
        .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
        .collect::<Vec<_>>();
    let decoded = String::from_utf16_lossy(&units);
    Ok(decoded
        .trim_matches('\0')
        .split(';')
        .map(str::trim)
        .filter(|tag| !tag.is_empty())
        .map(ToOwned::to_owned)
        .collect())
}

fn verify_jpeg_metadata(data: &[u8], expected: &[String]) -> Result<()> {
    if !data.starts_with(&[0xFF, 0xD8]) {
        bail!("Invalid JPEG file while verifying metadata");
    }
    let mut offset = 2;
    let mut xmp_tags = None;
    let mut xpkeywords = None;
    let mut legacy_keywords = None;
    let mut iptc_tags = Vec::new();
    let mut found_iptc_resource = false;
    while offset < data.len() {
        if data[offset] != 0xFF {
            bail!("Invalid JPEG marker while verifying metadata");
        }
        while offset < data.len() && data[offset] == 0xFF {
            offset += 1;
        }
        if offset >= data.len() {
            bail!("Truncated JPEG marker while verifying metadata");
        }
        let marker = data[offset];
        offset += 1;
        if marker == 0xDA {
            break;
        }
        if marker == 0xD8 || marker == 0xD9 || (0xD0..=0xD7).contains(&marker) || marker == 0x01 {
            continue;
        }
        if offset + 2 > data.len() {
            bail!("Truncated JPEG segment while verifying metadata");
        }
        let segment_length = u16::from_be_bytes([data[offset], data[offset + 1]]) as usize;
        if segment_length < 2 {
            bail!("Invalid JPEG segment length while verifying metadata");
        }
        let segment_end = offset
            .checked_add(segment_length)
            .context("JPEG segment overflow while verifying metadata")?;
        if segment_end > data.len() {
            bail!("Truncated JPEG segment while verifying metadata");
        }
        let payload = &data[offset + 2..segment_end];
        if marker == 0xE1 && payload.starts_with(XMP_HEADER) && xmp_tags.is_none() {
            xmp_tags = Some(parse_xmp_subject_tags(&payload[XMP_HEADER.len()..])?);
        } else if marker == 0xE1
            && payload.starts_with(b"Exif\0\0")
            && (xpkeywords.is_none() || legacy_keywords.is_none())
        {
            let exif = &payload[6..];
            let endian = tiff_endian(exif)?;
            if xpkeywords.is_none() {
                if let Some(value) = tiff_field_value(exif, endian, WINDOWS_XPKEYWORDS_TAG)? {
                    xpkeywords = Some(parse_xpkeywords(value)?);
                }
            }
            if legacy_keywords.is_none() {
                if let Some(value) = tiff_field_value(exif, endian, WINDOWS_LEGACY_KEYWORDS_TAG)? {
                    legacy_keywords = Some(parse_xpkeywords(value)?);
                }
            }
        } else if marker == 0xED && payload.starts_with(PHOTOSHOP_APP13_HEADER) {
            if let Some(values) = parse_photoshop_iptc_keywords(payload)? {
                found_iptc_resource = true;
                iptc_tags.extend(values);
            }
        }
        offset = segment_end;
    }
    let actual_xmp = xmp_tags.context("JPEG is missing XMP dc:subject metadata")?;
    if actual_xmp != expected {
        bail!(
            "JPEG XMP keyword verification failed (expected {} tags, found {})",
            expected.len(),
            actual_xmp.len()
        );
    }
    let actual_exif = xpkeywords.context("JPEG is missing EXIF XPKeywords metadata")?;
    if actual_exif != expected {
        bail!(
            "JPEG EXIF XPKeywords verification failed (expected {} tags, found {})",
            expected.len(),
            actual_exif.len()
        );
    }
    let actual_legacy =
        legacy_keywords.context("JPEG is missing Windows legacy keyword field 18247")?;
    if actual_legacy != expected {
        bail!(
            "JPEG Windows legacy keyword verification failed (expected {} tags, found {})",
            expected.len(),
            actual_legacy.len()
        );
    }
    if !found_iptc_resource {
        bail!("JPEG is missing its Photoshop APP13 IPTC Keywords resource");
    }
    if iptc_tags != expected {
        bail!(
            "JPEG IPTC keyword verification failed (expected {} tags, found {})",
            expected.len(),
            iptc_tags.len()
        );
    }
    Ok(())
}

fn verify_png_metadata(data: &[u8], expected: &[String], separator: TagSeparator) -> Result<()> {
    const SIGNATURE: &[u8] = b"\x89PNG\r\n\x1a\n";
    if !data.starts_with(SIGNATURE) {
        bail!("Invalid PNG signature while verifying metadata");
    }
    let mut offset = SIGNATURE.len();
    let mut xmp_tags = None;
    let mut text_tags = None;
    let mut keyword_tags = None;
    let mut first_idat_offset = None;
    let mut xmp_offset = None;
    let mut tags_offset = None;
    let mut keywords_offset = None;
    while offset + 12 <= data.len() {
        let length = u32::from_be_bytes(data[offset..offset + 4].try_into()?) as usize;
        let kind: [u8; 4] = data[offset + 4..offset + 8].try_into()?;
        let end = offset
            .checked_add(12 + length)
            .context("PNG chunk overflow while verifying metadata")?;
        if end > data.len() {
            bail!("Truncated PNG chunk while verifying metadata");
        }
        let payload = &data[offset + 8..offset + 8 + length];
        if kind == *b"IDAT" && first_idat_offset.is_none() {
            first_idat_offset = Some(offset);
        }
        if kind == *b"iTXt" {
            if let Some(xml) = payload.strip_prefix(b"XML:com.adobe.xmp\0\0\0\0\0") {
                if xmp_tags.is_none() {
                    xmp_tags = Some(parse_xmp_subject_tags(xml)?);
                    xmp_offset = Some(offset);
                }
            } else if let Some(value) = payload.strip_prefix(b"Tags\0\0\0\0\0") {
                text_tags = Some(parse_separated_tags(
                    std::str::from_utf8(value).context("PNG Tags iTXt value is not UTF-8")?,
                    separator,
                ));
                tags_offset = Some(offset);
            } else if let Some(value) = payload.strip_prefix(b"Keywords\0\0\0\0\0") {
                keyword_tags = Some(parse_separated_tags(
                    std::str::from_utf8(value).context("PNG Keywords iTXt value is not UTF-8")?,
                    separator,
                ));
                keywords_offset = Some(offset);
            }
        } else if kind == *b"tEXt" {
            // Accept previously written legacy tEXt fields during read-back.
            if let Some(value) = payload.strip_prefix(b"Tags\0") {
                text_tags = Some(parse_separated_tags(
                    std::str::from_utf8(value).context("PNG Tags text is not UTF-8")?,
                    separator,
                ));
                tags_offset = Some(offset);
            } else if let Some(value) = payload.strip_prefix(b"Keywords\0") {
                keyword_tags = Some(parse_separated_tags(
                    std::str::from_utf8(value).context("PNG Keywords text is not UTF-8")?,
                    separator,
                ));
                keywords_offset = Some(offset);
            }
        }
        offset = end;
        if kind == *b"IEND" {
            break;
        }
    }
    let first_idat = first_idat_offset.context("PNG is missing its IDAT image-data chunk")?;
    for (name, position) in [
        (
            "XMP",
            xmp_offset.context("PNG is missing XMP iTXt metadata")?,
        ),
        (
            "Tags",
            tags_offset.context("PNG is missing its Tags text field")?,
        ),
        (
            "Keywords",
            keywords_offset.context("PNG is missing its Keywords text field")?,
        ),
    ] {
        if position >= first_idat {
            bail!("PNG {name} metadata is after IDAT; some metadata readers may ignore it");
        }
    }
    let actual_xmp = xmp_tags.context("PNG is missing XMP iTXt metadata")?;
    if actual_xmp != expected {
        bail!(
            "PNG XMP keyword verification failed (expected {} tags, found {})",
            expected.len(),
            actual_xmp.len()
        );
    }
    for (label, actual) in [
        (
            "Tags",
            text_tags.context("PNG is missing its Tags text field")?,
        ),
        (
            "Keywords",
            keyword_tags.context("PNG is missing its Keywords text field")?,
        ),
    ] {
        if actual != expected {
            bail!(
                "PNG {label} text verification failed (expected {} tags, found {})",
                expected.len(),
                actual.len()
            );
        }
    }
    Ok(())
}

fn tiff_iptc_keywords(data: &[u8]) -> Result<Option<Vec<String>>> {
    let endian = tiff_endian(data)?;
    if data.len() < 8 {
        return Ok(None);
    }
    let first_ifd = endian.read_u32(data, 4)? as usize;
    let count = endian.read_u16(data, first_ifd)? as usize;
    let start = first_ifd + 2;
    let end = start
        .checked_add(count * 12)
        .context("TIFF IFD size overflow")?;
    if end + 4 > data.len() {
        bail!("Truncated TIFF IFD while reading IPTC keywords");
    }
    for index in 0..count {
        let entry = start + index * 12;
        if endian.read_u16(data, entry)? != TIFF_IPTC_TAG {
            continue;
        }
        let field_type = endian.read_u16(data, entry + 2)?;
        let value_count = endian.read_u32(data, entry + 4)? as usize;
        let value_field = &data[entry + 8..entry + 12];
        let iptc_bytes: &[u8] = match field_type {
            // Standard TIFF/EP and common LibTIFF representations store the
            // IPTC-IIM stream as BYTE or UNDEFINED data with a byte count.
            1 | 7 => {
                if value_count == 0 {
                    bail!("TIFF IPTC tag is empty");
                }
                if value_count <= 4 {
                    &value_field[..value_count]
                } else {
                    let value_offset = endian.read_u32(data, entry + 8)? as usize;
                    let value_end = value_offset
                        .checked_add(value_count)
                        .context("TIFF IPTC data size overflow")?;
                    data.get(value_offset..value_end)
                        .context("TIFF IPTC data extends beyond the file")?
                }
            }
            // Compatibility with files produced by earlier WD Tagger builds,
            // which incorrectly emitted LONG/count=1 with a file offset.
            4 if value_count == 1 => {
                let value_offset = endian.read_u32(data, entry + 8)? as usize;
                data.get(value_offset..)
                    .context("Legacy TIFF IPTC offset is outside the file")?
            }
            _ => bail!("TIFF IPTC tag has unsupported type/count ({field_type}/{value_count})"),
        };
        let consumed = iptc_iim_consumed_length(iptc_bytes)?;
        return Ok(Some(parse_iptc_iim_keywords(&iptc_bytes[..consumed])?));
    }
    Ok(None)
}

fn verify_tiff_metadata(data: &[u8], expected: &[String]) -> Result<()> {
    let endian = tiff_endian(data)?;
    let xmp =
        tiff_field_value(data, endian, 700)?.context("TIFF is missing its XMP metadata tag")?;
    let xmp_tags = parse_xmp_subject_tags(xmp)?;
    if xmp_tags != expected {
        bail!(
            "TIFF XMP keyword verification failed (expected {} tags, found {})",
            expected.len(),
            xmp_tags.len()
        );
    }
    let keywords = tiff_field_value(data, endian, WINDOWS_XPKEYWORDS_TAG)?
        .context("TIFF is missing its EXIF XPKeywords tag (40094)")?;
    let xp_tags = parse_xpkeywords(keywords)?;
    if xp_tags != expected {
        bail!(
            "TIFF EXIF XPKeywords verification failed (expected {} tags, found {})",
            expected.len(),
            xp_tags.len()
        );
    }
    let legacy_keywords = tiff_field_value(data, endian, WINDOWS_LEGACY_KEYWORDS_TAG)?
        .context("TIFF is missing Windows legacy keyword field 18247")?;
    let legacy_tags = parse_xpkeywords(legacy_keywords)?;
    if legacy_tags != expected {
        bail!(
            "TIFF Windows legacy keyword verification failed (expected {} tags, found {})",
            expected.len(),
            legacy_tags.len()
        );
    }
    let iptc_tags =
        tiff_iptc_keywords(data)?.context("TIFF is missing its IPTC Keywords tag (33723)")?;
    if iptc_tags != expected {
        bail!(
            "TIFF IPTC keyword verification failed (expected {} tags, found {})",
            expected.len(),
            iptc_tags.len()
        );
    }
    let irb_tags = tiff_photoshop_iptc_keywords(data, endian)?
        .context("TIFF is missing Photoshop IPTC keyword resources (tag 34377)")?;
    if irb_tags != expected {
        bail!(
            "TIFF Photoshop IRB keyword verification failed (expected {} tags, found {})",
            expected.len(),
            irb_tags.len()
        );
    }
    Ok(())
}

fn verify_webp_metadata(data: &[u8], expected: &[String]) -> Result<()> {
    if data.len() < 12 || &data[..4] != b"RIFF" || &data[8..12] != b"WEBP" {
        bail!("Invalid WebP RIFF header while verifying metadata");
    }
    let declared_size = u32::from_le_bytes(data[4..8].try_into()?) as usize;
    if declared_size + 8 != data.len() {
        bail!("Invalid WebP RIFF size while verifying metadata");
    }
    let mut offset = 12;
    while offset + 8 <= data.len() {
        let kind = &data[offset..offset + 4];
        let size = u32::from_le_bytes(data[offset + 4..offset + 8].try_into()?) as usize;
        let end = offset
            .checked_add(8 + size + (size & 1))
            .context("WebP chunk overflow while verifying metadata")?;
        if end > data.len() {
            bail!("Truncated WebP chunk while verifying metadata");
        }
        if kind == b"XMP " {
            let actual = parse_xmp_subject_tags(&data[offset + 8..offset + 8 + size])?;
            if actual != expected {
                bail!(
                    "WebP XMP keyword verification failed (expected {} tags, found {})",
                    expected.len(),
                    actual.len()
                );
            }
            return Ok(());
        }
        offset = end;
    }
    bail!("WebP is missing its XMP metadata chunk")
}

fn verify_embedded_metadata(
    data: &[u8],
    extension: &str,
    expected: &[String],
    separator: TagSeparator,
) -> Result<()> {
    match extension {
        "jpg" | "jpeg" | "jpe" => verify_jpeg_metadata(data, expected),
        "png" => verify_png_metadata(data, expected, separator),
        "tif" | "tiff" => verify_tiff_metadata(data, expected),
        "webp" => verify_webp_metadata(data, expected),
        _ => bail!("No metadata verification is available for .{extension}"),
    }
}

pub fn write_image_tags(path: &Path, tags: &[String], separator: TagSeparator) -> Result<()> {
    // ZIP exports retain portable embedded metadata. A Windows property-handler
    // warning is surfaced in the direct-overwrite UI, where Explorer visibility
    // is the user's explicit goal.
    write_image_tags_inner(path, tags, None, separator).map(|_| ())
}

pub fn write_image_tags_if_unchanged(
    path: &Path,
    tags: &[String],
    expected: &FileSignature,
    separator: TagSeparator,
) -> Result<Option<String>> {
    write_image_tags_inner(path, tags, Some(expected), separator)
}

fn write_image_tags_inner(
    path: &Path,
    tags: &[String],
    expected: Option<&FileSignature>,
    separator: TagSeparator,
) -> Result<Option<String>> {
    if !path.is_file() {
        bail!("Image file does not exist: {}", path.display());
    }
    let extension = path
        .extension()
        .and_then(|ext| ext.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let clean = clean_tags(tags);
    let original = fs::read(path).with_context(|| format!("Could not read {}", path.display()))?;
    if let Some(expected) = expected {
        let actual_hash = format!("{:x}", Sha256::digest(&original));
        if original.len() as u64 != expected.size || actual_hash != expected.sha256 {
            bail!("File contents changed before metadata was written; left untouched");
        }
    }

    // Windows JPEGs use the native photo property handler as the final writer.
    // If WIC rejects an existing metadata header, progressively sanitize only
    // the JPEG application metadata, let Windows create its own valid metadata
    // structures on a temporary sibling file, verify them, then replace the
    // original. This avoids preserving a malformed APP1/APP13 block forever.
    #[cfg(windows)]
    if let Some(signature) = expected {
        if matches!(extension.as_str(), "jpg" | "jpeg" | "jpe") {
            return write_windows_jpeg_keywords_with_repair(path, &original, &clean, signature);
        }
    }

    // On Windows, prefer the registered property handler for TIFF before
    // attempting to replace the file. This is the same System.Keywords path used
    // by Explorer's Details pane and avoids requiring DELETE sharing merely to
    // update tags. Older files with malformed IPTC may be rejected by WIC; in
    // that case continue with the lossless repair rewrite below, then retry the
    // property handler on the repaired file.
    #[cfg(windows)]
    let initial_windows_handler_error =
        if expected.is_some() && matches!(extension.as_str(), "tif" | "tiff") {
            match crate::windows_metadata::write_system_keywords(path, &clean) {
                Ok(()) => return Ok(None),
                Err(error) => Some(format!(
                    "Initial Windows System.Keywords write failed: {error:#}"
                )),
            }
        } else {
            None
        };

    // Build the portable/lossless fallback only when the direct Windows property
    // handler is unavailable or rejects an older image. Updated-copy ZIP exports
    // always use this writer and never need a Shell property store.
    let updated = match extension.as_str() {
        "jpg" | "jpeg" | "jpe" => write_jpeg(&original, &clean)?,
        "png" => write_png(&original, &clean, separator)?,
        "tif" | "tiff" => write_tiff(&original, &clean)?,
        "webp" => write_webp(&original, &clean)?,
        _ => {
            return Err(UnsupportedImageMetadataError(if extension.is_empty() {
                "Unknown format".into()
            } else {
                format!(".{extension}")
            })
            .into());
        }
    };
    // Validate the generated container and its metadata before touching the
    // user's original file. This catches malformed metadata at the source.
    verify_embedded_metadata(&updated, &extension, &clean, separator)
        .context("Generated image metadata failed its pre-write verification")?;

    let temp = temporary_sibling(path);
    // The operation returns an optional Windows Shell warning after the embedded
    // metadata has been committed and verified. Keep that value in the closure
    // result so the overwrite worker can display it to the user.
    let result = (|| -> Result<Option<String>> {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temp)?;
        file.write_all(&updated)?;
        file.sync_all()?;
        // ReplaceFileW opens the replacement file without sharing permissions.
        // Close our own writer before asking Windows to replace the original;
        // otherwise this process causes ERROR_SHARING_VIOLATION (os error 32).
        drop(file);

        // The portable metadata schemas are written into the staged image and
        // verified below. This fallback is used only when the initial Windows
        // property-handler write could not handle the original file, or when
        // exporting an updated copy rather than overwriting an original.
        // Copy permissions only after the staged image is complete; a read-only
        // source must not prevent creation and validation of the replacement.
        if let Ok(metadata) = fs::metadata(path) {
            fs::set_permissions(&temp, metadata.permissions())?;
        }

        // Validate the staged bytes again before replacing the user's original.
        let staged = fs::read(&temp)?;
        verify_embedded_metadata(&staged, &extension, &clean, separator)
            .context("Staged image metadata failed verification before replacing the original")?;

        atomic_replace(&temp, path)
            .with_context(|| format!("Could not replace {}", path.display()))?;
        // Re-open the final file and read the metadata back. A successful OS
        // replace alone is not proof that the expected tags are present.
        let persisted = fs::read(path)
            .with_context(|| format!("Could not verify written metadata in {}", path.display()))?;
        verify_embedded_metadata(&persisted, &extension, &clean, separator).with_context(|| {
            format!(
                "Metadata was written to {} but read-back verification failed",
                path.display()
            )
        })?;

        // If the direct Windows property-handler write failed before repair,
        // retry it now that the malformed IPTC/EXIF structures have been replaced
        // with validated data. This is the source of truth for Explorer's Tags
        // property; embedded XMP/IPTC verification alone is not sufficient.
        #[cfg(windows)]
        let shell_warning = if expected.is_some() && matches!(extension.as_str(), "tif" | "tiff") {
            let initial_error = initial_windows_handler_error
                .as_deref()
                .unwrap_or("The initial Windows property-handler write was not attempted.");
            match crate::windows_metadata::write_system_keywords(path, &clean) {
                Ok(()) => None,
                Err(error) => Some(format!(
                    "Embedded metadata was saved, but Windows Explorer's System.Keywords property could not be verified after repairing/replacing the image: {error:#}. Initial attempt: {initial_error}"
                )),
            }
        } else {
            Some(format!(
                "Embedded metadata was saved. Windows' built-in photo System.Keywords policy supports JPEG and TIFF, not .{extension}; these tags remain embedded in the image but are not expected to appear in Explorer's Details > Tags field without an additional Windows property handler."
            ))
        };
        #[cfg(not(windows))]
        let shell_warning: Option<String> = None;

        Ok(shell_warning)
    })();
    if temp.exists() {
        let _ = fs::remove_file(&temp);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn temporary_sibling_preserves_the_original_extension_for_windows_handlers() {
        let original = Path::new("a.sample.jpeg");
        let temporary = temporary_sibling(original);
        assert_eq!(
            temporary.extension().and_then(|value| value.to_str()),
            Some("jpeg")
        );
        assert!(
            temporary
                .file_name()
                .unwrap()
                .to_string_lossy()
                .contains(".wd-tagger-")
        );
    }

    #[test]
    fn xmp_packet_contains_standard_and_windows_keyword_lists() {
        let tags = vec!["blue hair".to_owned(), "1girl".to_owned()];
        let packet = xmp_packet(&tags, None);
        let root = Element::parse(packet.as_slice()).unwrap();
        fn find<'a>(element: &'a Element, name: &str, ns: &str) -> Option<&'a Element> {
            if element.name == name && element.namespace.as_deref() == Some(ns) {
                return Some(element);
            }
            element.children.iter().find_map(|node| match node {
                XMLNode::Element(child) => find(child, name, ns),
                _ => None,
            })
        }
        let subject = find(&root, "subject", DC_NS).unwrap();
        let bag = subject.get_child(("Bag", RDF_NS)).unwrap();
        let items: Vec<String> = bag
            .children
            .iter()
            .filter_map(|node| match node {
                XMLNode::Element(item) => item.get_text().map(|value| value.to_string()),
                _ => None,
            })
            .collect();
        assert_eq!(items, tags);
        assert!(find(&root, "LastKeywordXMP", MICROSOFT_PHOTO_NS).is_some());
        assert!(find(&root, "LastKeywordIPTC", MICROSOFT_PHOTO_NS).is_some());
        assert!(find(&root, "LastKeywordIPTC_TIFF_IRB", MICROSOFT_PHOTO_NS).is_some());
    }

    #[test]
    fn writes_and_reads_back_tags_for_all_supported_image_formats() {
        let directory = tempfile::tempdir().unwrap();
        let pixels = image::RgbImage::from_pixel(16, 12, image::Rgb([30, 80, 120]));
        let sample = image::DynamicImage::ImageRgb8(pixels);
        let tags = vec![
            "blue hair".to_owned(),
            "1girl".to_owned(),
            "smile".to_owned(),
        ];
        let formats = [
            ("sample.jpg", image::ImageFormat::Jpeg),
            ("sample.png", image::ImageFormat::Png),
            ("sample.tiff", image::ImageFormat::Tiff),
            ("sample.webp", image::ImageFormat::WebP),
        ];

        for (filename, format) in formats {
            let path = directory.path().join(filename);
            sample.save_with_format(&path, format).unwrap();
            let pixels_before = image::open(&path).unwrap().to_rgb8();

            write_image_tags(&path, &tags, TagSeparator::Semicolon).unwrap();

            let persisted = fs::read(&path).unwrap();
            verify_embedded_metadata(
                &persisted,
                path.extension().unwrap().to_str().unwrap(),
                &tags,
                TagSeparator::Semicolon,
            )
            .unwrap();
            let pixels_after = image::open(&path).unwrap().to_rgb8();
            assert_eq!(
                pixels_before, pixels_after,
                "pixel data changed for {filename}"
            );
        }
    }

    #[test]
    fn png_writes_utf8_xmp_and_keyword_chunks_before_idat() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("sample.png");
        image::RgbImage::from_pixel(3, 3, image::Rgb([0, 0, 0]))
            .save(&path)
            .unwrap();
        let tags = vec!["blue hair".to_owned(), "猫".to_owned()];

        write_image_tags(&path, &tags, TagSeparator::CommaSpace).unwrap();
        let bytes = fs::read(&path).unwrap();
        let mut offset = 8;
        let mut first_idat = None;
        let mut xmp_offset = None;
        let mut tags_offset = None;
        let mut keywords_offset = None;
        while offset + 12 <= bytes.len() {
            let length = u32::from_be_bytes(bytes[offset..offset + 4].try_into().unwrap()) as usize;
            let kind = &bytes[offset + 4..offset + 8];
            let payload = &bytes[offset + 8..offset + 8 + length];
            if kind == b"iTXt" {
                if payload.starts_with(b"XML:com.adobe.xmp\0") {
                    xmp_offset = Some(offset);
                }
                if payload.starts_with(b"Tags\0\0\0\0\0") {
                    tags_offset = Some(offset);
                    assert!(payload.ends_with("blue hair, 猫".as_bytes()));
                }
                if payload.starts_with(b"Keywords\0\0\0\0\0") {
                    keywords_offset = Some(offset);
                    assert!(payload.ends_with("blue hair, 猫".as_bytes()));
                }
            }
            if kind == b"IDAT" && first_idat.is_none() {
                first_idat = Some(offset);
            }
            offset += 12 + length;
            if kind == b"IEND" {
                break;
            }
        }
        let first_idat = first_idat.expect("PNG has IDAT");
        assert!(xmp_offset.expect("XMP iTXt") < first_idat);
        assert!(tags_offset.expect("Tags iTXt") < first_idat);
        assert!(keywords_offset.expect("Keywords iTXt") < first_idat);
        verify_png_metadata(&bytes, &tags, TagSeparator::CommaSpace).unwrap();
    }

    #[test]
    fn iptc_iim_keywords_round_trip_utf8_with_mandatory_record_version() {
        let tags = vec!["1girl".to_owned(), "blue hair".to_owned(), "猫".to_owned()];
        let encoded = iptc_iim_keywords(&tags).unwrap();

        // DataSet 1:90 (UTF-8 declaration), followed by mandatory DataSet 2:00
        // (Record Version 4), followed by the keyword DataSet 2:25 records.
        assert_eq!(&encoded[..8], &[0x1c, 1, 90, 0, 3, 0x1b, b'%', b'G']);
        assert_eq!(&encoded[8..15], &[0x1c, 2, 0, 0, 2, 0, 4]);
        assert_eq!(iptc_iim_consumed_length(&encoded).unwrap(), encoded.len());
        assert_eq!(parse_iptc_iim_keywords(&encoded).unwrap(), tags);
    }

    #[test]
    fn tiff_iptc_tag_uses_a_byte_counted_undefined_value() {
        let tags = vec!["1girl".to_owned(), "blue hair".to_owned()];
        let image = image::RgbImage::from_pixel(8, 8, image::Rgb([20, 40, 60]));
        let mut bytes = Vec::new();
        image::DynamicImage::ImageRgb8(image)
            .write_to(
                &mut std::io::Cursor::new(&mut bytes),
                image::ImageFormat::Tiff,
            )
            .unwrap();
        let updated = write_tiff(&bytes, &tags).unwrap();
        let endian = tiff_endian(&updated).unwrap();
        let first_ifd = endian.read_u32(&updated, 4).unwrap() as usize;
        let count = endian.read_u16(&updated, first_ifd).unwrap() as usize;
        let start = first_ifd + 2;
        let entry = (0..count)
            .map(|index| start + index * 12)
            .find(|entry| endian.read_u16(&updated, *entry).unwrap() == TIFF_IPTC_TAG)
            .expect("TIFF IPTC tag present");
        assert_eq!(endian.read_u16(&updated, entry + 2).unwrap(), 7);
        assert_eq!(
            endian.read_u32(&updated, entry + 4).unwrap() as usize,
            iptc_iim_keywords(&tags).unwrap().len()
        );
        assert_eq!(tiff_iptc_keywords(&updated).unwrap().unwrap(), tags);
    }

    #[test]
    fn photoshop_app13_replaces_keywords_and_preserves_other_resources() {
        let old = iptc_iim_keywords(&["old tag".to_owned()]).unwrap();
        let old_payload = photoshop_iptc_resource(&old).unwrap();
        let mut payload = PHOTOSHOP_APP13_HEADER.to_vec();
        payload.extend_from_slice(b"8BIM");
        payload.extend_from_slice(&0x040F_u16.to_be_bytes());
        payload.extend_from_slice(&[0, 0]);
        payload.extend_from_slice(&1_u32.to_be_bytes());
        payload.extend_from_slice(&[0x42, 0]);
        payload.extend_from_slice(&old_payload[PHOTOSHOP_APP13_HEADER.len()..]);

        let expected = vec!["blue hair".to_owned(), "猫".to_owned()];
        let replacement = iptc_iim_keywords(&expected).unwrap();
        let updated = replace_photoshop_iptc_resource(&payload, Some(&replacement))
            .unwrap()
            .unwrap();
        assert_eq!(
            parse_photoshop_iptc_keywords(&updated).unwrap().unwrap(),
            expected
        );
        assert!(
            updated
                .windows(2)
                .any(|window| window[0] == 0x04 && window[1] == 0x0F)
        );
    }

    #[test]
    fn windows_keyword_policy_ifd_fields_are_written_for_jpeg_and_tiff() {
        let tags = vec!["1girl".to_owned(), "blue hair".to_owned(), "猫".to_owned()];
        let jpeg_dir = tempfile::tempdir().unwrap();
        let jpeg_path = jpeg_dir.path().join("keywords.jpg");
        image::RgbImage::from_pixel(8, 8, image::Rgb([20, 40, 60]))
            .save_with_format(&jpeg_path, image::ImageFormat::Jpeg)
            .unwrap();
        let jpeg = fs::read(&jpeg_path).unwrap();
        let updated_jpeg = write_jpeg(&jpeg, &tags).unwrap();
        verify_jpeg_metadata(&updated_jpeg, &tags).unwrap();

        let tiff_dir = tempfile::tempdir().unwrap();
        let tiff_path = tiff_dir.path().join("keywords.tiff");
        image::RgbImage::from_pixel(8, 8, image::Rgb([20, 40, 60]))
            .save_with_format(&tiff_path, image::ImageFormat::Tiff)
            .unwrap();
        let tiff = fs::read(&tiff_path).unwrap();
        let updated_tiff = write_tiff(&tiff, &tags).unwrap();
        verify_tiff_metadata(&updated_tiff, &tags).unwrap();
    }

    #[test]
    fn windows_jpeg_repair_stages_remove_unrecognized_metadata_progressively() {
        let directory = tempfile::tempdir().unwrap();
        let source = directory.path().join("source.jpg");
        image::RgbImage::from_pixel(8, 8, image::Rgb([20, 40, 60]))
            .save_with_format(&source, image::ImageFormat::Jpeg)
            .unwrap();
        let original = fs::read(&source).unwrap();

        let mut with_metadata = original[..2].to_vec();
        // Add an XMP APP1 marker and a Photoshop APP13 marker before the first
        // existing JPEG marker. The sanitizer must remove these by stage.
        let mut xmp_payload = XMP_HEADER.to_vec();
        xmp_payload.extend_from_slice(b"<x:xmpmeta/>");
        with_metadata.extend_from_slice(&jpeg_app1(&xmp_payload).unwrap());
        with_metadata.extend_from_slice(
            &jpeg_app13(
                &photoshop_iptc_resource(&iptc_iim_keywords(&["old".into()]).unwrap()).unwrap(),
            )
            .unwrap(),
        );
        with_metadata.extend_from_slice(&original[2..]);

        let app13_only =
            sanitize_jpeg_for_windows_wic(&with_metadata, WindowsJpegRepairStage::RemoveApp13)
                .unwrap();
        let (segments, _) = parse_jpeg_header_segments(&app13_only).unwrap();
        assert!(segments.iter().any(|segment| segment.marker == 0xE1));
        assert!(!segments.iter().any(|segment| segment.marker == 0xED));
        image::load_from_memory_with_format(&app13_only, image::ImageFormat::Jpeg).unwrap();

        let app1_and_app13 = sanitize_jpeg_for_windows_wic(
            &with_metadata,
            WindowsJpegRepairStage::RemoveApp1AndApp13,
        )
        .unwrap();
        let (segments, _) = parse_jpeg_header_segments(&app1_and_app13).unwrap();
        assert!(
            !segments
                .iter()
                .any(|segment| segment.marker == 0xE1 || segment.marker == 0xED)
        );
        image::load_from_memory_with_format(&app1_and_app13, image::ImageFormat::Jpeg).unwrap();
    }

    #[test]
    fn jpeg_sanitizer_removes_app_metadata_between_scan_and_eoi() {
        let directory = tempfile::tempdir().unwrap();
        let source = directory.path().join("source.jpg");
        image::RgbImage::from_pixel(8, 8, image::Rgb([20, 40, 60]))
            .save_with_format(&source, image::ImageFormat::Jpeg)
            .unwrap();
        let original = fs::read(&source).unwrap();
        let eoi = original
            .windows(2)
            .rposition(|pair| pair == [0xFF, 0xD9])
            .expect("JPEG has an EOI marker");

        let mut with_late_xmp = original[..eoi].to_vec();
        let mut xmp_payload = XMP_HEADER.to_vec();
        xmp_payload.extend_from_slice(b"<x:xmpmeta/>");
        with_late_xmp.extend_from_slice(&jpeg_app1(&xmp_payload).unwrap());
        with_late_xmp.extend_from_slice(&original[eoi..]);

        let sanitized = sanitize_jpeg_for_windows_wic(
            &with_late_xmp,
            WindowsJpegRepairStage::DropAllApplicationMarkers,
        )
        .unwrap();
        assert!(
            !sanitized
                .windows(XMP_HEADER.len())
                .any(|window| window == XMP_HEADER)
        );
        assert!(sanitized.ends_with(&[0xFF, 0xD9]));
        image::load_from_memory_with_format(&sanitized, image::ImageFormat::Jpeg).unwrap();
    }

    #[test]
    fn jpeg_sanitizer_preserves_scan_data_byte_for_byte() {
        let directory = tempfile::tempdir().unwrap();
        let source = directory.path().join("source.jpg");
        image::RgbImage::from_pixel(8, 8, image::Rgb([20, 40, 60]))
            .save_with_format(&source, image::ImageFormat::Jpeg)
            .unwrap();
        let original = fs::read(&source).unwrap();
        let (segments, scan_start) = parse_jpeg_header_segments(&original).unwrap();
        let sanitized = sanitize_jpeg_for_windows_wic(
            &original,
            WindowsJpegRepairStage::KeepOnlyKnownAppMarkers,
        )
        .unwrap();
        let (sanitized_segments, sanitized_scan_start) =
            parse_jpeg_header_segments(&sanitized).unwrap();
        assert_eq!(&original[scan_start..], &sanitized[sanitized_scan_start..]);
        assert!(sanitized_segments.iter().all(|segment| {
            !(0xE0..=0xEF).contains(&segment.marker) || matches!(segment.marker, 0xE0 | 0xE2 | 0xEE)
        }));
        image::load_from_memory_with_format(&sanitized, image::ImageFormat::Jpeg).unwrap();

        let fully_stripped = sanitize_jpeg_for_windows_wic(
            &original,
            WindowsJpegRepairStage::DropAllApplicationMarkers,
        )
        .unwrap();
        let (fully_stripped_segments, _) = parse_jpeg_header_segments(&fully_stripped).unwrap();
        assert!(
            fully_stripped_segments.iter().all(|segment| {
                !(0xE0..=0xEF).contains(&segment.marker) && segment.marker != 0xFE
            })
        );
        image::load_from_memory_with_format(&fully_stripped, image::ImageFormat::Jpeg).unwrap();
    }

    #[test]
    fn xpkeywords_is_utf16le_semicolon_separated() {
        let value = xpkeywords_value(&["blue hair".into(), "1girl".into()]);
        assert_eq!(
            String::from_utf16(
                &value
                    .chunks_exact(2)
                    .take(value.len() / 2 - 1)
                    .map(|p| u16::from_le_bytes([p[0], p[1]]))
                    .collect::<Vec<_>>()
            )
            .unwrap(),
            "blue hair;1girl"
        );
    }

    // Verify that the native Windows keyword property is committed and read
    // back for a valid JPEG without changing its decoded image pixels.
    #[cfg(windows)]
    #[test]
    fn overwriting_jpeg_writes_windows_system_keywords_without_changing_pixels() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("windows-tags.jpg");
        let source_pixels = image::RgbImage::from_pixel(8, 8, image::Rgb([30, 80, 120]));
        source_pixels
            .save_with_format(&path, image::ImageFormat::Jpeg)
            .unwrap();
        let pixels_before = image::open(&path).unwrap().to_rgb8();

        let tags = vec!["1girl".to_owned(), "blue hair".to_owned()];
        let original_signature = crate::original_files::file_signature(&path).unwrap();
        let shell_warning = write_image_tags_if_unchanged(
            &path,
            &tags,
            &original_signature,
            TagSeparator::Semicolon,
        )
        .unwrap();
        if let Some(warning) = shell_warning {
            panic!("Windows Explorer System.Keywords did not round-trip the tags: {warning}");
        }

        // The native Windows property handler is the source of truth for
        // Explorer-visible keywords and already performed an independent
        // System.Keywords read-back. Ensure image pixels remain unchanged.
        let pixels_after = image::open(&path).unwrap().to_rgb8();
        assert_eq!(pixels_before, pixels_after);
    }

    #[cfg(windows)]
    #[test]
    fn windows_property_handler_repairs_jpeg_with_malformed_photoshop_app13() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("malformed-photoshop.jpg");
        image::RgbImage::from_pixel(16, 16, image::Rgb([30, 80, 120]))
            .save_with_format(&path, image::ImageFormat::Jpeg)
            .unwrap();

        let encoded = fs::read(&path).unwrap();
        let (_, scan_start) = parse_jpeg_header_segments(&encoded).unwrap();
        let mut malformed_irb = PHOTOSHOP_APP13_HEADER.to_vec();
        // A Photoshop signature followed by an invalid resource block header
        // exercises the WIC APP13 parser failure that this repair path handles.
        malformed_irb.extend_from_slice(b"not-an-8BIM-resource");
        let mut with_malformed_metadata = encoded[..scan_start].to_vec();
        with_malformed_metadata.extend_from_slice(&jpeg_app13(&malformed_irb).unwrap());
        with_malformed_metadata.extend_from_slice(&encoded[scan_start..]);
        fs::write(&path, &with_malformed_metadata).unwrap();

        let pixels_before = image::open(&path).unwrap().to_rgb8();
        let signature = crate::original_files::file_signature(&path).unwrap();
        let tags = vec!["1girl".to_owned(), "blue hair".to_owned()];
        let warning =
            write_image_tags_if_unchanged(&path, &tags, &signature, TagSeparator::Semicolon)
                .unwrap();

        if let Some(warning) = warning {
            assert!(
                warning.contains("Windows Explorer tags were written and verified"),
                "unexpected Windows metadata warning: {warning}"
            );
        }
        crate::windows_metadata::verify_system_keywords(&path, &tags).unwrap();
        let pixels_after = image::open(&path).unwrap().to_rgb8();
        assert_eq!(pixels_before, pixels_after);
    }

    #[cfg(windows)]
    #[test]
    fn replace_with_backup_moves_original_bytes_to_recovery_path() {
        let directory = tempfile::tempdir().unwrap();
        let destination = directory.path().join("source.jpg");
        let replacement = directory.path().join("replacement.jpg");
        let backup = directory
            .path()
            .join("source.jpg.wd-tagger-original-backup");
        fs::write(&destination, b"original bytes").unwrap();
        fs::write(&replacement, b"updated bytes").unwrap();

        atomic_replace_with_backup(&replacement, &destination, &backup).unwrap();

        assert_eq!(fs::read(&destination).unwrap(), b"updated bytes");
        assert_eq!(fs::read(&backup).unwrap(), b"original bytes");
        assert!(!replacement.exists());
    }

    #[cfg(windows)]
    #[test]
    fn replace_retries_a_transient_windows_sharing_violation() {
        use std::{os::windows::fs::OpenOptionsExt, thread, time::Duration};
        use windows_sys::Win32::Storage::FileSystem::{FILE_SHARE_READ, FILE_SHARE_WRITE};

        let directory = tempfile::tempdir().unwrap();
        let destination = directory.path().join("locked-source.jpg");
        let replacement = directory.path().join("replacement.jpg");
        std::fs::write(&destination, b"original bytes").unwrap();
        std::fs::write(&replacement, b"replacement bytes").unwrap();

        // Simulate Explorer/the preview handler holding a reader that allows
        // reads and writes but not DELETE sharing. ReplaceFileW must retry until
        // that handle is released rather than immediately returning os error 32.
        let lock = OpenOptions::new()
            .read(true)
            .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE)
            .open(&destination)
            .unwrap();
        let release = thread::spawn(move || {
            thread::sleep(Duration::from_millis(450));
            drop(lock);
        });

        atomic_replace(&replacement, &destination).unwrap();
        release.join().unwrap();
        assert_eq!(std::fs::read(destination).unwrap(), b"replacement bytes");
    }
}
