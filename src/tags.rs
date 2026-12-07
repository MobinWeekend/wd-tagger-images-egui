use std::collections::HashSet;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TagSeparator {
    #[default]
    Semicolon,
    CommaSpace,
}

impl TagSeparator {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Semicolon => ";",
            Self::CommaSpace => ", ",
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Semicolon => "; (semicolon)",
            Self::CommaSpace => ", (comma + space)",
        }
    }
}

pub fn parse_tags(value: &str) -> Vec<String> {
    let normalized = value.replace("\\(", "(").replace("\\)", ")");
    let mut result = Vec::new();
    let mut seen = HashSet::new();
    for part in normalized.split([';', ',', '\n', '\r']) {
        let tag = part.trim();
        if !tag.is_empty() && seen.insert(tag.to_owned()) {
            result.push(tag.to_owned());
        }
    }
    result
}

pub fn format_tags(tags: &[String], separator: TagSeparator) -> String {
    tags.iter()
        .map(|tag| tag.trim())
        .filter(|tag| !tag.is_empty())
        .collect::<Vec<_>>()
        .join(separator.as_str())
}


/// Ensures a non-SFW safety classification is the first generated tag.
///
/// The classification marker is intentionally reinserted after user edits so
/// batch remove rules or manual editor changes cannot silently discard it.
pub fn ensure_classification_tag_first(tags: &mut Vec<String>, classification_tag: Option<&str>) {
    let Some(classification_tag) = classification_tag.map(str::trim).filter(|tag| !tag.is_empty()) else {
        return;
    };

    tags.retain(|tag| !tag.eq_ignore_ascii_case(classification_tag));
    tags.insert(0, classification_tag.to_owned());
}

pub fn parse_tag_input(value: &str) -> Vec<String> {
    parse_tags(value)
}

pub fn apply_prepend_append_remove(
    original: &[String],
    prepend: &[String],
    append: &[String],
    remove: &[String],
) -> Vec<String> {
    let prepend_set: HashSet<&str> = prepend.iter().map(String::as_str).collect();
    let append_set: HashSet<&str> = append.iter().map(String::as_str).collect();
    let remove_set: HashSet<&str> = remove.iter().map(String::as_str).collect();

    let mut result = Vec::new();
    let mut seen = HashSet::new();

    for tag in prepend {
        if !tag.trim().is_empty()
            && !remove_set.contains(tag.as_str())
            && seen.insert(tag.clone())
        {
            result.push(tag.clone());
        }
    }
    for tag in original {
        if !prepend_set.contains(tag.as_str())
            && !append_set.contains(tag.as_str())
            && !remove_set.contains(tag.as_str())
            && seen.insert(tag.clone())
        {
            result.push(tag.clone());
        }
    }
    for tag in append {
        if !remove_set.contains(tag.as_str()) && seen.insert(tag.clone()) {
            result.push(tag.clone());
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn semicolons_are_output_delimiters_and_commas_are_accepted_as_input() {
        assert_eq!(parse_tags("blue hair, 1girl;blue hair\nsmile"), ["blue hair", "1girl", "smile"]);
        assert_eq!(format_tags(&parse_tags("blue hair,1girl"), TagSeparator::Semicolon), "blue hair;1girl");
    }

    #[test]
    fn comma_space_separator_formats_tags_with_a_space_after_each_comma() {
        assert_eq!(
            format_tags(&parse_tags("blue hair;1girl;smile"), TagSeparator::CommaSpace),
            "blue hair, 1girl, smile"
        );
    }

    #[test]
    fn default_separator_remains_semicolon() {
        assert_eq!(TagSeparator::default(), TagSeparator::Semicolon);
    }

    #[test]
    fn non_sfw_classification_is_first_and_unique() {
        let mut tags = parse_tags("1girl;nsfw;blue hair;NSFW");
        ensure_classification_tag_first(&mut tags, Some("nsfw"));
        assert_eq!(tags, ["nsfw", "1girl", "blue hair"]);
    }

    #[test]
    fn absent_classification_does_not_change_tags() {
        let mut tags = parse_tags("1girl;blue hair");
        ensure_classification_tag_first(&mut tags, None);
        assert_eq!(tags, ["1girl", "blue hair"]);
    }

    #[test]
    fn prepend_append_remove_are_deduplicated_in_stable_order() {
        let original = parse_tags("a;b;c");
        let final_tags = apply_prepend_append_remove(
            &original,
            &parse_tags("c;d"),
            &parse_tags("a;e"),
            &parse_tags("b"),
        );
        assert_eq!(final_tags, ["c", "d", "e"]);
    }

    #[test]
    fn remove_is_applied_to_prepend_tags_too() {
        let final_tags = apply_prepend_append_remove(
            &parse_tags("original"),
            &parse_tags("remove-me;keep-me"),
            &[],
            &parse_tags("remove-me"),
        );
        assert_eq!(final_tags, ["keep-me", "original"]);
    }
}
