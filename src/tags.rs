use std::collections::HashSet;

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

pub fn format_tags(tags: &[String]) -> String {
    tags.iter()
        .map(|tag| tag.trim())
        .filter(|tag| !tag.is_empty())
        .collect::<Vec<_>>()
        .join(";")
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
        assert_eq!(format_tags(&parse_tags("blue hair,1girl")), "blue hair;1girl");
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
