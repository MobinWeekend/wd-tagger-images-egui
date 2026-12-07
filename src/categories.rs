use std::{
    collections::HashSet,
    sync::OnceLock,
};

use serde::Deserialize;

#[derive(Debug, Clone)]
pub struct TagCategory {
    pub name: String,
    pub tags: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct RawCategory(String, Vec<String>);

fn reverse_category_map() -> &'static [(String, String)] {
    static REVERSE: OnceLock<Vec<(String, String)>> = OnceLock::new();
    REVERSE.get_or_init(|| {
        let raw: Vec<RawCategory> = serde_json::from_str(include_str!("../assets/tag_categories.json"))
            .expect("bundled tag category rules must be valid JSON");

        // Preserve the Python dictionary's insertion order while applying its
        // last-category-wins behavior for keywords duplicated between groups.
        let mut reverse: Vec<(String, String)> = Vec::new();
        for RawCategory(category, keywords) in raw {
            for keyword in keywords {
                if let Some((_, existing_category)) = reverse.iter_mut().find(|(key, _)| key == &keyword) {
                    *existing_category = category.clone();
                } else {
                    reverse.push((keyword, category.clone()));
                }
            }
        }
        reverse
    })
}

pub fn classify_tags(tags: &[String]) -> (Vec<TagCategory>, Vec<String>) {
    let reverse = reverse_category_map();
    let mut groups: Vec<TagCategory> = Vec::new();
    let mut unclassified = Vec::new();

    for tag in tags {
        let normalized = tag
            .replace(' ', "_")
            .replace('-', "_")
            .replace("\\(", "(")
            .replace("\\)", ")");

        let mut matched_category: Option<&str> = None;
        if let Some((_, category)) = reverse.iter().find(|(keyword, _)| keyword == &normalized) {
            matched_category = Some(category);
        } else {
            let tag_parts: HashSet<&str> = normalized.split('_').collect();
            for (keyword, category) in reverse {
                let cleaned_keyword = keyword.replace('-', "_");
                let cleaned_keyword = cleaned_keyword.trim_matches('_');
                if cleaned_keyword.is_empty() {
                    continue;
                }
                let remainder = normalized.replace(cleaned_keyword, "");
                let contains_delimited_keyword = normalized.contains(cleaned_keyword)
                    && (remainder.starts_with('_') || remainder.ends_with('_'));
                let number_prefix_match = normalized
                    .trim_start_matches(|c: char| c.is_ascii_digit())
                    == cleaned_keyword;
                let word_match = tag_parts.contains(cleaned_keyword);
                if normalized == cleaned_keyword
                    || number_prefix_match
                    || contains_delimited_keyword
                    || word_match
                {
                    matched_category = Some(category);
                    break;
                }
            }
        }

        if let Some(category_name) = matched_category {
            let index = groups.iter().position(|group| group.name == category_name);
            let group = if let Some(index) = index {
                &mut groups[index]
            } else {
                groups.push(TagCategory {
                    name: category_name.to_owned(),
                    tags: Vec::new(),
                });
                groups.last_mut().expect("group was just inserted")
            };
            if !group.tags.contains(tag) {
                group.tags.push(tag.clone());
            }
        } else if !unclassified.contains(tag) {
            unclassified.push(tag.clone());
        }
    }

    (groups, unclassified)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn groups_common_waifu_diffusion_tags() {
        let tags = vec!["1girl".to_owned(), "blue_hair".to_owned(), "smile".to_owned()];
        let (groups, unclassified) = classify_tags(&tags);
        assert!(groups.iter().any(|g| g.tags.contains(&"1girl".to_owned())));
        assert!(groups.iter().any(|g| g.tags.contains(&"blue_hair".to_owned())));
        assert!(unclassified.contains(&"smile".to_owned()) || groups.iter().any(|g| g.tags.contains(&"smile".to_owned())));
    }
}
