//! Skills: `SKILL.md` files, discovered, indexed, loaded on demand.
//!
//! Only the name and the description of a skill enter the context (progressive
//! disclosure, issue #81). The body is read when the model asks for it with the
//! `skill` tool, so a long skill list never eats the budget.

use std::path::{Path, PathBuf};

/// One skill: the front matter plus where its body lives.
#[derive(Debug, Clone)]
pub struct Skill {
    pub name: String,
    pub description: String,
    pub path: PathBuf,
}

/// Folders searched in order: project first, then the user's own.
pub fn search_dirs(workdir: &Path) -> Vec<PathBuf> {
    let mut dirs = vec![
        workdir.join(".agents").join("skills"),
        workdir.join(".claude").join("skills"),
    ];
    if let Some(user) = user_dir() {
        dirs.push(user.join("skills"));
    }
    dirs.retain(|d| d.is_dir());
    dirs
}

/// `~/.config/qwen38-client` on Linux, the OS equivalent elsewhere.
pub fn user_dir() -> Option<PathBuf> {
    qwen38_core::profile::config_dir().ok()
}

/// Every SKILL.md under the search folders, one level deep (`<dir>/<name>/SKILL.md`).
pub fn discover(workdir: &Path) -> Vec<Skill> {
    let mut out: Vec<Skill> = Vec::new();
    for dir in search_dirs(workdir) {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path().join("SKILL.md");
            if let Some(skill) = parse(&path) {
                if !out.iter().any(|s| s.name == skill.name) {
                    out.push(skill);
                }
            }
        }
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    out
}

/// Read one SKILL.md. The front matter is YAML-ish `key: value` lines; a file
/// without a `name` is not a skill.
pub fn parse(path: &Path) -> Option<Skill> {
    let text = std::fs::read_to_string(path).ok()?;
    let mut name = String::new();
    let mut description = String::new();
    if let Some(rest) = text.strip_prefix("---") {
        if let Some(end) = rest.find("\n---") {
            for line in rest[..end].lines() {
                let Some((key, value)) = line.split_once(':') else {
                    continue;
                };
                let value = value
                    .trim()
                    .trim_matches('"')
                    .trim_matches('\'')
                    .to_string();
                match key.trim() {
                    "name" => name = value,
                    "description" => description = value,
                    _ => {}
                }
            }
        }
    }
    if name.is_empty() {
        let stem = path
            .parent()
            .and_then(|p| p.file_name())
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_default();
        if stem.is_empty() {
            return None;
        }
        name = stem;
    }
    Some(Skill {
        name,
        description,
        path: path.to_path_buf(),
    })
}

/// The skill index for the system prompt: name plus a short description, capped
/// at 40 tokens each (issue #81 budget).
pub fn index_block(skills: &[Skill]) -> String {
    if skills.is_empty() {
        return String::new();
    }
    let mut out = String::from("\nSkill yang bisa dipakai (nama: keterangan).\n");
    out.push_str("Ambil isi sebuah skill dengan tool skill(name=...) sebelum mengikutinya.\n");
    for s in skills {
        let desc = clip(&s.description, 40);
        if desc.is_empty() {
            out.push_str(&format!("- {}\n", s.name));
        } else {
            out.push_str(&format!("- {}: {}\n", s.name, desc));
        }
    }
    out
}

/// Cut a string to about `max_tokens` words, four characters each.
fn clip(text: &str, max_tokens: usize) -> String {
    let words: Vec<&str> = text.split_whitespace().collect();
    if words.len() <= max_tokens {
        return text.trim().to_string();
    }
    let kept: Vec<&str> = words.into_iter().take(max_tokens).collect();
    format!("{}…", kept.join(" "))
}

/// The full body of a skill: the front matter is dropped, the rest is the file.
pub fn body(skill: &Skill) -> String {
    let Ok(text) = std::fs::read_to_string(&skill.path) else {
        return format!(
            "skill {} tidak bisa dibaca dari {}",
            skill.name,
            skill.path.display()
        );
    };
    if let Some(rest) = text.strip_prefix("---") {
        if let Some(end) = rest.find("\n---") {
            let after = &rest[end + 4..];
            return after.trim().to_string();
        }
    }
    text
}

/// Find a skill by name (case-insensitive, dashes and underscores interchangeable).
pub fn find<'a>(skills: &'a [Skill], name: &str) -> Option<&'a Skill> {
    let key = normalize(name);
    skills.iter().find(|s| normalize(&s.name) == key)
}

fn normalize(name: &str) -> String {
    name.trim().to_lowercase().replace(['_', ' '], "-")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write(path: &Path, text: &str) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    }

    #[test]
    fn front_matter_and_body_are_split() {
        let dir = std::env::temp_dir().join(format!("qwen38-skill-{}", std::process::id()));
        let path = dir.join("brand-design").join("SKILL.md");
        write(
            &path,
            "---\nname: brand-design\ndescription: \"Pakai warna brand, bukan warna bebas.\"\n---\n\nIsi skill di sini.\n",
        );
        let skill = parse(&path).expect("parsed");
        assert_eq!(skill.name, "brand-design");
        assert_eq!(skill.description, "Pakai warna brand, bukan warna bebas.");
        assert_eq!(body(&skill), "Isi skill di sini.");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_folder_name_stands_in_for_a_missing_name() {
        let dir = std::env::temp_dir().join(format!("qwen38-skill2-{}", std::process::id()));
        let path = dir.join("antialgorithm").join("SKILL.md");
        write(
            &path,
            "---\ndescription: Hindari pola generik.\n---\nIsi.\n",
        );
        let skill = parse(&path).expect("parsed");
        assert_eq!(skill.name, "antialgorithm");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_index_block_clips_long_descriptions() {
        let skills = vec![Skill {
            name: "brand-design".to_string(),
            description: "a ".repeat(200),
            path: PathBuf::from("x"),
        }];
        let block = index_block(&skills);
        assert!(block.contains("- brand-design: "));
        assert!(block.ends_with("…\n"), "{block}");
        assert!(block.chars().count() < 400);
    }

    #[test]
    fn lookup_ignores_case_and_separators() {
        let skills = vec![Skill {
            name: "brand-design".to_string(),
            description: "x".to_string(),
            path: PathBuf::from("x"),
        }];
        assert!(find(&skills, "Brand_Design").is_some());
        assert!(find(&skills, "brand design").is_some());
        assert!(find(&skills, "other").is_none());
    }
}
