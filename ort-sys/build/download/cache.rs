use std::{
	cmp::Ordering,
	env, fs,
	path::{Path, PathBuf},
	time::{Duration, SystemTime}
};

use super::resolve;
use crate::{internal::random_identifier, log, vars};

const DEFAULT_SIZE_LIMIT_BYTES: u64 = 5_000_000_000;
const RECENT_USE_GRACE: Duration = Duration::from_secs(15 * 60);
const ABANDONED_TMP_MAX_AGE: Duration = Duration::from_secs(60 * 60);

fn cmp_semver(a: &str, b: &str) -> Option<Ordering> {
	// maybe this wouldnt have to be so complex if SOMEONE could just roll a stable release for once!
	fn parse(version: &str) -> Option<([u64; 3], Option<&str>)> {
		let version = version.split('+').next()?;
		let (main, pre) = match version.split_once('-') {
			Some((main, pre)) => (main, Some(pre)),
			None => (version, None)
		};
		let mut parts = main.split('.').map(|p| p.parse::<u64>().ok());
		let main = [parts.next()??, parts.next()??, parts.next()??];
		if parts.next().is_some() {
			return None;
		}
		Some((main, pre))
	}

	fn compare_pre(a: &str, b: &str) -> Ordering {
		let (mut a, mut b) = (a.split('.'), b.split('.'));
		loop {
			let ord = match (a.next(), b.next()) {
				(None, None) => return Ordering::Equal,
				(None, Some(_)) => return Ordering::Less,
				(Some(_), None) => return Ordering::Greater,
				(Some(a), Some(b)) => match (a.parse::<u64>(), b.parse::<u64>()) {
					(Ok(a), Ok(b)) => a.cmp(&b),
					(Ok(_), Err(_)) => Ordering::Less,
					(Err(_), Ok(_)) => Ordering::Greater,
					(Err(_), Err(_)) => a.cmp(b)
				}
			};
			if ord != Ordering::Equal {
				return ord;
			}
		}
	}

	let (a_main, a_pre) = parse(a)?;
	let (b_main, b_pre) = parse(b)?;
	Some(a_main.cmp(&b_main).then_with(|| match (a_pre, b_pre) {
		(None, None) => Ordering::Equal,
		(None, Some(_)) => Ordering::Greater,
		(Some(_), None) => Ordering::Less,
		(Some(a), Some(b)) => compare_pre(a, b)
	}))
}

fn read_meta_version(meta_path: &Path) -> Option<String> {
	fs::read_to_string(meta_path)
		.ok()?
		.lines()
		.find_map(|line| line.strip_prefix("sys-ver="))
		.map(|v| v.trim().to_string())
}

pub fn mark_used(entry: &Path) {
	let meta_path = entry.with_extension("meta");
	let mut version = env!("CARGO_PKG_VERSION").to_string();
	if let Some(existing) = read_meta_version(&meta_path)
		&& cmp_semver(&existing, &version) == Some(Ordering::Greater)
	{
		version = existing;
	}

	// always write to update mtime
	if let Err(e) = fs::write(&meta_path, format!("sys-ver={version}\n")) {
		log::debug!("failed to write cache metadata to '{}': {e}", meta_path.display());
	}
}

fn parse_size(value: &str) -> Option<Option<u64>> {
	let value = value.trim();
	if ["unlimited", "none", "off"].iter().any(|v| value.eq_ignore_ascii_case(v)) {
		return Some(None);
	}

	let unit_start = value.find(|c: char| !(c.is_ascii_digit() || c == '.')).unwrap_or(value.len());
	let (number, unit) = value.split_at(unit_start);
	let number: f64 = number.parse().ok()?;
	let multiplier: u64 = match unit.trim().to_ascii_lowercase().as_str() {
		"" | "b" => 1,
		"k" | "kb" => 1_000,
		"m" | "mb" => 1_000_000,
		"g" | "gb" => 1_000_000_000,
		"t" | "tb" => 1_000_000_000_000,
		// for the nerds
		"ki" | "kib" => 1024,
		"mi" | "mib" => 1024 * 1024,
		"gi" | "gib" => 1024 * 1024 * 1024,
		"ti" | "tib" => 1024 * 1024 * 1024 * 1024,
		_ => return None
	};
	Some(Some((number * multiplier as f64) as u64))
}

fn read_dir(path: &Path) -> impl Iterator<Item = fs::DirEntry> {
	fs::read_dir(path).into_iter().flatten().flatten()
}

fn mtime(path: &Path) -> Option<SystemTime> {
	fs::metadata(path).and_then(|m| m.modified()).ok()
}

fn is_hash(name: &str) -> bool {
	name.len() == 64 && name.bytes().all(|b| b.is_ascii_hexdigit())
}

fn dir_size(path: &Path) -> u64 {
	read_dir(path)
		.map(|entry| match entry.file_type() {
			Ok(t) if t.is_dir() => dir_size(&entry.path()),
			Ok(t) if t.is_file() => entry.metadata().map(|m| m.len()).unwrap_or(0),
			_ => 0
		})
		.sum()
}

struct PruneCandidate {
	path: PathBuf,
	size: u64,
	last_used: SystemTime,
	outdated: bool,
	native: bool
}

pub fn prune(dfbin_dir: &Path, selected_target: &str, selected_hash: &str) {
	let Some(limit) = (match vars::get(vars::CACHE_SIZE_LIMIT) {
		Some(v) => parse_size(&v).unwrap_or_else(|| {
			log::warning!("couldnt parse custom cache size limit '{v}'; using the default of 5 GB");
			Some(DEFAULT_SIZE_LIMIT_BYTES)
		}),
		None => Some(DEFAULT_SIZE_LIMIT_BYTES)
	}) else {
		return;
	};

	let now = SystemTime::now();
	let host = env::var("HOST").unwrap_or_default();
	let known_hashes = resolve::dist_hashes();
	let current_version = env!("CARGO_PKG_VERSION");

	let mut total_size = 0;
	let mut candidates = Vec::new();
	for target_dir in read_dir(dfbin_dir) {
		if !target_dir.file_type().is_ok_and(|t| t.is_dir()) {
			continue;
		}

		let target = target_dir.file_name().to_string_lossy().into_owned();
		let target_path = target_dir.path();
		for child in read_dir(&target_path) {
			let Ok(file_type) = child.file_type() else {
				continue;
			};

			let path = child.path();
			let name = child.file_name();
			let name = name.to_string_lossy();

			if file_type.is_dir() && (name.starts_with("tmp.") || name.starts_with("del.")) {
				if mtime(&path)
					.and_then(|m| now.duration_since(m).ok())
					.is_some_and(|age| age > ABANDONED_TMP_MAX_AGE)
				{
					log::debug!("pruning old temp dir {}", path.display());
					let _ = fs::remove_dir_all(&path);
				}
				continue;
			}

			if file_type.is_file()
				&& let Some(hash) = name.strip_suffix(".meta")
			{
				// let me finish cleaning that up for you
				if is_hash(hash) && !target_path.join(hash).exists() {
					let _ = fs::remove_file(&path);
				}
				continue;
			}

			if !file_type.is_dir() || !is_hash(&name) {
				// no idea where this came from, we probably shouldnt touch it
				continue;
			}

			let size = dir_size(&path);
			total_size += size;
			if target == selected_target && name == selected_hash {
				continue;
			}

			let meta_path = path.with_extension("meta");
			let last_used = mtime(&meta_path).or_else(|| mtime(&path)).unwrap_or(SystemTime::UNIX_EPOCH);
			let outdated = !known_hashes.contains(&*name)
				&& read_meta_version(&meta_path)
					.and_then(|v| cmp_semver(&v, current_version))
					.is_none_or(|c| c != Ordering::Greater);
			candidates.push(PruneCandidate {
				native: target == host,
				path,
				size,
				last_used,
				outdated
			});
		}
	}

	log::debug!("binary cache is using {total_size} bytes (limit {limit})");
	if total_size <= limit {
		return;
	}

	candidates.sort_by_key(|c| (!c.outdated, c.native, c.last_used));
	let mut candidates = candidates.into_iter();
	while total_size <= limit {
		let Some(candidate) = candidates.next() else {
			break;
		};

		if now.duration_since(candidate.last_used).unwrap_or_default() < RECENT_USE_GRACE {
			continue;
		}

		let temp_path = candidate.path.with_file_name(format!("del.{}", random_identifier()));
		if let Err(e) = fs::rename(&candidate.path, &temp_path) {
			log::debug!("couldnt prune '{}' from binary cache: {e}", candidate.path.display());
			continue;
		}
		let _ = fs::remove_file(candidate.path.with_extension("meta"));
		let _ = fs::remove_dir_all(&temp_path); // if this fails, whatever, we tried (and `prune` will try again next time)

		log::debug!(
			"pruned '{}' ({} bytes; outdated={} native={}) from binary cache",
			candidate.path.display(),
			candidate.size,
			candidate.outdated,
			candidate.native
		);
		total_size -= candidate.size;
	}

	if total_size > limit {
		log::debug!("couldnt get binary cache under {limit} bytes (using {total_size})");
	}
}
