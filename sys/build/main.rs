#[cfg(feature = "download-binaries")]
use std::io::Read;
use std::{env, path::PathBuf};

#[cfg(feature = "download-binaries")]
mod download;
mod dynamic_link;
#[cfg(feature = "download-binaries")]
mod error;
mod hints;
mod log;
#[cfg(feature = "pkg-config")]
mod pkg_config;
mod static_link;
mod vars;

#[path = "../src/internal/mod.rs"]
#[cfg(feature = "download-binaries")]
mod internal;

use crate::static_link::BinariesSource;

fn main() {
	println!("cargo:rustc-check-cfg=cfg(link_error)");
	println!("cargo:rustc-check-cfg=cfg(pyke)");

	if env::var("DOCS_RS").is_ok() || cfg!(feature = "disable-linking") {
		// On docs.rs, A) we don't need to link, and B) we don't have network, so we couldn't download anything if we
		// wanted to. If `disable-linking` is specified, either:
		// - `load-dynamic` is enabled, thus we don't need to link since we load the DLL at runtime, and we don't need
		//   to download anything because we don't provide DLLs anymore.
		// - The application intends to configure a custom backend. This build script only does ONNX Runtime, so no need
		//   to do anything.
		return;
	}

	let mut tried = Vec::new();
	#[cfg_attr(not(feature = "pkg-config"), allow(unused_mut))]
	let mut fixes = Vec::new();

	#[cfg(not(feature = "pkg-config"))]
	tried.push("pkg-config: the `pkg-config` feature is not enabled".to_string());
	#[cfg(feature = "pkg-config")]
	match self::pkg_config::attempt() {
		// linking with `pkg-config` was successful, no need to do anything
		Ok(()) => return,
		Err(self::pkg_config::Failure { reason, fix }) => {
			log::warning!("{reason}\nTrying other ways to link to ONNX Runtime.");
			if let Some(fix) = &fix {
				log::warning!("To fix this:\n   {fix}");
			}
			tried.push(reason);
			fixes.extend(fix);
		}
	}

	// Try to link to iOS frameworks first since this process is very different from normal static linking.
	if self::static_link::link_ios_frameworks() {
		self::static_link::static_link_prerequisites(BinariesSource::UserProvided);
		return;
	}

	if env::var("TARGET").is_ok_and(|t| t.contains("apple-ios")) {
		tried.push(match vars::get_any_named(vars::IOS_ONNX_XCFWK_PATH) {
			Some((var, path)) => format!("iOS framework: not found in {var}={path}"),
			None => "iOS framework: ORT_IOS_XCFWK_PATH is not set".to_string()
		});
	}

	if let Some((lib_dir_var, lib_dir)) = vars::get_any_named(vars::SYSTEM_LIB_PATH) {
		let lib_dir = PathBuf::from(lib_dir);
		if dynamic_link::prefer_dynamic_linking() {
			if let Some(missing) = hints::missing_dylib(&lib_dir) {
				log::warning!(
					"ORT_PREFER_DYNAMIC_LINK is set, but there is no `{missing}` in {lib_dir_var}=`{}`, so linking will probably fail",
					lib_dir.display()
				);
			}

			println!("cargo:rustc-link-lib=onnxruntime");
			println!("cargo:rustc-link-search=native={}", lib_dir.display());
			#[cfg(feature = "copy-dylibs")]
			dynamic_link::copy_dylibs(&lib_dir);
			return;
		}

		if lib_dir.parent().is_none() || !self::static_link::static_link(&lib_dir) {
			log::error!("{}", hints::describe_bad_lib_path(lib_dir_var, &lib_dir));
		} else {
			self::static_link::static_link_prerequisites(BinariesSource::UserProvided);
		}

		return;
	}
	tried.push("your own build: ORT_LIB_PATH is not set".to_string());
	if dynamic_link::prefer_dynamic_linking() {
		log::warning!("ORT_PREFER_DYNAMIC_LINK has no effect because ORT_LIB_PATH isn't set");
	}

	#[cfg(not(feature = "download-binaries"))]
	let skip_reason = Some("the `download-binaries` feature is not enabled".to_string());
	#[cfg(feature = "download-binaries")]
	let skip_reason = self::download::skip_reason().map(|(var, value)| {
		fixes.push(format!("Allow downloading prebuilt binaries: unset {var}"));
		format!("not downloaded because {var}={value} is set")
	});
	if let Some(reason) = skip_reason {
		tried.push(format!("prebuilt binaries: {reason}"));
		// Defer the error to the linking step so `cargo check` still works when `default-features = false`.
		hints::defer_link_error(&hints::not_configured(&tried, &fixes));
		return;
	}

	#[cfg(feature = "download-binaries")]
	{
		log::debug!("Using prebuilt binaries");
		println!("cargo:rustc-cfg=pyke");

		use std::fs;

		let target = env::var("TARGET").unwrap();

		let dist = match download::resolve_dist() {
			Ok(dist) => dist,
			Err((feature_set, best_dists)) => {
				if cfg!(feature = "lax-feature-matching") {
					let Some(dist) = best_dists.first() else {
						// no binaries available for target
						return;
					};

					log::debug!("falling back to dist with features '{}' due to lax-feature-matching", dist.features_str());
					dist.clone()
				} else {
					if !best_dists.is_empty() {
						hints::defer_link_error(&download::describe_bad_features(&target, &feature_set, &best_dists));
					} // `resolve_dist` emits its own error when the target has no dists, so we don't need to do anything in that case

					return;
				}
			}
		};

		let Some(cache_dir) = internal::dirs::cache_dir() else {
			log::error!("could not find a folder to keep prebuilt binaries in\nSet ORT_CACHE_DIR to the absolute path of a folder that ort-sys can write to.");
			return;
		};
		let dfbin = cache_dir.join("dfbin");
		let mut bin_extract_dir = dfbin.join(&target).join(dist.hash);
		let mut in_cache = true;
		if !bin_extract_dir.exists() {
			let mut url = dist.url.to_string();
			let mut is_mirror = false;
			if let Some(mut mirror_base) = vars::get(vars::MIRROR)
				&& let Some(name) = url.split('/').next_back()
			{
				assert!(url.starts_with("http://") || url.starts_with("https://"));

				if mirror_base.ends_with('/') {
					mirror_base.pop();
				}
				url = format!("{mirror_base}/{name}");
				is_mirror = true;
			}

			let mut verified_reader = match download::fetch_file(&url, is_mirror) {
				Ok(reader) => download::VerifyReader::new(reader),
				Err(e) => {
					log::error!("{}", download::describe_failure(&url, is_mirror, &e));
					return;
				}
			};

			let mut bin = Vec::new();
			if let Err(e) = verified_reader.read_to_end(&mut bin) {
				log::error!("{}", download::describe_failure(&url, is_mirror, &error::Error::new(format!("the connection was interrupted: {e}"))));
				return;
			};
			let (calculated_hash, _) = verified_reader.finalize().expect("Failed to finalize read");
			if calculated_hash[..] != download::hex_str_to_bytes(dist.hash) {
				log::error!(
					"⚠️ the file downloaded from `{url}` is not the one ort-sys expected, so it will not be used ⚠️\nexpected SHA-256: {}\n     got SHA-256: {} ({} bytes)\n{}",
					dist.hash,
					download::bytes_to_hex_str(&calculated_hash),
					bin.len(),
					if is_mirror {
						concat!(
							"ORT_MIRROR has to serve the exact files for ort-sys ",
							env!("CARGO_PKG_VERSION"),
							". File names don't include a version, so use a separate folder for each version of `ort`."
						)
					} else {
						"A proxy, antivirus, or network login page may have replaced the file. Try again from a different network.\nIf this keeps happening, please report it to https://github.com/pykeio/ort/issues and contact@pyke.io."
					}
				);
				return;
			}

			let mut temp_extract_dir = bin_extract_dir
				.parent()
				.unwrap()
				.join(format!("tmp.{}_{}", self::internal::random_identifier(), dist.hash));
			if fs::create_dir_all(&temp_extract_dir).is_err() {
				temp_extract_dir = env::var("OUT_DIR").unwrap().into();
				bin_extract_dir = temp_extract_dir.clone();
				in_cache = false;
			}
			if let Err(e) = self::download::extract_tgz(&mut bin.as_slice(), &temp_extract_dir.canonicalize().expect("failed to canonicalize cache directory"))
			{
				log::error!(
					"could not extract the prebuilt binaries downloaded from `{url}`\ncause: {e}\nCheck that the disk isn't full. To extract somewhere else, set ORT_CACHE_DIR to the absolute path of a folder that ort-sys can write to."
				);
				return;
			}

			if in_cache {
				match fs::rename(&temp_extract_dir, &bin_extract_dir) {
					Ok(()) => {}
					Err(e) => {
						if bin_extract_dir.exists() {
							let _ = fs::remove_dir_all(temp_extract_dir);
						} else {
							log::error!("could not move the extracted binaries from `{}` to `{}`: {e}", temp_extract_dir.display(), bin_extract_dir.display());
						}
					}
				}
			}
		}

		if in_cache {
			download::cache::mark_used(&bin_extract_dir);
			download::cache::prune(&dfbin, &target, dist.hash);
		}

		static_link::static_link_prerequisites(BinariesSource::Pyke { feature_set: dist.features });

		#[cfg(feature = "copy-dylibs")]
		dynamic_link::copy_dylibs(&bin_extract_dir);

		println!("cargo:rerun-if-changed={}", bin_extract_dir.display());
		println!("cargo:rustc-link-search=native={}", bin_extract_dir.display());
		println!("cargo:rustc-link-lib=static=onnxruntime");
	}
}
