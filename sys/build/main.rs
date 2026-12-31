#[cfg(feature = "download-binaries")]
use std::io::Read;
use std::{env, path::PathBuf};

#[cfg(feature = "download-binaries")]
mod download;
mod dynamic_link;
#[cfg(feature = "download-binaries")]
mod error;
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
	println!("cargo:rustc-check-cfg=cfg(link_error_generic)");
	println!("cargo:rustc-check-cfg=cfg(link_error_bad_dist_features)");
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

	#[cfg(feature = "pkg-config")]
	if self::pkg_config::attempt() {
		// linking with `pkg-config` was successful, no need to do anything
		return;
	}

	// Try to link to iOS frameworks first since this process is very different from normal static linking.
	if self::static_link::link_ios_frameworks() {
		self::static_link::static_link_prerequisites(BinariesSource::UserProvided);
		return;
	}

	if let Some(lib_dir) = vars::get_any(vars::SYSTEM_LIB_PATH) {
		let lib_dir = PathBuf::from(lib_dir);
		if dynamic_link::prefer_dynamic_linking() {
			println!("cargo:rustc-link-lib=onnxruntime");
			println!("cargo:rustc-link-search=native={}", lib_dir.display());
			#[cfg(feature = "copy-dylibs")]
			dynamic_link::copy_dylibs(&lib_dir);
			return;
		}

		if !self::static_link::static_link(&lib_dir) {
			log::error!(
				"ort-sys could not link to the ONNX Runtime build in `{}`
note: rerun the build with `cargo build -vv | grep ort-sys` to see debug messages",
				lib_dir.display()
			);
		} else {
			self::static_link::static_link_prerequisites(BinariesSource::UserProvided);
		}

		return;
	}

	#[cfg(not(feature = "download-binaries"))]
	let should_skip = true;
	#[cfg(feature = "download-binaries")]
	let should_skip = self::download::should_skip();
	if should_skip {
		// Defer the error to the linking step so `cargo check` still works when `default-features = false`.
		println!("cargo:rustc-cfg=link_error_generic");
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
						println!("cargo:rustc-cfg=link_error_bad_dist_features");
						println!("cargo:rustc-env=ORT_FEATURE_SET={feature_set}");
						println!(
							"cargo:rustc-env=ORT_AVAILABLE_DISTS=\t{}",
							best_dists
								.into_iter()
								.enumerate()
								.map(|(i, c)| format!("'{}'{}", c.features_str(), if i == 0 { " (*)" } else { "" }))
								.collect::<Vec<String>>()
								.join("; ")
						);
					} // `resolve_dist` emits its own error when the target has no dists, so we don't need to do anything in that case

					return;
				}
			}
		};

		let dfbin = internal::dirs::cache_dir().expect("could not determine cache directory").join("dfbin");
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
					log::error!("ort-sys failed to download prebuilt binaries from `{}`: {e}", &url);
					return;
				}
			};

			let mut bin = Vec::new();
			if let Err(e) = verified_reader.read_to_end(&mut bin) {
				log::error!("ort-sys failed to download prebuilt binaries from `{}`: {e}", dist.url);
				return;
			};
			let (calculated_hash, _) = verified_reader.finalize().expect("Failed to finalize read");
			if calculated_hash[..] != download::hex_str_to_bytes(dist.hash) {
				log::error!(
					r"⚠️ The hash of the file downloaded from `{}` does not match the expected hash. ⚠️ -- Got {}, expected {}{}",
					dist.url,
					download::bytes_to_hex_str(&calculated_hash),
					dist.hash,
					if !is_mirror {
						"\nnote: if you're using a proxy, make sure it's not doing something weird. Otherwise, report this incident to https://github.com/pykeio/ort/issues & email contact@pyke.io."
					} else {
						""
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
				log::error!("extraction of prebuilt binaries downloaded from `{}` failed: {e}", dist.url);
				return;
			}

			if in_cache {
				match fs::rename(&temp_extract_dir, &bin_extract_dir) {
					Ok(()) => {}
					Err(e) => {
						if bin_extract_dir.exists() {
							let _ = fs::remove_dir_all(temp_extract_dir);
						} else {
							log::error!("failed to finalize extraction of downloaded binaries: {e}");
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
