use std::{
	env, fs,
	path::{Path, PathBuf}
};

use crate::{hints, log, vars};

pub fn prefer_dynamic_linking() -> bool {
	match vars::get(vars::PREFER_DYNAMIC_LINK) {
		Some(val) => val == "1" || val.to_lowercase() == "true",
		None => false
	}
}

pub fn link(var: &str, lib_dir: &Path) {
	if let Some(problem) = hints::describe_bad_dylib_path(var, lib_dir) {
		// run again when the user fixes it
		println!("cargo:rerun-if-changed={}", lib_dir.display());

		if cfg!(feature = "copy-dylibs") && fs::read_dir(lib_dir).is_err() {
			log::error!("{}", problem.message);
			return;
		}

		if problem.has_unusable_library && !maybe_found_elsewhere() {
			hints::defer_link_error(&problem.message);
			return;
		}

		// the linker might find it elsewhere
		log::warning!("{}", problem.message);
	}

	println!("cargo:rustc-link-lib=onnxruntime");
	println!("cargo:rustc-link-search=native={}", lib_dir.display());
	#[cfg(feature = "copy-dylibs")]
	copy_dylibs(lib_dir);
}

fn maybe_found_elsewhere() -> bool {
	let (host, target) = (env::var("HOST").unwrap_or_default(), env::var("TARGET").unwrap_or_default());
	if host != target || target.contains("windows") {
		// cross compile/VS are a mess
		return true;
	}

	if env::var_os("RUSTC_LINKER").is_some()
		|| env::var("CARGO_ENCODED_RUSTFLAGS").is_ok_and(|flags| flags.contains("-L"))
		|| env::vars_os().any(|(var, _)| var.to_string_lossy().starts_with("NIX_"))
	{
		// could add search paths of their own
		return true;
	}

	let mut dirs = ["/usr/local/lib", "/usr/local/lib64", "/usr/lib", "/usr/lib64", "/lib", "/lib64"]
		.map(PathBuf::from)
		.to_vec();
	// debian/ubuntu have a folder for each platform like `x86_64-linux-gnu`
	let multiarch = target.replace("-unknown-", "-");
	dirs.extend(["/usr/local/lib", "/usr/lib", "/lib"].map(|dir| Path::new(dir).join(&multiarch)));
	if let Some(library_path) = vars::get("LIBRARY_PATH") {
		dirs.extend(env::split_paths(&library_path));
	}
	dirs.iter().any(|dir| hints::linkable_dylib(dir).is_some())
}

#[cfg(feature = "copy-dylibs")]
pub fn copy_dylibs(lib_dir: &Path) {
	if let Err(e) = fs::read_dir(lib_dir) {
		log::error!("could not list the files in `{}`: {e}\nSee {}", lib_dir.display(), hints::LINKING_URL);
		return;
	}

	// we need to place the dlls next to the executable so they can be properly loaded by windows
	let target_dir = vars::target_dir();
	for out_dir in [target_dir.to_path_buf(), target_dir.join("examples"), target_dir.join("deps")] {
		#[cfg(windows)]
		let mut copy_fallback = false;
		#[cfg(not(windows))]
		let copy_fallback = false;

		let lib_files = fs::read_dir(lib_dir).unwrap_or_else(|_| panic!("Failed to read contents of `{}` (does it exist?)", lib_dir.display()));
		for lib_file in lib_files.filter(|e| {
			e.as_ref().ok().is_some_and(|e| {
				e.file_type().is_ok_and(|e| !e.is_dir()) && [".dll", ".so", ".dylib"].into_iter().any(|v| e.path().to_string_lossy().contains(v))
			})
		}) {
			let lib_file = lib_file.unwrap();
			let lib_path = lib_file.path();
			let lib_name = lib_path.file_name().unwrap();
			let out_path = out_dir.join(lib_name);
			if out_path.is_symlink() {
				fs::remove_file(&out_path).unwrap();
			}

			// recent rust versions no longer use the deps folder
			if out_dir.exists() {
				if !out_path.exists() {
					#[cfg(windows)]
					if std::os::windows::fs::symlink_file(&lib_path, &out_path).is_err() {
						copy_fallback = true;
						fs::copy(&lib_path, &out_path).unwrap();
					}
					#[cfg(unix)]
					std::os::unix::fs::symlink(&lib_path, &out_path).unwrap();
				}

				if !copy_fallback {
					println!("cargo:rerun-if-changed={}", out_path.to_str().unwrap());
				}
			}
		}

		// If we had to fallback to copying files on Windows, break early to avoid copying to 3 different directories
		if copy_fallback {
			log::warning!(
				"had to copy dylibs because Windows Developer Mode is not enabled, or the cache dir is on a different drive. examples & tests will not be able to access the dylibs"
			);
			break;
		}
	}
}
