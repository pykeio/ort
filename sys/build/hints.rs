#![allow(dead_code)]

use std::{env, fs, path::Path};

use crate::vars;

pub const LINKING_URL: &str = "https://ort.pyke.io/setup/linking";
pub const NIX_URL: &str = "https://ort.pyke.io/setup/nix";
pub const COMPILING_URL: &str = "https://ort.pyke.io/troubleshooting/compiling";

pub fn cargo_toml(indent: &str, extra_features: &[&str]) -> String {
	let version = env!("CARGO_PKG_VERSION");
	format!(
		"{indent}[dependencies.ort]
{indent}version = \"{requirement}\"
{indent}default-features = false
{indent}features = [ {features} ]",
		requirement = if version.contains('-') { format!("={version}") } else { version.to_string() },
		features = ["std", "ndarray", "tracing"]
			.iter()
			.chain(extra_features)
			.map(|f| format!("\"{f}\""))
			.collect::<Vec<_>>()
			.join(", ")
	)
}

pub fn is_nix() -> bool {
	env::var_os("NIX_BUILD_TOP").is_some()
}

pub fn describe_bad_lib_path(var: &str, lib_dir: &Path) -> String {
	let mut lines = vec![format!("could not find a static build of ONNX Runtime in {var}=`{}`", lib_dir.display())];

	let is_windows = env::var("CARGO_CFG_TARGET_OS").is_ok_and(|os| os == "windows");
	let static_name = |name: &str| if is_windows { format!("{name}.lib") } else { format!("lib{name}.a") };

	if lib_dir.as_os_str().is_empty() {
		lines.push(format!("{var} is set, but empty; unset it, or set it to the folder that contains the library."));
	} else if lib_dir.is_file() {
		lines.push("This is a file; set it to the folder that contains the library instead.".to_string());
	} else if !lib_dir.exists() {
		lines.push("This folder does not exist.".to_string());
		if lib_dir.is_relative()
			&& let Ok(cwd) = env::current_dir()
		{
			lines.push(format!("The path is relative, and was looked up from `{}`; use an absolute path instead.", cwd.display()));
		}
	} else if let Some(dylib) = find_dylib(lib_dir) {
		if is_windows {
			lines.push(format!("It has a DLL (`{}`), but not the `onnxruntime.lib` file that is needed to link to it. Either:", dylib.display()));
			lines.push("- copy `onnxruntime.lib` from the same ONNX Runtime release to this folder".to_string());
		} else {
			lines.push(format!("It has a shared library (`{}`), but ort-sys links statically by default. Either:", dylib.display()));
			lines.push("- set ORT_PREFER_DYNAMIC_LINK=1 as well, to link to the shared library".to_string());
		}
		lines.push(format!(
			"- or unset {var}, enable the `load-dynamic` feature of `ort`, and set ORT_DYLIB_PATH=`{}` when running your program",
			lib_dir.join(&dylib).display()
		));
	} else if let Some(sub_dir) = ["lib", "lib64"]
		.into_iter()
		.map(|d| lib_dir.join(d))
		.find(|d| d.join(static_name("onnxruntime")).exists() || (!is_windows && find_dylib(d).is_some()))
	{
		lines.push(format!("Did you mean {var}=`{}`?", sub_dir.display()));
		if !is_windows && !sub_dir.join(static_name("onnxruntime")).exists() {
			lines.push("That folder has a shared library, so you'll also need to set ORT_PREFER_DYNAMIC_LINK=1.".to_string());
		}
	} else {
		let profiles = ["Release", "RelWithDebInfo", "MinSizeRel", "Debug"]
			.into_iter()
			.filter(|p| lib_dir.join(p).join(static_name("onnxruntime_common")).exists())
			.collect::<Vec<_>>();
		match vars::get(vars::SYSTEM_LIB_PROFILE) {
			Some(profile) if !profile.is_empty() && !profiles.contains(&profile.as_str()) && !profiles.is_empty() => {
				lines.push(format!("ORT_LIB_PROFILE is `{profile}`, but the profiles built here are: {}", profiles.join(", ")));
			}
			_ => {
				lines.push(format!(
					"ort-sys looked for `{}`, or `{}` and the other libraries from a full ONNX Runtime build.",
					static_name("onnxruntime"),
					static_name("onnxruntime_common")
				));
				lines.push("For a build made with ONNX Runtime's `build.sh`, use `<onnxruntime>/build/<OS>/<profile>`.".to_string());
			}
		}
	}

	lines.push(format!("See {LINKING_URL}"));
	lines.join("\n")
}

pub fn find_dylib(dir: &Path) -> Option<std::path::PathBuf> {
	["libonnxruntime.so", "libonnxruntime.dylib", "onnxruntime.dll"]
		.into_iter()
		.find(|name| dir.join(name).exists())
		.map(Into::into)
}

pub fn missing_dylib(dir: &Path) -> Option<&'static str> {
	let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
	let name = match target_os.as_str() {
		// windows needs an import library to link to a DLL
		"windows" => "onnxruntime.lib",
		"macos" | "ios" => "libonnxruntime.dylib",
		_ => "libonnxruntime.so"
	};
	(!dir.join(name).exists()).then_some(name)
}

pub fn defer_link_error(message: &str) {
	let message = message.replace('@', "(at)").replace('\0', "");
	let path = Path::new(&env::var("OUT_DIR").unwrap()).join("link_error.txt");
	if let Err(e) = fs::write(&path, format!("\n\n!!! {message}\n")) {
		crate::log::error!("could not write `{}`: {e}\n{message}", path.display());
		return;
	}
	println!("cargo:rustc-cfg=link_error");
}

pub fn not_configured(tried: &[String], fixes: &[String]) -> String {
	let mut text = String::from("`ort` could not link to ONNX Runtime, the native library it needs. I tried:\n");
	for reason in tried {
		text.push_str(&format!("- {reason}\n"));
	}

	text.push_str("\nTo fix, do one of the following:\n");
	let mut fixes = fixes.to_vec();
	if !cfg!(feature = "download-binaries") {
		fixes.push("Download prebuilt binaries: add these features to `ort` in Cargo.toml:\n     \"download-binaries\", \"tls-native\"".to_string());
	}
	fixes.push(
		"Link to a copy you already have: set the environment variable\n     ORT_LIB_PATH=/absolute/path/to/folder/with/library\n   and, if it's a shared library (.so/.dylib/.dll), also\n     ORT_PREFER_DYNAMIC_LINK=1".to_string()
	);
	fixes.push(
		"Load a shared library when your program starts: enable the\n   `load-dynamic` feature of `ort`, then run the program with\n     ORT_DYLIB_PATH=/path/to/libonnxruntime.so".to_string()
	);
	fixes.push("If you use another backend (ort-tract, ort-candle, ort-web):\n   enable the `alternative-backend` feature of `ort`".to_string());
	for (i, fix) in fixes.iter().enumerate() {
		text.push_str(&format!("{}. {fix}\n", i + 1));
	}

	text.push_str(&format!("\nGuide: {LINKING_URL}\nNix: {NIX_URL}\n"));
	text
}
