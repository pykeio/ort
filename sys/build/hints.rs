#![allow(dead_code)]

use std::{env, fs, io::Read, path::Path};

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

	if let Some(reason) = describe_not_a_folder(var, lib_dir) {
		lines.extend(reason);
	} else if let Some(dylib) = find_dylib(lib_dir)
		&& let Some(built_for) = describe_other_platform(&lib_dir.join(&dylib))
	{
		lines.push(format!("It has a shared library (`{dylib}`), but for a different platform: {built_for}"));
	} else if let Some(dylib) = find_dylib(lib_dir) {
		if is_windows {
			lines.push(format!("It has a DLL (`{dylib}`), but not the `onnxruntime.lib` file that is needed to link to it. Either:"));
			lines.push("- copy `onnxruntime.lib` from the same ONNX Runtime release to this folder".to_string());
		} else {
			lines.push(format!("It has a shared library (`{dylib}`), but ort-sys links statically by default. Either:"));
			lines.push("- set ORT_PREFER_DYNAMIC_LINK=1 as well, to link to the shared library".to_string());
			if linkable_dylib(lib_dir).is_none() && is_for_target_os(&dylib) {
				lines.extend(describe_links(lib_dir, &dylib).into_iter().map(|line| format!("  {line}")));
			}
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

fn describe_not_a_folder(var: &str, lib_dir: &Path) -> Option<Vec<String>> {
	let mut lines = Vec::new();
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
	} else {
		return None;
	}
	Some(lines)
}

pub struct DylibProblem {
	pub message: String,
	pub has_unusable_library: bool
}

pub fn describe_bad_dylib_path(var: &str, lib_dir: &Path) -> Option<DylibProblem> {
	let mut lines = vec![format!("Could not find a shared library of ONNX Runtime to link to in {var}=`{}`", lib_dir.display())];
	let mut has_unusable_library = true;

	let target = env::var("TARGET").unwrap_or_default();
	let link_name = link_names()[0];
	if let Some(reason) = describe_not_a_folder(var, lib_dir) {
		lines.extend(reason);
		has_unusable_library = lib_dir.is_file();
	} else if let Some(name) = linkable_dylib(lib_dir) {
		let built_for = describe_other_platform(&lib_dir.join(name))?;
		lines.push(format!("`{name}` was built for {built_for}, but this build is for `{target}`"));
	} else if let Some(dylib) = find_dylib(lib_dir) {
		if target_os() == "windows" && is_for_target_os(&dylib) {
			lines.push(format!("The path has a DLL (`{dylib}`), but not the `{link_name}` file that is needed to link to it"));
			lines.push(format!("Copy `{link_name}` from the same ONNX Runtime release to this folder"));
		} else if let Some(built_for) = describe_other_platform(&lib_dir.join(&dylib)) {
			lines.push(format!("`{dylib}` was built for {built_for}, but this build is for `{target}`"));
		} else {
			lines.push(format!("It has a shared library, but its name is versioned: `{dylib}`"));
			lines.extend(describe_links(lib_dir, &dylib));
		}
	} else if let Some(sub_dir) = ["lib", "lib64"]
		.into_iter()
		.map(|d| lib_dir.join(d))
		.find(|d| linkable_dylib(d).is_some())
	{
		lines.push(format!("Did you mean {var}=`{}`?", sub_dir.display()));
	} else {
		lines.push(format!("There is no `{link_name}` in this folder, so linking will probably fail."));
		has_unusable_library = false;
	}

	lines.push(format!("See {LINKING_URL}#compile-time-dynamic-linking"));
	Some(DylibProblem {
		message: lines.join("\n"),
		has_unusable_library
	})
}

fn target_os() -> String {
	env::var("CARGO_CFG_TARGET_OS").unwrap_or_default()
}

fn is_apple() -> bool {
	env::var("CARGO_CFG_TARGET_VENDOR").is_ok_and(|vendor| vendor == "apple")
}

fn link_names() -> &'static [&'static str] {
	match target_os().as_str() {
		"windows" => {
			if env::var("CARGO_CFG_TARGET_ENV").is_ok_and(|env| env == "gnu") {
				// apparently mingw can link directly
				&["onnxruntime.lib", "libonnxruntime.dll.a", "onnxruntime.dll.a", "libonnxruntime.a", "onnxruntime.dll"]
			} else {
				&["onnxruntime.lib"]
			}
		}
		_ if is_apple() => &["libonnxruntime.dylib", "libonnxruntime.tbd", "libonnxruntime.a"],
		_ => &["libonnxruntime.so", "libonnxruntime.a"]
	}
}

pub fn linkable_dylib(dir: &Path) -> Option<&'static str> {
	link_names().iter().copied().find(|name| dir.join(name).exists())
}

pub fn find_dylib(dir: &Path) -> Option<String> {
	if let Some(name) = ["libonnxruntime.so", "libonnxruntime.dylib", "onnxruntime.dll"]
		.into_iter()
		.find(|name| dir.join(name).exists())
	{
		return Some(name.to_string());
	}

	let is_version = |version: &str| !version.is_empty() && version.bytes().all(|b| b.is_ascii_digit() || b == b'.');
	fs::read_dir(dir)
		.ok()?
		.flatten()
		.filter(|entry| entry.path().is_file())
		.filter_map(|entry| entry.file_name().into_string().ok())
		.filter(|name| {
			name.strip_prefix("libonnxruntime.so.")
				.or_else(|| name.strip_prefix("libonnxruntime.")?.strip_suffix(".dylib"))
				.is_some_and(is_version)
		})
		// prefer libonnxruntime.so.1 over libonnxruntime.so.1.32.0
		.min_by_key(|name| (name.len(), name.clone()))
}

fn is_for_target_os(dylib: &str) -> bool {
	if dylib.ends_with(".dll") {
		target_os() == "windows"
	} else if dylib.ends_with(".dylib") {
		is_apple()
	} else {
		target_os() != "windows" && !is_apple()
	}
}

fn describe_links(lib_dir: &Path, dylib: &str) -> Vec<String> {
	let link_name = link_names()[0];
	let mut lines = vec![
		format!("Linking needs the name `{link_name}`, so create a link:"),
		format!("  $ ln -s {dylib} {}", lib_dir.join(link_name).display()),
	];
	let runtime_name = if is_apple() { "libonnxruntime.1.dylib" } else { "libonnxruntime.so.1" };
	if target_os() != "android" && !lib_dir.join(runtime_name).exists() {
		lines.push(format!("Your program looks for the name `{runtime_name}` when it starts, so create that too:"));
		lines.push(format!("  $ ln -s {dylib} {}", lib_dir.join(runtime_name).display()));
	}
	lines
}

fn describe_other_platform(dylib: &Path) -> Option<String> {
	let mut header = Vec::new();
	fs::File::open(dylib).ok()?.take(4096).read_to_end(&mut header).ok()?;
	let u32_at = |offset: usize| header.get(offset..offset + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()));
	let mach_arch = |cpu_type: u32| match cpu_type {
		0x0100_0007 => Some("x86_64"),
		0x0100_000c => Some("aarch64"),
		_ => None
	};

	let (os, archs) = match header.get(..4)? {
		b"MZ\x90\0" => ("Windows", Vec::new()),
		b"\x7fELF" if header.get(5) == Some(&1) => (
			"Linux or Android",
			vec![match u32_at(16)? >> 16 {
				3 => "x86",
				40 => "arm",
				62 => "x86_64",
				183 => "aarch64",
				243 => "riscv64", // my beloved
				_ => return None
			}]
		),
		b"\xcf\xfa\xed\xfe" => ("macOS or iOS", vec![mach_arch(u32_at(4)?)?]),
		b"\xca\xfe\xba\xbe" => {
			(
				"macOS or iOS",
				// universal binary headers are big endian
				(0..(u32_at(4)?.swap_bytes() as usize).min(8))
					.map(|i| mach_arch(u32_at(8 + i * 20)?.swap_bytes()))
					.collect::<Option<Vec<_>>>()?
			)
		}
		_ => return None
	};

	let is_same_os = match os {
		"Windows" => target_os() == "windows",
		"macOS or iOS" => is_apple(),
		_ => target_os() != "windows" && !is_apple()
	};
	let target_arch = env::var("CARGO_CFG_TARGET_ARCH").ok()?;
	if is_same_os && (archs.is_empty() || archs.contains(&target_arch.as_str())) {
		return None;
	}
	Some(if archs.is_empty() { os.to_string() } else { format!("{} ({os})", archs.join(" and ")) })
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
