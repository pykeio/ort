use std::{env, path::Path};

use crate::{
	log,
	vars::{self}
};

fn search_and_link_frameworks(var: &str, xcfwk_dir: &str, sub_dirs: &[&str]) -> bool {
	let xcfwk_dir = Path::new(xcfwk_dir);
	let Some(sub_dir) = sub_dirs.iter().find(|dir| xcfwk_dir.join(dir).join("onnxruntime.framework").exists()) else {
		log::warning!(
			"ignoring {var}=`{}`, because it does not contain `{}/onnxruntime.framework`\nSet it to the absolute path of the `onnxruntime.xcframework` folder.",
			xcfwk_dir.display(),
			sub_dirs.join("/onnxruntime.framework` or `")
		);
		return false;
	};
	let fwk_dir = xcfwk_dir.join(sub_dir);
	println!("cargo:rustc-link-search=framework={}", fwk_dir.display());
	println!("cargo:rustc-link-lib=framework=onnxruntime");

	log::debug!("successfully linked framework from {}", fwk_dir.display());

	let Some(ext_xcfwk_dir) = vars::get_any(vars::IOS_ONNX_EXT_XCFWK_PATH) else {
		// If ext is not set, skip linking
		return true;
	};

	let ext_fwk_dir = Path::new(&ext_xcfwk_dir).join(sub_dir);
	if !ext_fwk_dir.exists() {
		// Extension framework directory not found, don't add search path at all
		return true;
	}
	println!("cargo:rustc-link-search=framework={}", ext_fwk_dir.display());

	// Link extensions framework if found
	if ext_fwk_dir.join("onnxruntime_extensions.framework").exists() {
		println!("cargo:rustc-link-lib=framework=onnxruntime_extensions");
	}

	true
}

pub fn link_ios_frameworks() -> bool {
	let Ok(target) = env::var("TARGET") else {
		return false;
	};

	let Some((var, xcfwk_dir)) = vars::get_any_named(vars::IOS_ONNX_XCFWK_PATH) else {
		return false;
	};

	// XCFramework for onnxruntime only has support for ios, ios-sim and macos.
	// Here we only care about ios target triples
	match &*target {
		"aarch64-apple-ios" => search_and_link_frameworks(var, &xcfwk_dir, &["ios-arm64"]),
		"aarch64-apple-ios-sim" => {
			// Legacy xcode builds will have ios-arm64_x86_64-simulator and newer ones will use ios-arm64-simulator
			search_and_link_frameworks(var, &xcfwk_dir, &["ios-arm64_x86_64-simulator", "ios-arm64-simulator"])
		}
		_ => {
			if target.contains("apple") {
				log::warning!("ignoring {var}: it's only used for `aarch64-apple-ios` and `aarch64-apple-ios-sim`, and this is a build for `{target}`");
			}
			false
		}
	}
}
