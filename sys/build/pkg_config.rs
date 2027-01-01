use pkg_config::{Config, Error};

use crate::{hints, log};

#[path = "../src/version.rs"]
mod version;
use self::version::ORT_API_VERSION;

const MIN_SUPPORTED_VERSION: u32 = 23;

pub struct Failure {
	pub reason: String,
	pub fix: Option<String>
}

pub fn attempt() -> Result<(), Failure> {
	match Config::new().probe("libonnxruntime") {
		Ok(lib) => {
			let got_minor = lib.version.split('.').nth(1).and_then(|v| v.parse::<u32>().ok()).unwrap_or_else(|| {
				panic!("`pkg-config` returned an invalid version for `libonnxruntime`: '{}'", lib.version);
			});
			if got_minor < ORT_API_VERSION {
				return Err(too_old(&lib.version, got_minor));
			}

			// Setting the link paths
			for path in lib.link_paths {
				println!("cargo:rustc-link-search=native={}", path.display());
			}

			// Setting the libraries to link against
			for lib in lib.libs {
				println!("cargo:rustc-link-lib={}", lib);
			}

			log::debug!("Using `libonnxruntime` as configured by `pkg-config`.");
			Ok(())
		}
		Err(e) => Err(not_found(e))
	}
}

fn too_old(version: &str, got_minor: u32) -> Failure {
	let reason = format!("pkg-config found ONNX Runtime {version}, but `api-{ORT_API_VERSION}` needs 1.{ORT_API_VERSION}+");
	let fix = if got_minor >= MIN_SUPPORTED_VERSION {
		let api_feature = format!("api-{got_minor}");
		format!(
			"Use ONNX Runtime {version} from pkg-config: replace `api-{ORT_API_VERSION}` (a default\n   feature of `ort`) with `{api_feature}` in Cargo.toml,\n   keeping any other features you need:\n{}\n   If the error persists, another crate enables `api-{ORT_API_VERSION}`. Find it with:\n     cargo tree -e features -i ort-sys",
			hints::cargo_toml("     ", &["pkg-config", &api_feature])
		)
	} else {
		format!("Upgrade the ONNX Runtime package that pkg-config finds: `ort`\n   supports 1.{MIN_SUPPORTED_VERSION} and newer")
	};
	Failure { reason, fix: Some(fix) }
}

fn not_found(error: Error) -> Failure {
	match error {
		Error::EnvNoPkgConfig(var) => Failure {
			reason: format!("pkg-config: disabled because {var} is set"),
			fix: None
		},
		Error::CrossCompilation => Failure {
			reason: "pkg-config: not used when cross-compiling, unless configured for it".to_string(),
			fix: Some("Set PKG_CONFIG_ALLOW_CROSS=1, and point PKG_CONFIG_PATH to a folder\n   with a libonnxruntime.pc for the target platform".to_string())
		},
		Error::Command { cause, .. } => Failure {
			reason: format!("pkg-config: could not run the `pkg-config` program: {cause}"),
			fix: Some("Install pkg-config, plus an ONNX Runtime package that has a\n   libonnxruntime.pc file".to_string())
		},
		_ => Failure {
			reason: "pkg-config: no package named `libonnxruntime` known".to_string(),
			fix: Some(
				"Install an ONNX Runtime package that has a libonnxruntime.pc file, or\n   add the folder that contains that file to PKG_CONFIG_PATH"
					.to_string()
			)
		}
	}
}
