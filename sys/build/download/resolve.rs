use std::{cmp::Reverse, collections::HashSet, env, process::Command};

use crate::{
	hints::{COMPILING_URL, LINKING_URL},
	log, vars
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Distribution {
	pub features: HashSet<&'static str>,
	pub url: &'static str,
	pub hash: &'static str
}

impl Distribution {
	pub fn features_str(&self) -> String {
		features_str(&self.features)
	}
}

fn dist_table() -> impl Iterator<Item = Vec<&'static str>> {
	include_str!("dist.tsv")
		.split('\n')
		.skip(1)
		.filter(|c| !c.is_empty() && !c.starts_with('#'))
		.map(|c| c.split('\t').collect::<Vec<_>>())
}

pub fn dist_hashes() -> HashSet<&'static str> {
	dist_table().map(|c| c[3]).collect()
}

fn dists_for_target(target: &str) -> impl Iterator<Item = Distribution> {
	dist_table().filter(move |c| c[0] == target).map(|c| Distribution {
		features: if c[1] == "none" { HashSet::new() } else { c[1].split(',').collect() },
		url: c[2],
		hash: c[3]
	})
}

fn describe_unsupported_target(target: &str) -> String {
	let mut available = dist_table().map(|c| c[0]).collect::<Vec<_>>();
	available.dedup();

	let fix = if target.starts_with("wasm32") && target.ends_with("unknown-unknown") {
		"Normal ONNX Runtime can't be linked on this target. Use the `ort-web` crate and the `alternative-backend` feature of `ort`; see https://ort.pyke.io/backends/web"
	} else {
		"Do one of the following:\n\
		- compile ONNX Runtime from source, and set ORT_LIB_PATH to its build folder\n\
		- load a shared library when your program starts: enable the `load-dynamic` feature of `ort`\n\
		- use a backend written in Rust, like `ort-tract`: see https://ort.pyke.io/backends"
	};
	format!("there are no prebuilt ONNX Runtime binaries for `{target}`, only for:\n{}\n{fix}\nSee {LINKING_URL}", available.join(", "))
}

pub fn describe_bad_features(target: &str, requested: &HashSet<&'static str>, best_dists: &[Distribution]) -> String {
	let mut text =
		format!("There is no prebuilt ONNX Runtime with all requested features.\n\nTarget: {target}\nRequested: {}\nAvailable:\n", features_str(requested));
	for dist in best_dists {
		text.push_str(&format!("- {}\n", dist.features_str()));
	}

	let mut never_available = requested
		.iter()
		.copied()
		.filter(|f| !best_dists.iter().any(|d| d.features.contains(f)))
		.collect::<Vec<_>>();
	never_available.sort();
	if !never_available.is_empty() {
		text.push_str(&format!("Not in any build for this target: {}\n", never_available.join(", ")));
	}
	if never_available.contains(&"cuda12") {
		text.push_str("(cuda12 was chosen by ORT_CUDA_VERSION=12)\n");
	}

	text.push_str(&format!(
		"\nTo fix this, do one of the following:\n\
		1. Remove features of `ort` that you don't need on this target. If you\n   need them on another platform, enable them only there:\n     \
		[target.'cfg(windows)'.dependencies]\n     ort = {{ version = \"...\", features = [ \"directml\" ] }}\n\
		2. Enable the `lax-feature-matching` feature of `ort` to use the closest\n   build ({}).\n   Missing execution providers won't be usable.\n\
		3. Compile ONNX Runtime with these features, and set ORT_LIB_PATH.\n\nGuide: {LINKING_URL}\nMore help: {COMPILING_URL}\n",
		best_dists[0].features_str()
	));
	text
}

fn features_str(set: &HashSet<&'static str>) -> String {
	if !set.is_empty() {
		let mut set = set.iter().copied().collect::<Vec<_>>();
		set.sort();
		set.join(", ")
	} else {
		"(no features)".to_string()
	}
}

macro_rules! add_features {
	($set:ident <- [$($flag:literal),+]) => {
		$(
			#[cfg(feature = $flag)]
			$set.insert($flag);
		)+
	};
}

pub fn resolve_dist() -> Result<Distribution, (HashSet<&'static str>, Vec<Distribution>)> {
	let target = env::var("TARGET").unwrap().to_string();

	let mut feature_set = HashSet::new();
	add_features!(feature_set <- [
		"training",
		// CUDA has its own handling below
		"tensorrt", "openvino", "onednn", "directml", "nnapi", "coreml", "xnnpack", "rocm", "acl", "armnn", "tvm", "migraphx",
		"rknpu", "vitis", "cann", "qnn", "webgpu", "azure", "nvrtx", "vsinpu"
	]);

	if cfg!(any(feature = "cuda", feature = "tensorrt")) {
		let cuda_feature = match vars::get(vars::CUDA_VERSION).as_deref() {
			Some("12") => "cuda12",
			Some("13") => "cuda13",
			_ => {
				if let Some(cuda_home) = vars::get("CUDA_HOME")
					&& (cuda_home.contains("v13.") || cuda_home.contains("-13."))
				{
					log::debug!("detected CUDA 13 from CUDA_HOME");
					// People often have CUDA_HOME set to the CUDA dir.
					// On Windows this is usually C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1
					// On Linux this is usually /usr/local/cuda-13.1
					// so detecting v13. or -13. in the path usually works
					"cuda13"
				} else if let Some(ver) = vars::get("NV_CUDA_CUDART_VERSION")
					&& ver.starts_with("13.")
				{
					log::debug!("detected CUDA 13 from NV_CUDA_CUDART_VERSION");
					// Set by NVIDIA docker images (both devel & runtime)
					"cuda13"
				} else if let Ok(output) = Command::new("nvcc").arg("--version").output()
					&& let Ok(stdout) = str::from_utf8(&output.stdout)
					&& stdout.contains("Build cuda_13")
				{
					log::debug!("detected CUDA 13 from nvcc");
					"cuda13"
				} else {
					log::debug!("couldn't determine CUDA version, guessing 13");
					"cuda13" // "fallback" to the lowest version we ship (we only ship 13 for now)
				}
			}
		};
		feature_set.insert(cuda_feature);
	}

	log::debug!("looking for prebuilt binaries matching feature set: {}", features_str(&feature_set));

	let mut candidates: Vec<_> = dists_for_target(&target)
		.map(|c| {
			let common_features = c.features.intersection(&feature_set).count();
			(c, common_features)
		})
		.collect();
	if candidates.is_empty() {
		log::error!("{}", describe_unsupported_target(&target));
		return Err((feature_set, Vec::new()));
	}
	// sort by best matches in descending order
	candidates.sort_by_key(|c| Reverse(c.1));

	let Some((best_dist, best_features)) = candidates
		.iter()
		// ideally find a build that matches our feature set exactly
		.find(|x| x.0.features.symmetric_difference(&feature_set).count() == 0)
		.or_else(|| candidates.first())
	else {
		unreachable!(); // we return on is_empty earlier
	};

	if *best_features == feature_set.len() {
		// perfect, we have all the features we need
		Ok(best_dist.clone())
	} else {
		Err((feature_set, candidates.into_iter().map(|(d, _)| d).collect()))
	}
}
