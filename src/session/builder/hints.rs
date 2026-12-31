use alloc::format;
#[cfg(feature = "std")]
use std::{fs::File, io::Read, path::Path};

use crate::error::{Error, ErrorCode};

pub(crate) enum ModelSource<'m> {
	#[cfg(feature = "std")]
	File(&'m Path),
	Memory(&'m [u8]),
	Editor,
	Unknown
}

const NEEDS_EXPORT: &str = "Models in other formats must be exported to ONNX first; see https://ort.pyke.io/guides/export";

fn identify(bytes: &[u8]) -> Option<&'static str> {
	if bytes.is_empty() {
		return Some("The model is empty (0 bytes).");
	}
	if bytes.starts_with(b"version https://git-lfs") {
		return Some("This is a Git LFS pointer, not the actual model. Run `git lfs pull` in the model's repository to download it.");
	}
	if bytes.trim_ascii_start().starts_with(b"<") {
		return Some("This looks like an HTML or XML page, not a model. The download may have failed or required a login.");
	}
	if bytes.starts_with(b"PK\x03\x04") {
		return Some("This is a ZIP archive or a PyTorch checkpoint (`.pt`, `.pth`), not an ONNX model.");
	}
	if bytes.starts_with(b"GGUF") {
		return Some("This is a GGUF model, not an ONNX model.");
	}
	if bytes.starts_with(b"\x89HDF") {
		return Some("This is an HDF5 file, such as a Keras model (`.h5`), not an ONNX model.");
	}
	if bytes.get(4..8) == Some(b"TFL3") {
		return Some("This is a TensorFlow Lite model, not an ONNX model.");
	}
	if bytes.get(8..10) == Some(b"{\"") && bytes[4..8] == [0; 4] {
		return Some("This is a `.safetensors` weights file, not an ONNX model.");
	}
	None
}

#[cfg(feature = "std")]
fn read_prefix(path: &Path) -> Option<([u8; 64], usize)> {
	let mut prefix = [0; 64];
	let mut len = 0;
	let mut file = File::open(path).ok()?;
	while len < prefix.len() {
		match file.read(&mut prefix[len..]).ok()? {
			0 => break,
			n => len += n
		}
	}
	Some((prefix, len))
}

#[cold]
pub(crate) fn explain_load_error(err: Error, source: ModelSource<'_>) -> Error {
	let message = err.message().trim_end();
	let has = |needle: &str| message.contains(needle);

	let hint = if err.code() == ErrorCode::InvalidProtobuf || has("No graph was found in the protobuf") || has("ORT model verification failed") {
		let identified = match source {
			#[cfg(feature = "std")]
			ModelSource::File(path) => read_prefix(path).and_then(|(prefix, len)| identify(&prefix[..len])),
			ModelSource::Memory(bytes) => identify(bytes),
			_ => None
		};
		match identified {
			Some(identified) if identified.contains("ONNX model") => format!("{identified} {NEEDS_EXPORT}"),
			Some(identified) => identified.into(),
			None => format!("This isn't a complete ONNX model. It may be truncated or corrupted, or in another format. {NEEDS_EXPORT}")
		}
	} else if has("Unsupported model IR version") {
		"The model was saved by a newer version of the `onnx` package than this version of ONNX Runtime supports. Use a newer version of ONNX Runtime, or save the model with a lower `ir_version`.".into()
	} else if has("is under development and support for this is limited") {
		"The model uses a newer opset than this version of ONNX Runtime supports. Use a newer version of ONNX Runtime, or export the model again with a lower opset version.".into()
	} else if has("External data path") || has("not found from the table user provided") {
		match source {
			ModelSource::Memory(_) => "This model stores its weights in separate files, which can't be found when it's loaded from memory. Provide the contents of each file using `SessionBuilder::with_external_initializer_file_in_memory`, with the names the model expects.".into(),
			ModelSource::Unknown => "This model stores its weights in separate files. If you're loading it from a file, they must be in the same directory as the model, with the same names that they had when it was exported. If you're loading it from memory, provide their contents using `SessionBuilder::with_external_initializer_file_in_memory`.".into(),
			_ => "This model stores its weights in separate files. They must be in the same directory as the model, with the same names that they had when it was exported.".into()
		}
	} else if has("is not a registered function/op") || has("No Op registered for") || has("No opset import for domain") {
		match source {
			ModelSource::Editor => "The operator doesn't exist, or the model is missing the opset that it's in. Custom operators can't be used with `SessionBuilder::commit_from_model`.".into(),
			_ => "The model uses an operator that this version of ONNX Runtime doesn't include. If it's a custom operator, register it using `SessionBuilder::with_operators` or `SessionBuilder::with_operator_library` before loading the model.".into()
		}
	} else if has("Could not find an implementation for") {
		"None of the session's execution providers support this operator with the data types that the model uses. Try another execution provider, or export the model with another data type (such as `f32` instead of `f16`).".into()
	} else if has("compatible with any execution provider added to the session") {
		"The model was compiled for an execution provider that this session doesn't use. Register that execution provider, or load the original uncompiled model instead."
			.into()
	} else {
		return err;
	};
	Error::new_with_code(err.code(), format!("{message}\n{hint}"))
}

#[cfg(all(test, feature = "std", not(all(target_family = "wasm", target_os = "unknown"))))]
mod tests {
	use std::{env, fs, process};

	use crate::{ErrorCode, Result, session::Session};

	fn load_error(bytes: &[u8]) -> Result<crate::Error> {
		Ok(Session::builder()?.commit_from_memory(bytes).expect_err("model should be invalid"))
	}

	#[test]
	fn test_explain_not_a_model() -> Result<()> {
		let lfs = b"version https://git-lfs.github.com/spec/v1\noid sha256:5b96e08d5b886c0e54e463f1dbd57ea7bd7ed621ddec1c951ada04888d46db41\nsize 1738\n";
		for (bytes, expected) in [
			(&lfs[..], "Git LFS pointer"),
			(b"", "empty"),
			(b"<!doctype html><html><body>404</body></html>", "HTML"),
			(b"PK\x03\x04aaaaaaaaaaaaaaaaaaaaaaaa", "PyTorch"),
			(b"\x40\0\0\0\0\0\0\0{\"__metadata__\":{\"format\":\"pt\"}}", ".safetensors"),
			(b"definitely not a model", "isn't a complete ONNX model")
		] {
			let err = load_error(bytes)?;
			assert!(err.message().contains(expected), "expected `{expected}` in: {err}");
		}
		assert_eq!(load_error(lfs)?.code(), ErrorCode::InvalidProtobuf);

		let path = env::temp_dir().join(format!("ort-lfs-{}.onnx", process::id()));
		fs::write(&path, lfs).expect("failed to write file");
		let result = Session::builder()?.commit_from_file(&path);
		let _ = fs::remove_file(&path);
		let err = result.expect_err("model should be invalid");
		assert!(err.message().contains("Git LFS pointer"), "{err}");
		Ok(())
	}

	#[test]
	fn test_explain_missing_external_data() -> Result<()> {
		let model = fs::read("tests/data/external_data.onnx").expect("failed to read model");
		let err = load_error(&model)?;
		assert!(err.message().contains("external_data.onnx.data"), "{err}");
		assert!(err.message().contains("with_external_initializer_file_in_memory"), "{err}");
		Ok(())
	}

	#[test]
	fn test_explain_missing_operator() -> Result<()> {
		let err = Session::builder()?
			.commit_from_file("tests/data/custom_op_test.onnx")
			.expect_err("custom operators arent registered");
		assert!(err.message().contains("with_operator_library"), "{err}");
		Ok(())
	}
}
