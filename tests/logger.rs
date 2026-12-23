use std::sync::{Arc, Mutex};

use ort::{
	logging::{LogLevel, LogRecord, Logger},
	session::Session
};

type Seen = Arc<Mutex<Vec<(String, String)>>>;

#[inline(never)]
fn clobber_stack() {
	let mut buf = [0xAAu8; 64 * 1024];
	std::hint::black_box(&mut buf);
}

#[test]
fn environment_custom_logger() -> ort::Result<()> {
	struct TestLogger(Seen);
	impl Logger for TestLogger {
		fn level(&self) -> LogLevel {
			LogLevel::Verbose
		}
		fn log(&self, record: &LogRecord<'_>) {
			self.0
				.lock()
				.unwrap()
				.push((record.category.unwrap_or("!").to_string(), record.file.unwrap_or("!").to_string()));
		}
	}

	let seen = Seen::default();
	let _ = ort::init().with_name("logger-test").with_logger(TestLogger(Arc::clone(&seen))).commit();

	clobber_stack();
	let logged_during_build = seen.lock().unwrap().len();

	let _session = Session::builder()?
		.with_log_level(LogLevel::Verbose)?
		.commit_from_file("tests/data/upsample.onnx")?;

	let seen = seen.lock().unwrap();
	assert!(seen.len() > logged_during_build, "custom logger was not called after the environment was built");
	for (category, code_location) in seen.iter() {
		assert_ne!(category, code_location, "logger received the code location as the category");
	}
	Ok(())
}
