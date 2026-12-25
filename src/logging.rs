use alloc::sync::Arc;
use core::{
	ffi::{self, CStr},
	marker::PhantomData,
	ptr::NonNull
};

use crate::{
	AsPointer, ortsys,
	util::{c_enum, catch_unwind, with_cstr_ptr_array}
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum LogLevel {
	Verbose,
	Info,
	Warning,
	Error,
	Fatal
}

impl From<LogLevel> for ort_sys::OrtLoggingLevel {
	fn from(value: LogLevel) -> Self {
		match value {
			LogLevel::Verbose => ort_sys::OrtLoggingLevel::ORT_LOGGING_LEVEL_VERBOSE,
			LogLevel::Info => ort_sys::OrtLoggingLevel::ORT_LOGGING_LEVEL_INFO,
			LogLevel::Warning => ort_sys::OrtLoggingLevel::ORT_LOGGING_LEVEL_WARNING,
			LogLevel::Error => ort_sys::OrtLoggingLevel::ORT_LOGGING_LEVEL_ERROR,
			LogLevel::Fatal => ort_sys::OrtLoggingLevel::ORT_LOGGING_LEVEL_FATAL
		}
	}
}

impl From<ort_sys::OrtLoggingLevel> for LogLevel {
	fn from(value: ort_sys::OrtLoggingLevel) -> Self {
		match value {
			ort_sys::OrtLoggingLevel::ORT_LOGGING_LEVEL_VERBOSE => LogLevel::Verbose,
			ort_sys::OrtLoggingLevel::ORT_LOGGING_LEVEL_INFO => LogLevel::Info,
			ort_sys::OrtLoggingLevel::ORT_LOGGING_LEVEL_WARNING => LogLevel::Warning,
			ort_sys::OrtLoggingLevel::ORT_LOGGING_LEVEL_ERROR => LogLevel::Error,
			ort_sys::OrtLoggingLevel::ORT_LOGGING_LEVEL_FATAL => LogLevel::Fatal
		}
	}
}

macro_rules! trace {
	($($arg:tt)+) => {{
		#[cfg(feature = "tracing")]
		tracing::trace!($($arg)+);
	}}
}
macro_rules! debug {
	($($arg:tt)+) => {{
		#[cfg(feature = "tracing")]
		tracing::debug!($($arg)+);
	}}
}
macro_rules! info {
	($($arg:tt)+) => {{
		#[cfg(feature = "tracing")]
		tracing::info!($($arg)+);
	}}
}
macro_rules! warning {
	($($arg:tt)+) => {{
		#[cfg(feature = "tracing")]
		tracing::warn!($($arg)+);
	}}
}
macro_rules! error {
	($($arg:tt)+) => {{
		#[cfg(feature = "tracing")]
		tracing::error!($($arg)+);
	}}
}
pub(crate) use debug;
pub(crate) use error;
pub(crate) use info;
pub(crate) use trace;
pub(crate) use warning;

macro_rules! create {
	($name:ident, $ptr:expr) => {
		$crate::trace!(target: "ort::lifetime", "+NEW {} @ {:p}", stringify!($name), $ptr);
	};
}
macro_rules! drop {
	($name:ident, $ptr:expr) => {
		$crate::trace!(target: "ort::lifetime", "-DROP {} @ {:p}", stringify!($name), $ptr);
	};
}
pub(crate) use create;
pub(crate) use drop;

pub trait Logger: Send + Sync {
	/// Returns the current [`LogLevel`] of this logger.
	fn level(&self) -> LogLevel;

	/// Logs a message to this logger with the given level and message.
	///
	/// For more convenient usage, see the [`log!`](crate::log) macro.
	fn log(&self, record: &LogRecord<'_>);
}

pub(crate) fn default_log_level() -> ort_sys::OrtLoggingLevel {
	#[cfg(feature = "std")]
	match std::env::var("ORT_LOG").as_deref() {
		Ok("fatal") => ort_sys::OrtLoggingLevel::ORT_LOGGING_LEVEL_FATAL,
		Ok("error") => ort_sys::OrtLoggingLevel::ORT_LOGGING_LEVEL_ERROR,
		Ok("warning") => ort_sys::OrtLoggingLevel::ORT_LOGGING_LEVEL_WARNING,
		Ok("info") => ort_sys::OrtLoggingLevel::ORT_LOGGING_LEVEL_INFO,
		Ok("verbose") => ort_sys::OrtLoggingLevel::ORT_LOGGING_LEVEL_VERBOSE,
		_ => ort_sys::OrtLoggingLevel::ORT_LOGGING_LEVEL_ERROR
	}
	#[cfg(not(feature = "std"))]
	ort_sys::OrtLoggingLevel::ORT_LOGGING_LEVEL_WARNING
}

#[cfg(feature = "tracing")]
pub(crate) struct TracingLogger;

#[cfg(feature = "tracing")]
impl Logger for TracingLogger {
	fn level(&self) -> LogLevel {
		match tracing::level_filters::LevelFilter::current().into_level() {
			Some(tracing::Level::INFO) => LogLevel::Info,
			Some(tracing::Level::WARN) => LogLevel::Warning,
			Some(tracing::Level::ERROR) => LogLevel::Error,
			_ => LogLevel::Verbose
		}
	}

	fn log(&self, record: &LogRecord<'_>) {
		let span = tracing::span!(tracing::Level::TRACE, "ort", id = record.id, file = record.file, function = record.function);
		match record.level {
			LogLevel::Verbose => tracing::event!(parent: &span, tracing::Level::TRACE, "{}", record.message),
			LogLevel::Info => tracing::event!(parent: &span, tracing::Level::INFO, "{}", record.message),
			LogLevel::Warning => tracing::event!(parent: &span, tracing::Level::WARN, "{}", record.message),
			LogLevel::Error => tracing::event!(parent: &span, tracing::Level::ERROR, "{}", record.message),
			LogLevel::Fatal => tracing::event!(parent: &span, tracing::Level::ERROR, "(FATAL): {}", record.message)
		}
	}
}

pub(crate) unsafe extern "system" fn env_logger(
	logger: *mut ffi::c_void,
	severity: ort_sys::OrtLoggingLevel,
	category: *const ffi::c_char,
	id: *const ffi::c_char,
	code_location: *const ffi::c_char,
	message: *const ffi::c_char
) {
	if category.is_null() || code_location.is_null() || message.is_null() || id.is_null() {
		return;
	}

	let (file, line, function) = if let Ok(location) = (unsafe { CStr::from_ptr(code_location) }).to_str() {
		let mut splitter = location.split(' ');
		let file_and_line = splitter.next().unwrap_or("?:0");
		let function = splitter.next().unwrap_or("?");
		let mut splitter = file_and_line.split(':');
		(Some(splitter.next().unwrap_or("?")), splitter.next().and_then(|c| c.parse().ok()).unwrap_or(0), Some(function))
	} else {
		(None, 0, None)
	};

	let _ = catch_unwind(|| {
		let logger = logger.cast::<Arc<dyn Logger>>();
		unsafe {
			(*logger).log(&LogRecord {
				level: severity.into(),
				category: CStr::from_ptr(category).to_str().ok(),
				id: CStr::from_ptr(id).to_str().ok(),
				file,
				line,
				function,
				message: CStr::from_ptr(message).to_str().unwrap_or("<decode error>")
			})
		}
	});
}

#[derive(Debug, Clone, Copy)]
pub struct LogRecord<'a> {
	pub level: LogLevel,
	pub category: Option<&'a str>,
	pub id: Option<&'a str>,
	pub file: Option<&'a str>,
	pub line: u32,
	pub function: Option<&'a str>,
	pub message: &'a str
}

impl<'a> Default for LogRecord<'a> {
	fn default() -> Self {
		LogRecord {
			level: LogLevel::Verbose,
			category: None,
			id: None,
			file: None,
			line: 0,
			function: None,
			message: ""
		}
	}
}

/// A reference to a session's logger, typically obtained in custom operator contexts.
///
/// Messages can be logged to a [`Logger`] via the [`log!`](crate::log) macro.
#[derive(Debug)]
pub struct OperatorLogger<'a> {
	ptr: NonNull<ort_sys::OrtLogger>,
	_p: PhantomData<&'a ()>
}

unsafe impl Send for OperatorLogger<'_> {}
unsafe impl Sync for OperatorLogger<'_> {}

impl<'a> OperatorLogger<'a> {
	pub(crate) unsafe fn from_raw(ptr: NonNull<ort_sys::OrtLogger>) -> Self {
		Self { ptr, _p: PhantomData }
	}
}

impl<'a> Logger for OperatorLogger<'a> {
	fn level(&self) -> LogLevel {
		let mut log_level = c_enum::Out::new(ort_sys::OrtLoggingLevel::ORT_LOGGING_LEVEL_VERBOSE);
		ortsys![unsafe Logger_GetLoggingSeverityLevel(self.ptr(), log_level.as_mut_ptr()).expect("infallible")];
		log_level.get().map_or(LogLevel::Verbose, LogLevel::from)
	}

	fn log(&self, record: &LogRecord<'_>) {
		let _ = with_cstr_ptr_array(&[record.message, record.function.unwrap_or("?")], &mut |arr| {
			let (message, func_name) = (arr[0], arr[1]);
			#[cfg(target_family = "windows")]
			{
				let file_path = crate::util::str_to_os_char(record.file.unwrap_or("?"));
				ortsys![unsafe Logger_LogMessage(self.ptr.as_ptr(), record.level.into(), message, file_path.as_ptr(), record.line as _, func_name)?];
				Ok(())
			}
			#[cfg(not(target_family = "windows"))]
			crate::util::with_cstr(record.file.unwrap_or("?").as_bytes(), &|file_path| {
				ortsys![unsafe Logger_LogMessage(self.ptr.as_ptr(), record.level.into(), message, file_path.as_ptr(), record.line as _, func_name)?];
				Ok(())
			})
		});
	}
}

impl<'a> AsPointer for OperatorLogger<'a> {
	type Sys = ort_sys::OrtLogger;
	fn ptr(&self) -> *const Self::Sys {
		self.ptr.as_ptr()
	}
	private_impl!();
}

/// Logs a message to a given [`Logger`].
///
/// ```
/// # use ort::operator::{Kernel, ComputeContext};
/// struct MyKernel;
///
/// impl Kernel for MyKernel {
/// 	fn compute(&self, ctx: &ComputeContext) -> ort::Result<()> {
/// 		let logger = ctx.logger()?;
/// 		ort::log!(logger, Warning @ "something is off");
///
/// 		// log!() can also be used with formatting arguments:
/// 		ort::log!(logger, Info @ "value: {:?}", 42);
///
/// 		Ok(())
/// 	}
/// }
/// ```
///
/// See [`LogLevel`] for supported log levels.
#[macro_export]
macro_rules! log {
	($logger:expr, $level:ident @ $fmt:expr) => {{
		$crate::logging::Logger::log(&$logger, &$crate::logging::LogRecord {
			level: $crate::logging::LogLevel::$level,
			file: Some($crate::__private::core::file!()),
			line: $crate::__private::core::line!(),
			function: Some($crate::__private::core::module_path!()),
			message: &$crate::__private::alloc::format!($fmt),
			..$crate::__private::core::default::Default::default()
		});
	}};
	($logger:expr, $level:ident @ $fmt:expr, $($arg:tt),+) => {{
		$crate::logging::Logger::log(&$logger, &$crate::logging::LogRecord {
			level: $crate::logging::LogLevel::$level,
			file: Some($crate::__private::core::file!()),
			line: $crate::__private::core::line!(),
			function: Some($crate::__private::core::module_path!()),
			message: &$crate::__private::alloc::format!($fmt, $($arg),+),
			..$crate::__private::core::default::Default::default()
		})
	}};
}

#[cfg(test)]
mod tests {
	use super::LogLevel;

	#[test]
	fn test_log_level_round_trip_sanity() {
		for level in [LogLevel::Verbose, LogLevel::Info, LogLevel::Warning, LogLevel::Error, LogLevel::Fatal] {
			assert_eq!(LogLevel::from(ort_sys::OrtLoggingLevel::from(level)), level);
		}
		assert!(LogLevel::Verbose < LogLevel::Fatal);
	}
}
