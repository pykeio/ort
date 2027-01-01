macro_rules! debug {
	($($args:tt)*) => {
		println!("[ort-sys] [DEBUG] {}", format!($($args)*))
	};
}
pub(crate) use debug;

macro_rules! warning {
	($($args:tt)*) => {
		for line in format!($($args)*).lines() {
			println!("cargo:warning=[ort-sys] [WARN] {line}");
		}
	};
}
pub(crate) use warning;

macro_rules! error {
	($($args:tt)*) => {
		for line in format!($($args)*).lines() {
			println!("cargo::error={line}");
		}
	};
}
pub(crate) use error;
