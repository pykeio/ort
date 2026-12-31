use alloc::{
	format,
	string::{String, ToString},
	sync::Arc,
	vec::Vec
};
use core::fmt;

use super::{DynExecutionProvider, ExecutionProviderDispatch};
use crate::{Error, ErrorCode, Result, device::Device, session::builder::SessionBuilder};

type DevicePredicate = Arc<dyn Fn(&Device<'_>) -> bool + Send + Sync>;

#[derive(Clone)]
enum DeviceSelection {
	First(Option<DevicePredicate>),
	All(DevicePredicate)
}

/// An execution provider from a plugin library.
///
/// Plugin EPs are not built into ONNX Runtime, but loaded from a separate library with
/// [`Environment::register_ep_library`]. They are identified by the name reported by their [`Device`]s:
///
/// ```no_run
/// # use ort::{environment::Environment, ep, memory::DeviceType, session::Session};
/// # fn main() -> ort::Result<()> {
/// let env = Environment::current()?;
/// env.register_ep_library("foo", "/path/to/foo_ep.dll")?;
///
/// let session = Session::builder()?
/// 	.with_execution_providers([ep::Plugin::new("FooExecutionProvider")
/// 		.with_device(|device| device.hardware_device().ty() == DeviceType::NPU)
/// 		.with_option("performance_mode", "burst")
/// 		.build()])?
/// 	.commit_from_file("model.onnx")?;
/// # 	Ok(())
/// # }
/// ```
///
/// The devices are looked up when a session is created. This means a plugin EP can also be configured for all sessions
/// with [`EnvironmentBuilder::with_execution_providers`], as long as its library is registered before the first session
/// is created.
///
/// # Device selection
/// By default, the EP will use the first of its devices (in the order returned by [`Environment::devices`]). Use
/// [`Plugin::with_device`] to pick a different one.
///
/// Some EPs can use multiple devices at once; for those, see [`Plugin::with_devices`].
///
/// # Typed options
/// A crate which provides a plugin EP can offer a type with its own configuration methods by making it convertible to
/// an [`ExecutionProviderDispatch`]:
///
/// ```
/// use ort::ep::{self, ExecutionProviderDispatch};
///
/// #[derive(Default)]
/// pub struct FooEP {
/// 	num_threads: Option<usize>
/// }
///
/// impl FooEP {
/// 	pub fn with_num_threads(mut self, num_threads: usize) -> Self {
/// 		self.num_threads = Some(num_threads);
/// 		self
/// 	}
///
/// 	pub fn build(self) -> ExecutionProviderDispatch {
/// 		self.into()
/// 	}
/// }
///
/// impl From<FooEP> for ExecutionProviderDispatch {
/// 	fn from(ep: FooEP) -> Self {
/// 		let mut plugin = ep::Plugin::new("FooExecutionProvider");
/// 		if let Some(num_threads) = ep.num_threads {
/// 			plugin = plugin.with_option("num_threads", num_threads);
/// 		}
/// 		plugin.build()
/// 	}
/// }
/// ```
///
/// [`Environment::register_ep_library`]: crate::environment::Environment::register_ep_library
/// [`Environment::devices`]: crate::environment::Environment::devices
/// [`EnvironmentBuilder::with_execution_providers`]: crate::environment::EnvironmentBuilder::with_execution_providers
#[derive(Clone)]
pub struct Plugin {
	name: String,
	devices: DeviceSelection,
	options: Vec<(String, String)>
}

impl Plugin {
	/// Creates a plugin EP from its name, as returned by [`Device::ep`].
	///
	/// Note that this is **not** the name that was given to
	/// [`Environment::register_ep_library`](crate::environment::Environment::register_ep_library).
	#[must_use]
	pub fn new(name: impl Into<String>) -> Self {
		Self {
			name: name.into(),
			devices: DeviceSelection::First(None),
			options: Vec::new()
		}
	}

	/// Use the first of the EP's devices for which `predicate` returns `true`.
	#[must_use]
	pub fn with_device(mut self, predicate: impl Fn(&Device<'_>) -> bool + Send + Sync + 'static) -> Self {
		self.devices = DeviceSelection::First(Some(Arc::new(predicate)));
		self
	}

	/// Use **all** of the EP's devices for which `predicate` returns `true`.
	#[must_use]
	pub fn with_devices(mut self, predicate: impl Fn(&Device<'_>) -> bool + Send + Sync + 'static) -> Self {
		self.devices = DeviceSelection::All(Arc::new(predicate));
		self
	}

	/// Sets the option `key` to `value`.
	#[must_use]
	pub fn with_option(mut self, key: impl Into<String>, value: impl ToString) -> Self {
		let (key, value) = (key.into(), value.to_string());
		match self.options.iter_mut().find(|(k, _)| *k == key) {
			Some((_, v)) => *v = value,
			None => self.options.push((key, value))
		}
		self
	}

	#[must_use]
	pub fn build(self) -> ExecutionProviderDispatch {
		self.into()
	}
}

impl DynExecutionProvider for Plugin {
	fn name(&self) -> &str {
		&self.name
	}

	fn register(&self, session_builder: &mut SessionBuilder) -> Result<()> {
		let environment = Arc::clone(&session_builder.environment);
		let mut ep_devices = environment
			.devices()
			.filter(|device| device.ep().is_ok_and(|ep| ep == self.name))
			.peekable();
		if ep_devices.peek().is_none() {
			let mut available: Vec<&str> = environment.devices().filter_map(|device| device.ep().ok()).collect();
			available.dedup();
			return Err(Error::new_with_code(
				ErrorCode::NotFound,
				format!(
					"no devices found for execution provider `{}`; make sure its library is registered with `Environment::register_ep_library`, the name is spelled correctly, and compatible hardware is present (EPs with devices: {})",
					self.name,
					if available.is_empty() { "none".to_string() } else { available.join(", ") }
				)
			));
		}

		let devices: Vec<_> = match &self.devices {
			DeviceSelection::First(None) => ep_devices.take(1).collect(),
			DeviceSelection::First(Some(predicate)) => ep_devices.find(|device| predicate(device)).into_iter().collect(),
			DeviceSelection::All(predicate) => ep_devices.filter(|device| predicate(device)).collect()
		};
		if devices.is_empty() {
			return Err(Error::new_with_code(
				ErrorCode::NotFound,
				format!("execution provider `{}` has devices, but none were accepted by the predicate given to `Plugin::with_device(s)`", self.name)
			));
		}

		session_builder.with_devices(devices, self.options.iter().map(|(key, value)| (key.as_str(), value.as_str())))?;

		Ok(())
	}
}

impl From<Plugin> for ExecutionProviderDispatch {
	fn from(value: Plugin) -> Self {
		ExecutionProviderDispatch::new(value)
	}
}

impl fmt::Debug for Plugin {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		f.debug_struct("Plugin")
			.field("name", &self.name)
			.field("options", &self.options)
			.finish_non_exhaustive()
	}
}

#[cfg(test)]
mod tests {
	use super::Plugin;
	use crate::{
		AsPointer, ErrorCode, Result,
		ep::apply_environment_execution_providers,
		memory::DeviceType,
		ortsys,
		session::{Session, builder::SessionBuilder}
	};

	const NAME: &str = "CPUExecutionProvider";

	fn config_entry(builder: &SessionBuilder, key: &core::ffi::CStr) -> Result<Vec<u8>> {
		let mut value = [0u8; 16];
		let mut len = value.len();
		ortsys![unsafe GetSessionConfigEntry(builder.ptr(), key.as_ptr(), value.as_mut_ptr().cast(), &mut len)?];
		Ok(value[..len - 1].to_vec())
	}

	#[test]
	fn test_plugin() -> Result<()> {
		let mut builder = Session::builder()?;
		builder.with_execution_providers([Plugin::new(NAME)
			.with_device(|device| device.hardware_device().ty() == DeviceType::CPU)
			.with_option("use_arena", 1)
			.with_option("use_arena", 0)
			.build()])?;
		assert_eq!(config_entry(&builder, c"ep.cpuexecutionprovider.use_arena")?, b"0");
		builder.commit_from_file("tests/data/upsample.onnx")?;

		for plugin in [Plugin::new(NAME), Plugin::new(NAME).with_devices(|_| true)] {
			assert_eq!(plugin.clone().build().name(), NAME);
			Session::builder()?
				.with_execution_providers([plugin.build()])?
				.commit_from_file("tests/data/upsample.onnx")?;
		}
		Ok(())
	}

	#[test]
	fn test_plugin_no_devices() -> Result<()> {
		for plugin in [
			Plugin::new("NotARealExecutionProvider"),
			// shouldnt be called for devices of other EPs
			Plugin::new("NotARealExecutionProvider").with_device(|_| panic!("should not be called")),
			Plugin::new(NAME).with_device(|_| false),
			Plugin::new(NAME).with_devices(|_| false)
		] {
			let ep = plugin.build();
			let err = Session::builder()?
				.with_execution_providers([ep.clone()])
				.map(|_| ())
				.expect_err("should be no devices");
			assert_eq!(err.code(), ErrorCode::NotFound);
			assert!(err.message().contains(ep.name()), "{err}");

			Session::builder()?
				.with_execution_providers([ep.fail_silently()])?
				.commit_from_file("tests/data/upsample.onnx")?;
		}
		Ok(())
	}

	#[test]
	fn test_plugin_in_environment() -> Result<()> {
		let mut builder = Session::builder()?;
		let eps = [Plugin::new(NAME).with_option("use_arena", "env").build()];

		// session's config should win
		builder.with_execution_providers([Plugin::new(NAME).with_option("use_arena", "session").build()])?;
		apply_environment_execution_providers(&mut builder, &eps)?;
		assert_eq!(config_entry(&builder, c"ep.cpuexecutionprovider.use_arena")?, b"session");
		assert_eq!(builder.registered_eps.len(), 1);

		let mut builder = Session::builder()?;
		apply_environment_execution_providers(&mut builder, &eps)?;
		apply_environment_execution_providers(&mut builder, &eps)?;
		assert_eq!(builder.registered_eps.len(), 1);
		Ok(())
	}
}
