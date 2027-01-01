#[cfg(not(feature = "__tls"))]
compile_error!(
	"the `download-binaries` feature needs a TLS feature, because it always downloads ONNX Runtime over HTTPS\n\
	\n\
	Add one of these to the features of `ort` in Cargo.toml:\n\
	- \"tls-native\": uses the operating system's TLS library (OpenSSL on Linux). This is the default.\n\
	- \"tls-native-vendored\": like `tls-native`, but compiles OpenSSL from source on Linux.\n\
	- \"tls-rustls\": uses rustls. This doesn't need a system library, but takes longer to compile.\n\
	\n\
	This only affects the build script. If you don't want `ort` to download ONNX Runtime, remove `download-binaries` instead and \
	see https://ort.pyke.io/setup/linking"
);

use std::{env, time::Duration};

#[cfg(feature = "__tls")]
use ureq::tls::{RootCerts, TlsConfig, TlsProvider};
use ureq::{Agent, BodyReader, Proxy, config::Config as UreqConfig, http::StatusCode};

use crate::{
	error::Error,
	hints::{self, LINKING_URL, NIX_URL},
	log, vars
};

pub mod cache;
mod extract;
mod resolve;
mod verify;
pub use self::{
	extract::extract_tgz,
	resolve::{describe_bad_features, resolve_dist},
	verify::{VerifyReader, bytes_to_hex_str, hex_str_to_bytes}
};

#[cfg(feature = "__tls")]
fn tls_config() -> TlsConfig {
	let (provider, root_certs) = if cfg!(feature = "tls-rustls-no-provider") {
		(TlsProvider::Rustls, RootCerts::WebPki)
	} else {
		(TlsProvider::NativeTls, RootCerts::PlatformVerifier)
	};
	log::debug!("using tls_provider={provider:?}, root_certs={root_certs:?}");
	TlsConfig::builder().provider(provider).root_certs(root_certs).build()
}

pub fn fetch_file(source_url: &str, is_mirror: bool) -> Result<BodyReader<'static>, Error> {
	log::debug!("downloading from '{source_url}'");

	let config = UreqConfig::builder()
		.proxy(Proxy::try_from_env())
		.max_redirects(1)
		.https_only(true)
		.user_agent(format!(
			"{}/{} (host {}; for {})",
			env!("CARGO_PKG_NAME"),
			env!("CARGO_PKG_VERSION"),
			env::var("HOST").unwrap(),
			env::var("TARGET").unwrap()
		))
		.timeout_global(Some(Duration::from_secs(1800)))
		.http_status_as_error(false);
	#[cfg(feature = "__tls")]
	let config = config.tls_config(tls_config());

	let resp = Agent::new_with_config(config.build())
		.get(source_url)
		.call()
		.map_err(|e| Error::new(explain(e)))?;

	match resp.status() {
		StatusCode::OK => Ok(resp
			.into_body()
			.into_with_config()
			.limit(1_073_741_824) // 1 GiB
			.reader()),
		StatusCode::NOT_FOUND if !is_mirror => Err(Error::new(
			"the server returned status 404. This version of `ort` is no longer supported, and its binaries are being phased out.\nThese outages are usually temporary, so trying again later may work, but you should upgrade `ort` soon. To stay on this version, you'll need your own build of ONNX Runtime."
		)),
		StatusCode::GONE if !is_mirror => Err(Error::new(
			"the server returned status 410: this version of `ort` is no longer supported, and its binaries were removed.\nUpgrade `ort`. To stay on this version, you'll need your own build of ONNX Runtime."
		)),
		code @ (StatusCode::INTERNAL_SERVER_ERROR | StatusCode::BAD_GATEWAY | StatusCode::SERVICE_UNAVAILABLE | StatusCode::GATEWAY_TIMEOUT) if !is_mirror => {
			Err(Error::new(format!(
				"the server is down (status {code}); try again later. If this persists, please report it at https://github.com/pykeio/ort/issues"
			)))
		}
		StatusCode::NOT_FOUND => Err(Error::new(
			"the server returned status 404; ORT_MIRROR is the URL of a folder which has to contain a copy of this file for your version of `ort`."
		)),
		code => Err(Error::new(format!("the server returned status {code}")))
	}
}

pub fn skip_reason() -> Option<(&'static str, String)> {
	vars::get_any_named(vars::SKIP_DOWNLOAD).filter(|(_, val)| val == "1" || val.to_lowercase() == "true")
}

fn explain(error: ureq::Error) -> String {
	let message = error.to_string();
	let proxy_var = ["ALL_PROXY", "all_proxy", "HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"]
		.into_iter()
		.find(|var| env::var_os(var).is_some());

	let hint = match &error {
		ureq::Error::RequireHttpsOnly(_) => Some("ORT_MIRROR must be an `https://` URL.".to_string()),
		ureq::Error::Tls(e) if e.contains("CryptoProvider") => {
			Some("The `tls-rustls-no-provider` feature does not come with a crypto provider. Use `tls-rustls` or `tls-native` instead.".to_string())
		}
		_ if message.to_lowercase().contains("certificate") => Some(if cfg!(feature = "tls-rustls-no-provider") {
			"The server's certificate is not trusted. If your network inspects HTTPS traffic, use the `tls-native` feature instead of `tls-rustls`; \
			`tls-native` trusts the certificates installed on your system."
				.to_string()
		} else {
			"The server's certificate is not trusted. If your network inspects HTTPS traffic, install its root certificate on this system.".to_string()
		}),
		_ => proxy_var.map(|var| format!("A proxy is configured by {var}; check that it's correct and operational."))
	};
	match hint {
		Some(hint) => format!("{message}\n{hint}"),
		None => message
	}
}

pub fn describe_failure(url: &str, is_mirror: bool, cause: &Error) -> String {
	let mut text =
		format!("could not download prebuilt ONNX Runtime binaries\nURL: {url}{}\ncause: {cause}\n", if is_mirror { " (from ORT_MIRROR)" } else { "" });
	if hints::is_nix() {
		text.push_str(&format!(
			"This looks like a Nix build. Its sandbox has no network access, so link to the `onnxruntime` package from nixpkgs instead; see {NIX_URL}\n"
		));
	}
	text.push_str(&format!(
		"If downloading isn't possible here (sandbox, container, offline CI), do one of the following:\n\
		- bring the cache: build once with network access, copy ort's cache folder to this machine, and set ORT_CACHE_DIR to its absolute path\n\
		- link to an installed ONNX Runtime that has a libonnxruntime.pc file: enable the `pkg-config` feature of `ort`\n\
		- link to a folder with ONNX Runtime libraries: set ORT_LIB_PATH=/absolute/path/to/folder (and ORT_PREFER_DYNAMIC_LINK=1 if it has shared libraries)\n\
		- load a shared library when your program starts: enable the `load-dynamic` feature of `ort`\n\
		- download from your own server: set ORT_MIRROR=https://example.com/folder\n\
		See {LINKING_URL}#building-without-network-access"
	));
	text
}
