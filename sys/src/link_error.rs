#[cfg(link_error)]
unsafe extern "C" {
	#[link_name = include_str!(concat!(env!("OUT_DIR"), "/link_error.txt"))]
	fn ort_link_error() -> !;
}

#[cfg(link_error)]
#[used]
static _TRIGGER_LINK_ERROR: unsafe extern "C" fn() -> ! = ort_link_error;
