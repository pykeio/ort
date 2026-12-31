const V24: u32 = cfg!(feature = "api-24") as u32;
const V25: u32 = cfg!(feature = "api-25") as u32;
const V26: u32 = cfg!(feature = "api-26") as u32;
const V27: u32 = cfg!(feature = "api-27") as u32;
const V28: u32 = cfg!(feature = "api-28") as u32;
const V29: u32 = cfg!(feature = "api-29") as u32;
const V30: u32 = cfg!(feature = "api-30") as u32;
const V31: u32 = cfg!(feature = "api-31") as u32;
const V32: u32 = cfg!(feature = "api-32") as u32;

#[rustfmt::skip]
pub const ORT_API_VERSION: u32 = 23 // minimum version
	+ V24 + V25 + V26 + V27 + V28 + V29 + V30 + V31 + V32; // We can do this because each API also enables the one before it.
