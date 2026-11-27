//! `nimages` — the image analysis and levelling algorithms behind `vs-nimages`,
//! with no VapourSynth dependency.
//!
//! Every function works on plain sample slices, so a host that is not a
//! VapourSynth plugin can use them directly:
//!
//! * [`histogram`] counts a plane (or the reference luma of three) into a
//!   [`histogram::Histogram`]
//! * [`peaks`] and [`book_peak`] find the black and white peaks and apply the
//!   book-wide fallback, the autolevel detection
//! * [`levels`] builds the level lookup tables and `automatic_gamma`
//! * [`gray_shades`], [`posterize`], [`median`] and [`deblur`] cover the other
//!   filters
//!
//! The Vulkan paths stay in `vs-nimages`.

pub mod book_peak;
pub mod deblur;
pub mod gray_shades;
pub mod histogram;
pub mod levels;
pub mod luma;
pub mod median;
pub mod peaks;
pub mod posterize;
pub mod round;
