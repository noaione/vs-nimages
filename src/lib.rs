//! `vapoursynth-nimages` — a VapourSynth plugin for analyzing and manipulating images.
//!
//! The crate is split in two halves:
//!
//! * the VapourSynth-free algorithm modules, now the `nimages` crate ([`book_peak`], [`deblur`], [`gray_shades`],
//!   [`histogram`], [`levels`], [`median`], [`peaks`], [`posterize`]) that hold all of the
//!   behaviour, so they can be tested without a core
//! * the filter layer in [`filters`] and the device layer in `gpu`, the two
//!   places that touch the plugin API
//! * `gpu` holds Vulkan kernels behind each filter's `gpu` argument; its
//!   `shared` module names no binding type, so kernel geometry stays testable
//!
//! `PeakStats` and `PeakGrayShades` leave pixels alone and attach their results
//! as frame properties, so a caller composes `PeakStats` -> `Levels(use_props=True)`
//! instead of asking for automatic levels in one call.

mod error;
mod filters;
mod gpu;
mod vulkan;

// The algorithms live in the `nimages` crate; re-exported so `crate::levels` and
// `vs_nimages::levels` keep resolving.
pub use nimages::{
    book_peak, deblur, gray_shades, histogram, levels, luma, median, peaks, posterize, round,
};

use filters::{Deblur, Levels, PeakGrayShades, PeakStats, Posterize};

vapoursynth4_rs::declare_plugin!(
    c"xyz.n4o.nimages",
    c"nimages",
    c"A collection of analyzer and tooling to manipulate images",
    (0, 4), // VERSION 0.4.0
    vapoursynth4_rs::VAPOURSYNTH_API_VERSION,
    0,
    (PeakStats, None),
    (PeakGrayShades, None),
    (Levels, None),
    (Posterize, None),
    (Deblur, None)
);
