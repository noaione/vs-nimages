//! `Levels`: the ImageMagick `-level` curve for integer and float samples.
//!
//! The curve applies per sample. Integer Gray, RGB and YUV formats through 16
//! bits use native-range tables. GrayS and RGBS use per-sample float math.

use std::borrow::Cow;
use std::ffi::{CStr, c_void};
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use vapoursynth4_rs::frame::VideoFormat;
use vapoursynth4_rs::frame::{FrameContext, VideoFrame};
use vapoursynth4_rs::map::{KeyStr, MapMut, MapRef};
use vapoursynth4_rs::node::{Filter, Node, VideoNode};
use vapoursynth4_rs::{ColorFamily, SampleType, core::CoreRef, ffi, key};

use crate::error::{NImagesError, Result};
use crate::gpu;
use crate::gpu::map::Map;
use crate::levels::{automatic_gamma_for_range, levels_lut, levels_lut_u16, validate};
use crate::round::round_to_places;

use super::{
    Accept, FrameTrace, MappingTable, add_filter, check_frame_format, checked_info, describe_frame,
    device_table, input_failed, map_frame, max_sample_value, read_clip, read_float, read_int,
    report_settings_once,
};

/// Default black point.
/// Default black point, in code values for an integer clip and in 8-bit code
/// values for a float one.
const DEFAULT_BLACK: f64 = 0.0;
/// Default gamma.
const DEFAULT_GAMMA: f64 = 1.0;
/// Code values per unit on the float side.
///
/// A float clip takes its endpoints in the same 8-bit units an integer clip uses,
/// so the curve is built from `endpoint / 255`: `white=245` is `245 / 255` and the
/// default white point of 255 maps to 1.0.
const FLOAT_SCALE: f64 = 255.0;
/// One frame's curve, with the parameters it was resolved from so `debug` can
/// report what a page was actually leveled with.
#[derive(Clone)]
struct Resolved {
    table: MappingTable,
    domain: CurveDomain,
    black: f64,
    white: f64,
    gamma: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CurveDomain {
    Integer(u16),
    Float32,
}

/// A level operation, either fixed at creation or read from each input frame's
/// properties.
///
/// The size difference between the variants is deliberate: the table stays
/// inline so a constant `Levels` never dereferences a pointer per frame, and
/// `create_video_filter` moves the whole filter behind a `Box`, so the larger
/// variant never lands on the stack.
#[expect(
    clippy::large_enum_variant,
    reason = "inline LUT storage avoids a pointer dereference for every frame"
)]
enum Curve {
    /// One table, built once and shared by every frame.
    Constant(Resolved),
    /// Parameters deferred until a variable-format frame supplies its depth.
    ConstantForFormat {
        black: f64,
        white: Option<f64>,
        gamma: f64,
        peak_offset: i64,
        auto_gamma: bool,
    },
    /// Built per frame from `NImagesBlackLevel` and `NImagesWhiteLevel`.
    FromProperties {
        gamma: f64,
        peak_offset: i64,
        auto_gamma: bool,
    },
}

/// Applies level adjustments to each frame.
pub struct Levels {
    source: VideoNode,
    curve: Curve,
    debug: bool,
    /// Whether this instance runs the table on the device.
    gpu: bool,
    /// The device kernel, built once when `gpu` is set.
    engine: Option<Map>,
    /// The table uploaded at creation, and its length in samples. Unset when
    /// the curve is rebuilt per frame, which uploads one per frame instead.
    table: Option<(crate::gpu::SharedFrame, u32)>,
    /// Set once the settings line has been written for this instance.
    reported: AtomicBool,
}

impl Filter for Levels {
    type Error = NImagesError;
    type FrameType = VideoFrame;
    type FilterData = ();

    const NAME: &'static CStr = c"Levels";
    const ARGS: &'static CStr = c"clip:vnode:all;black:float:opt;white:float:opt;gamma:float:opt;use_props:int:opt;peak_offset:int:opt;auto_gamma:int:opt;gpu:int:opt;debug:int:opt;";
    const RETURN_TYPE: &'static CStr = c"clip:vnode:all;";

    fn create(
        input: MapRef,
        mut output: MapMut,
        _data: Option<&Self::FilterData>,
        mut core: CoreRef,
    ) -> Result<()> {
        let source = read_clip(&input, "Levels")?;
        let info = checked_info(&source, "Levels", Accept::Levels)?;

        let peak_offset = read_int(&input, key!(c"peak_offset"))?.unwrap_or(0);
        let auto_gamma = read_int(&input, key!(c"auto_gamma"))?.unwrap_or(0) != 0;
        let use_props = read_int(&input, key!(c"use_props"))?.unwrap_or(0) != 0;
        let black = read_float(&input, key!(c"black"))?.unwrap_or(DEFAULT_BLACK);
        let white = read_float(&input, key!(c"white"))?;
        let gamma = read_float(&input, key!(c"gamma"))?.unwrap_or(DEFAULT_GAMMA);

        // One set of endpoints covers both domains. A clip whose format varies
        // reports `Undefined`, and only a frame can say whether its endpoints are
        // code values or 8-bit float units, so that case resolves per frame.
        let domain = if info.format.color_family == ColorFamily::Undefined {
            None
        } else {
            Some(curve_domain(&info.format)?)
        };

        let curve = if use_props {
            if domain == Some(CurveDomain::Float32) {
                return Err(float_mode_error());
            }
            Curve::FromProperties {
                gamma,
                peak_offset,
                auto_gamma,
            }
        } else {
            match domain {
                Some(domain) => Curve::Constant(resolve_for_domain(
                    black,
                    white,
                    gamma,
                    peak_offset,
                    auto_gamma,
                    domain,
                )?),
                None => Curve::ConstantForFormat {
                    black,
                    white,
                    gamma,
                    peak_offset,
                    auto_gamma,
                },
            }
        };
        let debug = read_int(&input, key!(c"debug"))?.unwrap_or(0) != 0;
        let gpu = read_int(&input, key!(c"gpu"))?.unwrap_or(0) != 0;
        let (source, engine, table) = if gpu {
            gpu::require_device(&core)?;
            // The float curve has no device table, so the device path refuses it
            // rather than quietly running the frame on the host. A clip that
            // declares no format is judged per frame instead, because only the
            // frame can say whether it holds floats.
            if domain == Some(CurveDomain::Float32) {
                return Err(gpu_float_error());
            }
            let source = if source.residency() == ffi::VSNodeResidency::GPU {
                source
            } else {
                gpu::upload(&core, &source)?
            };
            let engine = Map::new(&core)?;
            let table = match &curve {
                Curve::Constant(resolved) => device_table(&core, &engine, &resolved.table)?,
                _ => None,
            };
            (source, Some(engine), table)
        } else {
            let source = if source.residency() == ffi::VSNodeResidency::GPU {
                gpu::download(&core, &source)?
            } else {
                source
            };
            (source, None, None)
        };

        let dependency = source.as_ptr();
        add_filter(
            &mut core,
            &mut output,
            Self::NAME,
            &info,
            gpu,
            Self {
                source,
                curve,
                debug,
                gpu,
                engine,
                table,
                reported: AtomicBool::new(false),
            },
            dependency,
        )?;
        Ok(())
    }

    fn get_frame(
        &self,
        n: i32,
        activation_reason: ffi::VSActivationReason,
        _frame_data: *mut *mut c_void,
        mut frame_ctx: FrameContext,
        mut core: CoreRef,
    ) -> Result<Option<Self::FrameType>> {
        match activation_reason {
            ffi::VSActivationReason::Initial => {
                frame_ctx.request_frame_filter(n, &self.source);
                Ok(None)
            }
            ffi::VSActivationReason::AllFramesReady => {
                let mut trace = FrameTrace::new(self.debug, "Levels");

                let input = self.source.get_frame_filter(n, &mut frame_ctx);
                check_frame_format(&input, "Levels", Accept::Levels)?;
                let domain = curve_domain(input.get_video_format())?;
                // Only a clip that declares no format reaches the device path
                // without this check at creation.
                if self.gpu && domain == CurveDomain::Float32 {
                    return Err(gpu_float_error());
                }

                if self.debug {
                    let settings = describe_frame(&input);
                    let source = match &self.curve {
                        Curve::Constant(resolved) => format!(
                            "use_props=false resolved black={} white={} gamma={}",
                            resolved.black, resolved.white, resolved.gamma
                        ),
                        Curve::ConstantForFormat {
                            black,
                            white,
                            gamma,
                            peak_offset,
                            auto_gamma,
                        } => format!(
                            "use_props=false black={black} white={white:?} \
                             peak_offset={peak_offset} auto_gamma={auto_gamma} gamma={gamma}"
                        ),
                        Curve::FromProperties {
                            gamma,
                            peak_offset,
                            auto_gamma,
                        } => format!(
                            "use_props=true peak_offset={peak_offset} \
                             auto_gamma={auto_gamma} gamma={gamma}"
                        ),
                    };
                    report_settings_once(
                        self.debug,
                        &self.reported,
                        &mut core,
                        format_args!("Levels: {source} input={settings}"),
                    );
                }

                let mark = Instant::now();
                let resolved: Cow<'_, Resolved> = match &self.curve {
                    Curve::Constant(resolved) if resolved.domain == domain => {
                        Cow::Borrowed(resolved)
                    }
                    Curve::Constant(_) => {
                        return Err(NImagesError::new(
                            "Levels: the input sample depth changed after filter creation",
                        ));
                    }
                    Curve::ConstantForFormat {
                        black,
                        white,
                        gamma,
                        peak_offset,
                        auto_gamma,
                    } => Cow::Owned(resolve_for_domain(
                        *black,
                        *white,
                        *gamma,
                        *peak_offset,
                        *auto_gamma,
                        domain,
                    )?),
                    Curve::FromProperties {
                        gamma,
                        peak_offset,
                        auto_gamma,
                    } => match domain {
                        CurveDomain::Integer(max_sample) => Cow::Owned(resolve_from_properties(
                            &input,
                            *gamma,
                            *peak_offset,
                            *auto_gamma,
                            max_sample,
                        )?),
                        CurveDomain::Float32 => {
                            return Err(NImagesError::new(
                                "Levels(use_props=True) needs an integer Gray frame from PeakStats",
                            ));
                        }
                    },
                };
                trace.mark("curve", mark);

                let mark = Instant::now();
                let output = match (&self.engine, &self.table) {
                    // A fixed curve uploaded its table at creation. A curve that
                    // is rebuilt per frame uploads one per frame, because a shared
                    // table would be rewritten while a recording still reads it.
                    (Some(engine), Some((table, length))) => {
                        engine.render(&core, &input, table, *length)?
                    }
                    (Some(engine), None) => {
                        let (table, length) = device_table(&core, engine, &resolved.table)?
                            .ok_or_else(|| {
                                NImagesError::new("Levels gpu=1: the curve has no table to upload")
                            })?;
                        engine.render(&core, &input, &table, length)?
                    }
                    _ => map_frame(&core, &input, &resolved.table)?,
                };
                trace.mark("map", mark);

                trace.emit(
                    &mut core,
                    n,
                    format_args!(
                        "black={} white={} gamma={:.2} ",
                        resolved.black, resolved.white, resolved.gamma
                    ),
                );

                Ok(Some(output))
            }
            ffi::VSActivationReason::Error => Err(input_failed("Levels")),
        }
    }
}

/// An 8-bit black point as post-processor's ImageMagick-style `-level` sees it:
/// a percentage rounded to two places, converted back.
fn percent_black(black: i64) -> f64 {
    round_to_places(black as f64 / 255.0 * 100.0, 2) / 100.0 * 255.0
}

/// Resolves one parameter set, folding in `peak_offset` and `auto_gamma`.
fn resolve(
    black: i64,
    white: i64,
    gamma: f64,
    peak_offset: i64,
    auto_gamma: bool,
    max_sample: u16,
) -> Result<Resolved> {
    let gamma_black = black;
    let black = black.checked_add(peak_offset).ok_or_else(|| {
        NImagesError::new("Levels: black point plus peak_offset exceeds the integer range")
    })?;
    check_endpoints(black, white, max_sample)?;
    let gamma = if auto_gamma {
        let gamma_black = u16::try_from(gamma_black)
            .ok()
            .filter(|&value| value <= max_sample)
            .ok_or_else(gamma_domain_error)?;
        automatic_gamma_for_range(gamma_black, max_sample).ok_or_else(gamma_domain_error)?
    } else {
        gamma
    };
    let table = if max_sample == u16::from(u8::MAX) {
        MappingTable::U8(
            levels_lut(percent_black(black), white as f64, gamma)
                .map_err(|error| NImagesError::new(format!("Levels: {}", error.message())))?,
        )
    } else {
        MappingTable::U16(
            levels_lut_u16(black as u16, white as u16, gamma, max_sample)
                .map_err(|error| NImagesError::new(format!("Levels: {}", error.message())))?,
        )
    };
    Ok(Resolved {
        table,
        domain: CurveDomain::Integer(max_sample),
        black: black as f64,
        white: white as f64,
        gamma,
    })
}

/// Resolves the caller's endpoints against one frame's own domain.
///
/// An integer frame takes them as code values, and a float frame takes the same
/// numbers scaled by 255, so one call serves a clip whose format varies.
fn resolve_for_domain(
    black: f64,
    white: Option<f64>,
    gamma: f64,
    peak_offset: i64,
    auto_gamma: bool,
    domain: CurveDomain,
) -> Result<Resolved> {
    match domain {
        CurveDomain::Integer(max_sample) => {
            let black = code_value(black, "black", max_sample)?;
            let white = match white {
                Some(white) => code_value(white, "white", max_sample)?,
                None => i64::from(max_sample),
            };
            resolve(black, white, gamma, peak_offset, auto_gamma, max_sample)
        }
        CurveDomain::Float32 => {
            if peak_offset != 0 || auto_gamma {
                return Err(float_mode_error());
            }
            resolve_float(
                black / FLOAT_SCALE,
                white.unwrap_or(FLOAT_SCALE) / FLOAT_SCALE,
                gamma,
            )
        }
    }
}

/// Converts one endpoint into a code value for an integer frame.
///
/// An integer frame takes endpoints in code values, so an endpoint has to be a
/// finite whole number inside the sample range. A fractional endpoint belongs to
/// the float side, where the same argument is scaled.
fn code_value(value: f64, name: &str, max_sample: u16) -> Result<i64> {
    if !value.is_finite() {
        return Err(NImagesError::new(format!(
            "Levels: the {name} point must be a finite number, got {value}"
        )));
    }
    if value.fract() != 0.0 {
        return Err(NImagesError::new(format!(
            "Levels: the {name} point must be a whole number of code values on an \
             integer clip, got {value}"
        )));
    }
    if value < 0.0 || value > f64::from(max_sample) {
        return Err(NImagesError::new(format!(
            "Levels: the {name} point must be between 0 and {max_sample}, got {value}"
        )));
    }
    Ok(value as i64)
}

/// Resolves the per-sample float curve without quantizing through a table.
fn resolve_float(black: f64, white: f64, gamma: f64) -> Result<Resolved> {
    validate(black, white, gamma)
        .map_err(|error| NImagesError::new(format!("Levels: {}", error.message())))?;
    Ok(Resolved {
        table: MappingTable::F32 {
            black,
            white,
            gamma,
        },
        domain: CurveDomain::Float32,
        black,
        white,
        gamma,
    })
}

fn curve_domain(format: &VideoFormat) -> Result<CurveDomain> {
    if format.sample_type == SampleType::Float {
        if format.bits_per_sample == 32
            && matches!(format.color_family, ColorFamily::Gray | ColorFamily::RGB)
        {
            return Ok(CurveDomain::Float32);
        }
        return Err(NImagesError::new(
            "Levels: only GrayS and RGBS float formats are supported",
        ));
    }
    Ok(CurveDomain::Integer(max_sample_value(
        format.bits_per_sample,
    )?))
}

fn float_mode_error() -> NImagesError {
    NImagesError::new(
        "Levels: float clips take their endpoints in 8-bit code values, and do not \
         support use_props=True, nonzero peak_offset, or auto_gamma=True",
    )
}

/// The refusal a float frame gets under `gpu=1`, from creation or from a frame.
fn gpu_float_error() -> NImagesError {
    NImagesError::new(
        "Levels gpu=1: the float curve stays on the host; run a Gray or RGB \
         float clip with gpu=0",
    )
}

/// Resolves the curve for one frame from the properties `PeakStats` wrote.
fn resolve_from_properties(
    frame: &VideoFrame,
    gamma: f64,
    peak_offset: i64,
    auto_gamma: bool,
    max_sample: u16,
) -> Result<Resolved> {
    let properties = frame
        .properties()
        .ok_or_else(|| NImagesError::new("Levels: the input frame holds no properties"))?;

    let black = read_peak(&properties, c"NImagesBlackLevel")?;
    let white = read_peak(&properties, c"NImagesWhiteLevel")?;
    resolve(black, white, gamma, peak_offset, auto_gamma, max_sample)
}

/// Reads one level property written by `PeakStats`.
fn read_peak(properties: &MapRef<'_>, name: &CStr) -> Result<i64> {
    let name = KeyStr::from_cstr(name);
    properties.get_int(name, 0).map_err(|error| {
        NImagesError::new(format!(
            "Levels(use_props=True) needs {name} on the input frame, which \
             PeakStats writes; {error}"
        ))
    })
}

/// Checks that the adjusted black point is still a usable code value.
fn check_endpoints(black: i64, white: i64, max_sample: u16) -> Result<()> {
    if !(0..=i64::from(max_sample)).contains(&black) {
        return Err(NImagesError::new(format!(
            "Levels: the black point must land between 0 and {max_sample}, got {black}"
        )));
    }
    if !(0..=i64::from(max_sample)).contains(&white) {
        return Err(NImagesError::new(format!(
            "Levels: the white point must be between 0 and {max_sample}, got {white}"
        )));
    }
    if black >= white {
        return Err(NImagesError::new(format!(
            "Levels: black level {black} must be lower than white level {white}"
        )));
    }
    Ok(())
}

/// The error for a black point the automatic gamma cannot use.
fn gamma_domain_error() -> NImagesError {
    NImagesError::new(
        "Levels: auto_gamma needs a black point below half of the sample range, \
         because the gamma expression is undefined at or above it",
    )
}
