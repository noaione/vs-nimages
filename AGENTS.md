# agents

## project

`vs-nimages` is a rust VapourSynth plugin that analyzes and manipulates images,
shipped as `vapoursynth-nimages`. keep the public identity unchanged:

- project name: `vapoursynth-nimages`
- plugin identifier: `xyz.n4o.nimages`
- callable namespace: `nimages`
- filters: `PeakStats`, `PeakGrayShades`, `Levels`, `Posterize`, `Deblur`
- crate: `vs-nimages`
- native artifact: `vs_nimages.dll`, `libvs_nimages.so`, `libvs_nimages.dylib`
- cpu variants: a baseline build at `-C target-cpu=x86-64-v2` and an
  `-C target-cpu=x86-64-v3` build suffixed `.avx2` before the extension. the
  wheel stages both, plus a `manifest.vs`, under `vapoursynth/plugins/nimages/`
- python distribution: `vapoursynth-nimages`

the first release is 8 bit integer only. `PeakStats` and `PeakGrayShades` take an
integer Gray, YUV or RGB clip and leave pixels alone, attaching their results as
frame properties, so a caller composes `PeakStats` -> `Levels(use_props=True)`
instead of asking for automatic levels in one call. `Levels` and `Posterize`
take any 8 bit integer family and rewrite every plane. `Deblur` takes Gray, RGB
and YUV formats, at any integer depth from 8 to 16 bits and the 32 bit float
ones. Every filter handles a clip whose dimensions are not known until a frame
is asked for.

`docs/IMPLEMENTATIONS.md` is the plan of record for the filter surface, the
argument names and the property names. read it before changing anything public.
`docs/FINDINGS.md` is what was verified against the python reference, what the
crate gets wrong, and which decisions are already locked.

## status

the five filters are implemented and covered by `tests/check-nimages.py`.
`docs/FINDINGS.md` §8 tracks the milestones: M1, M2 and M3 are done, M4 is
deferred because it touches the sibling checkout, and M5 is distribution work.

the Vulkan device path is in part implemented. `Deblur(gpu=1)` runs both methods
on Gray, RGB and YUV at every integer depth from 8 to 16 bits and on their 32 bit
float formats; 8 bit is byte-identical to `gpu=0`, the deeper integers within
one LSB and the float path within two ULP, and a clip that declares no format
is refused. every device path takes a clip whose dimensions vary per frame,
because each kernel reads its geometry from the frame;
[17](docs/improvements/17-vulkan-deblur.md#outcome-so-far) has the per-format
parity, and [the aggregate](docs/improvements/17-vulkan-deblur.md#aggregate) the
fan-in numbers. aggregate is 5.6x to 7.8x the CPU at 12 MP; at 24 MP the four
96 MB planes per frame hold five frames in flight, and a caller bounding
`core.max_vram_cache_size` is what keeps the allocator from aborting the host
past that.
`Levels(gpu=1)` and `Posterize(gpu=1)` map integer planes on the device and are
byte-identical to the host path; they are worth it only inside a device chain,
1.2x to 1.5x while the chain fits and a loss at a wide fan-in, and
[18](docs/improvements/18-vulkan-pointwise-maps.md#outcome-so-far) records both.

`PeakStats(gpu=1)` and `PeakGrayShades(gpu=1)` count on the device and analyse
the table with the same host code, so the properties, the shade arrays and the
pixels match `gpu=0` exactly; `Posterize(method=1, gpu=1)` solves its
levels from that table. counting is 5x to 20x cheaper than the host's inside a
device chain, which takes `PeakGrayShades` into `Posterize(method=1)` from 23.9
to 7.2 ms at 12 MP `GRAY8` and from 55.5 to 18.2 ms at `GRAY16`; a lone analyzer
is transfer bound, so on its own it loses to the host.
[19](docs/improvements/19-vulkan-histogram-analyzers.md#outcome-so-far) records
both, and `tools/histogram_hash.py` is the gate.
the analyzers also take `YUV` and `RGB`: plane 0 for `YUV`, the reference's
fixed-point luma for `RGB`, so an `RGB` page with equal planes reports what the
same page as gray does. that puts the `Posterize(method=1)` chain at 2.7x for
`YUV420P8` and 1.6x to 1.9x for `RGB24`;
[20](docs/improvements/20-analyzer-color-inputs.md#outcome-so-far) and
[21](docs/improvements/21-vector-rgb-luma.md#outcome-so-far) record them. the
host `RGB` luma is vectorised, so an RGB count costs 1.1 to 1.5 times the gray
one rather than three times.

the device section [16](docs/improvements/16-vulkan-validation.md#outcome-so-far)
asked for is in `tests/check-nimages.py`: it holds `gpu=1` against `gpu=0` for
all five filters, adds 27 checks, and on a host without a device prints the
creation error and passes, unless `NIMAGES_REQUIRE_DEVICE=1` makes the skip a
failure.

`docs/improvements/15-vulkan-device-path.md` records what the upstream
bindings offer, what the host/device bus costs, and which filters pay for it:
the device `Deblur` is a win, the pointwise maps and the histogram analyzers
are chain members, and float `Levels` stays on the host. plans 16 through 19
are the validation harness, the Deblur kernel, the pointwise maps and the
analyzers, and all of them have landed.
the dependency is upstream `vapoursynth4-rs` 0.6.0 with its `vulkan` feature,
and the safe wrapper over the ash-based `VSVULKANAPI` table is `src/vulkan.rs`;
that raises the floor to VapourSynth R80.
[23](docs/improvements/23-async-frame-pipeline.md) records the asynchronous
request audit, and [24](docs/improvements/24-shared-upload-pool.md) the shared
per-frame table pool.

## where the behaviour comes from

the filters port `nmanga/autolevel.py` from the sibling checkout
`../nao-manga-rls`. that checkout is reference material: read it, run it, do not
modify it.

`tools/golden.py` imports it and refuses to write fixtures when the reference
implementation disagrees with it, so the golden vectors cannot drift away from
the python pipeline silently. the places where this plugin deliberately differs
are recorded in `docs/FINDINGS.md` §3.7 and §5, and every affected shade case
carries a `parity` of `nmanga`, `diverges` or `reference-only` plus the
`nmanga_expect` value it diverges from.

## repository rules

- use `pyproject.toml` and hatchling. do not add `setup.py`.
- keep the wheel plugin-only. it installs a `vapoursynth/plugins/nimages/`
  directory holding `manifest.vs` and the CPU variants and adds no python
  module.
- never commit anything yourself. ask the maintainer first.
- `CHANGELOG.md` is the user-facing record and `pyproject.toml` points at it.
  unreleased work lands under `### unreleased`, under an `Added` or `Changed`
  heading, one bullet per change with filter names in backticks. a version
  heading is cut at release by the maintainer.
- treat `tests/fixtures/` as generated. change it by running `tools/golden.py`,
  never by editing the json or the `.bin` files.
- keep `src/` free of VapourSynth types outside `lib.rs`, `src/filters/`,
  `src/gpu/` and `src/vulkan.rs`. the algorithms must stay testable without a
  core, and `src/gpu/shared.rs` names no binding type.
- pass `--locked` to cargo so the committed lockfile is what gets built.

## source layout

the repository is a cargo workspace. `crates/nimages` is the VapourSynth-free
algorithm crate: `book_peak`, `deblur`, `gray_shades`, `histogram`, `levels`,
`luma`, `median`, `peaks`, `posterize` and `round`, each described below. the
root `vs-nimages` crate re-exports them from `src/lib.rs`, so `crate::levels`
and `vs_nimages::levels` still resolve. the Vulkan code stays in `vs-nimages`.
paths below that start with `src/` for these modules now live under
`crates/nimages/src/`. run `cargo test --workspace --locked`.

- `src/lib.rs`: plugin declaration through `declare_plugin!`, and the five filter
  registrations.
- `src/error.rs`: `NImagesError`, the type that crosses the boundary.
- `src/filters/mod.rs`: the shared filter layer. reading a clip, the `Accept`
  rules for what each filter takes, reading optional arguments, registering the
  node, building a frame's histogram, and rewriting a plane through a table.
- `src/filters/{peak_stats,peak_gray_shades,levels,posterize,deblur}.rs`: the
  five filters. all `Parallel`, all with a strict spatial dependency on their
  input.
- `src/gpu/`: the device layer. `mod.rs` is the VapourSynth-facing half (gate,
  pipeline, pool, plane binding, barriers, upload/download), `shared.rs` the
  launch geometry and the GLSL preamble with no binding type, `deblur.rs` the
  Deblur kernels, `map.rs` the table lookup `Levels` and `Posterize` share, and
  `histogram.rs` the counting kernel both analyzers use.
  see `docs/improvements/15-vulkan-device-path.md`.
- `src/vulkan.rs`: the safe wrapper over the core's ash-based Vulkan table.
  `VulkanCoreExt` reaches the core's device, and `Shader`, `ComputePipeline`,
  `GpuBuffer`, `ExecPool`, `GpuFrame` and `ExecContext` each own or borrow one
  handle; a GPU-resident `VideoFrame` is assembled through `newVideoFrame2`
  from a seed frame because upstream cannot construct one from a raw pointer.
- `src/histogram.rs`: the stride-aware `[u64; 256]` histogram every analyzer
  shares. `from_plane` refuses rows that do not fit instead of reading past them.
- `src/luma.rs`: the reference luma, `(r * 19595 + g * 38470 + b * 7471 + 32768)
  >> 16`, as a scalar expression plus `std::arch` kernels for 8-bit and native
  16-bit rows, each with a scalar fallback. the RGB readers in `histogram.rs`
  call it; `std::is_x86_feature_detected!` picks the kernel.
- `src/peaks.rs`: `find_local_peak`, a dependency-free replacement for
  `scipy.signal.find_peaks` as `nmanga` uses it. the region of interest is
  assembled in a fixed `[u64; 258]` buffer, so frame evaluation allocates nothing.
- `src/gray_shades.rs`: `analyze_gray_shades` over the fixed `0..=255` binning.
- `src/levels.rs`: the level lookup table, `automatic_gamma`, and `validate`.
- `src/posterize.rs`: the posterization lookup table and the Lloyd-Max level
  solver.
- `src/round.rs`: the ties-to-even helper `levels` and `posterize` share.
- `src/deblur.rs`: the reflected gaussian blur, the edge mask, the two
  sharpening candidates and the masked blend, over caller-owned scratch space.
- `tests/test_golden.rs`: replays every fixture through the algorithms. frame
  fixtures are rebuilt into a stride-padded buffer whose padding byte is not a
  shade value, so a histogram that over-reads a row cannot pass.
- `tests/check-nimages.py`: the integration validator. replays the same fixtures
  through the built plugin, then checks geometry, per-frame independence,
  repeated and out-of-order and concurrent requests, property preservation,
  determinism and the error messages.
  it ends with a device section: `gpu=1` against `gpu=0` on the same source and
  arguments for every filter that has the argument, skipped with the creation
  error on a host without a device.
- `tools/map_hash.py`: `Levels` and `Posterize` byte-exactness, `--device` against
  the host path and `--check` for the recorded host table.
- `tools/histogram_hash.py`: `PeakStats` and `PeakGrayShades` property parity,
  `--device` against the host path and `--check` for the recorded host table.
- `tools/golden.py`: the golden-vector generator. see below.
- `tools/deblur_hash.py`: the Deblur hash harness. `--check` is the CPU gate and
  `--device` compares `gpu=1` against `gpu=0` on the same cases.
- `tools/deblur_fanin.py`: aggregate throughput through a 13 frame
  `std.AverageFrames` fan-in, for `gpu=0` and `gpu=1`.
- `tools/async_probe.py`: frames-in-flight timing with `get_frame_async` for
  every filter, host and device, with an asynchronous exactness check.
- `tools/bench.py`: times the python reference against the plugin on the same
  pages. see below.
- `docs/BENCH.md`: the method and the measured results.
- `hatch_build.py`: cargo build, plugin staging, wheel tagging, license
  inclusion.

## sandbox

`sandbox/level-check`, `sandbox/level-webp-check` and `sandbox/posterize-check`
hold real manga pages for manual and benchmark runs. they are a private working
tree: read them, run them through the plugin, and name the directories where a
command needs a path, but do not commit them, copy them anywhere else, or quote
their contents. `.gitignore` already excludes `sandbox/`.

`posterize-check` is the useful one for dimension handling, because its pages are
four different sizes including a 5806x4128 spread and two widths that differ by a
single pixel. `level-webp-check` is the useful one for conversion, because a
lossy webp arrives as limited range YUV420P8 at an odd width, which `resize`
refuses; `docs/BENCH.md` has the detail.

## hard constraints from the crate

`vapoursynth4-rs` 0.6.0 has four traps that still shape this tree.
`docs/FINDINGS.md` §2 records the 0.5.1 findings behind them.

- `Core::create_video_filter` never passes `VSFilterFlags`. a GPU-output
  filter is built with `VideoNode::new`, which does, and the node is handed to
  the output map with `MapMut::set(key!(c"clip"), Value::VideoNode(node),
  AppendMode::Replace)`. `VideoNode::new` returns `Option`, so a failed
  creation cannot escape as a null node.
- pass `None` to `FilterRegister::new`. API 4's plugin `registerFunction` takes
  no free callback, so any `functionData` leaks for the life of the plugin. read
  every argument from the input map in `Filter::create` instead.
- write total code. the release profile sets `panic = "abort"`, so a panic
  aborts the host process rather than failing one frame, and the binding's own
  panic recovery is unsound for a formatted panic payload. no `unwrap`, no
  panicking index, fixed-size arrays over `Vec` where the bound is known, and
  clamp or saturate rather than assert.
- bind the dependency array before taking a reference to it.
  `Dependencies::new(&array)` is correct; `impl From<[T; N]> for &Dependencies`
  returns a reference to a temporary.

three smaller ones: property keys must be ascii alphanumeric or underscore
because `KeyStr::from_cstr` asserts, `MapRef::from_ptr` is crate-private so a
mutable property map comes from `VideoFrameMut::properties_mut`, and the
upstream `VideoFrame` cannot be built from an owned GPU pointer. a GPU-resident
output frame is assembled by `src/vulkan.rs` through `newVideoFrame2` from a
seed frame, which shares the planes and leaves the returned frame as their
only owner.

## local build and test

the crate builds both a `cdylib` for VapourSynth and an `rlib` for `tests/`.
keep both in `crate-type`, or the integration tests stop linking.

```powershell
cargo build --release --locked
cargo test --locked
cargo clippy --all-targets --locked -- -D warnings
cargo fmt --check
```

clippy warnings are failures. keep the `-D warnings` flag so clippy cannot
report success while emitting warnings.

the development python is `.venv\Scripts\python.exe` (3.12, VapourSynth R80). the
test extras add numpy, which the validator needs:

```powershell
uv sync --extra dev --extra dev-tests
.venv\Scripts\python.exe tests\check-nimages.py
```

run the validator after any change to `src/filters/`, `src/lib.rs` or a fixture.
`uv sync` builds the wheel, which runs cargo and installs the plugin into the
venv, so the validator always sees the current source.

to install a hand-built plugin instead, in the directory layout vapoursynth
reads, with `manifest.vs` holding the header and `vs_nimages`:

```powershell
cargo build --release
$plugin = ".venv\Lib\site-packages\vapoursynth\plugins\nimages"
New-Item -ItemType Directory -Force -Path $plugin | Out-Null
copy target\release\vs_nimages.dll $plugin
Set-Content -Path "$plugin\manifest.vs" -Value "[VapourSynth Manifest V1]`nvs_nimages"
.venv\Scripts\python.exe -c "import vapoursynth as vs; print([p.identifier for p in vs.core.plugins()])"
```

## filter contract

things worth knowing before touching `src/filters/`. `README.md` has the full
argument and property tables.

- a filter checks the format the node declares, and re-checks the format of each
  frame. a clip whose dimensions or format vary reports `Undefined`, and only the
  frame can answer for it.
- `PeakStats` and `PeakGrayShades` take an integer Gray, YUV or RGB clip from 8 to
  16 bits. a Gray clip counts its one plane, a YUV clip plane 0, which is luma,
  and an RGB clip the reference's fixed-point luma of its three planes, so an
  RGB page with equal planes reports what the same page as gray does. `Levels`
  and `Posterize` take any 8 bit integer family and rewrite every plane.
  `Deblur` takes Gray, RGB and YUV integer and float formats and moves luma
  alone, with chroma carried through and an RGB delta limited to the gamut each
  pixel has left.
- every plane walk uses the frame's own `frame_width`, `frame_height` and
  `stride`, so variable dimensions and subsampled chroma both work. samples are
  one byte apart: VapourSynth hands an RGB24 frame out as three separate plane
  buffers, not as one interleaved buffer, so the walk is the same as for Gray.
- `PeakStats` and `PeakGrayShades` copy the input frame, so pixels and properties
  both survive, and then attach their own properties.
- `Levels` and `Posterize` allocate from the input frame's format and pass the
  input as `prop_src`, which is what carries the properties onto the output.
- `Deblur` copies the input frame before it writes, so the planes it does not
  touch and the input's properties both survive byte for byte. its kernels take
  their scratch space from a pool, one workspace per concurrently evaluated
  frame.
- `NImagesGrayShades` and `NImagesGrayShadePercentages` are always both present
  and always the same length. a zero-length array is a valid property, so the
  empty case writes both rather than omitting them.
- `Levels(use_props=True)` reads `NImagesBlackLevel` and `NImagesWhiteLevel` per
  frame, so it fails at frame time, not at creation, when they are missing.
- `peak_offset` is a code value, added to the black point before the curve is
  built. it is not a percentage point, which is the `nmanga` cli bug recorded in
  `docs/FINDINGS.md` §7.
- `auto_gamma` refuses a black point of 128 or more, because the expression is
  undefined there.
- `Posterize(method=1)` solves the levels for each frame from plane 0's
  histogram with Lloyd-Max, and `method=0`, the default, spaces them evenly. under
  `gpu=1` the histogram comes from the device and the solve stays on the host.
- every filter takes `debug:int:opt`. it writes a settings line on the first
  frame it is asked for and a stage timing line per frame, both through
  `core.log`, so a host collects them with `add_log_handler`. `tools/bench.py`
  parses those lines, so changing their shape means changing `DebugLog` too.
- do not build a log line from `Core::get_video_format_name`. see
  `docs/FINDINGS.md` §2.5: the name carries NUL padding and silently kills the
  line.

## golden vectors

`tools/golden.py` needs numpy, scipy and pillow, which the `golden` extra
provides:

```powershell
uv run --extra golden tools\golden.py --nmanga-path ..\nao-manga-rls
uv run --extra golden tools\golden.py --check
```

`--check` fails when a committed fixture is stale, so run it after touching
anything that changes a fixture's inputs. it compares the data files only:
`manifest.json` records the interpreter and library versions a run used, so it
differs between machines even when the data is current, and a mismatch there is
reported as a note rather than a failure. the generator self-checks the peak
reference against `scipy.signal.find_peaks` on every run and aborts on any
disagreement with `nmanga`, so a failure there means the reference moved, not
that the fixtures need accepting.

## benchmarks

`tools/bench.py` times the python reference against the plugin on the same pages,
one pipeline per process so peak resident memory is comparable, and reports the
per-stage split. it needs numpy, scipy and pillow, so it runs with both extras:

```powershell
uv run --extra golden --extra dev-tests tools\bench.py
uv run --extra golden --extra dev-tests tools\bench.py --write docs\BENCH.md
```

`--write` replaces the block between the `<!-- bench:start -->` and
`<!-- bench:end -->` markers in `docs/BENCH.md`. every run uses a 512 MiB frame
cache, which is what a caller would set for a manga volume and far below the
core's default; `--cache MB` moves it. run it before changing anything that
affects per-page cost, and keep the prose around the block honest about what is
and is not comparable: decoding differs by library, and the plugin side does not
write files because no VapourSynth writer is installed.

`tools/deblur_fanin.py` is the aggregate measurement: 13 frames through
`std.AverageFrames`, one pull, a fresh node per repeat. `--device` adds the
Vulkan engine, `--sweep` walks the frames in flight, and `--vram MB` bounds
`core.max_vram_cache_size`, which is what keeps a 24 MP run from exhausting the
card:

```powershell
.venv\Scripts\python.exe tools\deblur_fanin.py --device --sweep
```

## readme

README.md is the user-facing entry point. Keep it short and practical: explain
what the plugin does, how to install and use it, supported inputs, and public
filter arguments. Use a runnable example and concise reference tables. Keep
implementation history, benchmark results, and internal validation details in
their existing docs. Do not add links to docs/improvements/ or move improvement
notes into README.md.

## writing style

prose in `AGENTS.md`, `README.md` and code comments is lowercase and direct.

- say what the code does and why, not what it visibly is
- no `we`, no `our`, no `should`, no `might`. state the rule or the fact
- prefer the concrete number or path over a description of it
- do not end a list item with `;`. a full stop is fine, as in the sibling
  repositories
- code comments keep the same directness but may use any capitalization
