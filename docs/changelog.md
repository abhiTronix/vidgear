<!--
===============================================
vidgear library source-code is deployed under the Apache 2.0 License:

Copyright (c) 2019 Abhishek Thakur(@abhiTronix) <abhi.una12@gmail.com>

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

   http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
===============================================
-->

# Release Notes

## v0.4.1 (2026-12-20)

???+ tip "New Features"
    - [x] ⚡️ **FFGear: Video Stabilization:**
        * Added `-stabilize` option _(`True` for defaults, or a dictionary of settings e.g. `{"shakiness": 8, "smoothing": 30}`)_ to stabilize shaky video files through FFmpeg's `vid.stab` filters, before frames reach your code _(#510)_.
        * Requires `deffcode>=0.3.3` and FFmpeg built with `libvidstab`. If stabilization isn't possible _(e.g. live sources)_, FFGear logs a warning and returns the original frames.
        * Reads the whole source once before the first frame. For cameras and other live sources, use the Stabilizer class instead.
    - [x] 🚩 **StreamGear:** Added `-ffprefixes` _(list)_ attribute for FFmpeg options before the `-video_source` input in Single-Source Mode _(e.g. `-rtsp_transport`, `-protocol_whitelist`, `-ss`, `-hwaccel`)_, also used when validating the source _(#504)_.
    - [x] 🚩 **NetGear_Async:** Added `send_hwm` attribute _(sender queue length with `zmq.PUSH/zmq.PULL` pattern, default `4`)_, same as NetGear _(#506)_.

??? success "Updates/Improvements"
    - [x] **Dependencies:** Raised minimum version: `deffcode>=0.3.3`; updated `poetry.lock`.
    - [x] **StreamGear:** `-enable_force_termination` now kills FFmpeg if it ignores `SIGTERM` for 2 seconds, instead of waiting for it forever _(#502)_.
    - [x] **Helper:** `validate_video` also accepts a list of FFmpeg input arguments, same as `validate_audio` _(#504)_.
    - [x] **NetGear/NetGear_Async:** With `zmq.PUB/zmq.SUB` pattern, the sender now waits 0.5 seconds before its termination signal _(`close()`, `aclose()` or NetGear's `send(None)`)_, so it's no longer dropped behind the last queued frame and receivers end promptly. It's still best-effort _(#507)_.
    - [x] **Tests:**
        * **FFmpeg on Windows:** Added `test_stop_process_tree` for stopping FFmpeg behind a launcher shim _(#502)_, `test_disable_ffmpeg_window` for FFGear _(abhiTronix/deffcode#113)_, and `test_check_output_no_window` for FFmpeg checks.
        * **FFGear:** Added `test_stop_from_multiple_threads` for simultaneous `stop()` calls _(#508)_, and `test_stabilize`/`test_stabilize_fallback` for `-stabilize` _(#510)_.
        * **WriteGear:** Added `test_output_params_order` _(#501)_.
        * **StreamGear:** Added `test_ss_ffprefixes`/`test_ffprefixes_invalid` _(#504)_.
        * **NetGear/NetGear_Async:** Added `test_pubsub_termination_delivered`/`test_netgear_async_pubsub_termination` for the `zmq.PUB/zmq.SUB` termination signal _(#507)_.
        * **NetGear_Async:** Added `test_netgear_async_push_queue_bounded` for `send_hwm` _(#506)_, and `test_netgear_async_client_server_gone` for a client whose server is gone.
        * **NetGear_Async's `aclose()`:** Added `test_netgear_async_aclose_cancelled`, `test_netgear_async_aclose_cancelled_busy_executor`, `test_netgear_async_aclose_in_cancelled_task`, `test_netgear_async_aclose_from_generator`, `test_netgear_async_aclose_other_loop`, `test_netgear_async_aclose_stuck_task`, `test_netgear_async_aclose_pending_reply`, `test_netgear_async_aclose_overlapping` and `test_netgear_async_aclose_overlapping_generator`.
        * **Logging:** Added `test_check_gstreamer_support_logging` _(#503)_, and `test_generate_webdata_logging` _(#505)_.
        * **CamGear:** `test_stream_mode_valid` is now xfailed when YouTube refuses the stream.
    - [x] **Docs:** Documented WriteGear's parameter order around an extra `-i`, and fixed the `-clones` example that had input options below it _(#501)_.
    - [x] **Docs:** Added FFGear video stabilization usage example, parameter and FAQ; compared it with the Stabilizer class _(#510)_.

??? danger "Breaking Updates/Changes"
    - [ ] 💥 **FFGear:** Requires `deffcode>=0.3.3`.
    - [ ] ⚠️ **WriteGear:** `-vcodec` and `-pix_fmt` placed above an extra `-i` in `output_params` now always apply to the output. To set them for that input, define the input with `-clones` instead _(#501)_.
    - [ ] ⚠️ **NetGear_Async:** With `zmq.PUSH/zmq.PULL` pattern, the Server's `task` now raises `TimeoutError` if its queue stays full for `timeout` seconds _(no client, or a stalled one)_, instead of queueing up to 1000 frames _(#506)_.

??? bug "Bug-fixes"
    - [x] **WriteGear/StreamGear/FFGear/WebGear/Helper:** Fixed the real FFmpeg left running on Windows after a forced stop _(timeout, cancellation or client disconnect)_, when `ffmpeg` is a launcher shim _(e.g. Chocolatey)_. The whole process tree is now stopped, which needs `deffcode>=0.3.3` _(installed with `core` and `asyncio` extras)_ _(#502)_.
    - [x] **FFGear:** Fixed `-disable_ffmpeg_window` giving no frames and opening an FFmpeg window on Windows when `ffmpeg` is a launcher shim _(e.g. Chocolatey)_. FFmpeg checks no longer flash console windows in windowed apps either. Both are fixed in `deffcode>=0.3.3` _(abhiTronix/deffcode#113)_.
    - [x] **FFGear:** Fixed `stop()` crashing with `AttributeError` when called from multiple threads at the same time _(e.g. WebGear's `shutdown()` together with Uvicorn's own)_. Later callers now wait for the first one _(#508)_.
    - [x] **WebGear:** Fixed the same race in `shutdown()` _(#508)_.
    - [x] **WriteGear:** Fixed `-disable_ffmpeg_window` opening an FFmpeg window on Windows when `ffmpeg` is a launcher shim _(e.g. Chocolatey)_. FFmpeg now starts with `CREATE_NO_WINDOW` instead of `DETACHED_PROCESS`.
    - [x] **WriteGear:** Fixed output-only parameters _(e.g. `-vcodec`, `-crf`, `-preset`, `-b:v`, `-pix_fmt`)_ placed above an extra `-i` in `output_params` being applied to that input, which made FFmpeg fail. They're now moved below it, while input options _(e.g. `-f`, `-ss`)_ keep their position _(#501)_.
    - [x] **WriteGear:** Fixed `-codec:v` being overridden by the default encoder. It's now an alias of `-vcodec`, same as `-c:v`.
    - [x] **NetGear_Async:** Fixed the `zmq.PUSH/zmq.PULL` sender queueing up to 1000 raw frames in memory _(about 6 GB at 1080p)_ with a slow or absent receiver _(#506)_.
    - [x] **NetGear_Async:** Fixed `aclose()` leaving the ZMQ context open or ignoring the cancellation when cancelled, and waiting forever for a frame generator that doesn't stop.
    - [x] **NetGear_Async:** Fixed overlapping `aclose()` calls _(such as `close()` inside an `async with` block)_ raising `ZMQError`, hanging forever, or aborting the process. Later calls now wait for the first one.
    - [x] **NetGear_Async:** Fixed the client hanging forever with `zmq.PAIR` pattern, if the server disappears before the client's reply. The reply is now bounded by `timeout`. The server also no longer takes a late reply to a frame for the client's termination confirmation.
    - [x] **Helper:** Fixed FFmpeg checks _(version, encoders, pixel formats, etc.)_ flashing console windows in windowed apps on Windows, even with WriteGear's `-disable_ffmpeg_window`. `check_output` now always uses `CREATE_NO_WINDOW`.
    - [x] **Helper:** Fixed `check_gstreamer_support(logging=False)` still logging a `GStreamer not found!` warning _(#503)_.
    - [x] **WebGear/WebGear_RTC:** Fixed a `CRITICAL` message about missing data-files on a normal first run, even with `logging=False`. It's now logged only when existing data-files are overwritten _(#505)_.

??? question "Pull Requests"
    * PR #513
    * PR #512
    * PR #511
    * PR #509

## v0.4.0 (2026-12-13)

??? success "Updates/Improvements"
    - [x] **WriteGear:** `-input_pixfmt` with planar/semi-planar YUV formats _(`yuv*`/`nv*`/`p0*`/`p2*`/`p4*`, 8 to 16-bit, e.g. `yuv420p9le`/`yuv420p10le`/`p010le`/`nv20le`)_ accepts 2D `uint8`/`uint16` frames with stacked planes _(`(H*1.5, W)` for 4:2:0, `(H*2, W)` for 4:2:2, `(H*3, W)` for 4:4:4)_, as yielded by FFdecoder/FFGear with `-enforce_cv_patch` or `frame_format="null"`, and derives the real height from them.
    - [x] **Dependencies:** Raised minimum versions: `deffcode>=0.3.1` _(whole stacked-plane YUV frames)_, `uvicorn>=0.56.0` and `uvloop>=0.24.0`; updated `poetry.lock`.
    - [x] **CI:**
        * Azure macOS jobs install brew dependencies from Intelbrew bottles, as Homebrew no longer ships Intel macOS bottles.
        * Azure fetches the Codecov CLI signing key from `codecovsecops`; bumped `codecov/codecov-action` to v7 on Linux.
        * CircleCI Windows pipeline now installs FFmpeg on system `PATH` via Chocolatey, since FFmpeg is no longer auto-downloaded on Windows by `deffcode>=0.3.1` _(#479)_.
        * Backend pipelines run `tests/backend`, and changes only to `tests/frontend` no longer trigger them _(#491)_.
    - [x] **Tests:**
        * WriteGear `test_write` covers stacked-plane `yuv420p`, `nv12`, `yuv422p`, `yuv420p9le`, `yuv420p10le`, `p010le`, `yuv420p12le` and `frame_format="null"` frames, and 2D YUV frames declared with a packed or 10-bit `-input_pixfmt`; it now fails when mismatched frames aren't rejected.
        * Added WriteGear `test_write_stacked` for stacked-plane frames with odd dimensions and 0-padded `-input_pixfmt` _(e.g. `yuv420p0le`)_.
        * Removed FFmpeg auto-download tests; added coverage for the missing FFmpeg message and the ignored `-ffmpeg_download_path` parameter _(#479)_.
        * Moved test-suite from `vidgear/tests` to `tests/backend`, next to `tests/frontend`, so all tests live under one top-level `tests/` folder; `pytest` now runs `tests/backend` by default _(#491)_.
    - [x] **Docs:**
        * Documented stacked-plane YUV frames for `-input_pixfmt`; updated FFGear's `deffcode` install requirement.
        * Merged WriteGear, StreamGear and FFGear FFmpeg installation docs into one shared [FFmpeg Installation](installation/ffmpeg_install/) page, which also covers WebGear; old pages now link to it _(#479)_.
        * Windows FFmpeg installation docs now recommend WinGet, Chocolatey and Scoop, instead of auto-installation _(#479)_.
        * Added breaking-change warnings for removed FFmpeg auto-download on Windows to FFmpeg installation, WriteGear, StreamGear and WebGear docs _(#479)_.
        * Updated "Running Tests" contribution docs for `tests/backend` and added frontend test instructions, including OpenCV, `asyncio` extra and FFmpeg prerequisites _(#491)_.

??? danger "Breaking Updates/Changes"
    - [ ] 💥 **FFGear:** Requires `deffcode>=0.3.1`, which no longer auto-downloads FFmpeg on Windows _(#479)_.
    - [ ] 💥 **WriteGear/StreamGear/WebGear:** FFmpeg is no longer auto-downloaded on Windows. With no `custom_ffmpeg`, they use `ffmpeg` from the system `PATH`, as on Linux and macOS _(#479)_.
    - [ ] 💥 **Helper:** Removed `download_ffmpeg_binaries()`, `TimeoutHTTPAdapter`, and `get_valid_ffmpeg_path()`'s `ffmpeg_download_path` parameter _(#479)_.
    - [ ] ⚠️ **WriteGear/StreamGear:** `-ffmpeg_download_path` parameter is deprecated and ignored, with a logged warning _(#479)_.
    - [ ] ⚠️ **WriteGear/StreamGear/WebGear:** Missing FFmpeg messages now link to the FFmpeg installation docs, and WriteGear shows its install hint on Windows too _(#479)_.
    - [ ] ⚠️ **Dependencies:** Removed `requests` runtime dependency _(only used by FFmpeg auto-download)_ _(#479)_.

??? bug "Bug-fixes"
    - [x] **WriteGear:** Fixed `-input_pixfmt` rejecting YUV 4:2:0/4:2:2 frames from FFdecoder/FFGear _(e.g. FFGear's "Transcoding NV12 frames" recipe)_ with `Frames (1 channels, uint8) don't match`, and silently writing wrong-sized video from 10-bit ones _(#494)_.
    - [x] **WriteGear:** Stacked-plane YUV frames whose width/height don't fit `-input_pixfmt`'s chroma subsampling _(e.g. odd height with `yuv420p`)_ now raise `ValueError` instead of FFmpeg silently dropping frames; fixed `ZeroDivisionError` with 0-padded formats _(e.g. `yuv420p0le`)_.
    - [x] **FFGear:** Fixed older installed `deffcode` versions passing the import check; `deffcode>=0.3.1` is now always enforced.

??? question "Pull Requests"
    * PR #499
    * PR #498
    * PR #497
    * PR #496

## v0.3.9 (2026-12-10)

??? tip "New Features"
    - [x] ⚡️ **CamGear: Open-time properties:**
        * `CAP_PROP_HW_ACCELERATION`, `CAP_PROP_HW_DEVICE`, `CAP_PROP_HW_ACCELERATION_USE_OPENCL`, `CAP_PROP_OPEN_TIMEOUT_MSEC`, `CAP_PROP_READ_TIMEOUT_MSEC`, `CAP_PROP_N_THREADS`, `CAP_PROP_VIDEO_STREAM`, `CAP_PROP_AUDIO_STREAM` and `CAP_PROP_IMAGE_SEQ_START` in `options` are now passed to `cv2.VideoCapture` at open time, enabling hardware-accelerated decoding and timeouts.
        * If the selected backend rejects them _(e.g. MSMF, GStreamer)_, CamGear warns and reopens the source without them.
    - [x] 🚩 **CamGear:** Added `with CamGear(...) as stream:` context manager support.
    - [x] 🚩 **YT_backend:**
        * Prefers H.264 streams at equal resolution via yt-dlp's `format_sort` _(overridable in `STREAM_PARAMS`)_, which every OpenCV/FFmpeg build decodes.
        * `STREAM_RESOLUTION` labels now match the short side _(or the long side for non-16:9 videos)_ within 2%, so cropped _(`1280x718`)_, ultrawide and vertical videos get labels.
    - [x] ⚡️ **WriteGear: VideoWriter properties in Non-Compression Mode:**
        * Any `VIDEOWRITER_PROP_*` key in `output_params` _(e.g. `VIDEOWRITER_PROP_QUALITY`, `VIDEOWRITER_PROP_HW_ACCELERATION`, and OpenCV 5.1's `VIDEOWRITER_PROP_BITRATE`, `VIDEOWRITER_PROP_CRF`, `VIDEOWRITER_PROP_PRESET`, `VIDEOWRITER_PROP_GOP_SIZE`)_ is now passed to `cv2.VideoWriter` at open time and applied with `set()` afterwards.
        * If the selected backend/codec rejects them, WriteGear warns and opens the writer without them.
    - [x] 🚩 **ScreenGear:**
        * `mss` is now the default backend when `dxcam` isn't used, capturing the primary monitor.
        * `monitor=0` captures all monitors combined with `mss`.
    - [x] 🚩 **PiGear:** Added `read(return_metadata=True)`, returning a `(frame, metadata)` tuple from the same Picamera2 capture, and a read-only `metadata` attribute with the latest frame's metadata _(e.g. `SensorTimestamp`, `ExposureTime`, and Raspberry Pi AI Camera (IMX500) output tensors)_.
    - [x] 📦 **WebGear & WebGear_RTC: Bundled Default Themes:**
        * Default theme data-files _(WebGear & WebGear_RTC Default Theme `v0.2.0`)_ now ship inside vidgear package _(`vidgear/gears/asyncio/webdata`)_, and Auto-Generation copies them locally instead of downloading them from `vidgear-vitals` repository.
        * Both APIs now work fully offline _(e.g. air-gapped devices & containers)_ even on first run, and data-files always match the installed vidgear version.
        * `custom_data_location`, `overwrite_default_files` and `skip_generate_webdata` work as before.

??? success "Updates/Improvements"
    - [x] **CamGear:**
        * Unsupported, invalid or non-`CAP_PROP_*` options and invalid colorspaces are discarded with a warning instead of silently.
        * Colorspace conversion failures are discarded with a warning in both `__init__` and the reading thread.
        * Stream Mode errors now include the underlying yt-dlp error.
    - [x] **YT_backend:** `std_headers` mapped to per-instance `http_headers` instead of mutating yt-dlp's global headers; removed no-op `dump_single_json`.
    - [x] **Helper:** `capPropId` returns `None` for non-integer `cv2` attributes _(e.g. `VideoCapture`)_.
    - [x] **Asyncio Helper:** `generate_webdata` copies bundled data-files via `importlib.resources`, without copying permission bits _(so read-only installs don't make copies read-only)_, and leaves other files at given path untouched.
    - [x] **Setup:** Bundled theme data-files declared as package-data in `pyproject.toml`, adding ~24KB to the wheel.
    - [x] **PiGear/ScreenGear:** Colorspaces must be `COLOR_*` names.
    - [x] **PiGear:**
        * Picamera2 backend detects hardware failures with Picamera2's own capture timeout _(`capture_request(wait=...)`)_ instead of a watchdog thread; the legacy watchdog now sleeps instead of busy-spinning.
        * `HWFAILURE_TIMEOUT` accepts `1.0` and `10.0`, and is never shorter than two frame intervals, so slow framerates aren't reported as hardware failures.
        * `stop()` always closes the camera _(even without `start()`)_, so it can be reopened in the same process; threads join with a timeout; `read()` returns `None` after `stop()`.
        * Picamera2 logging uses `logging` levels instead of deprecated `Picamera2.DEBUG`/`WARNING`.
        * `framerate` attribute reports the measured rate for USB cameras, which ignore the requested `framerate`.
        * Custom `format` warning now fires when `colorspace` is missing _(was inverted)_; USB cameras warn that `MJPEG` frames are RGB and `YUYV` frames are packed.
        * Legacy `picamera` backend logs a deprecation warning.
    - [x] **Stabilizer:** Always uses `cv2.estimateAffinePartial2D`.
    - [x] **ScreenGear:**
        * All backends now output contiguous 3-channel `BGR` frames _(`dxcam` captures `BGR` directly)_.
        * `read()` returns `None` once the stream is stopped or the capture thread fails.
        * `dxcam_target_fps` defaults to `60` _(`0` disabled pacing)_; values `<= 0` are ignored.
        * Incomplete capture-area dimensions are ignored with a warning; `backend` given with `monitor` warns.
        * Init errors now keep their cause _(`raise ... from e`)_; on Wayland, the error suggests a pyscreenshot `backend`.
        * Grab code merged into one private method.
    - [x] **Dependencies:** Raised minimum versions: `yt-dlp>=2026.12.6`, `simplejpeg>=1.10.1`, `msgspec>=0.23.0`, `aiortc>=1.17.2`, `uvicorn>=0.55.0`, `picamera2>=0.3.20` _(PiGear: native capture timeouts)_, and `paramiko>=5.1.0`/`tornado>=6.6.2` _(Windows)_; updated `poetry.lock`.
    - [x] **CI:**
        * Linux tests run under `xvfb-run`, so ScreenGear is tested on all CI platforms; `pyscreenshot` installed explicitly.
        * Added GitHub Actions workflow running Playwright frontend tests of bundled themes in real Chromium _(moved from `vidgear-vitals`)_, triggered by asyncio or theme changes only.
        * Ruff now also lints and format-checks `tests/`; applied `ruff format` repo-wide, CI fails on format drift, and `ruff` is pinned to `0.17.6`.
        * CircleCI: `testing` pushes are diffed against the previous pipeline's commit _(running all tests when it can't be resolved)_, so multi-commit pushes ending in a docs-only commit no longer skip tests; PR path-filter now skips the same docs/theme-only changes as the push filter.
    - [x] **Tests:**
        * Rewrote ScreenGear tests to check frame shape, channels and capture-area size per backend, monitor indexes, errors, `read()` after `stop()` and `dxcam`; re-enabled them on Windows.
        * Rewrote CamGear Stream Mode tests to check frames and resolutions, with `pytest.raises` for invalid URLs and playlists; added mocked yt-dlp resolution-label and header tests.
        * Network playback test now serves the test video locally with FFmpeg.
        * Tests point `SSL_CERT_FILE` to `certifi`'s CA bundle when unset, so `https://` sources work with `opencv-python` wheels _(their bundled FFmpeg looks for CA certificates in a build-host path)_.
        * Added CamGear tests for open-time properties, invalid options/colorspaces, context manager, `stop()` without `start()`, and GStreamer pipelines _(when OpenCV is built with GStreamer)_; added `capPropId` tests.
        * GStreamer support test now checks against OpenCV's build information.
        * Added WriteGear Non-Compression test for `VIDEOWRITER_PROP_*` properties, including one the backend rejects.
        * Added Playwright frontend tests for WebGear _(H.264, MJPEG fallbacks, fullscreen, error pages, static assets)_ and WebGear_RTC _(stream & performance overlay, multiple viewers, offer failures, reload, reconnect, fullscreen, error pages, static assets, zero third-party requests)_ themes under `tests/frontend`, served from bundled data-files.
        * Added test for bundled data-files being copied byte-identical, kept unless overwritten, and extra files left untouched; dropped obsolete download-timeout handling from WebGear data-files tests.
        * WebGear_RTC tests skip when PyAV import fails on binary incompatibility _(intermittent with Windows wheels)_; fixed NetGear_Async PUB/SUB test race on Windows _(subscriber now binds before PUB connects)_.
        * Added a fake `picamera2` and PiGear tests for its Picamera2 backend _(framerate, USB cameras, sensor mode, option validation, invalid config, init and capture failures, backend choice, `stop()`, watchdog CPU, hardware failure, metadata, format warnings)_, plus hardware tests that run on a Raspberry Pi; `pytest.raises` replaces `xfail` in existing cases; `pigear.py` is no longer excluded from coverage.
    - [x] **Docs:**
        * Documented open-time properties, hardware-accelerated decoding, `format_sort`/`js_runtimes` in `STREAM_PARAMS`, YouTube codec/JavaScript runtime requirements, and approximate resolution labels.
        * Added Deep Learning examples with CamGear _(YuNet face detection, YOLOX object detection, VitTrack tracking, MOG2 motion detection)_ that work with OpenCV 4.x and 5.x, and notes on APIs removed in OpenCV 5.x.
        * Added CamGear FAQs for GPU decoding and `certificate verify failed` errors; noted `-1` from `get()` on OpenCV 5.x.
        * Updated OpenCV requirement to 4.5.2+ in installation docs and README, fixed OpenCV `3.4` links, mislabelled VideoWriter links and `cv2.write()` references.
        * Documented `VIDEOWRITER_PROP_*` properties in WriteGear Non-Compression Mode.
        * Added CamGear context manager example; restructured README WebGear modes into MJPEG/H.264 list.
        * Updated citation to VidGear v0.3.8 with new Zenodo DOI.
        * WebGear & WebGear_RTC: Updated Auto-Generation process, FAQs, README and default theme links for bundled data-files; removed `download_webdata` from helper reference.
        * Fixed WriteGear GStreamer examples: the `output_params` snippet didn't enable GStreamer Pipeline Mode, and `avenc_mpeg4` ignored its `bitrate`, so the examples now use `x264enc bitrate=1000` _(1 Mbps)_ with `I420` frames.
        * ScreenGear: fixed `(gpu_idx, monitor_idx)` tuple order, `0` _(not `-1`)_ for all monitors, `pyscreenshot` link and backend list _(now Wayland-focused)_; documented `dxcam_target_fps`, default `monitor`, and that `monitor` selects a `dxcam` output on Windows; retitled the dual-GPU `dxcam` FAQ.
        * PiGear: fixed `SyntaxError` examples, `auto_align_output_config` → `auto_align_output_size`, `exposure_compensation` in Picamera2 examples, `COLOR_YUV420p2BGR` tip, USB camera example _(`MJPEG` + `COLOR_RGB2BGR`)_ and `AnalogueGain` value.
        * PiGear: corrected `output_size` _(selects the sensor mode, doesn't override `resolution`)_, `camera_num` _(negative values warn)_, `HWFAILURE_TIMEOUT` and `colour_space` descriptions.
        * PiGear: documented `read(return_metadata=True)` and `metadata`, with AI Camera _(IMX500)_ object detection and classification and AI Kit _(Hailo)_ object detection examples adapted from `picamera2-examples`, `read()` semantics, USB `framerate` limitation and legacy `picamera` deprecation; updated FAQs, Picamera2 manual links and `apt full-upgrade` install step.

??? danger "Breaking Updates/Changes"
    - [ ] 💥 **OpenCV:** Dropped OpenCV 3.x support; VidGear now requires OpenCV 4.5.2 or newer _(4.x and 5.x)_.
    - [ ] 💥 **Helper:** Removed `check_CV_version`, and unused `dimensions_to_resolutions`.
    - [ ] 💥 **Asyncio Helper:** Removed `download_webdata` and `TimeoutHTTPAdapter` from `vidgear.gears.asyncio.helper`, as WebGear & WebGear_RTC no longer download data-files.
    - [ ] 💥 **ScreenGear:**
        * `mss` replaces `pyscreenshot` as the default backend; on multi-monitor X11, use `monitor=0` to keep capturing all screens.
        * `pyscreenshot` removed from the `core` and `asyncio` extras; install it yourself to use `backend`.
        * `monitor=` frames are now 3-channel `BGR` instead of 4-channel `BGRA`/`ARGB`.
        * An integer `monitor` with `dxcam` now selects the output _(monitor)_ on GPU `0`, not the GPU; the tuple is `(gpu_idx, monitor_idx)`.
        * Invalid values raise `ValueError` _(including bad `dxcam` GPU/output indexes)_, and `dxcam` on non-Windows raises `RuntimeError`, instead of `AssertionError`.
    - [ ] 💥 **PiGear:**
        * Invalid Picamera2 configuration _(e.g. unsupported `format`, odd size, out-of-range control)_ or legacy Picamera option now raises `ValueError`, instead of silently running a 640x480 4-channel default stream.
        * `sensor={"output_size": ...}` only selects the sensor mode, output frames keep `resolution` _(previously fell back to 640x480)_.
        * Invalid `framerate` or `resolution` now raises `ValueError` instead of `AssertionError` _(which `python -O` skipped)_.
        * `frame` and `metadata` attributes are now read-only.

??? bug "Bug-fixes"
    - [x] **CamGear:**
        * Fixed open-time properties being silently dropped by `set()`.
        * Fixed `read()` blocking forever when the reading thread failed _(e.g. resolution change on a running MSMF camera)_; the source is now always released.
        * Fixed `stop()` without `start()` leaking the source.
        * Fixed invalid colorspaces for the frames raising from `__init__`.
    - [x] **YT_backend:**
        * Fixed `720p` and other labels reverting to `best` for videos that aren't exactly 16:9.
        * Fixed AV1 streams being selected by default, which OpenCV 5.0 wheels can't decode on Linux.
        * Fixed `std_headers` leaking into every other `YoutubeDL` instance.
    - [x] **WriteGear:**
        * Fixed `-fourcc` being upper-cased, which made FFmpeg reject case-sensitive codes such as `mp4v` in `.mp4` files.
        * Fixed spurious "isn't a valid system path" warnings for GStreamer pipelines in GStreamer Pipeline Mode.
    - [x] **ScreenGear:**
        * Fixed capture area passed as `(top, left, width, height)`/`(left, top, width, height)` instead of `(left, top, right, bottom)` to `pyscreenshot` and `dxcam`, giving wrong size and position.
        * Fixed `dxcam` capture thread dying on every `start()`, which froze `read()` on the first frame; it now uses paced one-shot grabs, so a static screen no longer blocks the thread or `stop()`.
        * Fixed `dxcam` camera not being released, so a new ScreenGear reused the old region.
        * Fixed `monitor=0` being rejected and out-of-range indexes raising `IndexError`.
        * Fixed `AttributeError` from `get_error_details()` _(removed in mss 8.0)_ hiding `ScreenShotError`, and `NameError` from `ScreenShotError` without mss installed.
        * Fixed bare `ScreenGear()` failing on WSLg by forcing pyscreenshot's `pil` backend.
        * Fixed RGBA images from some `pyscreenshot` backends.
    - [x] **PiGear:**
        * Fixed `framerate` being ignored with Picamera2 _(overwritten by `configure()`)_.
        * Fixed watchdog thread busy-spinning a full CPU core, starving the capture thread _(~12 of 42 fps delivered on a Pi 3)_.
        * Fixed `enforce_legacy_picamera` switching every later PiGear instance in the process to legacy `picamera`.
        * Fixed camera never being closed, so reopening it failed with `Device or resource busy`; also on failed init.
        * Fixed `stop()` hanging forever on a blocked capture after a hardware failure.
        * Fixed `camera_num` warning printing a literal `{}`.

??? question "Pull Requests"
    * PR #492
    * PR #490
    * PR #489
    * PR #488

## v0.3.8 (2026-11-23)

??? tip "New Features"
    - [x] 🔀 **NetGear: PUSH/PULL pattern:**
        * Added `pattern=3` _(`zmq.PUSH/zmq.PULL`)_, matching NetGear_Async. Multi-Client mode load-balances frames between clients, Multi-Server mode fair-queues them.
        * Added `send_hwm` attribute _(sender queue length, default `4`)_; `send()` raises `RuntimeError` after `request_timeout` when no client takes frames.
    - [x] 🚩 **NetGear:**
        * Added `receive_timeout` attribute for patterns 2 and 3 _(`subscriber_timeout` kept as alias)_.
        * Added `allowed_ips` attribute, an optional Secure Mode whitelist of sender IPs.
        * Added `jpeg_compression_colorsubsampling` attribute _(`"444"`, `"422"` default, `"420"`, `"440"`, `"411"`)_.
        * `send(None)` now signals end of stream to the client(s).
    - [x] 🔐 **NetGear_Async:**
        * Added Secure Mode _(ZMQ CURVE)_ with `secure_mode`, `custom_cert_location` and `overwrite_cert` attributes, same keys as NetGear.
        * Added `aclose()` coroutine and `async with` support.
    - [x] ⬆️ **FFGear: deffcode `0.3.0`:**
        * Added `metadata` attribute with parsed source metadata, retained after `stop()` like `framerate`.
        * Multi-stream selection, cover-art-first sources and correct frame size for rotated sources, via deffcode `0.3.0`.
    - [x] 🚩 **StreamGear:** Allowed `-livestream` in Single-Source Mode _(adds `-re` for files)_.
    - [x] 🏗️ **Helper:**
        * `validate_video` now reads the first real video stream _(skipping cover art)_ and also returns display `rotation`, `dar`, `hdr` _(PQ/HLG)_ and first `audio_codec`.
        * Added `has_muxer_option` _(cached per FFmpeg path)_, `is_number`, `to_float`, `zmq_endpoint` and `load_curve_keys` helpers.
        * `dict2Args` emits a key with value `None` as a bare flag _(e.g. `{"-shortest": None}`)_.

??? success "Updates/Improvements"
    - [x] **NetGear:**
        * Receive thread owns its socket and polls, so `close()` returns promptly in every pattern; `recv()` blocks on a queue instead of busy-waiting.
        * Lazy-Pirate retries now reset after every successful exchange, and `max_retries=0` is rejected.
        * Frames JPEG can't encode _(non-`uint8`, or channels not matching the colorspace)_ are sent uncompressed with a one-time warning, instead of raising.
        * Each end decodes JPEG with its own `fastdct`/`fastupsample` flags; row-strided ROI crops are encoded without a copy; header and frame go out as one multipart message _(same wire format)_.
        * Invalid `pattern`/`protocol`/`jpeg_compression` values now always warn.
        * Reconnect messages logged as warnings instead of critical.
        * CURVE secret keys are created owner-only _(`0600`, dir `0700`)_, and Secure Mode fails fast without libzmq CURVE support.
        * SSH tunnel backend chosen by pyzmq _(pexpect on Linux/macOS, paramiko on Windows)_.
    - [x] **NetGear_Async:**
        * Uses the running event loop or owns a new one _(uvloop if installed)_, without setting process-wide loop policies _(deprecated, removed in Python 3.16)_.
        * Received frames are writeable; header and raw frame buffer go out as one zero-copy multipart message.
        * VideoGear frames are read off the event loop.
        * Lifecycle messages logged at INFO/DEBUG instead of critical.
    - [x] **StreamGear:**
        * Each rendition is capped with `-maxrate:v:N`/`-bufsize:v:N`, so manifests declare real bitrates.
        * Maps `0:V:0` plus first audio per rendition in DASH and HLS, so cover art, subtitles and extra tracks are ignored.
        * Copies source audio only when AAC, else encodes `aac`; raw PCM/Opus bitrate estimates clamped to `128k`.
        * Applies per-stream `-framerate` _(`-r:v:N`)_ with time-based keyframes, and merges `-x265-params` with the GOP.
        * Honours user `-s:v:0`/`-b:v:0`/`-b:a:0` for the primary stream, checks rendition aspect against DAR, and warns on HDR sources.
        * Checks FFmpeg supports required muxer options; live DASH segments default to 4s, fractional durations accepted, and options muxers don't use are dropped.
        * Re-running `transcode_source()` builds the same command, and `-streams` dicts are no longer mutated.
        * `-shortest` + `apad` with external audio; quieter silent mode, guarded `-progress_callback`, progress in seconds.
    - [x] **WriteGear:**
        * Extra inputs _(`-i` in `output_params`, `-clones` or `-ffpreheaders`)_ map `<pipe>:v:0` plus `<n>:a?`, pad audio with `apad` and add `-shortest`, so every frame is kept and infinite inputs end with the frames.
        * Defaults `-pix_fmt yuv420p` for `libx264`/`libx265` with 8-bit frames, padding odd sizes to even.
        * Frames are checked against `-input_pixfmt` _(warns on unsupported values)_, and `write()` errors include FFmpeg's returncode and stderr tail.
        * Skips write-access checks for URL/device outputs, warns about `-disable_ffmpeg_window` only when passed, and replaces validation `assert`s with exceptions.
        * Non-Compression Mode: float `-fps`, bool-only `-color`, and `isColor` derived from frames.
    - [x] **WriteGear/StreamGear:** FFmpeg's stderr tail is always captured.
    - [x] **FFGear:** `-enforce_cv_patch` BGR conversion keyed on decoded pixel format _(`yuv420p`, `nv12`, `nv21`)_ instead of `frame_format`, so `frame_format="null"` with a YUV filter _(e.g. CUDA)_ is converted too.
    - [x] **Helper:**
        * `get_supported_vencoders` and `get_supported_pixfmts` cached per FFmpeg path, saving two FFmpeg spawns on every WriteGear's first `write()`.
        * `deprecated()` warns about a parameter only when it is actually passed.
    - [x] **Dependencies:**
        * Replaced `msgpack` and `msgpack_numpy` with `msgspec>=0.20.0`.
        * Added `pexpect` _(non-Windows)_, `paramiko` _(Windows)_ and `tornado` _(Windows, required by pyzmq for Secure Mode authentication and Proactor event loops)_ to `core`/`asyncio` extras.
        * Raised minimum versions: `deffcode>=0.3.0`, `aiortc>=1.16.0` _(allows PyAV 18/19)_ and `pyzmq>=27.3.0`; bumped `dnspython` to `2.9.2` _(CVE-2026-128089)_.
        * Raised simplejpeg runtime check to `1.9.0` _(NetGear & WebGear)_, and updated `poetry.lock`.
    - [x] **Packaging:** Migrated `pyproject.toml` license to `Apache-2.0` SPDX expression _(`setuptools>=77.0`)_, and require `poetry>=2.0` for lock-version 2.1.
    - [x] **CI:**
        * Replaced AppVeyor with CircleCI Windows pipeline _(Python 3.11-3.14, path-filtered against PR base revision, coverage via `codecov-cli`)_, and updated README badge.
        * Ported `prepare_dataset.sh` from deffcode _(unified temp dir and download helper with retries, optional static FFmpeg build date, v4l2 permission setup)_.
        * `check_links.sh` now validates `#fragment` anchors across pages.
        * Install `pytest-timeout`, and pin `opencv-python` to `4.12.0.88` on Azure Pipelines.
    - [x] **Tests:**
        * Rewrote NetGear and NetGear_Async tests so they can fail: exact frame equality, no blanket `xfail`, free ports, per-test certificates, `pytest-timeout`, and failing on unhandled thread exceptions.
        * Added NetGear tests for PUSH/PULL, Secure Mode with default/LAN addresses, reconnect keeping CURVE, end-of-stream delivery, `send(None)`, `ipc`, corrupt/oversized JPEGs, JPEG fallback, retry budget and prompt `close()`; and NetGear_Async tests for malicious/malformed messages, bi-mode data round-trips and `asyncio.run()` usage.
        * Rewrote WriteGear and StreamGear tests to check decoded frames, counts, bitrates, fps, pix_fmt and audio; added synthetic cover art, subtitle, PCM, Opus, rotated, anamorphic and HDR sources, extra inputs, FFmpeg death and write-after-close cases.
        * Added FFGear tests for CV patch formats, multi-stream selection, cover-art-first and rotated sources, `-vf scale` parity and `metadata`; replaced flaky CPU-timing EOF busy-spin check.
        * Added WebGear_RTC test for stopping source mid-read.
        * Replaced `xfail`/"any exception passes" patterns with `pytest.raises`, and write outputs to `tmp_path`.
        * Tag HDR test clip via `setparams` for FFmpeg 8.1+, probe StreamGear HLS output with system FFmpeg on Linux, and use short ipc paths for macOS.
    - [x] **Docs:**
        * Updated NetGear and NetGear_Async docs, examples, FAQs and README for all of the above, and fixed broken examples.
        * Documented new StreamGear and WriteGear pipeline behaviour; fixed lossless x265, 60fps and `hls_out.mpd` StreamGear examples, and dropped `.avi` as WriteGear raw frames container.
        * Updated FFGear docs for deffcode `0.3.0` _(multi-stream, HLS rendition, anamorphic/HDR and rotated recipes)_; CUDA examples use `-fps_mode passthrough` and crop after `hwdownload`; added notes for FFmpeg older than 5.1.
        * Fixed broken links and stale anchors, and replaced removed `poetry shell` with `poetry env activate`.

??? danger "Breaking Updates/Changes"
    - [ ] 💥 **NetGear_Async:** New msgspec wire format _(header + raw frame buffer)_, incompatible with older NetGear_Async peers: upgrade both ends together. Bi-mode `data` keeps lists as lists and falsy values as-is _(were tuples and `None`)_.
    - [ ] 💥 **NetGear_Async:** `launch()` is a no-op in receive mode, and `close()` inside a running event loop schedules `aclose()` and returns its task.
    - [ ] 💥 **NetGear:** Multi-Server `recv()` always returns `(port, message, frame)` _(was `(port, frame)` when `message` was falsy)_.
    - [ ] 💥 **NetGear:** Secure Mode no longer whitelists the receiver's `address`; use `allowed_ips` to restrict sender IPs.
    - [ ] 💥 **NetGear:** `protocol="ipc"` uses `address` as the socket path _(default `<tempdir>/vidgear-<port>.ipc`)_ instead of `ipc://<address>:<port>`.
    - [ ] 💥 **NetGear:** No longer sets a `WindowsSelectorEventLoopPolicy` on Windows.
    - [ ] 💥 **StreamGear:**
        * Dropped default `-crf`; renditions are bitrate-capped instead.
        * Always uses `libx264` _(RGB input only changes `-pix_fmt`)_.
        * Raises `ValueError` on invalid `-video_source`/`-audio` or bad output paths instead of silent fallbacks.
        * Rejects non-`uint8` frames, and `stream()` after `close()`.
        * `-clear_prev_assets` deletes only StreamGear's own assets.
        * `-capture_stderr` deprecated _(no-op)_.
    - [ ] 💥 **WriteGear:**
        * `-output_dimensions` scales the output _(`-s W:H`)_ instead of setting the raw input size.
        * Raises on unsupported encoders _(`copy` allowed)_ and on GStreamer Pipeline Mode without GStreamer support, instead of silent fallbacks.
        * Rejects non-`uint8`/`uint16` frames, frames not matching `-input_pixfmt`, and `write()` after `close()`.
        * `-disable_force_termination` and `-capture_stderr` deprecated _(no-ops)_.
    - [ ] 💥 **FFGear:** Requires `deffcode>=0.3.0`; `-enforce_cv_patch` converts only 8-bit 4:2:0 _(other YUV layouts and bit depths returned unconverted)_.
    - [ ] 💥 **Helper:** `get_supported_pixfmts` returns a `dict` of pixel format to bits per pixel _(was `list`)_.

??? bug "Bug-fixes"
    - [x] **NetGear:**
        * Fixed Secure Mode denying every peer with default `address`, and remote senders with explicit addresses.
        * Fixed CURVE (and REQ/HWM options) being silently dropped on Lazy-Pirate reconnect.
        * Fixed frames queued at the receiver being discarded when the termination flag arrived.
        * Fixed `send(None)` crashing.
        * Fixed `protocol="ipc"` never connecting with default addresses.
        * Fixed receiver `close()` hanging forever with pattern 2, and cross-thread socket use.
        * Fixed `recv()` hanging forever when the receive thread failed; errors are now re-raised.
        * Fixed JPEG decompression bomb _(frames over 8K×8K are dropped)_ and a single corrupt JPEG ending the stream.
        * Fixed SSH ports containing `47` skipping the reachability check and corrupting the endpoint.
        * Fixed Multi-Client pattern 2 server never sending the termination flag.
        * Fixed Secure Mode authenticator thread dying on Windows _(Proactor loop without tornado)_, hanging `close()`.
    - [x] **NetGear_Async:**
        * Fixed remote-code-execution via `msgpack_numpy` pickle payloads.
        * Fixed `close()` crashing before `launch()`, hanging without a client, and leaking the ZMQ context.
        * Fixed `bidirectional_mode=False` raising with pattern 2/3 or a `source`, and `api=Backend.PIGEAR` without `source`.
        * Fixed bi-mode tuple detection mis-unpacking 2-row frames, and invalid `timeout` silently becoming `15.0`.
        * Fixed `recv_generator()` and bi-mode replies failing on a spurious pyzmq `zmq.Again` wakeup _(seen right after a CURVE handshake)_.
    - [x] **StreamGear:**
        * Fixed default `-crf` overriding every `-b:v:N`, so ABR ladder bitrates were ignored.
        * Fixed cover art, subtitles and extra tracks breaking or bloating output.
        * Fixed external `-audio` not replacing source audio in both DASH and HLS.
        * Fixed rotated sources losing orientation, and odd resolutions _(now rounded up to even)_.
        * Fixed `-clear_prev_assets` missing assets of new manifest names.
        * Fixed `close()` raising or leaking `BrokenPipeError` after FFmpeg died.
    - [x] **WriteGear:**
        * Fixed `-output_dimensions` mis-slicing frames into garbage.
        * Fixed extra inputs replacing piped video.
        * Fixed forced termination on `close()` dropping buffered frames.
        * Fixed `close()` raising or leaking `BrokenPipeError` after FFmpeg died.
        * Fixed grayscale frames not being written in Non-Compression Mode.
    - [x] **WebGear_RTC:** Fixed `terminate()` stopping the source while a `read()` was in flight _(access violation on Windows)_; `terminate()` now waits up to 5s.
    - [x] **Helper:**
        * Fixed `deprecated()` warning on every call instead of only when the parameter is passed.
        * Fixed `dict2Args` emitting literal `"None"` for valueless flags.
    - [x] **Scripts:** Restored write permissions on testing dir root, which made StreamGear and WriteGear reject every output path under `sudo` CI runs.

??? question "Pull Requests"
    * PR #486
    * PR #482
    * PR #481
    * PR #477
    * PR #475

## v0.3.7 (2026-11-07)

??? tip "New Features"
    - [x] ⚡️ **WebGear: Low-Latency H.264 Streaming:**
        * Added `streaming_mode` parameter _(`"mjpeg"` default/`"h264"`)_ and `h264_options` attribute. In `"h264"` mode, frames are encoded with FFmpeg _(`libx264 -preset ultrafast -tune zerolatency`, baseline profile)_ and streamed as complete H.264 Annex-B access units over a WebSocket at `/ws/<video endpoint>`, while `/video` MJPEG endpoint stays available as fallback.
        * Added `h264_access_units` async helper that groups NAL units into whole frames _(SPS/PPS/SEI bundled with IDR, multi-slice pictures kept together)_.
        * Reuses `custom_ffmpeg` parameter for the encoder, and falls back to MJPEG with a warning when FFmpeg or `source` is unavailable.
        * Homepage template now receives `streaming_mode` and `video_endpoint` context, so Default Theme follows `custom_video_endpoint` too.
        * Up to ~9x _(high-motion)_ to ~38x _(static)_ lower bandwidth than MJPEG at 1080p30, with ~50ms server-to-canvas latency on localhost.
    - [x] 💄 **WebGear Default Theme `v0.2.0`** _(vidgear-vitals)_:
        * Added off-thread WebCodecs `VideoDecoder` worker _(`videoFrameDecoderWorker.js`)_ with SPS-derived codec string and backlog dropping, `<canvas>` renderer, and automatic MJPEG fallback.
        * Added live telemetry HUD _(status, codec, resolution, FPS, bandwidth, decode latency)_.
        * Modernized dark theme with zero external dependencies _(native Fullscreen API, inline SVG icons, system fonts)_.
        * Added Playwright CI tests covering all streaming & fallback paths.
    - [x] 🌐 **WebGear_RTC:**
        * Added `codec` attribute _(`"VP8"`/`"H264"`)_ to force the negotiated video codec, replacing the no-op H265 codec-preference hack.
        * Added `ice_servers` attribute for STUN/TURN servers, applied to server-side peers and passed to the homepage template context _(`ice_servers`)_ for the browser.
        * `/offer` now returns a peer `id`, and `/close_connection` closes only the peer with that `id`.
        * Frames are paced at the source's `framerate` _(fallback 30fps)_, and FFGear `rgb24`/`rgba` frame formats stream with correct colors.
    - [x] 💄 **WebGear_RTC Default Theme `v0.2.0`** _(vidgear-vitals)_:
        * Added real-time performance overlay from WebRTC `getStats()` _(status, codec, resolution, FPS, bitrate, RTT, jitter-buffer, packet-loss)_ with stall detection.
        * Added auto-reconnect with backoff, `sendBeacon` peer close on page hide, capped ICE gathering, `ended` status on `503`, and relative endpoints _(reverse-proxy sub-paths)_.
        * Same modern dark theme as WebGear with zero external dependencies _(no axios, Font-Awesome, Google Fonts or hard-coded Google STUN)_.
        * Added Playwright CI tests.
    - [x] 🏗️ **Helper: Unified FFmpeg Execution (`helper.run_ffmpeg`):**
        * Added a shared primitive for one-shot FFmpeg runs, capturing exit code, a bounded stderr tail, progress, timeout and cancellation in one place. Used by WriteGear's `execute_ffmpeg_cmd` and StreamGear's Single-Source Mode.
    - [x] 🏗️ **WriteGear:**
        * `execute_ffmpeg_cmd` now returns a `subprocess.CompletedProcess` _(was `None`)_, and accepts `check` and `timeout` parameters.
        * Added `-capture_stderr` output parameter, `stderr_tail` property and `returncode` attribute; `write()` errors now include FFmpeg's stderr tail when capturing.
        * Added `timeout` parameter to `close()`.
    - [x] 🚩 **StreamGear:**
        * Added `-progress_callback` and `-capture_stderr` stream parameters, `stderr_tail` property and `returncode` attribute.
        * Added `timeout` parameter to `close()`; calling `close()` from another thread now cleanly cancels a running `transcode_source()`.
    - [x] 🚩 **FFGear:**
        * Added `timeout` parameter to `read()`, raising `TimeoutError` on stalled sources.
        * Added `framerate` attribute, and `returncode`/`stderr_tail` attributes retained from FFdecoder on `stop()`.
    - [x] 🚩**Stabilizer:**
        * Added `flush()` to retrieve frames still buffered by the ASW backend at end of stream, exposed in VideoGear via the `STABILIZER_FLUSH` option.
        * Added support for single-channel grayscale frames.

??? success "Updates/Improvements"
    - [x] **Helper:** `check_output` now defaults FFmpeg's `stdin` to `DEVNULL` and supports a `timeout` _(terminate, then kill)_.
    - [x] **WriteGear/StreamGear:** `stderr_tail` now returns a `list[str]` of lines _(empty when `-capture_stderr` is off)_, matching FFdecoder and FFGear.
    - [x] **FFGear:** Now requires `deffcode>=0.2.9` at runtime, which adds `-extra_outputs` multi-output pipelines.
    - [x] **WebGear:**
        * `generate_webdata` now also validates and downloads `videoFrameDecoderWorker.js` for WebGear, and re-downloads when critical js files are missing.
        * Raw-frame pipeline is shared between MJPEG and H.264 modes.
        * H.264 encoder runs via `subprocess.Popen` with pipe I/O in threads, so it works on any event loop _(incl. Windows `SelectorEventLoop` set by NetGear and uvicorn reload/workers)_, and FFmpeg is killed and reaped on client disconnect.
        * Invalid `streaming_mode` values warn and fall back to MJPEG.
    - [x] **WebGear_RTC:**
        * Every peer now gets frames through aiortc's `MediaRelay` _(latest-frame, unbuffered)_, source is read off the event-loop, and is paused while no peer is connected.
        * Peers are dropped on `failed`/`closed` connection state, and on shutdown via app lifespan.
        * `from __future__ import annotations`, so missing `starlette` raises vidgear's friendly import error on Python 3.11-3.13.
    - [x] **ScreenGear:** Switched to `mss.MSS` class instead of deprecated `mss.mss` factory.
    - [x] **Dependencies:** Raised minimum versions of core and asyncio dependencies: `yt-dlp>=2026.10.26`, `deffcode>=0.2.9`, `starlette>=1.10.0` and `msgpack>=1.2.4`, and updated `poetry.lock`.
    - [x] **CI:**
        * Install `linux-modules-extra` only when available on the runner, tolerating its absence on kernel 7+.
        * Softened greeting in `needs-more-info` bot comment.
    - [x] **Tests:**
        * Added tests for all of the above, plus regressions for the bug-fixes below.
        * Added WebGear H.264 WebSocket streaming/fallback tests and `h264_access_units` parser tests.
        * Rewrote WebGear_RTC tests to receive real frames over loopback _(no STUN)_, covering multi-peer framerate, odd dimensions, invalid offers, per-peer close & reconnect, peer pruning, stream end and lifespan.
        * Added FFGear multi-output `-extra_outputs` tests.
        * Migrated asyncio tests to pytest-asyncio `loop_scope` API with a shared `SelectorEventLoop` factory in `conftest.py`.
        * Use static FFmpeg binary on non-Linux in helper tests, tolerate last-frame progress time in `test_run_ffmpeg`, and use CI test clip in `test_ss_close_cancels_transcode`.
        * Ignore `rgb_mode`, `terminate()` and `mss.mss` deprecation warnings in pytest.
    - [x] **Docs:**
        * Added WebGear Modes of Operation _(MJPEG default vs H.264)_, `streaming_mode` parameter, Low-Latency H.264 Streaming usage, benchmarks & FAQs, and set explicit `streaming_mode` in all WebGear examples.
        * Added WebGear_RTC `codec`/`ice_servers` attributes, STUN/TURN and native-client examples, endpoints contract and limitations; fixed stale `TemplateResponse` examples _(WebGear & WebGear_RTC)_, `.start()` and deprecated `enablePiCamera` usages, and misc. links.
        * Documented FFmpeg execution, timeout and stabilizer updates across WriteGear, StreamGear, FFGear, VideoGear and Stabilizer, and added `run_ffmpeg` to Helper API reference.
        * Added FFGear multi-output filtergraph examples _(same/different filtering)_.
        * Noted FFmpeg prerequisite for WebGear H.264 Mode in installation docs.
        * Refreshed WebGear and WebGear_RTC Default Theme screenshots.
        * Updated citation to VidGear v0.3.6 with new Zenodo DOI.

??? danger "Breaking Updates/Changes"
    - [ ] 💥 **Removed WebGear/WebGear_RTC terminal CLI:**
        * Removed outdated `vidgear/gears/asyncio/__main__.py` _(i.e. `python -m vidgear.gears.asyncio`)_ and its docs. Run WebGear/WebGear_RTC programmatically with Uvicorn instead.
    - [ ] 💥 **WebGear_RTC:**
        * `/offer` accepts only `POST`, and answers invalid offers with `400` and offers after stream end/shutdown with `503` _(was `500`)_.
        * `/close_connection` no longer closes every peer for legacy `1`/`0` bodies _(answers `DISABLED`)_; send `{"id": "<peer id>"}` instead.
        * Removed `RTC_VideoServer.reset()`; the pacing clock now resyncs by itself after pauses.
        * Default Theme `v0.2.0` uses no STUN server by default; pass `ice_servers` to restore one.

??? bug "Bug-fixes"
    - [x] **FFGear:**
        * Fixed `stop()` deadlocking when the producer thread was blocked reading a stalled source.
        * Fixed 100% CPU busy-spin of the producer thread at end of stream in Threaded Queue Mode.
        * Fixed `VideoGear(api=Backend.FFGEAR).framerate` always being `0.0`.
    - [x] **StreamGear:**
        * Fixed `-extra_window_size` being assigned the `-window_size` value.
        * Fixed Single-Source Mode progress bar updating only at the end _(FFmpeg's `\r`-terminated progress lines)_, and crashing when source duration is unknown.
    - [x] **VideoGear:** `stabilize=True` with `-extract_metadata` now raises `ValueError` at init, instead of crashing on the first `read()`.
    - [x] **WebGear/WebGear_RTC:** Fixed `frame_size_reduction` accepting `90`, which crashed at runtime.
    - [x] **WebGear_RTC:**
        * Fixed multiple peers without `enable_live_broadcast` silently splitting frames among themselves.
        * Fixed odd-sized frames _(e.g. from `frame_size_reduction`)_ producing no video with H.264.
        * Fixed peer-connection leaks _(closed/failed peers, and peers of rejected offers)_.
        * Fixed blocking `read()` of the source stalling the whole event loop.
        * Fixed `frame_size_reduction=True` being accepted as `1`, and errors in custom streams hanging peers instead of ending the stream.
    - [x] **NetGear:** Each instance now owns its ZMQ context, so `close(kill=True)` no longer breaks other NetGear instances in the same process.

??? question "Pull Requests"
    * PR #471
    * PR #470
    * PR #468
    * PR #467
    * PR #465

## v0.3.6 (2026-10-26)

??? tip "New Features"
    - [x] ✨ **Zero-Latency Kalman Stabilizer:**
        * Added `KalmanStabilizer` backend, selectable via `StabilizerMode.KALMAN`, that smooths the camera trajectory online with a vectorized Kalman filter and stabilizes every frame immediately (no frame buffering), ideal for live streams.
        * Added `process_noise` and `measurement_noise` tuning parameters, exposed in `VideoGear` (and gears wrapping it) as `PROCESS_NOISE` and `MEASUREMENT_NOISE` options.
        * Noise parameters are validated at initialization, raising `ValueError` unless a finite positive scalar or a 3-element `[x, y, a]` sequence is given.
    - [x] ⬆️ **Python 3.14 Support:**
        * Added official support for Python 3.14 across package classifiers and all CI pipelines (test matrix now covers Python 3.11–3.14).

??? success "Updates/Improvements"
    - [x] **Stabilizer:** Moved shared feature tracking and motion estimation into `_StabilizerBase` for reuse across all backends.
    - [x] **Dependencies:**
        * Raised minimum versions of core and asyncio dependencies: `yt-dlp>=2026.8.19`, `pyzmq>=27.2.0`, `Pillow>=13.0.0`, `deffcode>=0.2.8`, `dxcam>=0.3.0`, `starlette>=1.8.0`, `jinja2>=3.1.6`, `msgpack>=1.2.3`, `aiortc>=1.15.0`, `uvicorn>=0.54.0`, and `uvloop>=0.23.0`.
        * Previously unpinned `Pillow` and `jinja2` now have lower bounds.
    - [x] **Packaging:**
        * Added `poetry.lock` to the repository and a static `[tool.poetry]` version to `pyproject.toml`, since Poetry can't read setuptools' dynamic version.
        * Enforced LF line endings project-wide via `.gitattributes` (`* text=auto eol=lf`) and renormalized existing CRLF files.
    - [x] **Typing:** Replaced the `TypeVar` self-bound workaround with `typing.Self` for fluent `start()`/`launch()` return types in CamGear, VideoGear, ScreenGear, PiGear, and NetGear_Async.
    - [x] **CI:**
        * Updated CI test matrices (GitHub Actions, AppVeyor, Azure Pipelines) to Python 3.11–3.14.
        * Bumped `actions/checkout` and `actions/setup-python` to `v7`.
        * Pinned GitHub Actions runners to `ubuntu-24.04` instead of `ubuntu-latest` so runner upgrades don't unexpectedly break builds.
        * Added `scripts/bash/check_links.sh` relative link checker (with glob whitelist in `check_links_whitelist.txt`) that fails on unresolved, case-mismatched relative `href`/`src` in the built docs site, and run it before deploying dev docs.
        * Added a GIF to the `no-response` bot close comment.
    - [x] **Tests:**
        * Added Kalman stabilizer tests, including a jitter-reduction check on synthetic shaky footage, noise parameter validation, and featureless frames.
        * Switched from `httpx` to `httpx2` for Starlette `TestClient` (Starlette 1.8+ deprecates the `httpx` fallback).
        * Replaced `asyncio.TimeoutError` with builtin `TimeoutError`.
    - [x] **Documentation:**
        * Documented the Kalman backend across Stabilizer, VideoGear, WebGear, WebGear_RTC, and NetGear_Async docs, with zero-latency mode usage examples for Stabilizer and VideoGear.
        * Added FFGear advanced recipes for multi-input decoding: a 2x2 mosaic grid using FFmpeg's `xstack` filter, and a crossfade between two inputs using the `xfade` filter.
        * Updated supported Python versions to 3.11+ in installation docs.
        * Updated `poetry_install.md` to use `poetry` commands instead of `pip`.
        * Updated citation to VidGear v0.3.5 with new Zenodo DOI.
        * Updated PiGear description in README.
    - [x] **Docs Engine Migration (MkDocs → Zensical):**
        * Migrated documentation builds from MkDocs + Material for MkDocs to [Zensical](https://zensical.org), reusing the existing `mkdocs.yml` configuration.
        * Switched emoji extension namespace from `material.extensions.emoji` to `zensical.extensions.emoji` and dropped the unsupported `git-revision-date-localized` plugin.
        * Moved static assets from `docs/overrides/assets` to `docs/assets`, since Zensical only reads templates from `custom_dir`.
        * Updated docs deployment CI to install `zensical`, `mkdocstrings-python`, and the Zensical-compatible `mike` fork, replacing all MkDocs dependencies.
        * Switched archived Clappr plugin repos (`dash-shaka-playback`, `clappr-level-selector-plugin`) to their Clappr monorepo npm packages (`dash-shaka-playback`, `@clappr/level-selector`) with `shaka-player` loaded as a peer, and pinned all CDN script versions in `mkdocs.yml` instead of `@latest`.
        * Adapted relative links and images on all non-index pages to Zensical's source-file-based path resolution.

??? danger "Breaking Updates/Changes"
    - [ ] **Dropped Python 3.10 Support:**
        * Python 3.10 has reached end-of-life; VidGear now requires **Python 3.11 or newer** (`requires-python = ">=3.11"`). _(Fixes #453)_

??? bug "Bug-fixes"
    - [x] **Stabilizer:**
        * Fixed `stabilize()` crashing with an uncaught `TypeError` on an empty keypoint array, and logging a misleading "too dark" warning when no keypoints were found; both cases now short-circuit to zero motion before optical flow.
    - [x] **Docs Video Demos:**
        * Fixed broken StreamGear HLS and Stabilizer DASH demo players caused by `@clappr/hlsjs-playback` v3 requiring a separately loaded `hls.js`; now uses the HLS playback bundled in `@clappr/player`.
        * Credited `hls.js` instead of `HlsjsPlayback` for the StreamGear HLS demo.
    - [x] **Docs Links:**
        * Fixed broken `#picamera2` anchor links in pip and source installation docs.
        * Fixed pre-existing wrong-depth and wrong-target internal links in FFGear, StreamGear, WriteGear, NetGear, NetGear_Async, and help pages.
        * Fixed case of `NetGear_Async` reference link.
        * Fixed line highlight number in FFGear NVENC example.

??? question "Pull Requests"
    * PR #457
    * PR #455
    * PR #452

## v0.3.5 (2026-05-16)

??? tip "New Features"
    - [x] ✨ **FFGear API:**
        * Introduced a brand-new high-performance, multi-threaded video decoding Gear built on top of DeFFcode's `FFdecoder` API.
        * Supports real-time FFmpeg subprocess pipelines, low-overhead hardware-accelerated decoding (e.g., CUDA/NVDEC), flexible pixel format conversions, and asynchronous per-frame metadata extraction.
        * Includes dedicated parameters: `source_demuxer`, `frame_format`, `custom_ffmpeg`, and `extract_metadata`.
    - [x] ⚡️ **Unified Backend Selection (`Backend` Enum):**
        * Introduced a unified `api` parameter accepting a new `Backend` enum (`Backend.CAMGEAR`, `Backend.PIGEAR`, `Backend.FFGEAR`) across `VideoGear`, `WebGear`, `WebGear_RTC`, and `NetGear_Async`.
        * Replaces the legacy `enablePiCamera` boolean flag with a clean, explicit enumeration-based backend selection.
    - [x] ⚡️ **Plugin-Ready Stabilizer Architecture:**
        * Refactored the monolithic `Stabilizer` class into a plugin-style `stabilizer/` sub-package with a shared `_StabilizerBase`, an `ASWStabilizer` implementation, and a factory `Stabilizer()` function.
        * Added a new `StabilizerMode` enum for selecting stabilization backends via `VideoGear`'s `STABILIZER_MODE` option, with clean provisions for upcoming real-time backends (e.g., Kalman tracking).
    - [x] 🚩 **WriteGear: Discard `-vcodec` via `None`:**
        * Setting `-vcodec` or `-c:v` to `None` in `output_params` now cleanly omits the video codec parameter, letting FFmpeg auto-select the encoder (useful for GIF output and similar workflows).
    - [x] 📦️ **Poetry Package Management:**
        * Added an official Poetry installation guide and ecosystem support for Poetry-managed environments.

??? success "Updates/Improvements"
    - [x] **Packaging Infrastructure Modernization:**
        * Migrated build and metadata configurations from legacy `setup.py`/`setup.cfg` to modern `pyproject.toml` configuration standards.
        * Switched to automatic package discovery via setuptools, excluding tests and docs from distribution builds.
    - [x] **Toolchain Overhaul (Ruff Migration):**
        * Completely replaced `flake8` and `black` with `ruff` for unified, high-speed linting and formatting across the entire codebase.
    - [x] **Type Hint Modernization:**
        * Systematically updated type hints to leverage native Python 3.10+ structures, including PEP 604 union types (`X | Y`) and built-in collection generics.
    - [x] **PEP 561 Compliance:**
        * Added a `py.typed` marker file so external type checkers (e.g., `pyright`, `mypy`) properly recognize VidGear as an inline-typed package.
    - [x] **CamGear YouTube Backend Refactor:**
        * Extracted `YT_backend` into a dedicated `yt_backend` module for cleaner separation of concerns and improved maintainability.
    - [x] **Asyncio CLI Updates:**
        * Replaced boolean string arguments with proper `store_true` flags for `-S`, `-yt`, `-l`, and `-ep`.
        * Added `-a`/`--api` flag for backend selection (`camgear`/`pigear`/`ffgear`) and FFGear-specific arguments (`-sd`, `-ff`, `-cf`).
        * Marked `--enablePiCamera` as a deprecated CLI flag with a runtime warning.
    - [x] **CI & Pipeline Enhancements:**
        * Upgraded AppVeyor CI testing images to Visual Studio 2022 environments.
        * Integrated path-filtering flags to intelligently skip docs-only CI pipeline runs.
        * Centralized test utility paths into a shared `vidgear/tests/utils/helpers.py` module.
    - [x] **Documentation Updates:**
        * Added comprehensive FFGear documentation: overview, usage examples, advanced guides (CUDA transcoding, camera/screen capture, WriteGear integration), FAQs, and API reference.
        * Updated `VideoGear`, `WebGear`, `WebGear_RTC`, and `NetGear_Async` docs to reflect the new `Backend` enum API and FFGear backend parameters.
        * Added `StabilizerMode` usage examples, FAQs, and parameter documentation across all relevant Gears.

??? danger "Breaking Updates/Changes"
    - [ ] **Deprecated `enablePiCamera`:**
        * The `enablePiCamera` boolean flag has been officially deprecated across all core capture APIs (`VideoGear`, `WebGear`, `WebGear_RTC`, `NetGear_Async`) in favor of the explicit `api=Backend.PIGEAR` enumeration syntax.
        * Using the old flag will emit a `DeprecationWarning` at runtime. It will be removed in a future release.

??? bug "Bug-fixes"
    - [x] **Stabilizer Memory Leak:**
        * Fixed a severe memory bottleneck where `self.__transforms` tracking records grew unbounded over the entire runtime duration (O(total_frames) → O(smoothing_radius)), eliminating an out-of-memory hazard for long-running sessions.
    - [x] **FFGear Metadata Tuple Handling:**
        * Fixed `read()` to correctly enqueue and return `(frame, metadata)` tuples when `extract_metadata` mode is enabled.
    - [x] **Helper Utilities:**
        * Fixed `validate_video` to verify file path existence before processing.
        * Fixed missing demuxer header handling in `get_supported_demuxers`.
        * Corrected `StopIteration` handling in default video codec selection logic.
        * Fixed `IndexError` in `validate_audio` bit-depth parsing by replacing bare `re.findall` indexing with guarded `re.search` and adding a fallback parser for planar sample formats (`fltp`, `s16p`, `u8p`, etc.).
        * Fixed `get_supported_demuxers` to expand all comma-separated demuxer aliases (e.g. `"matroska,webm"` now yields both entries instead of only the last).

??? question "Pull Requests"
    * PR #451
    * PR #449
    * PR #448
    * PR #447
    * PR #445

??? new "New Contributors"
    * @markovejnovic


## v0.3.4 (2025-11-11)

??? tip "New Features"
    - [x] **Type Hints:**
        * Added comprehensive type hints to function signatures and return types across all API modules for improved code readability and IDE support.
    - [x] **Docker Guide:**
        * Added a comprehensive new guide, `docs/bonus/docker_example.md`, detailing the challenges of containerizing VidGear, particularly around building OpenCV with correct GStreamer and FFmpeg support.
        * Provides three distinct approaches for Dockerization, complete with Dockerfile examples, dependency breakdowns, application configuration patterns, and troubleshooting sections.
    - [x] **Sponsor Recognition:**
        * Added prominent sponsor section in the `README.md` and a new dedicated "Our Sponsors" page (`docs/sponsors.md`) to highlight and thank supporters.

??? success "Updates/Improvements" 
    - [x] **Core:**
        * Migrated from deprecated `pkg_resources` to `packaging` library for version parsing to ensure compatibility with future Python versions.
        * Updated dependencies in `setup.py` for better stability and performance.
        * Replaced `yt_dlp` dependency with `yt-dlp[default]` to ensure all necessary features are installed.
        * Updated `install_opencv.sh` script with more comprehensive build dependencies (codecs, GStreamer, GUI libs) and now builds `v4l2loopback` from source.
        * Removed `v4l2loopback-dkms` and `v4l2loopback-utils` from the `apt_dependencies` in `ci_linux.yml`.
    - [x] **CI:**
        * Updated test configuration for `pytest-asyncio` to align with latest testing practices by adding `@pytest.mark.asyncio(scope="module")` to async tests.
        * Upgraded all CI workflows (`ci_linux.yml`, `appveyor.yml`, `azure-pipelines.yml`, `deploy_docs.yml`) to test against Python versions 3.10, 3.11, 3.12, and 3.13.
        * Upgraded GitHub Actions versions (e.g., `actions/checkout@v3` to `v5`, `actions/setup-python@v4` to `v6`, `codecov/codecov-action@v3` to `v5`).
        * Updated the Linux CI runner from `ubuntu-20.04` to `ubuntu-22.04`.
        * Migrated Codecov uploader from deprecated uploader to new `codecov` CLI tool in `azure-pipelines.yml`.
    - [x] **Docs:**
        * Restructured documentation and updated links for improved navigation and accuracy.
        * Updated MkDocs configuration with `navigation.indexes` and `navigation.prune` for cleaner URLs.
        * Renamed all `overview.md` files for each Gear to `index.md` to create cleaner URLs and navigation.
        * Added new `docs/gears/writegear/params.md` file to centralize parameter definitions for WriteGear.
        * Renamed "Examples" pages in `docs/help/` to "Bonus Examples".
        * Updated README.md tagline to use a dynamic `<picture>` element supporting light/dark modes.
        * Added sponsors section with Ko-fi images and buttons.
        * Updated BibTeX citation and Zenodo DOI.
        * Removed custom Python hook (`docs/overrides/hooks/js_hook.py`) and loaded required Clappr player JavaScript files directly in `mkdocs.yml`.
        * Added image titles and converted admonitions for better accessibility.

??? danger "Breaking Updates/Changes"
    - [ ] **Setup.py:**
        * Raised minimum Python version requirement from 3.8+ to 3.10+ to leverage modern Python features and ensure long-term support.
        * VidGear no longer installs `opencv-python` automatically as a dependency when installed from source. Users must now manually install their preferred OpenCV binaries (e.g., `opencv-python`, `opencv-contrib-python`) as a prerequisite.
    - [ ] **StreamGear:**
        * The `terminate()` method is now formally deprecated and will be removed in a future release. The `close()` method should be used instead for safer process termination.

??? bug "Bug-fixes"
    - [x] Various minor bug fixes and improvements across the codebase as part of the type hint additions and dependency updates.
    - [x] Fixed YAML syntax error in GitHub issue templates (`proposal.yaml` and `question.yaml`) by changing `labels` from string to array format.
    - [x] Updated `.gitignore` to replace the short project-specific list with the comprehensive standard Python `.gitignore` template, covering build artifacts, virtualenvs, test outputs, tool caches, IDEs, and packaging metadata.

??? question "Pull Requests"
    * PR #441
    * PR #440
    * PR #439
    * PR #438
    * PR #437
    * PR #436
    * PR #434
    * PR #431
    * PR #376

??? new "New Contributors"
    * @abhisheksuran
    * @Copilot

&nbsp; 

&nbsp;

## v0.3.3 (2024-06-22)

??? tip "New Features"
    - [x] **PiGear:**
        * ⚡️ Official Support for [**Picamera2**](https://datasheets.raspberrypi.com/camera/picamera2-manual.pdf) API backend. (Fixes #342)
            + This massive update brings official support for the new Picamera2 API, unlocking powerful features for Raspberry Pi Camera Modules and limited USB camera support. 
            + **Seamless Python wrapper:** A robust wrapper around Picamera2 API library simplifies integration with minimal code changes for existing PiGear users.
            + **Enhanced camera control:** Leverages libcamera API under the hood for Raspberry Pi Camera Modules.
            + **Existing compatibility:** Maintains compatibility with PiGear's existing super-charged multi-threaded and colorspace manipulation framework.
            + **Proper Resource management:** Ensures proper resource release during PiGear termination.
            + **USB camera support (limited):** Provides basic functionality for USB webcams. PiGear could accurately differentiates between USB and Raspberry Pi cameras using metadata.
            + **Backward compatibility:** Seamlessly switches to the legacy Picamera library backend if Picamera2 is unavailable.
            + **Standalone functionalities:** Standalone functionalities for both legacy `picamera` and newer `picamera2` backends for clarity.
            + **Advanced optional parameters handling:** Handles camera configurational parameters and user-defined settings for various camera types.
                * **New optional configurational parameters:** Currently Supports `sensor`, `format`, `controls`, `transform`, `stride`, `buffer_count`, and `queue` with sanity checks. 
                * **New user-defined optional parameters:** Such as `auto_align_output_config`, `enable_verbose_logs`, and more.
    - [x] **StreamGear:**
        * Introduced new `-enable_force_termination` attribute for immediate FFmpeg process termination.
    - [x] **Helper:**
        * Added support for SRTP/RTSPS in `is_valid_url` function (Fixes #410)
            + Enhanced `is_valid_url` in `helper.py` to recognize and support both `rtsp` and `rtsps` protocols. (Suggested by @jonra1993)
            + SRTP/RTSPS extends RTSP/RTP to encrypt video and audio data using the same ciphers as HTTPS, typically AES with a 128-bit key length.
        * Added a custom deprecated decorator to mark deprecated functions and parameters to display a warning message when a deprecated one is used.
    - [x] **Docs:**
        * Overhauled mkdocs material theme:
            + Added `unrecognized_links: ignore` to `mkdocs.yml` for validations.
            + Added custom admonition icons.
            + Added new `git-authors` plugin.
            + Added new tables markdown extension.
            + Added custom fences to `pymdownx.superfences` markdown extension. 
            + Added `line_spans: __span` and `pygments_lang_class: true` parameters to `pymdownx.highlight` markdown extension. 
            + Added `normalize_issue_symbols: true` to `pymdownx.magiclink` markdown extension.
            + Added new mkdocs feature dependency `mkdocs-git-authors-plugin`.
        * Added the use of new `-enable_force_termination` parameter.
        * Added a new FAQ entry about the deprecated `rgb_mode` parameter.
        * Added new `screengear_error11.png` asset.
    - [x] **CI:**
        * Added test cases for `import_dependency_safe` function to validate different scenarios and error handling in `import_dependency_safe`.

??? success "Updates/Improvements" 
    - [x] Core: 
        * Improved exception handling for module imports: 
            + Updated `import_dependency_safe` in `helper.py`:
                * Added specific handling for `ModuleNotFoundError`.
                * Included original exception in `ImportError` for better error tracing.
                * Enhanced logging to include exception traceback when error is set to "log".
            + Enhanced `import_core_dependency` in `__init__.py`:
                * Added specific handling for `ModuleNotFoundError`.
                * Included original exception in `ImportError` for better error tracing.
        * Improved colorspace handling in videocapture gears:
            + Logged a warning and discarded invalid colorspace values instead of raising an exception.
            + Consolidated colorspace logging into a single line using a ternary operation.
    - [x] Asyncio:
        * Replaced deprecated Starlette's `on_shutdown` parameter with an async context manager `lifespan` in WebGear and WebGear_RTC APIs. (Fixes #397)
            + Moved shutdown logic for VideoGear and peer RTC connections to this new `lifespan` context manager.
            + Added new `contextlib` import for using `asynccontextmanager`.
    - [x] NetGear_Async API:
        * Modified `__init__` method to handle event loop more robustly:
            + Try to get the running event loop using `asyncio.get_running_loop()`
            + If no running event loop found, create a new one with `asyncio.new_event_loop()`
            + Log if creating a new event loop
        * Changed launch method to use `self.loop.create_task()` instead of `asyncio.ensure_future()`
            + Ensures the task is created using the correct event loop instance.
        * Moved the event loop initialization code to an earlier point before setting event loop policy to ensure it is set up correctly before selecting `WindowsSelectorEventLoop` policy.
            + On Windows, vidgear requires the `WindowsSelectorEventLoop`, but Python 3.8 and above defaults to the `ProactorEventLoop` which is not compatible.
        * Removed redundant python version check to set `WindowsSelectorEventLoop` policy, as minimum supported version is already `3.8`.
        * Move event loop setup and policy assignment to the beginning of `__init__` before zmq Context creation.
        * Refactored return data handling.
    - [x] StreamGear:
        * Updated `close()` methods for handling gracefully signal interruptions based on different operating systems with device audio streams.
        * Deprecated `terminate()` method, introducing `close()` for safer process termination.
        * Enhanced stream copy support in Single Source mode (Fixes #396).
            + Moved settings for "-vf" and "-aspect" inside conditional blocks.
            + Added warnings and discarded these parameters in stream copy mode.
            + Ignored stream copy parameter in Real-time Frames Mode or Custom Streams with appropriate warnings.
            + Updated `-acodec` handling:
                * Default to `aac` for Custom Streams.
                * Use stream copy (`-acodec copy`) for input video’s audio when Custom Streams are disabled.
            + Refined `-livestream` parameter usage to Real-time Frames Mode only.
            + Adjusted video and audio bitrate assignment to skip when stream copy is enabled.
            + Improved log message for `-clear_prev_assets` parameter.
        * Restricted `-livestream` parameter to Real-time Frames Mode only.
            + Disabled live streaming for video files and updated relevant logging.
        * Enhanced warning messages and clarified description.
    - [x] PiGear:
        * Logging optimization with warning for common `libcamera` messages.
        * Lowered `framerate` minimum value to `0.0`.
        * Moved `sensor` optional parameter to commonly supported picamera2 configurational parameters.
        * Removed unsupported `bit_depth` optional parameters.
        * Updated PiGear API tagline and introduction.
    - [x] NetGear: 
        * Enhanced logging and error handling for secure mode.
        * Logged Authenticator start/stop events.
        * Handled socket session expiration more gracefully in `recv_handler`.
        * Ensured proper termination of the ZMQ context and socket when closing the NetGear instance.
    - [x] WebGear:
        * Enhanced error messages for WebGear auto-generation workflow (Fixes #403)
            + Updated `homepage`, `not_found`, and `server_error` methods to include more detailed JSON error messages.
            + Added specific error and message prefixes to improve clarity.
    - [x] WebGear_RTC:
        * Optimized peer connection closure to avoid redundant closures.
        * Reduced unnecessary logging by only logging ICE connection state changes when they are not in a "failed" state.
    - [x] WriteGear:
        * Simplified the logic for formatting output parameters.
        * Improved error handling in `execute_ffmpeg_cmd` method:
            + Raised `ValueError` with descriptive messages for `BrokenPipeError` or `IOError`.
            + Updated error handling per PEP 409 to preserve original exception context or suppress it based on logging settings.
    - [x] CamGear:
        * Removed GStreamer support check.
        * Improved readability of livestream warning logs.
    - [x] Setup.py:
        * Dropped legacy picamera dependency in `setup.py`.
        * Updated setup.py to use the latest `pyzmq` version to address installation issues (Fixes #399).
    - [x] Helper:
        * Added patch for substring index bug in `get_supported_demuxers` helper method.
        * Updated `extract_time` helper function regex to handle milliseconds.
    - [x] Docs:
        * Update StreamGear documentation:
            + Updated documentation to deprecated `terminate()` method, and introducing `close()` for safer process termination.
            + Improved the overview section's description and wording.
            + Updated usage examples for both Single-Source Mode and Real-time Frames Mode.
            + Updated StreamGear usage examples for device audio input.
            + Refactored sections for Live Streaming usage.
                * Added warning for unsupported `-livestream` parameter in Single-Source Mode.
            + Added a tip box on benefits of using stream copy (`-vcodec copy`) for faster HLS/DASH transcoding.
                * Highlighted limitations of stream copy, including incompatibility with Real-time Frames Mode and Custom Streams.
                * Clarified automatic audio stream copy (`-acodec copy`) usage with input video’s audio stream.
            + Updated usage example for device video source.
            + Addressed deprecation of the `terminate()` method in favor of the new `close()` method.
            + Updated respective notices for the deprecated `terminate()` method and `rgb_mode` parameter.
            + Added a deprecation warning admonition for the `rgb_mode` parameter in the `stream()` method.
            + Removed the obsolete usage example for deprecation RGB mode with StreamGear.
            + Added documentation and usage of the new `-enable_force_termination` parameter.
            + Modified the warning message to mention that forced termination can cause corrupted output in certain scenarios.
            + Updated the docstring for the `stream()` method and `transcode_source()` method.
            + Refactored the StreamGear API Parameters documentation to enhance clarity and readability.
            + Refined the description of the `-streams` attribute of the StreamGear API.
        * Update PiGear documentation:
            + Added a warning advising users to disable common `libcamera` messages when logging is disabled.
            + Updated Picamera2 installation instructions _(including `apt`, `pip`, pre-installation on Raspberry Pi images, and compatibility warnings)_
            + Moved legacy Picamera library installation instructions to an admonition.
            + Removed Importing section from overview to avoid confusion.
        * Update NetGear documentation:
            + Added Admonition for warning users about the Client's end must run before the Server's end to establish a secure connection in Secure Mode.
            + Added warning log for potential issues with `flag=1` (NOBLOCK). (Fixes #390)
                * Changed default value of `copy` to `True` in NetGear API documentation.
            + Noted that `track` option is ignored when `copy=True`.
        * Update WriteGear documentation:
            + Updated the documentation for the `-disable_force_termination` parameter.
        * Update `README.md`:
            + Replaced deprecated options (`frame_jpeg_quality`, `frame_jpeg_optimize`, `frame_jpeg_progressive`) with their newer equivalents (`jpeg_compression_quality,` `jpeg_compression_fastdct`, `jpeg_compression_fastupsample`) in WebGear usage example.
        * Update `mkdocs.yml`:
            + Set `edit_uri` for GitHub edit links.
            + Add new theme features like content actions, tooltips, etc.
            + Update palette settings for light/dark mode.
            + Enable new markdown extensions.
            + Add custom javascript hook support.
            + Migrated to new Google Analytics 4.
            + Replaced depreciated `materialx `with supported emoji extension.
            + Replaced permalink icon with default one.
            + Change system mode toggle icon and name in `mkdocs.yml`.
        * Improved overall documentation quality by added detailed explanations, practical examples, following best practices, and clearer usage patterns.
        * Updated sections, code examples, admonitions, and comments for better readability, consistency, and precision.
        * Added missing version contributors to `changelog.md`.
        * Added new icons to make headings more readable.
        * Replaced unsupported admonitions with supported ones.
        * Removed all custom admonition icons and color CSS from `custom.css`.
        * Removed Twitter section from help and docs site metadata.
        * Updated Zenodo badge and BibTeX entry.
        * Added workaround for 'AttributeError: 'DXCamera' object has no attribute 'is_capturing'' error on Windows.
        * Remove script tags from `main.html` and use a custom hook for adding javascripts on certain pages.
        * Refactored all APIs and bonus examples to use `linenums` and `hl_lines` which makes it easier to highlight specific lines in code blocks.
        * Removed Gitter community chat sidecard javascript file.
        * Redefined spacing between sections.
        * Add failure warning in various docs about `picamera` incompatibility on 64-bit OS.
        * Update announcement icon in `main.html`.
        * Remove `site.webmanifest` file.
    - [x] Maintenance:
        * Improved logging, parameter validation, and added descriptive dialogs across various APIs.
        * Moved logging enablement before version logging for consistency in vidgear APIs.
        * Removed redundant boolean assignment for various APIs internal logging.
        * Simplified conditional statements and assignments using short-circuiting, Boolean operations, and ternary operators across various APIs and tests.
        * Refactored vidgear code to improve readability, maintainability, and performance.
        * Added `.cache` directory to `.gitignore`, 
        * Updated vidgear library version to `v0.3.3`.
        * Improved code efficiency with short-circuiting and formatting.
        * Updated logging practices to be more developer-friendly.
        * Removed unnecessary parentheses and type checks.
        * Removed unused imports.
        * Updated code comments.
    - [x] CI:
        * Temporarily removed PiGear API from code coverage due to hardware limitations.
        * Deprecated custom `event_loop` fixture overrides in WebGear_RTC and NetGear_Async tests
            + Removed redundant `pytest.mark.asyncio` decorators from several test functions. 
        * Add a new `event_loop_policy` fixture for pytest to override the event loop policy:
            + Added new recommended approach of using `pytest.mark.asyncio(scope="module")` to mark all WebGear_RTC and NetGear_Async tests as asynchronous and utilize the same event loop throughout the module.
            + Log the event loop being used for debugging.
        * Updated NetGear unit tests to reflect the new default for `copy`.
        * Ensured coverage for `raise`, `log`, `silent`, and unknown error types.
        * Improved parameterized test cases to support floating point values.
        * Updated StreamGear tests to use the new `close()` method instead of the deprecated terminate() method.
        * Updated tests of various APIs for better coverage and reliability.
        * Enabled `kill=True` in `close()` in NetGear Tests.
        * Removed pinned `cryptography==38.0.4` dependency.
        * Remove unused imports and code cleanup.
        * Rearranged the dependencies.

??? danger "Breaking Updates/Changes"
    - StreamGear:
        - [ ] Deprecated `terminate()` method and introduce `close()` method.
            + The `terminate()` method in StreamGear is now deprecated and will be removed in a future release. Developers should use the new `close()` method instead, which provides a more descriptive name like in  WriteGear API for terminating StreamGear processes safely.
        - [ ] Deprecated `rgb_mode` parameter in `stream()` method.
            + This parameter will be removed in a future version, and only BGR format frames will be supported.
        - [ ] Restricted `-livestream` parameter to Real-time Frames Mode only.
            + Live streaming is intended for low-latency streaming of real-time frames, where chunks contain only the most recent frames. It doesn't make sense when streaming from a video file, as the entire file can be streamed normally without the need for live streaming.


??? bug "Bug-fixes"
    - [x] PiGear:
        * Modify PiGear class behavior when `enforce_legacy_picamera=True` on unsupported system
            + Instead of silently disabling `picamera2` API directly, PiGear now raises an error if `picamera` is unavailable or unsupported
            + Prevented incorrect initialization of `PiGear` class on unsupported 64-bit OS systems.
        * Fixed `UnboundLocalError` bug for 'picamera2' variable assigment.
        * Fixed `UnboundLocalError` bug for 'queue' variable assignment.
        * Fixed colorspace typo bug.
    - [x] StreamGear:
        * Fixed incompatibility of stream copy with Real-time Frames Mode.
            + Added warnings and discarded `-vcodec copy` when using this mode.
        * Removed non-essential aspect ratio parameter to prevent unwanted distortions (Fixes #385).
        * Moved handle streaming format to beginning to fix 'StreamGear' object has no attribute '_StreamGear__format' bug.
    - [x] NetGear: 
        * Fixed Secure Mode failing to work on conflicting ZMQ Contexts:
            + Handled "Address in use" error more gracefully and disabled secure mode if errors occur.
            + Improved handling of ZMQ Authenticator and Certificates.
        * Fixed `msg_json` undefined when terminating context in the `recv_handler` method.
    - [x] CamGear:
        * Fixed logging condition for yt-dlp (Fixes #394) 
            + Updated `no_warnings` parameter in `CamGear` to be `False` when logging is enabled and `True` otherwise.
    - [x] Docs:
        * Replaced buggy kofi widget with a button image in `index.md`.
        * Fixed Ko-fi sponsorship heart hover effect in footer 
            + Replaced `twemoji` heart emoji with `heart-pulse` fontawesome SVG  
        * Fixed titles and indentations in various admonitions.
        * Fixed various issues in code comments, and hyperlinks URLs. 
        * Fixed typos, formatting, code highlighting, and grammar inconsistencies.
        * Fixed minor typo in `js_hook.py`.
    - [x] CI:
        * Fixed simplejpeg and opencv not compatible with `numpy==2.x.x` versions.
            + Pinned `numpy<2.0.0` in all CI envs.
        * Fixed expected duration value in parameterized test case from `8` to `8.44` since `test_extract_time` function now supports floating point values.
        * Fixed `test_secure_mode` NetGear test:
            + Added `"127.0.0.1"` address to allow common endpoint for connection.
            + Added `"jpeg_compression":False` to disable frame compression, allowing frame to be the same while assertion.
        * Fixed `pip install` hash bug in Azure Pipelines CI.
        * Fixed various typos and code issues in tests.
        * Fixed invalid escape sequence in test case string.
        * Fixed python environment bugs in `appveyor.yml`.

??? question "Pull Requests"
    * PR #411
    * PR #409
    * PR #406 
    * PR #401
    * PR #398
    * PR #392

??? new "New Contributors"
    * @jonra1993

&nbsp; 

&nbsp; 

## v0.3.2 (2023-09-10)

??? tip "New Features"
    - [x] **NetGear:** 
        * Added new `kill` parameter to `close()` method to forcefully kill ZMQ context instead of graceful exit only in the `receive` mode.
        * Added new `subscriber_timeout` integer optional parameter to support timeout with `pattern=2` _(or Publisher-Subscriber)_ pattern.
            + Receiver will exit safely if timeout defined(any value(in milliseconds) > 0), and timeout occurs in Receiver Mode with `pattern=2`.
            + 💬 Note: Default behavior still is to block the thread till infinite time.
    - [x] **WriteGear:** 
        * Added new `-disable_ffmpeg_window` optional Boolean flag to enable patch that prevents FFmpeg creation window from opening when building `.exe` files on Windows OS. _(PR by @ibtsam3301)_
            + 💬 Note: `-disable_ffmpeg_window` optional Boolean flag is only available on Windows OS with logging disabled(`logging=False`) in compression mode.
            + Use Case: This flag can be useful while creating an `.exe` file for a python script that uses WriteGear API. On windows even after creating the `.exe` file in windowed mode or no-console mode, the `ffmpeg.exe` command line window would pop up while its being used by WriteGear API.
    - [x] **Setup.py**
        * Added official support for python `3.11.x` legacies.
        * Bumped version to `0.3.1`. 
    - [x] **Docs**
        * Added doc for `subscriber_timeout` optional Integer parameter in NetGear.
        * Added doc for `disable_ffmpeg_window` optional Boolean parameter in WriteGear.
        * Added new asset `screengear_region.png`.
    - [x] **CI**
        * Added python 3.11 legacy support for MacOS, Windows and Linux environments.
        * Added kill argument to close() method in various NetGear tests.

??? success "Updates/Improvements" 
    - [x] Asyncio: 
        * Formatted TemplateResponse class parameters w.r.t new changes in backend Starlette API.
    - [x] Setup.py:
        * Readded latest patch to `uvicorn`, `starlette`, `pyzmq` dependencies.
        * Removed `3.7` legacy from Programming Language metadata.
    - [x] Maintenance: 
        * Added GitHub sponsors and dropped liberapay from `Funding.yml`.
        * Removed redundant code.
    - [x] Docs:
        * Updated information related to Supported Dimensional Attributes in ScreenGear docs.
        * Updated minimum python to version `3.8` while installing vidgear in docs.
        * Updated API-specific dependencies in docs.
        * Updated changelog.md
    - [x] CI:
        * Updated Azure Pipeline workflow. 
        * Updated Appveyor Pipeline workflow.
        * Updated GitHub Actions Pipeline workflow.
        * Migrated python version to `3.9` in `deploy_docs.yml` workflow.
        * Removed deprecated python `3.7` legacy support.
        * Increased code coverage by updating tests.
        * Updated tests for `subscriber_timeout` optional Integer parameter in NetGear.
        * Updated tests for `disable_ffmpeg_window` optional Boolean parameter in WriteGear.

??? danger "Breaking Updates/Changes"
    - [ ] Setup.py:
        * Removed support for python-3.7 legacies 
            + Raised `python_requires` to `>=3.8`. Thereby python `3.7` and any before legacy are no longer supported.

??? bug "Bug-fixes"
    - [x] ScreenGear:
        * Fixed swapped region dimensions bug with dxcam backend.
        * Fixed "mss" backend disabled when `monitor` parameter is not defined.
    - [x] Docs:
        * Fixed missing `compression_mode` flags in WriteGear API docs.
        * Fixed missing hyperlinks.
        * Fixed typos and context.
    - [x] CI:
        * Temporary fix for AST constructor depth mismatch in pytest on python `3.11.x`, More information: pytest-dev/pytest#10874
	        + Made temporary fix platform independent. 
            + Extended fix to all Webgear_RTC tests.
        * Fixed NetGear tests bugs.
        * Fixed condition logic bug.

??? question "Pull Requests"
    * PR #378
    * PR #375
    * PR #370

??? new "New Contributors"
    * @ibtsam3301

&nbsp; 

&nbsp; 

## v0.3.1 (2023-07-22)

??? tip "New Features"
    - [x] **WebGear:** 
        * Added an option to add a custom video endpoint path.
            + Users can now change the video endpoint path from `"/video"` to any alphanumeric string.
            + Added the `custom_video_endpoint` optional string attribute for this purpose.
            + Only alphanumeric strings with no spaces in between are allowed as its value.
    - [x] **ScreenGear:** 
        * Added `dxcam` support for Windows machines.
            + Implemented a complete end-to-end workflow for the `dxcam` backend.
            + `dxcam` is now the default backend for Windows machines when no backend is defined.
            + Added support for variable screen dimensions to capture an area from the screen.
            + Added the optional flag `dxcam_target_fps` to control the target fps in `dxcam`. Defaults to `0` (disabled).
            + RGB frames from `dxcam` are automatically converted into BGR.
            + For better performance, `video_mode` is enabled by default in `dxcam` backend.
            + Added necessary imports.
        * Added support for tuple values in the monitor parameter to specify device and output indexes as `(int[device_idx], int[output_idx])` in the `dxcam` backend only.
            + Default `int` index is also allowed as a value for selecting device index.
    - [x] **Helper**
        * Added multiple servers support for downloading assets.
            + Added GitHub server to the `generate_webdata` method to make it more robust for rate limits and other shortcomings.
            + Now, the `generate_webdata` method will retry a different server when one fails.
    - [x] **Setup.py**
        * Added `dxcam` dependency in `core` and `asyncio` extra requires.
        * Bumped version to `0.3.1`. 
    - [x] **Docs**
        * Added `dxcam` API specific prerequisites for ScreenGear API when installing on Windows via pip.
        * Added documentation for the `custom_video_endpoint` optional string attribute.
        * Added documentation for controlling Chunk size in HLS stream.
        * Added new hyperlinks for `dxcam` dependency.
    - [x] **CI**
        * Added a test case for `ndim==3` grayscale frames.
            + Added the `Custom_Grayscale_class` to generate `ndim==3` grayscale frames.
        * Added test cases for the `custom_video_endpoint` optional string attribute.


??? success "Updates/Improvements" 
    - [x] WebGear: 
        * Improved the conditions logic to check if non-empty values are assigned to optional parameters.
    - [x] WebGear_RTC: 
        * Improved the handling of the `format` parameter when constructing a `VideoFrame` from ndarray frames.
    - [x] ScreenGear: 
        * Enforced `dxcam` backend (if installed) when `monitor` is defined on Windows machines.
        * Refactored code blocks to ensure backward compatibility.
    - [x] Maintenance:
        * Cleaned up unused imports and code blocks.
        * Cleaned redundant code.
        * Improved logging.
        * Implemented short-circuiting.
        * Fixed comment typos.
        * Updated comments.
    - [x] Docs:
        * Updated ScreenGear API usage example docs, added new relevant information, updated requirements for `dxcam` support in Windows machines.
        * Refactored `monitor` and `backend` parameters docs of ScreenGear.
        * Updated class and class parameters descriptions in ScreenGear docs.
        * Updated a new description for ScreenGear API.
        * Updated Zenodo badge and the BibTeX entry.
        * Relocated some docs for a better context.
        * Removed ScreenGear name from Threaded Queue Mode doc.
        * Updated ScreenGear FAQs.
        * Updated changelog.md
    - [x] CI:
        * Updated the `test_webgear_rtc_custom_stream_class` method.
        * Updated the `test_webgear_options` method.
        * Updated the `test_webgear_routes` test to validate the new custom endpoint.
        * Increased code coverage by updating tests.


??? danger "Breaking Updates/Changes"
    - [ ] ScreenGear: 
        * Previously enforced threaded queue mode is now completely removed, resulting in a potential performance boost.
            + 💬 Reason: The IO is automatically blocked by the screen refresh rate, so adding the overhead of maintaining a separate queue is pointless.
        * Removed the `THREAD_TIMEOUT` optional flag.

??? bug "Bug-fixes"
    - [x] WebGear_RTC: 
        * Fixed a bug caused by PyAV's error when `ndim==3` grayscale frames are encountered. 
            + The API will now drop the third dimension if `ndim==3` grayscale frames are detected.
    - [x] ScreenGear:
        * Fixed backend not defined while logging.
    - [x] Setup.py:
        * Starting from version `8.0.0`, the python-mss library dropped support for Python `3.7`, so as a temporary measure, `mss` dependency has been pinned to version `7.0.1`.
    - [x] Docs:
        * Fixed context and added separate code for controlling chunk size in HLS and DASH streams in StreamGear docs.
        * Fixed naming conventions for the recently added DXcam backend in ScreenGear docs.
        * Fixed missing hyperlinks.
    - [x] CI:
        * Fixed m3u8 module failing to recognize Windows paths in ScreenGear tests.
        * Fixed a path bug by replacing the absolute file path with the decoded file content as a string in its `loads()` 


??? question "Pull Requests"
    * PR #367
    * PR #366
    * PR #365

&nbsp; 

&nbsp; 

## v0.3.0 (2023-01-26)

??? tip "New Features"
    - [x] **WriteGear:** 
        * Added support for user-defined and higher than 8-bit depth input frames pixel-format.
            + Added support for higher than 8-bit depth frames with datatypes of unsigned integer(`uint`) kind and element size `2`.
            + Added `dtype` parameter to internal `Preprocess` method for passing input frames datatype.
            + Implemented auto-calculation of input pixel-format based on number of channels in higher than 8-bit depth frames.
            + Added various known working pixel-formats(based on number of channels), supported by all prominent computer vision libraries.
            + Added support for up to 1-channel(`gray16-le/be`) to all the way up to 4-channels(`bgra64-le/be`) in input frames.
            + Added endianness little(`le`) or big(`be`) at the suffix of pixel-format based on byte-order of input frames datatypes.
            + Extended support for higher RGB 8-bit depth frames through RGB mode.
        * Added support for user-defined custom input pixel-format.
            + Added new `-input_pixfmt` attribute to `output_params` dictionary parameter for easily specifying custom input pixel-format.
            + Added newly implemented `get_supported_pixfmts` method import for verifying user-defined input pixel-format against Installed FFmpeg supported pixel-formats. Unsupported values will be discarded. 
            + Implemented runtime datatype validation check, such that all input frames must have same datatype.
        * Added support for Context Managers for proper handling of resources via `with` statement for allocating and releasing resources precisely. (Suggested by @sueskind)
            + Implement the `__enter__()` and `__exit__()` methods.
            + Added `__enter__` method that returns reference to the WriteGear Class.
            + Added `__exit__` method that automatically executes `close()` for performing the cleanup operations and handling exception gracefully. 
    - [x] **StreamGear:** 
        * Added support for Context Managers for proper handling of resources via `with` statement for allocating and releasing resources precisely. (Suggested by @sueskind)
            + Implement the `__enter__()` and `__exit__()` methods.
            + Added `__enter__` method that returns reference to the StreamGear Class.
            + Added `__exit__` method that automatically executes `close()` for performing the cleanup operations and handling exception gracefully. 
    - [x] **WebGear:**
        * Added way to completely disable Data-Files Auto-Generation WorkFlow.
            + Added new `skip_generate_webdata` boolean optional attribute(`False` by default) to completely disable Data-Files Auto-Generation WorkFlow.
            + This flag enables only `/video` route for disabled Data-Files Auto-Generation WorkFlow.
            + Implemented JSONResponse as placeholder response instead of Index, `404` and `500` HTML pages, when workflow is disabled. _(Note: Index HTML page will throw `404` status code.)_
            + Added necessary imports.
    - [x] **Helper:**
        * Added more robust implementation of validate_audio method.
            + Added new more robust regex pattern for extracting audio-samplerate.
            + Added new `validate_audio` method for calculating accurate bitrate(in kbps) from audio samplerate, channels, bit-depth values.
            + Implemented new patterns and logic for accurately extracting audio channels and bit-depth from given metadata.
        * Added support for Linux video device path _(such as `/dev/video0`)_.
    - [x] **Maintenance:** 
        * Logging current vidgear version when vidgear APIs are called, not at import.
            + Added `logcurr_vidgear_ver` helper function to facilitate logging current vidgear version, when called within a API.
            + Implemented `ver_is_logged` global variable in helper to log version only once, which can modifiable with `logcurr_vidgear_ver` method only. Followed recommendation given in official python docs: https://docs.python.org/3/faq/programming.html#how-do-i-share-global-variables-across-modules
            + Current version can only be logged by VidGear APIs with the logging turned on _(i.e. `logging=True`)_.
    - [x] **Docs:**
        * Added new WriteGear Bonus Example:
            + Added "Using WriteGear's Compression Mode with `v4l2loopback` Virtual Cameras bonus python example.
            + Added related prerequisites and dependencies for creating `v4l2loopback` Virtual Cameras on Linux machines.
            + Added both With/Without-Audio cases for "Using WriteGear's Compression Mode for YouTube-Live Streaming".
        * Added `content.code.copy` and `content.tabs.link` features.
        * Added docs related to `skip_generate_webdata` optional attribute.
        * Added feedback features to mkdocs.yml.
        * Added `404.html` static template to `mkdocs.yml`.
    - [x] **CI:**
        * Added v4l2loopback support for testing `/dev/video0` device on Linux machines.
        * Added test cases for newer implementation of `validate_audio` method.
        * Added `test_skip_generate_webdata` to test `skip_generate_webdata` optional attribute.
        * Added tests for user-defined and higher than 8-bit depth input frames pixel-format.


??? success "Updates/Improvements" 
    - [x] WriteGear: 
        * Completely revamped code structure and comments.
            + Updated comments, description, and logging messages to more sensible and developer friendly.
            + Implemented operator short-circuiting to cleanup code as much as possible.
            + Renamed `startFFmpeg_Process` internal class method to `start_FFProcess`.
            + Renamed `Preprocess` internal class method to `PreprocessFFParams`.
            + Renamed `startCV_Process` internal class method to `start_CVProcess`.
            + Renamed `initiate` internal class parameter to `initiate_process`.
            + Renamed `force_termination` internal class parameter to `forced_termination`.
            + Enabled `output_params` parameters logging in both modes.
            + Improved `compression` and `logging` parameters boolean value handling.
            + Implemented `stdout` closing to cleanup pipeline before terminating.
    - [x] Helper:
        *  Updated `validate_audio` method with improved and more robust regex patterns for identifying audio bitrate in ay audio file.
    - [x] Setup.py:
        * Bumped version to `0.3.0`.
        * Replaced `>=` comparison operator with more flexible `~=`.
        * Replaced `distutils.version.LooseVersion` with `pkg_resources.parse_version`.
    - [x] Maintenance: 
        * Replaced depreciated `LooseVersion` with `parse_version`.
        * Updated `Retry` package to be imported from `requests.adapters`.
        * Moved terminal and python code text area to Question GitHub Form Schema.
        * Removed unnecessary imports.
        * Removed redundant code.
        * Improved logging messages.
        * Updated code comments.
        * Updated method descriptions.
        * Refactored code.
        * Increased coverage.
    - [x] Bash Script:
        * Updated FFmpeg Static Binaries links to latest date/version tag to `12-07-2022`.
        * Removed depreciated binaries download links and code.
    - [x] Docs:
        * Replaced all `raw.githubusercontent.com` GIF URLs with `user-images.githubusercontent.com`.
        * Reformatted `custom.css` and added missing comments.
        * Updated sponsor block.
        * Enabled Code Highlights.
        * Updated announcement bar.
        * Updated `changelog.md`.
        * Reduced `webgear_rtc.gif` size.
        * Updated Zenodo badge and the BibTeX entry.
    - [x] CI:
        * Added more flexible formats to `return_testvideo_path` function.
        * Updated `test_write` test for higher than 8-bit depth input frames pixel-format in WriteGear's Compression Mode.
        * Updated `actions/checkout` to `v3`.
        * Updated `actions/setup-python` to `v4`.
        * Updated `codecov/codecov-action` to `v3`.
        * Moved `test_colorspaces` test to CamGear tests.
        * Added deffcode library import.
      * Re-stuctured yaml code.

??? danger "Breaking Updates/Changes"
    - [ ] WriteGear: 
        * Renamed `output_filename` string parameter to `output`.
            + Since WriteGear API accepts all sorts of streams _(such as valid filename/path/URL)_ for encoding, thereby changing parameter name to `output` will be more true to its purpose.
            + Renaming `output_filename` to `output` in WriteGear API will also help user to not accidentally assume WriteGear supports only encoding of video files.
            + It matches the `output` parameter in StreamGear which basically does the same thing.
        * Renamed `cmd` parameter in `execute_ffmpeg_cmd()` class method to more sensible `command`.
        * `ValueError` will be raised if datatype of input frames mismatches Writegear API

??? bug "Bug-fixes"
    - [x] Camgear: 
        * Fixed `CamGear.read()` blocked unnecessarily.
            + 💬 When `THREADED_QUEUE_MODE` is enabled `CamGear.read()` blocks for an excessive duration when attempting to read past the end of a stream.
            + Added `None` frame to the queue at the end to signal we're done.
            + Added `terminate` Event check before continuing.
        * Fixed deadlock on exit.
            + 💬 The deadlock is due to `self.__queue.get(timeout=self.__thread_timeout)` line in `read()` method, which still waits for timeout(thread_timeout) to happen when main `update()` thread was already terminated on exit and queue was empty. Since there was no way to signal queue that stream is already ended, the blocking `queue.get()` keeps on waiting until timeout occurs.
            + The solution was to signal `queue.get()` that stream is already ended by putting `None` in queue on exiting the main `update()` thread.
    - [x] ScreenGear: 
        * Fixed `ScreenGear.read()` blocked during cold startup.
          + 💬 During startup, `ScreenGear.read()` doesn't checks if queue is empty before continuing.
    - [x] WriteGear: 
        * Fixed gstpipeline_mode not activating when wrongly assuming `output` value as valid path.
        * Fixed name 'compression' is not defined bug.
        * Fixed `AttributeError`.
    - [x] Helper:
        * Fixed `fltp` keyword in regex pattern causing non-ftlp streams to be not recognized.
        * Fixed response.headers returning `content-length` as Nonetype since it may not necessarily have the Content-Legth header set.
            + Reason: The response from gitlab.com  contains a Transfer-Encoding field as `'Transfer-Encoding': 'chunked'`, which means data is sent in a series of chunks, so the Content-Length header is emitted. More info: https://developer.mozilla.org/en-US/docs/Web/HTTP/Headers/Transfer-Encoding#Directives
        * Fixed Linux video device paths still not working. 
            + Moved `helper.py` logic to WriteGear and StreamGear APIs resp.
        * Fixed KeyError for empty metadata.
    - [x] Setup:
        * Pinned `pyzmq==24.0.1` working version.
        * Removed redundant patch for the issue.
    - [x] Maintaince:
        * Fixed missing pkg name `import_dependency_safe` functions calls.
    - [x] Bash Script: 
        * Fixed gstreamer installation.
    - [x] CI:
        * Fixed missing v4l2loopback apt dependency on Linux envs.
        * Added fix for RTCPeerConnection fails to create RTCDtlsTransport (Related issue: aiortc/aiortc#804)
            + Pinned `cryptography==38.0.4` in dependencies.
        * Pinned Linux image to `ubuntu-20.04` in github actions.
        * Fixed No module named 'httpx' bug.
            + Added `httpx` library import.
        * Fixed F821 undefined name bug.
        * Fixed Gstreamer bug.
    - [x] Docs:
        * Fixed hyperlinks to new GitHub's form schemas. 
        * Fixed non-rendering images in README.md 
            + Replaced all relative image/gifs paths with absolute URLs in README.md.
        * Fixed badges/shields#8671 badge issue in README.md
        * Fixed GitLab CDN links throwing blocked by CORS policy bug.
            + Replaced gitlab GitHack CDN links with with bitbucket.
        * Fixed DASH playback failing by setting the `maxAttempts` to Infinity.
        * Removed `x-sign` glow-text effect CSS.
        * Fixed several typos (suggested by @timgates42)
        * Fixed coverage badge.

??? question "Pull Requests"
    * PR #346
    * PR #348
    * PR #349
    * PR #350
    * PR #351

??? new "New Contributors"
    * @sueskind


&nbsp; 

&nbsp; 

## v0.2.6 (2022-07-05)

??? tip "New Features"
    - [x] **Docs:**
        * Added new bonus example for RTSP/RTP Live-Streaming using WriteGear's Compression Mode.
        * Added "How to resolve zmq.error.ZMQError" FAQ for NetGear API.(PR by @iandol)
        * Added new ko-fi button to README.md
        * Added new contributors block to changelog.md
    - [x] **Maintenance:** 
        * Added new patterns to `.gitignore` to ignore pypi's `build` directory and `egg-info` files.
    - [x] **CI:**
        * Switched to new Issue GitHub's form schema using YAML
            + Added new `bug_report.yaml`.
            + Added new `question.yaml`.
            + Added new `proposal.yaml`.
            + Deleted depreciated markdown files.
            + Polished forms.

??? success "Updates/Improvements"  
    - [x] Setup.py:
        * Bumped version to `0.2.6`.
        * Updated logic operators and dependency.
            + Replaced `>=` comparsion operator with more flexible `~=`.
            + Replaced `distutils.version.LooseVersion` with `pkg_resources.parse_version`.
    - [x] Docs:
        * Updated Site Navigation.
            + Added new notices to inform users more effectively about bonus examples.
            + Added new `Bonus` section to navigation and moved suitable pages under it.
            + Updated headings and URLs.
        * Redesigned and Rewritten Donation and Contribution section to README.md
        * Updated Zenodo badge and Bibtex entry.
        * Updated Admonition Icon, FAQs and site-links.
        * Reformatted code and its comments.
        * Updated `changelog.md`.
    - [x] API:
        * Updated depreciated tostring() to tobytes(). `tostring` was renamed to `tobytes` for the purposes for clarity in Python 3.2. https://docs.python.org/3/library/array.html#array.array.tobytes
    - [x] CI:
        * Added more paths and files to skip commits.
    
??? danger "Breaking Updates/Changes"
    - [ ] `-input_framerate` parameter now accepts any positive value for WriteGear and StreamGear APIs.

??? bug "Bug-fixes"
    - [x] API:
        * Fixed `-input_framerate` less than 5 does not get used in WriteGear and StreamGear APIs.(PR by @freol35241)
    - [x] CamGear: Fixed Yt-dlp generated HTTP DASH Segments URLs not supported by OpenCV's VideoCapture(PR by @DynamiteC)
    - [x] StreamGear: 
        * Fixed `hls_segment_type` not working bug. (PR by @enarche-ahn)
        * Fixed critical logging parameter bug
            + Fixed debug logs even when `logging=False` in StreamGear's Real-time Mode. (patch suggested by @enarche-ahn)
            + Added length check to `-video_source` attribute to correctly infers it as empty(or invalid).
    - [x] CI:
        * Xfailed RTSP CamGear CI test.
        * Fixed pinned version syntax bug in docs_deployer workflow.
        * Fixed typos in Github forms and its context.
        * Added missing dependency.
    - [x] Docs:
        * Fixed jinja2 `3.1.0` or above breaks mkdocs.
            + `jinja2>=3.1.0` breaks mkdocs (mkdocs/mkdocs#2799), therefore pinned jinja2 version to `<3.1.0`.
        * Fixed support for new `mkdocstring` versions
            + Replaced rendering sub-value with options.
            + Removed pinned `mkdocstrings==0.17.0` version.
        * Fixed Netgear+Webgear bonus example code bugs.(PR by @iandol)
            + Added a missing import.
            + Removed `self.` typo.
            + Replaced the `return` value with `break` in the async as it triggers an error. 
        * Fixed external bug that causing "Home" tab to irresponsive randomly when accessed from other tabs.
        * Fixed indentation and spacing.
        * Fixed typos and updated context.
        * Removed dead code.

??? question "Pull Requests"
    * PR #288
    * PR #290
    * PR #293
    * PR #295
    * PR #307
    * PR #313
    * PR #320

??? new "New Contributors"
    * @iandol
    * @freol35241
    * @enarche-ahn
    * @DynamiteC

&nbsp; 

&nbsp; 

## v0.2.5 (2021-02-11)

??? tip "New Features"
    - [x] **WriteGear:** 
        * Add support for GStreamer pipeline in WriteGear API's Non-Compression mode:
            + Implemented GStreamer Pipeline Mode to accept GStreamer pipeline as string to its output_filename parameter.
            + Added new special `-gst_pipeline_mode` attribute for its output_params parameter.
            + This feature provides flexible way to directly write video frames into GStreamer Pipeline with controlled bitrate. 
            + Added new docs and updated existing docs with related changes.
        * Added new `-ffpreheaders` special attribute to WriteGear's options parameter:
            + This attribute is specifically required to set special FFmpeg parameters in Compression Mode that are present at the starting of command(such as `-re`).
            + This attribute only accepts **list** datatype as value.
            + Added related docs.
    - [x] **NetGear:** 
        * Added bidirectional data transfer support by extending Bidirectional mode support to exclusive Multi-Clients and Multi-Servers modes:
            + Users will now able to send data bidirectionally in both Multi-Clients and Multi-Servers exclusive modes.
            + Bidirectional mode will no longer disables automatically when Multi-Clients and Multi-Servers modes already enabled.
            + Added new docs and updated existing docs with related changes.
    - [x] **Maintenance:** 
        * ==Added official support for **Python-3.10** legacies.==
        * Added `float` value support to `THREAD_TIMEOUT` optional parameter.
        * Added info about dropped support for Python-3.6 legacies through announcement bar.
        * Added `config.md` file for Issue templates.
        * Added title to Issue templates.
    - [x] **Docs:**
        * Added new Code Annotations
        * Added new icons to headings.
        * Added Advanced VideoGear usage example with CamGear backend.

??? success "Updates/Improvements"  
    - [x] Setup.py:
        * Dropped support for Python-3.6 and below legacies.
        * Updated logging formatting.
        * Updated python_requires to `>=3.7`.
        * Bumped version to `0.2.5`.
    - [x] Helper:
        * Vidgear will now report current version on every run.
    - [x] Docs: 
        * Updated SSH tunneling docs context.
        * Excluded `docs` directory from CI envs.
        * Updated Zenodo badge and BibTeX entry.
        * Updated dark theme hue to `260`.
        * Updated Admonitions.
        * Additional warnings against pushing PR against VidGear's `testing` branch only.
        * Updated code comments.
    - [x] CI:
        * Removed support for Python-3.6 legacies from all workflows.
        * Updated NetGear's Exclusive Mode tests.
        * Added GStreamer Pipeline Mode tests.
    - [x] Maintenance: 
        * Updated Issue and PR templates.
        * Updated metadata.


??? danger "Breaking Updates/Changes"
    - [ ] **Dropped support for Python-3.6 legacies from vidgear.**

??? bug "Bug-fixes"
    - [x] NetGear: Fixed bidirectional mode overriding multi-clients mode's data.
    - [x] WriteGear: 
        * Fixed wrongly defined ffmpeg_preheaders.
        * Fixed condition logic bugs.
        * Fixed UnboundLocalError bug.
    - [x] Setup: Fixed uvicorn and aiortc dropped support for Python-3.6 legacies.
    - [x] CI: 
        * Fixed GitHub Actions interprets `3.10` as `3.1` if used without strings.
        * Fixed naming error in azure YAML.
    - [x] Docs:
        * Fixed codecov badge URL in README.md
        * Fixed hyperlinks in README.
        * Fixed indentation and spacing.
        * Fixed typos and updated context.
        * Removed dead code.
    - [x] Maintenance: 
        * Removed depreciated condition checks.

??? question "Pull Requests"
    * PR #283
    * PR #284


&nbsp; 

&nbsp; 

## v0.2.4 (2021-12-05)

??? tip "New Features"
    - [x] **CamGear:** 
        * Added a new YT_backend Internal Class with YT-DLP backend:
            + Implemented `YT_backend` a new CamGear's Internal YT-DLP backend class for extracting metadata from Streaming URLs.
            + Added support for pipeling (live) video-frames from all yt-dlp supported streaming sites: https://github.com/yt-dlp/yt-dlp/blob/master/supportedsites.md#supported-sites
            + Implemented algorithm from scratch for auto-extracting resolution specific streamable URLs for pipelineing.
            + Implemented logic for auto-calculating `best` and `worst` resolutions.
            + Added new `ytv_metadata` global parameter to CamGear for accessing video's metadata(such as duration, title, description) on-the-go.
            + ⚠️ Playlists are still unsupported.
    - [x] **WebGear_RTC:** 
        * Implemented a new easy way of defining Custom Streaming Class with suitable source(such as OpenCV):
            + Added new `custom_stream` attribute with WebGear_RTC `options` parameter that allows you to easily define your own Custom Streaming Class with suitable source(such as OpenCV).
            + This implementation supports repeated Auto-Reconnection or Auto-Refresh out-of-the-box.
            + This implementation is more user-friendly and easy to integrate within complex APIs.
            + This implementation requires at-least `read()` and `stop()` methods implemented within Custom Streaming Class, otherwise WebGear_RTC will throw ValueError.
            + This implementation supports all vidgear's VideoCapture APIs readily as input.
    - [x] **Maintenance:**
        * Added new `.gitignore`  for specifying intentionally untracked files to ignore
            + Added more files entries to `.gitignore`.
        * Added new `.gitattributes` to manage how Git reads line endings.
            + Enabled `auto` default behavior, in case people don't have `core.autocrlf` set.
            + Enforced LF line-endings for selective files types.
            + Added Binary data files that specifies they are not text, and git should not try to change them.
            + Added Language aware diff headers.
            + Added Linguist language overrides.
    - [x] **Docs:**
        * Added bonus example to add real-time file audio encoding with VideoGear and Stabilizer class.
        * Added complete usage docs with new CamGear's Internal Class with YT-DLP backend.
        * Added instructions to extract video's metadata in CamGear.
        * Added donation link in page footer with bouncing heart animation through pure CSS.
        * Added info about critical changes in `v0.2.4` and above installation through new announcement bar.
        * Added related usage docs for new WebGear_RTC custom streaming class.
        * Added changes for upgrading mkdocs-material from `v7.x` to newer `v8.x`.
        * Added outdated version warning block.

??? success "Updates/Improvements"  
    - [x] CamGear:
        * Added `is_livestream` global YT_backend parameters.
        * Added default options for yt-dlp for extracting info_dict(metadata) of the video as a single JSON line.
        * Completely removed old logic for extracting streams using pafy.
        * Removed all dead code related to streamlink backend.
    - [x] Setup.py:
        * Moved all API specific dependencies to `extra_requires` under the name `"core"`. **[PR #268 by @zpapakipos]**
        * Added rule to replace GitHub heading links in description.
        * Updated `extra_require` dependencies.
        * Removed `streamlink` dependency.
        * Removed `pafy` dependency.
        * Removed `pyzmq` from latest_version group.
        * Updated SEO Keywords.
    - [x] Docs: 
        * Re-written `pip` and `source` installation docs. 
        * Added warning for using `-disable_force_termination` flag for short duration videos.
        * Added `permalink_title` entry to mkdocs.yml.
        * Updated CamGear parameters.
        * Updated Admonitions with related information.
        * Updated Functional Block Diagram(`gears_fbd.png`) image.
        * Updated installation instructions.
        * Updated Advanced examples using WebGear_RTC's custom streaming class.
        * Updated code highlighting.
        * Updated zenodo badge.
        * Updated BibTex for project citation.
        * Replaced incorrect API parameter docs.
        * Updated WebGear_RTC parameters.
    - [x] CI:
        * Updated CI tests for new WebGear_RTC custom streaming class.
        * Restored `test_stream_mode` CamGear test.
        * Updated Streaming Sites test links.
        * Added more tests cases.
    - [x] Maintenance: 
        * Updated spacing in logger formatting.
        * Renamed Asyncio Helper logger name.
        * Changed logging colors.
        * Updated logging messages.


??? danger "Breaking Updates/Changes"
    - [ ] Installation command with `pip` has been changed in `v0.2.4`:
        * The legacy `#!sh  pip install vidgear` command now installs critical bare-minimum dependencies only. Therefore in order to automatically install all the API specific dependencies as previous versions, use `#!sh  pip install vidgear[core]` command instead.
    - [ ] CamGear:
        * Removed `streamlink` backend support from `stream_mode` in favor of more reliable CamGear's Internal YT-DLP backend class for extracting metadata from Streaming URLs.
            + CamGear will raise `ValueError` if streaming site URL is unsupported by yt-dlp backend.
            + CamGear will raise `ValueError` if `yt-dlp` isn't installed and `stream_mode` is enabled.
        * Removed automatic enforcing of GStreamer backend for YouTube-livestreams and made it optional.
            + The CamGear will not raise ValueError if GStreamer support is missing in OpenCV backends.
    - [ ] WebGear_RTC:
        * Removed support for assigning Custom Media Server Class(inherited from aiortc's VideoStreamTrack) in WebGear_RTC through its `config` global parameter.
        * WebGear_RTC API will now throws ValueError if `source` parameter is NoneType as well as `custom_stream` attribute is undefined.
    - [ ] Helper: 
        * Removed `restore_levelnames` method.
        * Removed `youtube_url_validator` helper method.


??? bug "Bug-fixes"
    - [x] CamGear:
        * Fixed KeyError Bug for missing attributed in meta_data json in some streaming sites.
    - [x] Helper: 
        * Removed unused imports.
    - [x] Docs:
        * Removed slugify from mkdocs which was causing invalid hyperlinks in docs.
        * Fixed GitHub hyperlinks in README.md.
        * Fixed hyperlink in announcement bar.
        * Fixed content tabs failing to work.
        * Fixed line-endings and usage example code.
        * Removed any `pafy` and `streamlink` references.
        * Fixed context and typos.
    - [x] CI: 
        * Fixed NameError bugs in WebGear_RTC CI test.
    - [x] Maintenance: 
        * Removed dead logger code causing Python's Built-in logging module to hide logs.
        * Removed unused `logging` import.
        * Updated code comments.

??? question "Pull Requests"
    * PR #268
    * PR #272
    * PR #274

??? new "New Contributors"
    * @zpapakipos

&nbsp; 

&nbsp; 


## v0.2.3 (2021-10-27)

??? tip "New Features"
    - [x] **CamGear:** 
        * Added support for `4K` Streaming URLs.
    - [x] **Helper:** 
        * Implemented logging ColorFormatter string alignment.
            + Center aligned logging Level-name and Class-name.
            + Changed `%` formatting style with modern `{`.
            + Re-added `asctime` value to Formatter string.
            + Re-arranged parameter positions in Formatter string.
    - [x] **Maintenance:**
        * Added new `.gitignore`  for specifying intentionally untracked files to ignore
            + Added more files entries to `.gitignore`.
        * Added new `.gitattributes` to manage how Git reads line endings.
            + Enabled `auto` default behavior, in case people don't have `core.autocrlf` set.
            + Enforced LF line-endings for selective files types.
            + Added Binary data files that specifies they are not text, and git should not try to change them.
            + Added Language aware diff headers.
            + Added Linguist language overrides.
    - [x] **Docs:**
        * Added new ScreenGear with WebGear_RTC API bonus example.
        * Added support for `hl_lines` argument for highlighting specific code lines.
        * Added drop-shadow effects for its `slate` theme to improve visibility.

??? success "Updates/Improvements"  
    - [x] CamGear:
        * Replaced `youtube-dl` with `yt-dlp` as pafy backend for YouTube videos pipelining.
            + Implemented hack to trick pafy into assuming `yt-dlp` as `youtube-dl`.
            + Using `sys.modules` to present `yt-dlp` as `youtube-dl`.
            + `yt-dlp` python API functions exactly similar to `youtube-dl`.
            + Replaced `youtube-dl` dependency with `yt-dlp`.
            + Replaced `youtube-dl` imports with `yt-dlp`.
    - [x] StreamGear: 
        * Updated default `stream_count` internal dict key value to 1.
    - [x] Maintenance:
        * Introduced python short-circuiting for handling logging logic.
        * Enabled logging for `check_WriteAccess` method in WriteGear, StreamGear and NetGear APIs.
    - [x] Docs:
        * Added warning for ScreenGear outputting RGBA frames instead of default BGR frames with `mss` backend.
        * Added warnings for properly formatting `output_params` when assigning external audio-source in WriteGear.
        * Added depreciation notice for Python 3.6 legacies.
        * Restructured docs to make it more user-friendly.
        * Updated, Extended and Improved context.
        * Improved code comments.
        * Updated docs admonitions.
        * Updated `Zenodo` badge.
    - [x] CI: 
        * Migrated to new Codecov Uploader in Azure Pipelines.
            + Support for the Bash Uploader will be deprecated on February 1st, 2022. See: https://docs.codecov.com/docs/about-the-codecov-bash-uploader
            + Added commands for signature and SHASUM verification to ensure integrity of the Uploader before use.
            + Replaced related bash commands.
        * Replaced `env` with `export` in ci_linux.yml.
        * Replaced `bubkoo/needs-more-info@v1` with `wow-actions/needs-more-info@v1`.
        * Added codecov secret token through `env` variable. 
        * Added wildcard to skip CI tests for doc(`.md`) files.
        * Added `.md` files to Codecov ignore list.
        * Update vidgear's banner image.

??? danger "Breaking Updates/Changes"
    - [ ] `check_WriteAccess` will now return as invalid path if writing directory does not exists. This will effect output file handling in WriteGear and StreamGear APIs.

??? bug "Bug-fixes"
    - [x] StreamGear:
        * Fixed StreamGear Malformed URI Error with HLS Segments **[PR #243 by @Vboivin]**
            + Removed the extra `'%'` character from the naming convention for segment files.
            + Used `stream_count` internal dict variable to alter template for HLS segment filenames.
    - [x] WriteGear: 
        * Fixed bug in disable_force_termination logic which accidentally disables force termination.
    - [x] WebGear_RTC: 
        * Fixed `name 'VideoStreamTrack' is not defined` bug.
    - [x] Setup.py: 
        * Fixed `TypeError` bug.
        * Fixed invalid `latest_version` retrieval.
    - [x] Helper:
        * Fixed `check_WriteAccess` failing to recognize correct permission for writing the output file on windows platform. 
            + Implemented separate logic for `Windows` and `*nix` platforms.
            + Added new `stat` import.
            + Improved warnings and error handling.
            + Added logging parameter to `check_WriteAccess`.
        * Fixed bug in check_WriteAccess that throws `OSError` while handling URLs.
    - [x] Docs:
        * Fixed bugs in WriteGear's Compression Mode with Live Audio Input example.
        * Fixed "drop-shadow" property via `filter` function conflicting with sidecard button.
            + Added new CSS classes for image, admonitions and code highlight in dark theme.
        * Several internal and external webpage links typos fixed.
        * Fixed several language typos.
    - [x] CI: 
        * Fixed Azure Pipeline coverage upload bugs.
        * Fixed random errors in CamGear `stream_mode` test.
    - [x] Bash:
        * Removed the Windows carriage returns from the shell scripts to be able to execute them on Linux. 
    - [x] Fixed logging comments.

??? question "Pull Requests"
    * PR #249
    * PR #262

??? new "New Contributors"
    * @Vboivin

&nbsp; 

&nbsp; 


## v0.2.2 (2021-09-02)

??? tip "New Features"
    - [x] **StreamGear:** 
        * Native Support for Apple HLS Multi-Bitrate Streaming format:
            + Added support for new [Apple HLS](https://developer.apple.com/documentation/http_live_streaming) _(HTTP Live Streaming)_ HTTP streaming format in StreamGear.
            + Implemented default workflow for auto-generating primary HLS stream of same resolution and framerate as source.
            + Added HLS support in *Single-Source* and *Real-time Frames* Modes.
            + Implemented inherit support for `fmp4` and `mpegts` HLS segment types.
            + Added adequate default parameters required for trans-coding HLS streams.
            + Added native support for HLS live-streaming.
            + Added `"hls"` value to `format` parameter for easily selecting HLS format.
            + Added HLS support in `-streams` attribute for transcoding additional streams.
            + Added support for `.m3u8` and `.ts` extensions in `clear_prev_assets` workflow.
            + Added validity check for `.m3u8` extension in output when HLS format is used.
            + Separated DASH and HLS command handlers.
            + Created HLS format exclusive parameters.
            + Implemented `-hls_base_url` FFMpeg parameter support.
        * Added support for audio input from external device:
            + Implemented support for audio input from external device.
            + Users can now easily add audio device and decoder by formatting them as python list.
            + Modified `-audio` parameter to support `list` data type as value.
            + Modified `validate_audio` helper function to validate external audio devices.
        * Added `-seg_duration` to control segment duration.
    - [x] **NetGear:**
        * New SSH Tunneling Mode for remote connection:
            + New SSH Tunneling Mode for connecting ZMQ sockets across machines via SSH tunneling.
            + Added new `ssh_tunnel_mode` attribute to enable ssh tunneling at provide address at server end only.
            + Implemented new `check_open_port` helper method to validate availability of host at given open port.
            + Added new attributes `ssh_tunnel_keyfile` and `ssh_tunnel_pwd` to easily validate ssh connection.
            + Extended this feature to be compatible with bi-directional mode and auto-reconnection.
            + Disabled support for exclusive Multi-Server and Multi-Clients modes.
            + Implemented logic to automatically enable `paramiko` support if installed.
            + Reserved port-`47` for testing.
        * Additional colorspace support for input frames with Frame-Compression enabled:
            + Allowed to manually select colorspace on-the-fly with JPEG frame compression.
            + Updated `jpeg_compression` dict parameter to support colorspace string values.
            + Added all supported colorspace values by underline `simplejpeg` library.
            + Server enforced frame-compression colorspace on client(s).
            + Enable "BGR" colorspace by default.
            + Added Example for changing incoming frames colorspace with NetGear's Frame Compression.
            + Updated Frame Compression parameters in NetGear docs.
            + Updated existing CI tests to cover new frame compression functionality.
    - [x] **NetGear_Async:**
        * New exclusive Bidirectional Mode for bidirectional data transfer:
            + NetGear_Async's first-ever exclusive Bidirectional mode with pure asyncio implementation.
            + Bidirectional mode is only available with User-defined Custom Source(i.e. `source=None`)
            + Added support for `PAIR` & `REQ/REP` bidirectional patterns for this mode.
            + Added powerful `asyncio.Queues` for handling user data and frames in real-time.
            + Implemented new `transceive_data` method  to Transmit _(in Recieve mode)_ and Receive _(in Send mode)_ data in real-time.
            + Implemented `terminate_connection` internal asyncio method to safely terminate ZMQ connection and queues.
            + Added `msgpack` automatic compression encoding and decoding of data and frames in bidirectional mode.
            + Added support for `np.ndarray` video frames.
            + Added new `bidirectional_mode` attribute for enabling this mode.
            + Added 8-digit random alphanumeric id generator for each device.
            + NetGear_Async will throw `RuntimeError` if bidirectional mode is disabled at server or client but not both.
        * Added new `disable_confirmation` used to force disable termination confirmation from client in `terminate_connection`.
        * Added `task_done()` method after every `get()` call to gracefully terminate queues.
        * Added new `secrets` and `string` imports.
    - [x] **WebGear:** 
        * Updated JPEG Frame compression with `simplejpeg`:
            + Implemented JPEG compression algorithm for 4-5% performance boost at cost of minor loss in quality.
            + Utilized `encode_jpeg` and `decode_jpeg` methods to implement turbo-JPEG transcoding with `simplejpeg`.
            + Added new options to control JPEG frames *quality*, enable fastest *dct*, fast *upsampling*  to boost performance.
            + Added new `jpeg_compression`, `jpeg_compression_quality`, `jpeg_compression_fastdct`, `jpeg_compression_fastupsample` attributes.
            + Enabled fast dct by default with JPEG frames at `90%`.
            + Incremented default frame reduction to `25%`.
            + Implemented automated grayscale colorspace frames handling.
            + Updated old and added new usage examples.
            + Dropped support for depreciated attributes from WebGear and added new attributes.
        * Added new WebGear Theme: _(Checkout at https://github.com/abhiTronix/vidgear-vitals)_
            - Added responsive image scaling according to screen aspect ratios.
            - Added responsive text scaling.
            - Added rounded border and auto-center to image tag.
            - Added bootstrap css properties to implement auto-scaling.
            - Removed old `resize()` hack.
            - Improved text spacing and weight.
            - Integrated toggle full-screen to new implementation.
            - Hide Scrollbar both in WebGear_RTC and WebGear Themes.
            - Beautify files syntax and updated files checksum.
            - Refactor files and removed redundant code.
            - Bumped theme version to `v0.1.2`.
    - [x] **WebGear_RTC:**
        * Added native support for middlewares:
            + Added new global `middleware` variable for easily defining Middlewares as list.
            + Added validity check for Middlewares.
            + Added tests for middlewares support.
            + Added example for middlewares support.
            + Extended middlewares support to WebGear API too.
            + Added related imports.
        * Added new WebGear_RTC Theme:  _(Checkout at https://github.com/abhiTronix/vidgear-vitals)_
            + Implemented new responsive video scaling according to screen aspect ratios.
            + Added bootstrap CSS properties to implement auto-scaling.
            + Removed old `resize()` hack.
            + Beautify files syntax and updated files checksum.
            + Refactored files and removed redundant code.
            + Bumped theme version to `v0.1.2`
    - [x] **Helper:** 
        * New automated interpolation selection for gears:
            + Implemented `retrieve_best_interpolation` method to automatically select best available interpolation within OpenCV.
            + Added support for this method in WebGear, WebGear_RTC and Stabilizer Classes/APIs.
            + Added new CI tests for this feature.
        * Implemented `get_supported_demuxers` method to get list of supported demuxers.
    - [x] **CI:**
        * Added new `no-response` work-flow for stale issues.
        * Added new CI tests for SSH Tunneling Mode.
        * Added `paramiko` to CI dependencies.
        * Added support for `"hls"` format in existing CI tests.
        * Added new functions `check_valid_m3u8` and `extract_meta_video` for validating HLS files.
        * Added new `m3u8` dependency to CI workflows.
        * Added complete CI tests for NetGear_Async's new Bidirectional Mode:
            + Implemented new exclusive `Custom_Generator` class for testing bidirectional data dynamically on server-end.
            + Implemented new exclusive `client_dataframe_iterator` method for testing bidirectional data on client-end.
            + Implemented `test_netgear_async_options` and `test_netgear_async_bidirectionalmode` two new tests.
            + Added `timeout` value on server end in CI tests.
    - [x] **Setup.py:**
        * Added new `cython` and `msgpack` dependency.
        * Added `msgpack` and `msgpack_numpy` to auto-install latest.
    - [x] **BASH:** 
        * Added new `temp_m3u8` folder for generating M3U8 assets in CI tests.
    - [x] **Docs:**
        * Added docs for new Apple HLS StreamGear format:
            + Added StreamGear HLS transcoding examples for both StreamGear modes.
            + Updated StreamGear parameters to w.r.t new HLS configurations.
            + Added open-sourced *"Sintel" - project Durian Teaser Demo* with StreamGear's HLS stream using `Clappr` and raw.githack.com.
            + Added new HLS chunks at https://github.com/abhiTronix/vidgear-docs-additionals for StreamGear
            + Added support for HLS video in Clappr within `custom.js` using HlsjsPlayback plugin.
            + Added support for Video Thumbnail preview for HLS video in Clappr within `custom.js`
            + Added `hlsjs-playback.min.js` JS script and suitable configuration for HlsjsPlayback plugin.
            + Added custom labels for quality levels selector in `custom.js`.
            + Added new docs content related to new Apple HLS format.
            + Updated DASH chunk folder at https://github.com/abhiTronix/vidgear-docs-additionals.
            + Added example for audio input support from external device in StreamGear.
            + Added steps for using `-audio` attribute on different OS platforms in StreamGear.
        * Added usage examples for NetGear_Async's Bidirectional Mode:
            + Added new Usage examples and Reference doc for NetGear_Async's Bidirectional Mode.
            + Added new image asset for NetGear_Async's Bidirectional Mode.
            + Added NetGear_Async's `option` parameter reference.
            + Updated NetGear_Async definition in docs.
            + Changed font size for Helper methods.
            + Renamed `Bonus` section to `References` in `mkdocs.yml`.
        * Added Gitter sidecard embed widget:
            + Imported gitter-sidecar script to `main.html`.
            + Updated `custom.js` to set global window option.
            + Updated Sidecard UI in `custom.css`.
        * Added bonus examples to help section:
            + Implemented a curated list of more advanced examples with unusual configuration for each API.
        * Added several new contents and updated context.
        * Added support for search suggestions, search highlighting and search sharing _(i.e. deep linking)_
        * Added more content to docs to make it more user-friendly.
        * Added warning that JPEG Frame-Compression is disabled with Custom Source in WebGear.
        * Added steps for identifying and specifying sound card on different OS platforms in WriteGear.
        * Added Zenodo DOI badge and its reference in BibTex citations.
        * Added `extra.homepage` parameter, which allows for setting a dedicated URL for `site_url`.
        * Added `pymdownx.striphtml` plugin for stripping comments.
        * Added complete docs for SSH Tunneling Mode.
        * Added complete docs for NetGear's SSH Tunneling Mode.
        * Added `pip` upgrade related docs.
        * Added docs for installing vidgear with only selective dependencies
        * Added new `advance`/`experiment` admonition with new background color.
        * Added new icons SVGs for `advance` and `warning` admonition.
        * Added new usage example and related information.
        * Added new image assets for ssh tunneling example.
        * Added new admonitions
        * Added new FAQs.
          

??? success "Updates/Improvements"
    - [x] VidGear Core: 
        * New behavior to virtually isolate optional API specific dependencies by silencing `ImportError` on all VidGear's APIs import.
        * Implemented algorithm to cache all imports on startup but silence any `ImportError` on missing optional dependency.
        * Now `ImportError` will be raised only any certain API specific dependency is missing during given API's initialization.
        * New `import_dependency_safe` to imports specified dependency safely with `importlib` module.
        * Replaced all APIs imports with `import_dependency_safe`.
        * Added support for relative imports in `import_dependency_safe`.
        * Implemented `error` parameter to by default `ImportError` with a meaningful message if a dependency is missing, Otherwise if `error = log` a warning will be logged and on `error = silent` everything will be quit. But If a dependency is present, but older than specified, an error is raised if specified.
        * Implemented behavior that if a dependency is present, but older than `min_version` specified, an error is raised always.
        * Implemented `custom_message` to display custom message on error instead of default one.
        * Implemented separate `import_core_dependency` function to import and check for specified core dependency. 
        * `ImportError` will be raised immediately if core dependency not found.
    - [x] StreamGear: 
        * Replaced depreciated `-min_seg_duration` flag with `-seg_duration`.
        * Removed redundant `-re` flag from RTFM.
        * Improved Live-Streaming performance by disabling SegmentTimline
        * Improved DASH assets detection for removal by using filename prefixes.
    - [x] NetGear:
        * Replaced `np.newaxis` with `np.expand_dims`.
        * Replaced `random` module with `secrets` while generating system ID.
        * Update array indexing with `np.copy`.
    - [x] NetGear_Async:
        * Improved custom source handling.
        * Removed deprecated `loop` parameter from asyncio methods.
        * Re-implemented `skip_loop` parameter in `close()` method.
        * `run_until_complete` will not used if `skip_loop` is enabled.
        * `skip_loop` now will create asyncio task instead and will enable `disable_confirmation` by default.
        * Replaced `create_task` with `ensure_future` to ensure backward compatibility with python-3.6 legacies.
        * Simplified code for `transceive_data` method.
    - [x] WebGear_RTC: 
        * Improved handling of failed ICE connection.
        * Made `is_running` variable globally available for internal use.
    - [x] Helper: 
        * Added `4320p` resolution support to `dimensions_to_resolutions` method.
        * Implemented new `delete_file_safe` to safely delete files at given path.
        * Replaced `os.remove` calls with `delete_file_safe`.
        * Added support for filename prefixes in `delete_ext_safe` method.
        * Improved and simplified `create_blank_frame` functions frame channels detection.
        * Added `logging` parameter to capPropId function to forcefully discard any error(if required).
    - [x] Setup.py: 
        * Added patch for `numpy` dependency, `numpy` recently dropped support for python 3.6.x legacies. See https://github.com/numpy/numpy/releases/tag/v1.20.0
        * Removed version check on certain dependencies.
        * Re-added `aiortc` to auto-install latest version.
    - [x] Asyncio: 
        * Changed `asyncio.sleep` value to `0`.
            + The amount of time sleep is irrelevant; the only purpose await asyncio.sleep() serves is to force asyncio to suspend execution to the event loop, and give other tasks a chance to run. Also, `await asyncio.sleep(0)` will achieve the same effect. https://stackoverflow.com/a/55782965/10158117
    - [x] License: 
        * Dropped publication year range to avoid confusion. _(Signed and Approved by @abhiTronix)_
        * Updated Vidgear license's year of first publication of the work in accordance with US copyright notices defined by Title 17, Chapter 4(Visually perceptible copies): https://www.copyright.gov/title17/92chap4.html
        * Reflected changes in all copyright notices.
    - [x] CI: 
        * Updated macOS VM Image to latest in azure devops.
        * Updated VidGear Docs Deployer Workflow.
        * Updated WebGear_RTC CI tests.
        * Removed redundant code from CI tests.
        * Updated tests to increase coverage.
        * Enabled Helper tests for python 3.8+ legacies.
        * Enabled logging in `validate_video` method.
        * Added `-hls_base_url` to streamgear tests.
        * Update `mpegdash` dependency to `0.3.0-dev2` version in Appveyor.
        * Updated CI tests for new HLS support
        * Updated CI tests from scratch for new native HLS support in StreamGear.
        * Updated test patch for StreamGear.
        * Added exception for RunTimeErrors in NetGear CI tests.
        * Added more directories to Codecov ignore list.
        * Imported relative `logger_handler` for asyncio tests.
    - [x] Docs:
        * Re-positioned few docs comments at bottom for easier detection during stripping.
        * Updated to new extra `analytics` parameter in Material Mkdocs.
        * Updated dark theme to `dark orange`.
        * Changed fonts => text: `Muli` & code: `Fira Code`
        * Updated fonts to `Source Sans Pro`.
        * Updated `setup.py` update-link for modules.
        * Re-added missing StreamGear Code docs.
        * Several minor tweaks and typos fixed.
        * Updated `404.html` page.
        * Updated admonitions colors and beautified `custom.css`.
        * Replaced VideoGear & CamGear with OpenCV in CPU intensive examples.
        * Updated `mkdocs.yml` with new changes and URLs.
        * Moved FAQ examples to bonus examples.
        * Moved StreamGear primary modes to separate sections for better readability.
        * Implemented separate overview and usage example pages for StreamGear primary modes.
        * Improved StreamGear docs context and simplified language.
        * Renamed StreamGear `overview` page to `introduction`.
        * Re-written Threaded-Queue-Mode from scratch with elaborated functioning.
        * Replace *Paypal* with *Liberpay* in `FUNDING.yml`.
        * Updated FFmpeg Download links.
        * Reverted UI change in CSS.
        * Updated `changelog.md` and fixed clutter.
        * Updated `README.md` and `mkdocs.yml` with new additions
        * Updated context for CamGear example.
        * Restructured and added more content to docs.
        * Updated comments in source code.
        * Removed redundant data table tweaks from `custom.css`.
        * Re-aligned badges in README.md.
        * Beautify `custom.css`.
        * Updated `mkdocs.yml`.
        * Updated context and fixed typos.
        * Added missing helper methods in Reference.
        * Updated Admonitions.
        * Updates images assets.
        * Bumped CodeCov.
    - [x] Logging:
        * Improved logging level-names.
        * Updated logging messages.
    - [x] Minor tweaks to `needs-more-info` template.
    - [x] Updated issue templates and labels.
    - [x] Removed redundant imports.

??? danger "Breaking Updates/Changes"
    - [ ] Virtually isolated all API specific dependencies, Now `ImportError` for API-specific dependencies will be raised only when any of them is missing at API's initialization.
    - [ ] Renamed `delete_safe` to `delete_ext_safe`.
    - [ ] Dropped support for `frame_jpeg_quality`, `frame_jpeg_optimize`, `frame_jpeg_progressive` attributes from WebGear.

??? bug "Bug-fixes"
    - [x] CamGear:
        * Hot-fix for Live Camera Streams:
            + Added new event flag to keep check on stream read.
            + Implemented event wait for  `read()` to block it when source stream is busy.
            + Added and Linked `THREAD_TIMEOUT` with event wait timout.
            + Improved backward compatibility of new additions.
        * Enforced logging for YouTube live.
    - [x] NetGear: 
        * Fixed Bidirectional Video-Frame Transfer broken with frame-compression:
            + Fixed `return_data` interfering with return JSON-data in receive mode.
            + Fixed logic.
        * Fixed color-subsampling interfering with colorspace.
        * Patched external `simplejpeg` bug. Issue: https://gitlab.com/jfolz/simplejpeg/-/issues/11
            + Added `np.squeeze` to drop grayscale frame's 3rd dimension on Client's end.
        * Fixed bug that cause server end frame dimensions differ from client's end when frame compression enabled.
    - [X] NetGear_Async: 
        * Fixed bug related asyncio queue freezing on calling `join()`.
        * Fixed ZMQ connection bugs in bidirectional mode.
        * Fixed several critical bugs in event loop handling.
        * Fixed several bugs in bidirectional mode implementation.
        * Fixed missing socket termination in both server and client end.
        * Fixed `timeout` parameter logic.
        * Fixed typos in error messages.
    - [x] WebGear_RTC: 
        * Fixed stream freezes after web-page reloading:
            + Implemented new algorithm to continue stream even when webpage is reloaded.
            + Inherit and modified `next_timestamp` VideoStreamTrack method for generating accurate timestamps.
            + Implemented `reset_connections` callable to reset all peer connections and recreate Video-Server timestamps. (Implemented by @kpetrykin)
            + Added `close_connection` endpoint in JavaScript to inform server page refreshing.(Thanks to @kpetrykin)
            + Added exclusive reset connection node `/close_connection` in routes.
            + Added `reset()` method to Video-Server class for manually resetting timestamp clock.
            + Added `reset_enabled` flag to keep check on reloads.
            + Fixed premature webpage auto-reloading.
            + Added additional related imports.
        * Fixed web-page reloading bug after stream ended:
            + Disable webpage reload behavior handling for Live broadcasting.
            + Disable reload CI test on Windows machines due to random failures.
            + Improved handling of failed ICE connection.
        * Fixed Assertion error bug:
            + Source must raise MediaStreamError when stream ends instead of returning None-type.
    - [x] WebGear
        * Removed format specific OpenCV decoding and encoding support for WebGear.
    - [x] Helper: 
        * Regex bugs fixed:
            + New improved regex for discovering supported encoders in `get_supported_vencoders`.
            + Re-implemented check for extracting only valid output protocols in `is_valid_url`.
            + Minor tweaks for better regex compatibility.
        * Bugfix related to OpenCV import:
            + Bug fixed for OpenCV import comparison test failing with Legacy versions and throwing `ImportError`.
            + Replaced `packaging.parse_version` with more robust `distutils.version`.
        * Fixed bug with `create_blank_frame` that throws error with gray frames:
            + Implemented automatic output channel correction inside `create_blank_frame` function.
            + Extended automatic output channel correction support to asyncio package.
        * Implemented `RTSP` protocol validation as _demuxer_, since it's not a protocol but a demuxer.
        * Removed redundant `logger_handler`, `mkdir_safe`, `retrieve_best_interpolation`, `capPropId` helper functions from asyncio package. Relatively imported helper functions from non-asyncio package.
        * Removed unused `aiohttp` dependency.
        * Removed `asctime` formatting from logging.
    - [x] StreamGear: 
        * Fixed Multi-Bitrate HLS VOD streams:
            + Re-implemented complete workflow for Multi-Bitrate HLS VOD streams.
            + Extended support to both *Single-Source* and *Real-time Frames* Modes.
        * Fixed bugs with audio-video mapping.
        * Fixed master playlist not generating in output.
        * Fixed improper `-seg_duration` value resulting in broken pipeline.
        * Fixed expected aspect ratio not calculated correctly for additional streams.
        * Fixed stream not terminating when provided input from external audio device.
        * Fixed bugs related to external audio not mapped correctly in HLS format.
        * Fixed OPUS audio fragments not supported with MP4 video in HLS.
        * Fixed unsupported high audio bit-rate bug.
    - [x] Setup.py: 
        * Fixed `latest_version` returning incorrect version for some PYPI packages.
        * Removed `latest_version` variable support from `simplejpeg`.
        * Fixed `streamlink` only supporting requests==2.25.1 on Windows.
        * Removed all redundant dependencies like `colorama`, `aiofiles`, `aiohttp`.
        * Fixed typos in dependencies.
    - [x] Setup.cfg: 
        * Replaced dashes with underscores to remove warnings.
    - [x] CI:
        * Replaced buggy `starlette.TestClient` with `async-asgi-testclient` in WebGear_RTC
        * Removed `run()` method and replaced with pure asyncio implementation.
        * Added new `async-asgi-testclient` CI dependency.
        * Fixed `fake_picamera` class logger calling `vidgear` imports prematurely before importing `picamera` class in tests.
            + Implemented new `fake_picamera` class logger inherently with `logging` module.
            + Moved `sys.module` logic for faking to `init.py`.
            + Added `__init__.py` to ignore in Codecov.
        * Fixed event loop closing prematurely while reloading:
            + Internally disabled suspending event loop while reloading.
        * Event Policy Loop patcher added for WebGear_RTC tests.
        * Fixed `return_assets_path` path bug.
        * Fixed typo in `TimeoutError` exception import.
        * Fixed eventloop is already closed bug.
        * Fixed eventloop bugs in Helper CI tests.
        * Fixed several minor bugs related to new CI tests.
        * Fixed bug in PiGear tests. 
    - [x] Docs:
        * Fixed 404 page does not work outside the site root with mkdocs.
        * Fixed markdown files comments not stripped when converted to HTML.
        * Fixed missing heading in VideoGear.
        * Typos in links and code comments fixed.
        * Several minor tweaks and typos fixed.
        * Fixed improper URLs/Hyperlinks and related typos.
        * Fixed typos in usage examples.
        * Fixed redundant properties in CSS.
        * Fixed bugs in `mkdocs.yml`.
        * Fixed docs contexts and typos.
        * Fixed `stream.release()` missing in docs.
        * Fixed several typos in code comments.
        * Removed dead code from docs.
    - [x] Refactored Code and reduced redundancy.
    - [x] Fixed shutdown in `main.py`.
    - [x] Fixed logging comments.

??? question "Pull Requests"
    * PR #210
    * PR #215
    * PR #222
    * PR #223
    * PR #227
    * PR #231
    * PR #233
    * PR #237  
    * PR #239 
    * PR #243 

??? new "New Contributors"
    * @kpetrykin

&nbsp; 

&nbsp; 


## v0.2.1 (2021-04-25)

??? tip "New Features"
    - [x] **WebGear_RTC:**
        * A new API that is similar to WeGear API in all aspects but utilizes WebRTC standard instead of Motion JPEG for streaming.
        * Now it is possible to share data and perform teleconferencing peer-to-peer, without requiring that the user install plugins or any other third-party software.
        * Added a flexible backend for `aiortc` - a python library for Web Real-Time Communication (WebRTC).
        * Integrated all functionality and parameters of WebGear into WebGear_RTC API.
        * Implemented JSON Response with a WebRTC Peer Connection of Video Server.
        * Added a internal `RTC_VideoServer` server on WebGear_RTC, a inherit-class to aiortc's VideoStreamTrack API.
        * New Standalone UI Default theme v0.1.1 for WebGear_RTC from scratch without using 3rd-party assets. (by @abhiTronix)
        * New `custom.js` and `custom.css` for custom responsive behavior.
        * Added WebRTC support to `custom.js` and ensured compatibility with WebGear_RTC.
        * Added example support for ICE framework and STUN protocol like WebRTC features to `custom.js`.
        * Added `resize()` function to `custom.js` to automatically adjust `video` & `img` tags for smaller screens.
        * Added WebGear_RTC support in main.py for easy access through terminal using `--mode` flag.
        * Integrated all WebGear_RTC enhancements to WebGear Themes.
        * Added CI test for WebGear_RTC.
        * Added complete docs for WebGear_RTC API.
        * Added bare-minimum as well as advanced examples usage code.
        * Added new theme images.
        * Added Reference and FAQs.
    - [x] **CamGear API:**
        * New Improved Pure-Python Multiple-Threaded Implementation:
            + Optimized Threaded-Queue-Mode Performance. (PR by @bml1g12)
            + Replaced regular `queue.full` checks followed by sleep with implicit sleep with blocking `queue.put`.
            + Replaced regular `queue.empty` checks followed by queue.
            + Replaced `nowait_get` with a blocking `queue.get` natural empty check.
            + Up-to 2x performance boost than previous implementations. 
        * New `THREAD_TIMEOUT` attribute to prevent deadlocks:
            + Added support for `THREAD_TIMEOUT` attribute to its `options` parameter.
            + Updated CI Tests and docs.
    - [x] **WriteGear API:**
        * New more robust handling of default video-encoder in compression mode:
            + Implemented auto-switching of default video-encoder automatically based on availability.
            + API now selects Default encoder based on priority: `"libx264" > "libx265" > "libxvid" > "mpeg4"`.
            + Added `get_supported_vencoders` Helper method to enumerate Supported Video Encoders.
            + Added common handler for `-c:v` and `-vcodec` flags.
    - [x] **NetGear API:**
        * New Turbo-JPEG compression with simplejpeg
            + Implemented JPEG compression algorithm for 4-5% performance boost at cost of minor loss in quality.
            + Utilized `encode_jpeg` and `decode_jpeg` methods to implement turbo-JPEG transcoding with `simplejpeg`.
            + Added options to control JPEG frames quality, enable fastest dct, fast upsampling  to boost performance.
            + Added new `jpeg_compression`, `jpeg_compression_quality`, `jpeg_compression_fastdct`, `jpeg_compression_fastupsample` attributes.
            + Enabled fast dct by default with JPEG frames at 90%.
            + Added Docs for JPEG Frame Compression.
    - [x] **WebGear API:** 
        * New modular and flexible configuration for Custom Sources:
            + Implemented more convenient approach for handling custom source configuration.
            + Added new `config` global variable for this new behavior.
            + Now None-type `source` parameter value is allowed for defining own custom sources.
            + Added new Example case and Updates Docs for this feature.
            + Added new CI Tests.
        * New Browser UI Updates:
            + New Standalone UI Default theme v0.1.0 for browser (by @abhiTronix)
            + Completely rewritten theme from scratch with only local resources.
            + New `custom.js` and `custom.css` for custom responsive behavior.
            + New sample glow effect with css.
            + New sample click to full-screen behavior with javascript.
            + Removed all third-party theme dependencies.
            + Update links to new github server `abhiTronix/vidgear-vitals`
            + Updated docs with new theme's screenshots.
        * Added `enable_infinite_frames` attribute for enabling infinite frames.
        * Added New modular and flexible configuration for Custom Sources.
        * Bumped WebGear Theme Version to v0.1.1.
        * Updated Docs and CI tests.
    - [x] **ScreenGear API:**
        * Implemented Improved Pure-Python Multiple-Threaded like CamGear.
        * Added support for `THREAD_TIMEOUT` attribute to its `options` parameter.
    - [X] **StreamGear API:**
        * Enabled pseudo live-streaming flag `re` for live content.
    - [x] **Docs:**
        * Added new native docs versioning to mkdocs-material.
        * Added new examples and few visual tweaks.
        * Updated Stylesheet for versioning.
        * Added new DASH video chunks at https://github.com/abhiTronix/vidgear-docs-additionals for StreamGear and Stabilizer streams.
        * Added open-sourced "Tears of Steel" * project Mango Teaser video chunks.
        * Added open-sourced "Subspace Video Stabilization" http://web.cecs.pdx.edu/~fliu/project/subspace_stabilization/ video chunks.
        * Added support for DASH Video Thumbnail preview in Clappr within `custom.js`.
        * Added responsive clappr DASH player with bootstrap's `embed-responsive`.
        * Added new permalink icon and slugify to toc.
        * Added "back-to-top" button for easy navigation.
    - [x] **Helper:**
        * New GitHub Mirror with latest Auto-built FFmpeg Static Binaries:
            + Replaced new GitHub Mirror `abhiTronix/FFmpeg-Builds` in helper.py
            + New CI maintained Auto-built FFmpeg Static Binaries.
            + Removed all 3rd-party and old links for better compatibility and Open-Source reliability.
            + Updated Related CI tests.
        * Added auto-font-scaling for `create_blank_frame` method.
        * Added `c_name` parameter to `generate_webdata` and `download_webdata` to specify class.
        * A more robust Implementation of Downloading Artifacts:
            + Added a custom HTTP `TimeoutHTTPAdapter` Adapter with a default timeout for all HTTP calls based on [this GitHub comment]().
            + Implemented http client and the `send()` method to ensure that the default timeout is used if a timeout argument isn't provided.
            + Implemented Requests session`with` block to exit properly even if there are unhandled exceptions.
            + Add a retry strategy to custom `TimeoutHTTPAdapter` Adapter with max 3 retries and sleep(`backoff_factor=1`) between failed requests.
        * Added `create_blank_frame` method to create bland frames with suitable text.
    - [x] **[CI] Continuous Integration:**
        * Added new fake frame generated for fake `picamera` class with numpy.
        * Added new `create_bug` parameter to fake `picamera` class for emulating various artificial bugs.
        * Added float/int instance check on `time_delay` for camgear and pigear.
        * Added `EXIT_CODE` to new timeout implementation for pytests to upload codecov report when no timeout.
        * Added auxiliary classes to  fake `picamera` for facilitating the emulation.
        * Added new CI tests for PiGear Class for testing on all platforms.
        * Added `shutdown()` function to gracefully terminate WebGear_RTC API.
        * Added new `coreutils` brew dependency.
        * Added handler for variable check on exit and codecov upload.
        * Added `is_running` flag to WebGear_RTC to exit safely.    
    - [x] **Setup:**
        * New automated latest version retriever for packages:
            + Implemented new `latest_version` method to automatically retrieve latest version for packages.
            + Added Some Dependencies.
        * Added `simplejpeg` package for all platforms.

??? success "Updates/Improvements"
    - [x] Added exception for RunTimeErrors in NetGear CI tests.
    - [x] WriteGear: Critical file write access checking method:
        * Added new `check_WriteAccess` Helper method.
        * Implemented a new robust algorithm to check if given directory has write-access.
        * Removed old behavior which gives irregular results.
    - [x] Helper: Maintenance Updates
        * Added workaround for Python bug.
        * Added `safe_mkdir` to `check_WriteAccess` to automatically create non-existential parent folder in path.
        * Extended `check_WriteAccess` Patch to StreamGear.
        * Simplified `check_WriteAccess` to handle Windows envs easily.
        * Updated FFmpeg Static Download URL for WriteGear.
        * Implemented fallback option for auto-calculating bitrate from extracted audio sample-rate in `validate_audio` method.
    - [x] Docs: General UI Updates
        * Updated Meta tags for og site and twitter cards.
        * Replaced Custom dark theme toggle with mkdocs-material's official Color palette toggle
        * Added example for external audio input and creating segmented MP4 video in WriteGear FAQ.
        * Added example for YouTube streaming with WriteGear.
        * Removed custom `dark-material.js` and `header.html` files from theme.
        * Added blogpost link for detailed information on Stabilizer Working.
        * Updated `mkdocs.yml` and `custom.css` configuration.
        * Remove old hack to resize clappr DASH player with css.
        * Updated Admonitions.
        * Improved docs contexts.
        * Updated CSS for version-selector-button.
        * Adjusted files to match new themes.
        * Updated welcome-bot message for typos.
        * Removed redundant FAQs from NetGear Docs.
        * Updated Assets Images.
        * Updated spacing.
    - [x] CI:
        * Removed unused `github.ref` from yaml.
        * Updated OpenCV Bash Script for Linux envs.
        * Added `timeout-minutes` flag to github-actions workflow.
        * Added `timeout` flag to pytest.
        * Replaced Threaded Gears with OpenCV VideoCapture API.
        * Moved files and Removed redundant code.
        * Replaced grayscale frames with color frames for WebGear tests. 
        * Updated pytest timeout value to 15mins.
        * Removed `aiortc` automated install on Windows platform within setup.py.
        * Added new timeout logic to continue to run on external timeout for GitHub Actions Workflows.
        * Removed unreliable old timeout solution from WebGear_RTC.
        * Removed `timeout_decorator` and `asyncio_timeout` dependencies for CI.
        * Removed WebGear_RTC API exception from codecov.
        * Implemented new fake `picamera` class to CI utils for emulating RPi Camera-Module Real-time capabilities.
        * Implemented new `get_RTCPeer_payload` method to receive WebGear_RTC peer payload.
        * Removed PiGear from Codecov exceptions.
        * Disable Frame Compression in few NetGear tests failing on frame matching.
        * Updated NetGear CI  tests to support new attributes
        * Removed warnings and updated yaml
            + Added `pytest.ini` to address multiple warnings.
            + Updated azure workflow condition syntax.
        * Update `mike` settings for mkdocs versioning.
        * Updated codecov configurations.
        * Minor logging and docs updates.
        * Implemented pytest timeout for azure pipelines for macOS envs.
        * Added `aiortc` as external dependency in `appveyor.yml`.
        * Re-implemented WebGear_RTC improper offer-answer handshake in CI tests.
        * WebGear_RTC CI Updated with `VideoTransformTrack` to test stream play.
        * Implemented fake `AttributeError` for fake picamera class.
        * Updated PiGear CI tests to increment codecov.
        * Update Tests docs and other minor tweaks to increase overall coverage.
        * Enabled debugging and disabled exit 1 on error in azure pipeline.
        * Removed redundant benchmark tests.
    - [x] Helper: Added missing RTSP URL scheme to `is_valid_url` method.
    - [x] NetGear_Async: Added fix for uvloop only supporting python>=3.7 legacies.
    - [x] Extended WebGear's Video-Handler scope to `https`.
    - [x] CI: Remove all redundant 32-bit Tests from Appveyor:
        * Appveyor 32-bit Windows envs are actually running on 64-bit machines.
        * More information here: https://help.appveyor.com/discussions/questions/20637-is-it-possible-to-force-running-tests-on-both-32-bit-and-64-bit-windows
    - [x] Setup: Removed `latest_version` behavior from some packages.
    - [x] NetGear_Async: Revised logic for handling uvloop for all platforms and legacies.
    - [x] Setup: Updated logic to install uvloop-"v0.14.0" for python-3.6 legacies.
    - [x] Removed any redundant code from webgear.
    - [x] StreamGear:
        * Replaced Ordinary dict with Ordered Dict to use `move_to_end` method.
        * Moved external audio input to output parameters dict.
        * Added additional imports.
        * Updated docs to reflect changes.
    - [x] Numerous Updates to Readme and `mkdocs.yml`.
    - [x] Updated font to `FONT_HERSHEY_SCRIPT_COMPLEX` and enabled logging in create_blank_frame.
    - [x] Separated channels for downloading and storing theme files for WebGear and WebGear_RTC APIs.
    - [x] Removed `logging` condition to always inform user in a event of FFmpeg binary download failure.
    - [x] WebGear_RTC: 
        * Improved auto internal termination.
        * More Performance updates through `setCodecPreferences`.
        * Moved default Video RTC video launcher to `__offer`.
    - [x] NetGear_Async: Added timeout to client in CI tests.
    - [x] Reimplemented and updated `changelog.md`.
    - [x] Updated code comments.
    - [x] Setup: Updated keywords and classifiers.
    - [x] Bumped codecov.

??? danger "Breaking Updates/Changes"
    - [ ] WriteGear will automatically switch video encoder to default if specified encoder not found.
    - [ ] WriteGear will throw `RuntimeError` if no suitable default encoder found!
    - [ ] Removed format specific OpenCV decoding and encoding support for NetGear.
    - [ ] Dropped support for `compression_format`, `compression_param` attributes from NetGear.
    - [ ] Non-existent parent folder in `output_filename` value will no longer be considered as invalid in StreamGear and WriteGear APIs.
    - [ ] None-type `source` parameter value is allowed for WebGear and NetGear_Async for defining custom sources.

??? bug "Bug-fixes"
    - [x] CamGear: Fixed F821 undefined name 'queue' bug.
    - [x] NetGear_Async: Fixed `source` parameter missing `None` as default value.
    - [x] Fixed uvloops only supporting python>=3.7 in NetGear_Async.
    - [x] Helper:
        * Fixed Zombie processes in `check_output` method due a hidden bug in python. For reference: https://bugs.python.org/issue37380
        * Fixed regex in `validate_video` method.
    - [x] Docs: 
        * Invalid `site_url` bug patched in mkdocs.yml
        * Remove redundant mike theme support and its files.
        * Fixed video not centered when DASH video in fullscreen mode with clappr.
        * Fixed Incompatible new mkdocs-docs theme.
        * Fixed missing hyperlinks.
    - [x] CI: 
        * Fixed NetGear Address bug
        * Fixed bugs related to termination in WebGear_RTC.
        * Fixed random CI test failures and code cleanup.
        * Fixed string formating bug in Helper.py.
        * Fixed F821 undefined name bugs in WebGear_RTC tests.
        * NetGear_Async Tests fixes.
        * Fixed F821 undefined name bugs.
        * Fixed typo bugs in `main.py`.
        * Fixed Relative import bug in PiGear.
        * Fixed regex bug in warning filter.
        * Fixed WebGear_RTC frozen threads on exit.
        * Fixed bugs in codecov bash uploader setting for azure pipelines.
        * Fixed False-positive `picamera` import due to improper sys.module settings.
        * Fixed Frozen Threads on exit in WebGear_RTC API.
        * Fixed deploy error in `VidGear Docs Deployer` workflow
        * Fixed low timeout bug.
        * Fixed bugs in PiGear tests.
        * Patched F821 undefined name bug.
    - [x] StreamGear:
        * Fixed StreamGear throwing `Picture size 0x0 is invalid` bug with external audio.
        * Fixed default input framerate value getting discarded in Real-time Frame Mode.
        * Fixed internal list-formatting bug.
    - [x] Fixed E999 SyntaxError bug in `main.py`.
    - [x] Fixed Typo in bash script.
    - [x] Fixed WebGear freeze on reloading bug.
    - [x] Fixed anomalies in `install_opencv` bash script.
    - [x] Helper: Bug Fixed in `download_ffmpeg_binaries` method.
    - [x] Helper: Fixed OSError bug in `check_WriteAccess` method.
    - [x] Helper: Fixed Input Audio stream bitrate test failing to detect audio-bitrate in certain videos with `validate_audio` method.
    - [x] Fixed bugs in `requests` module's function arguments.
    - [x] Fixed None-type stream bug in WebGear.
    - [x] Fixed random crashes in WebGear.
    - [x] Fixed numerous CI test bugs.
    - [x] Fixed several typos.

??? question "Pull Requests"
    * PR #192
    * PR #196
    * PR #203
    * PR #206

??? new "New Contributors"
    * @bml1g12

&nbsp; 

&nbsp; 


## v0.2.0 (2021-01-01)

??? tip "New Features"
    - [x] **CamGear API:**
        * Support for various Live-Video-Streaming services:
            + Added seamless support for live video streaming sites like Twitch, LiveStream, Dailymotion etc.
            + Implemented flexible framework around `streamlink` python library with easy control over parameters and quality.
            + Stream Mode can now automatically detects whether `source` belong to YouTube or elsewhere, and handles it with appropriate API.
        * Re-implemented YouTube URLs Handler:
            + Re-implemented CamGear's YouTube URLs Handler completely from scratch.
            + New Robust Logic to flexibly handing video and video-audio streams.
            + Intelligent stream selector for selecting best possible stream compatible with OpenCV.
            + Added support for selecting stream qualities and parameters.
            + Implemented new `get_supported_quality` helper method for handling specified qualities
            + Fixed Live-Stream URLs not supported by OpenCV's Videocapture and its FFmpeg.
        * Added additional `STREAM_QUALITY` and `STREAM_PARAMS` attributes.
    - [x] **ScreenGear API:**
        * Multiple Backends Support:
            + Added new multiple backend support with new [`pyscreenshot`](https://github.com/ponty/pyscreenshot) python library.
            + Made `pyscreenshot` the default API for ScreenGear, replaces `mss`.
            + Added new `backend` parameter for this feature while retaining previous behavior.
            + Added native automated RGB to BGR conversion for default PIL backend.
            + Kept support for old `mss` for old compatibility and multi-screen support.
            + Added native dimensional support for multi-screen.
            + Added support all input from all multiple screens.
            + Updated ScreenGear Docs.
            + Updated ScreenGear CI tests.
    - [X] **StreamGear API:**
        * Changed default behaviour to support complete video transcoding.
        * Added `-livestream` attribute to support live-streaming.
        * Added additional parameters for `-livestream` attribute functionality.
        * Updated StreamGear Tests.
        * Updated StreamGear docs.
    - [x] **Stabilizer Class:** 
        * New Robust Error Handling with Blank Frames:
            + Elegantly handles all crashes due to Empty/Blank/Dark frames.
            + Stabilizer throws Warning with this new behavior instead of crashing.
            + Updated CI test for this feature.
    - [x] **Docs:**
        * Automated Docs Versioning:
            + Implemented Docs versioning through `mike` API.
            + Separate new workflow steps to handle different versions.
            + Updated docs deploy worflow to support `release` and `dev` builds.
            + Added automatic version extraction from github events.
            + Added `version-select.js` and `version-select.css` files.
        * Toggleable Dark-White Docs Support:
            + Toggle-button to easily switch dark, white and preferred theme.
            + New Updated Assets for dark backgrounds
            + New css, js files/content to implement this behavior.
            + New material icons for button.
            + Updated scheme to `slate` in `mkdocs.yml`.
        * New Theme and assets:
            + New `purple` theme with `dark-purple` accent color.
            + New images assets with updated transparent background.
            + Support for both dark and white theme.
            + Increased `rebufferingGoal` for dash videos.
            + New updated custom 404 page for docs.
        * Issue and PR automated-bots changes
            + New `need_info.yml` YAML Workflow.
            + New `needs-more-info.yml` Request-Info template.
            + Replaced Request-Info templates.
            + Improved PR and Issue welcome formatting.
        * Added custom HTML pages.
        * Added `show_root_heading` flag to disable headings in References.
        * Added new `inserAfter` function to version-select.js.
        * Adjusted hue for dark-theme for better contrast.
        * New usage examples and FAQs.
        * Added `gitmoji` for commits.
    - [x] **Continuous Integration:**
        * Maintenance Updates:
            + Added support for new `VIDGEAR_LOGFILE` environment variable in Travis CI.
            + Added missing CI tests.
            + Added logging for helper functions.
        * Azure-Pipeline workflow for MacOS envs
            + Added Azure-Pipeline Workflow for testing MacOS environment.
            + Added codecov support.
        * GitHub Actions workflow for Linux envs
            + Added GitHub Action work-flow for testing Linux environment.
        * New YAML to implement GitHub Action workflow for python 3.6, 3.7, 3,8 & 3.9 matrices.
        * Added Upload coverage to Codecov GitHub Action workflow.
        * New codecov-bash uploader for Azure Pipelines.
    - [x] **Logging:**
        * Added file support
            + Added `VIDGEAR_LOGFILE` environment variable to manually add file/dir path.
            + Reworked `logger_handler()` Helper methods (in asyncio too).
            + Added new formatter and Filehandler for handling logger files.
        * Added `restore_levelnames` auxiliary method for restoring logging levelnames.
    - [x] Added auto version extraction from package `version.py` in setup.py.

??? success "Updates/Improvements"
    - [x] Added missing Lazy-pirate auto-reconnection support for Multi-Servers and Multi-Clients Mode in NetGear API.
    - [x] Added new FFmpeg test path to Bash-Script and updated README broken links.
    - [x] Asset Cleanup:
        * Removed all third-party javascripts from projects.
        * Linked all third-party javascript directly.
        * Cleaned up necessary code from CSS and JS files.
        * Removed any copyrighted material or links.
    - [x] Rewritten Docs from scratch:
        * Improved complete docs formatting.
        * Simplified language for easier understanding.
        * Fixed `mkdocstrings` showing root headings.
        * Included all APIs methods to `mkdocstrings` docs.
        * Removed unnecessary information from docs.
        * Corrected Spelling and typos.
        * Fixed context and grammar.
        * Removed `motivation.md`.
        * Renamed many terms.
        * Fixed hyper-links.
        * Reformatted missing or improper information.
        * Fixed context and spellings in Docs files.
        * Simplified language for easy understanding.
        * Updated image sizes for better visibility.
    - [x] Bash Script: Updated to Latest OpenCV Binaries version and related changes
    - [x] Docs: Moved version-selector to header and changed default to alias.
    - [x] Docs: Updated `deploy_docs.yml` for releasing dev, stable, and release versions.
    - [x] Re-implemented overridden material theme.
    - [x] Updated docs with all new additions and examples.
    - [x] CamGear: CI Stream Mode test updated.
    - [x] Updated ReadMe.md badges.
    - [x] Updated CI tests. 
    - [x] Updated `setup.py` with new features.
    - [x] Updated `contributing.md` and `ReadMe.md`.
    - [x] Updated OpenCV version to `4.5.1-dev` in bash scripts
    - [x] Updated `changelog.md`.
    - [x] Moved WebGear API to Streaming Gears.
    - [x] Bumped Codecov.
    - [x] UI changes to version-select.js
    - [x] Docs: Retitle the versions and `mkdocs.yml` formatting updated.
    - [x] Docs: Version Selector UI reworked and other minor changes.

??? danger "Breaking Updates/Changes"
    - [ ] `y_tube` parameter renamed as `stream_mode` in CamGear API!
    - [ ] Removed Travis support and `travis.yml` deleted.

??? bug "Bug-fixes"
    - [x] Fixed StreamGear API Limited Segments Bug
    - [x] Fixed Missing links in docs and bump up version.
    - [x] CI: Fixed Appveyor need newer VM image to support Python 3.9.x matrix.
    - [x] ScreenGear BugFix: Fixed Error Handling and updated CI Tests.
    - [x] Fixed improper `mkdocs.yml` variables.
    - [x] Fixed GStreamer plugin support in bash scripts.
    - [x] Fixed typos in YAMLs and docs.
    - [x] Docs: Fixed Docs Deployer YAML bug for CI envs.
    - [x] Fixed wrong import in YAML.
    - [x] Fixed visible hyperlink on hover in dark-toggle button.
    - [x] Docs: Deployer YAML bug fixed.
    - [x] Docs YAML: issue jimporter/mike#33 patched and fixed `fetch-depth=0`.
    - [x] Docs: `version-select.js` bug fixed.
    - [x] Docs: UI Bugs Fixed.
    - [x] CI: Codecov bugfixes.
    - [x] Azure-Pipelines Codecov BugFixes.
    - [x] Fixed `version.json` not detecting properly in `version-select.js`.
    - [x] Fixed images not centered inside `<figure>` tag.
    - [x] Fixed Asset Colors.
    - [x] Fixed failing CI tests.
    - [x] Fixed Several logging bugs.

??? question "Pull Requests"
    * PR #164
    * PR #170
    * PR #173
    * PR #181
    * PR #183
    * PR #184 


&nbsp; 

&nbsp; 


## v0.1.9 (2020-08-31)

??? tip "New Features"
    - [x] **StreamGear API:**
        * New API that automates transcoding workflow for generating Ultra-Low Latency, High-Quality, Dynamic & Adaptive Streaming Formats.
        * Implemented multi-platform , standalone, highly extensible and flexible wrapper around FFmpeg for generating chunked-encoded media segments of the media, and easily accessing almost all of its parameters.
        * API automatically transcodes videos/audio files & real-time frames into a sequence of multiple smaller chunks/segments and also creates a Manifest file.
        * Added initial support for [MPEG-DASH](https://www.encoding.com/mpeg-dash/) _(Dynamic Adaptive Streaming over HTTP, ISO/IEC 23009-1)_.
        * Constructed default behavior in StreamGear, for auto-creating a Primary Stream of same resolution and framerate as source.
        * Added [TQDM](https://github.com/tqdm/tqdm) progress bar in non-debugged output for visual representation of internal processes.
        * Implemented several internal methods for preprocessing FFmpeg and internal parameters for producing streams.
        * Several standalone internal checks to ensure robust performance.
        * New `terminate()` function to terminate StremGear Safely.
        * New StreamGear Dual Modes of Operation:
            + Implemented *Single-Source* and *Real-time Frames* like independent Transcoding Modes.
            + Linked `-video_source` attribute for activating these modes
            + **Single-Source Mode**, transcodes entire video/audio file _(as opposed to frames by frame)_ into a sequence of multiple smaller segments for streaming
            + **Real-time Frames Mode**, directly transcodes video-frames _(as opposed to a entire file)_, into a sequence of multiple smaller segments for streaming
            + Added separate functions, `stream()` for Real-time Frame Mode and `transcode_source()` for Single-Source Mode for easy transcoding.
            + Included auto-colorspace detection and RGB Mode like features _(extracted from WriteGear)_, into StreamGear.  
        * New StreamGear Parameters:
            + Developed several new parameters such as:
                + `output`: handles assets directory
                + `formats`: handles adaptive HTTP streaming format.
                + `custom_ffmpeg`: handles custom FFmpeg location.
                + `stream_params`: handles internal and FFmpeg parameter seamlessly.
                + `logging`: turns logging on or off.
            + New `stream_params` parameter allows us to exploit almost all FFmpeg parameters and flexibly change its internal settings, and seamlessly generating high-quality streams with its attributes:
                + `-streams` _(list of dictionaries)_ for building additional streams with `-resolution`, `-video_bitrate` & `-framerate` like sub-attributes.
                + `-audio` for specifying external audio.
                + `-video_source` for specifying Single-Source Mode source.
                + `-input_framerate` for handling input framerate in Real-time Frames Mode.
                + `-bpp` attribute for handling bits-per-pixels used to auto-calculate video-bitrate.
                + `-gop` to manually specify GOP length.
                + `-ffmpeg_download_path` to handle custom FFmpeg download path on windows.
                + `-clear_prev_assets` to remove any previous copies of SteamGear Assets.
        * New StreamGear docs, MPEG-DASH demo, and recommended DASH players list:
            + Added new StreamGear docs, usage examples, parameters, references, new FAQs.
            + Added Several StreamGear usage examples w.r.t Mode of Operation.
            + Implemented [**Clappr**](https://github.com/clappr/clappr) based on [**Shaka-Player**](https://github.com/google/shaka-player), as Demo Player.
            + Added Adaptive-dimensional behavior for Demo-player, purely in css.
            + Hosted StreamGear generated DASH chunks on GitHub and served with `raw.githack.com`.
            + Introduced variable quality level-selector plugin for Clapper Player.
            + Provide various required javascripts and implemented additional functionality for player in `extra.js`.
            + Recommended tested Online, Command-line and GUI Adaptive Stream players.
            + Implemented separate FFmpeg installation doc for StreamGear API.
            + Reduced `rebufferingGoal` for faster response.
        * New StreamGear CI tests:
            + Added IO and API initialization CI tests for its Modes.
            + Added various mode Streaming check CI tests.
    - [x] **NetGear_Async API:**
        * Added new `send_terminate_signal` internal method.
        * Added `WindowsSelectorEventLoopPolicy()` for windows 3.8+ envs.
        * Moved Client auto-termination to separate method.
        * Implemented graceful termination with `signal` API on UNIX machines.
        * Added new `timeout` attribute for controlling Timeout in Connections.
        * Added missing termination optimizer (`linger=0`) flag.
        * Several ZMQ Optimizer Flags added to boost performance.
    - [x] **WriteGear API:**
        * Added support for adding duplicate FFmpeg parameters to `output_params`:
            + Added new `-clones` attribute in `output_params` parameter for handing this behavior..
            + Support to pass FFmpeg parameters as list, while maintaining the exact order it was specified.
            + Built support for `zmq.REQ/zmq.REP` and `zmq.PUB/zmq.SUB` patterns in this mode.
            + Added new CI tests debugging this behavior.
            + Updated docs accordingly.
        * Added support for Networks URLs in Compression Mode:
            + `output_filename` parameter supports Networks URLs in compression modes only
            + Added automated handling of non path/file Networks URLs as input.
            + Implemented new `is_valid_url` helper method to easily validate assigned URLs value.
            + Validates whether the given URL value has scheme/protocol supported by assigned/installed ffmpeg or not. 
            + WriteGear will throw `ValueError` if `-output_filename` is not supported.
            + Added related CI tests and docs.
        * Added `disable_force_termination` attribute in WriteGear to disable force-termination.
    - [x] **NetGear API:**
        * Added option to completely disable Native Frame-Compression:
            + Checks if any Incorrect/Invalid value is assigned on `compression_format` attribute.
            + Completely disables Native Frame-Compression.
            + Updated docs accordingly.
    - [x] **CamGear API:**
        * Added new and robust regex for identifying YouTube URLs.
        * Moved `youtube_url_validator` to Helper.
    - [x] **New `helper.py` methods:** 
        * Added `validate_video` function to validate video_source.
        * Added `extract_time` Extract time from give string value.
        * Added `get_video_bitrate` to calculate video birate from resolution, framerate, bits-per-pixels values.
        * Added `delete_safe` to safely delete files of given extension.
        * Added `validate_audio` to validate audio source.
        * Added new Helper CI tests.
            + Added new `check_valid_mpd` function to test MPD files validity.
            + Added `mpegdash` library to CI requirements.
    - [x] **Deployed New Docs Upgrades:**
        * Added new assets like _images, gifs, custom scripts, javascripts fonts etc._ for achieving better visual graphics in docs.
        * Added `clappr.min.js`, `dash-shaka-playback.js`, `clappr-level-selector.min.js` third-party javascripts locally.
        * Extended Overview docs Hyperlinks to include all major sub-pages _(such as Usage Examples, Reference, FAQs etc.)_.
        * Replaced GIF with interactive MPEG-DASH Video Example in Stabilizer Docs. 
        * Added new `pymdownx.keys` to replace `[Ctrl+C]/[⌘+C]` formats.
        * Added new `custom.css` stylescripts variables for fluid animations in docs.
        * Overridden announce bar and added donation button. 
        * Lossless WEBP compressed all PNG assets for faster loading.
        * Enabled lazy-loading for GIFS and Images for performance.
        * Reimplemented Admonitions contexts and added new ones.
        * Added StreamGear and its different modes Docs Assets.
        * Added patch for images & unicodes for PiP flavored markdown in `setup.py`.
    - [x] **Added `Request Info` and `Welcome` GitHub Apps to automate PR and issue workflow**
        * Added new `config.yml` for customizations.
        * Added various suitable configurations.
    - [x] Added new `-clones` attribute to handle FFmpeg parameter clones in StreamGear and WriteGear API.
    - [x] Added new Video-only and Audio-Only sources in bash script.
    - [x] Added new paths in bash script for storing StreamGear & WriteGear assets temporarily.

??? success "Updates/Improvements"
    - [x] Added patch for `NotImplementedError` in NetGear_Async API on Windows 3.8+ envs.
    - [x] Check for valid `output` file extension according to `format` selected in StreamGear.
    - [x] Completed migration to `travis.com`.
    - [x] Created new `temp_write` temp directory for WriteGear Assets in bash script.
    - [x] Deleted old Redundant assets and added new ones.
    - [x] Employed `isort` library to sort and group imports in Vidgear APIs.
    - [x] Enabled exception for `list, tuple, int, float` in WriteGear API's `output_params` dict.
    - [x] Enabled missing support for frame-compression in its primary Receive Mode.
    - [x] Enforced pixel formats for streams.
    - [x] Improved check for valid system path detection in WriteGear API.
    - [x] Overrided `pytest-asyncio` fixture in NetGear_Async API.
    - [x] Quoted Gear Headline for understanding each gear easily. 
    - [x] Re-Positioned Gear's banner images in overview for better readability.
    - [x] Reduced redundant try-except blocks in NetGear Async.
    - [x] Reformatted and Simplified Docs context.
    - [x] Reimplemented `return_testvideo_path` CI function with variable streams.
    - [x] Reimplemented `skip_loop` in NetGear_Async to fix `asyncio.CancelledError`.
    - [x] Reimplemented buggy audio handler in StreamGear.
    - [x] Reimplemented images with `<figure>` and `<figurecaption>` like tags.
    - [x] Removed Python < 3.8 condition from all CI tests.
    - [x] Removed or Grouped redundant code for increasing codecov.
    - [x] Removed redundant code and simplified algorithmic complexities in Gears.
    - [x] Replaced `;nbsp` with `;thinsp` and `;emsp`.
    - [x] Replaced `IOError` with more reliable `RuntimeError` in StreamGear Pipelines.
    - [x] Replaced `del` with `pop` in dicts.
    - [x] Replaced all Netgear CI tests with more reliable `try-except-final` blocks.
    - [x] Replaced simple lists with `pymdownx.tasklist`.
    - [x] Replaced subprocess `call()` with `run()` for better error handling in `execute_ffmpeg_cmd` function.
    - [x] Resized over-sized docs images. 
    - [x] Simplified `delete_safe` Helper function.
    - [x] Simplified default audio-bitrate logic in StreamGear
    - [x] Updated CI tests and cleared redundant code from NetGear_Async API.
    - [x] Updated CI with new tests and Bumped Codecov.
    - [x] Updated Issue and PR templates.
    - [x] Updated Licenses for new files and shrink images dimensions.
    - [x] Updated Missing Helpful tips and increased logging.
    - [x] Updated PR guidelines for more clarity.
    - [x] Updated WebGear examples addresses from `0.0.0.0` to `localhost`.
    - [x] Updated WriteGear and StreamGear CI tests for not supporting temp directory.
    - [x] Updated `README.md` and `changelog.md` with new changes.
    - [x] Updated `check_output` and added `force_retrieve_stderr` support to `**kwargs` to extract `stderr` output even on FFmpeg  error.
    - [x] Updated `dicts2args` to support internal repeated `coreX` FFmpeg parameters for StreamGear. 
    - [x] Updated `mkdocs.yml`, `changelog.md` and `README.md` with latest changes.
    - [x] Updated `validate_audio` Helper function will now retrieve audio-bitrate for validation.
    - [x] Updated buggy `mpegdash` dependency with custom dev fork for Windows machines.
    - [x] Updated core parameters for audio handling.
    - [x] Updated logging for debugging selected eventloops in NetGear_Async API.
    - [x] Updated termination linger to zero at Server's end.

??? danger "Breaking Updates/Changes"
    - [ ] Changed Webgear API default address to `localhost` for cross-compatibility between different platforms.
    - [ ] In Netgear_Async API, `source` value can now be NoneType for a custom frame-generator at Server-end only.
    - [ ] Temp _(such as `/tmp` in linux)_ is now not a valid directory for WriteGear & StreamGear API outputs.
    - [ ] Moved vidgear docs assets _(i.e images, gifs, javascripts and stylescripts)_ to `override` directory.

??? bug "Bug-fixes"
    - [x] Added workaround for system path not handle correctly.
    - [x] Fixed Bug: URL Audio format not being handled properly.
    - [x] Fixed Critical Bug in NetGear_Async throwing `ValueError` with None-type Source.
    - [x] Fixed Critical StreamGear Bug: FFmpeg pipeline terminating prematurely in Single-Source Mode.
    - [x] Fixed Critical external audio handler bug: moved audio-input to input_parameters.
    - [x] Fixed Frozen-threads bug in CI tests.
    - [x] Fixed Mkdocs only accepting Relative paths.
    - [x] Fixed OSError in WriteGear's compression mode.
    - [x] Fixed StreamGear CI bugs for Windows and CI envs.
    - [x] Fixed Typos and Indentation bugs in NetGear API.
    - [x] Fixed ZMQ throwing error on termination if all max-tries exhausted.
    - [x] Fixed `NameError` bug in NetGear API and CI tests.
    - [x] Fixed `TimeoutError` bug in NetGear_Async CI tests.
    - [x] Fixed `get_valid_ffmpeg_path` throwing `TypeError` with non-string values.
    - [x] Fixed broken links in docs. 
    - [x] Fixed critical duplicate logging bug.
    - [x] Fixed default `gop` value not handle correctly.
    - [x] Fixed handling of incorrect paths detection.
    - [x] Fixed incorrect definitions in NetGear_Async.
    - [x] Fixed left-over attribute bug in WriteGear.
    - [x] Fixed logic and indentation bugs in CI tests.
    - [x] Fixed logic for handling output parameters in WriteGear API.
    - [x] Fixed missing definitions and logic bug in StreamGear.
    - [x] Fixed missing import and incorrect CI definitions. 
    - [x] Fixed missing source dimensions from `extract_resolutions` output in StreamGear API.
    - [x] Fixed missing support for compression parameters in Multi-Clients Mode.
    - [x] Fixed round off error in FPS.
    - [x] Fixed several CI bugs and updated `extract_resolutions` method.
    - [x] Fixed several bugs from CI Bidirectional Mode tests.
    - [x] Fixed several typos in docs usage examples.
    - [x] Fixed various `AttributeError` with wrong attribute names and definition in CI Helper functions.
    - [x] Fixed wrong and missing definitions in docs.
    - [x] Fixed wrong logic for extracting OpenCV frames.
    - [x] Fixed wrong type bug in StreamGear API.
    - [x] Fixed wrong type error bug in WriteGear API.
    - [x] Fixed wrong variable assignments bug in WriteGear API.
    - [x] Fixes to CLI tests and missing docs imports.
    - [x] Many minor typos and wrong definitions.

??? question "Pull Requests"
    * PR #129
    * PR #130
    * PR #155


&nbsp; 

&nbsp; 

## v0.1.8 (2020-06-12)

??? tip "New Features"
    - [x] **NetGear API:**
        * Multiple Clients support:
            + Implemented support for handling any number of Clients simultaneously with a single Server in this mode.
            + Added new `multiclient_mode` attribute for enabling this mode easily.
            + Built support for `zmq.REQ/zmq.REP` and `zmq.PUB/zmq.SUB` patterns in this mode.
            + Implemented ability to receive data from all Client(s) along with frames with `zmq.REQ/zmq.REP` pattern only.
            + Updated related CI tests
        * Support for robust Lazy Pirate pattern(auto-reconnection) in NetGear API for both server and client ends:
            + Implemented a algorithm where NetGear rather than doing a blocking receive, will now:
                + Poll the socket and receive from it only when it's sure a reply has arrived.
                + Attempt to reconnect, if no reply has arrived within a timeout period.
                + Abandon the connection if there is still no reply after several requests.
            + Implemented its default support for `REQ/REP` and `PAIR` messaging patterns internally.
            + Added new `max_retries` and `request_timeout`(in seconds) for handling polling.
            + Added `DONTWAIT` flag for interruption-free data receiving.
            + Both Server and Client can now reconnect even after a premature termination.
        * Performance Updates:
            + Added default Frame Compression support for Bidirectional frame transmission in Bidirectional mode.
            + Added support for `Reducer()` function in Helper.py to aid reducing frame-size on-the-go for more performance.
            + Added small delay in `recv()` function at client's end to reduce system load. 
            + Reworked and Optimized NetGear termination, and also removed/changed redundant definitions and flags.
    - [x] **Docs: Migration to Mkdocs**
        * Implemented a beautiful, static documentation site based on [MkDocs](https://www.mkdocs.org/) which will then be hosted on GitHub Pages.
        * Crafted base mkdocs with third-party elegant & simplistic [`mkdocs-material`](https://squidfunk.github.io/mkdocs-material/) theme.
        * Implemented new `mkdocs.yml` for Mkdocs with relevant data.
        * Added new `docs` folder to handle markdown pages and its assets.
        * Added new Markdown pages(`.md`) to docs folder, which are carefully crafted documents - [x] based on previous Wiki's docs, and some completely new additions.
        * Added navigation under tabs for easily accessing each document.
        * New Assets:
            + Added new assets like _gifs, images, custom scripts, favicons, site.webmanifest etc._ for bringing standard and quality to docs visual design.
            + Designed brand new logo and banner for VidGear Documents.
            + Deployed all assets under separate [*Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International Public License*](https://creativecommons.org/licenses/by-nc-sa/4.0/).
        * Added Required Plugins and Extensions:
            + Added support for all [pymarkdown-extensions](https://facelessuser.github.io/pymdown-extensions/).
            + Added support for some important `admonition`, `attr_list`, `codehilite`, `def_list`, `footnotes`, `meta`, and `toc` like Mkdocs extensions.
            + Enabled `search`, `minify` and `git-revision-date-localized` plugins support.
            + Added various VidGear's social links to yaml.
            + Added support for `en` _(English)_ language.
        * Auto-Build API Reference with `mkdocstrings:`
            + Added support for [`mkdocstrings`](https://github.com/pawamoy/mkdocstrings) plugin for auto-building each VidGear's API references.
            + Added python handler for parsing python source-code to `mkdocstrings`.
        * Auto-Deploy Docs with GitHub Actions:
            + Implemented Automated Docs Deployment on gh-pages through GitHub Actions workflow.
            + Added new workflow yaml with minimal configuration for automated docs deployment.
            + Added all required  python dependencies and environment for this workflow.
            + Added `master` branch on Ubuntu machine to build matrix.

??? success "Updates/Improvements"
    - [x] Added in-built support for bidirectional frames(`NDarray`) transfer in Bidirectional mode.
    - [x] Added support for User-Defined compression params in Bidirectional frames transfer.
    - [x] Added workaround for `address already in use` bug at client's end.
    - [x] Unified Bidirectional and Multi-Clients mode for client's return data transmission.
    - [x] Replaced `ValueError` with more suitable `RuntimeError`.
    - [x] Updated logging for better readability.
    - [x] Added CI test for Multi-Clients mode.
    - [x] Reformatted and grouped imports in VidGear.
    - [x] Added `Reducer` Helper function CI test.
    - [x] Added Reliability tests for both Server and Client end.
    - [x] Disabled reliable reconnection for Multi-Clients mode.
    - [x] Replaced `os.devnull` with suprocess's inbuilt function.
    - [x] Updated README.md, Issue and PR templates with new information and updates.
    - [x] Moved `changelog.md` to `/docs` and updated contribution guidelines.
    - [x] Improved source-code docs for compatibility with `mkdocstrings`.
    - [x] Added additional dependency `mkdocs-exclude`, for excluding files from Mkdocs builds.
    - [x] Updated license and compressed images/diagrams.
    - [x] Added new CI tests and Bumped Codecov.
    - [x] Changed YouTube video URL for CI tests to Creative Commons(CC) video.
    - [x] Removed redundant code.

??? danger "Breaking Updates/Changes"
    - [ ] VidGear Docs moved to GitHub Pages, Now Available at https://abhitronix.github.io/vidgear.
    - [ ] Removed `filter` attribute from `options` parameter in NetGear API.
    - [ ] Removed `force_terminate` parameter support from NetGear API.
    - [ ] Disabled additional data of datatype `numpy.ndarray` for Server end in Bidirectional Mode.

??? bug "Bug-fixes"
    - [x] Fixed `'NoneType' object is not subscriptable` bug.
    - [x] Fixed bugs related to delayed termination in NetGear API.
    - [x] Reduced default `request_timeout` value to 4 and also lowered cut-off limit for the same.
    - [x] Removed redundant ZMQ context termination and similar variables.
    - [x] Added missing VidGear installation in workflow.
    - [x] Excluded conflicting assets `README.md` from Mkdocs builds.
    - [x] Fixed `pattern` value check bypassed if wrong value is assigned.
    - [x] Fixed incorrect handling of additional data transferred in synchronous mode at both Server and Client end.
    - [x] Replaced Netgear CI test with more reliable `try-except-final` blocks.
    - [x] Updated termination linger to zero at Server's end.
    - [x] Fixed `NameError` bug in NetGear API.
    - [x] Fixed missing support for compression parameters in Multi-Clients Mode.
    - [x] Fixed ZMQ throwing error on termination if all max-tries exhausted.
    - [x] Enabled missing support for frame compression in its primary receive mode.
    - [x] Fixed several bugs from CI Bidirectional Mode tests.
    - [x] Removed or Grouped redundant code for increasing codecov.
    - [x] Fixed Mkdocs only accepting Relative paths.
    - [x] Fixed broken links in docs. 
    - [x] Fixed round off error in FPS.
    - [x] Many small typos and bugs fixes.

??? question "Pull Requests"
    * PR #129
    * PR #130


&nbsp; 

&nbsp; 

## v0.1.7 (2020-04-29)

??? tip "New Features"
    - [x] **WebGear API:**
        * Added a robust Live Video Server API that can transfer live video frames to any web browser on the network in real-time.
        * Implemented a flexible asyncio wrapper around [`starlette`](https://www.starlette.io/) ASGI Application Server.
        * Added seamless access to various starlette's Response classes, Routing tables, Static Files, Template engine(with Jinja2), etc.
        * Added a special internal access to VideoGear API and all its parameters.
        * Implemented a new Auto-Generation Work-flow to generate/download & thereby validate WebGear API data files from its GitHub server automatically.
        * Added on-the-go dictionary parameter in WebGear to tweak performance, Route Tables and other internal properties easily.
        * Added new simple & elegant default Bootstrap Cover Template for WebGear Server.
        * Added `__main__.py` to directly run WebGear Server through the terminal.
        * Added new gif and related docs for WebGear API.
        * Added and Updated various CI tests for this API.
    - [x] **NetGear_Async API:** 
        * Designed NetGear_Async asynchronous network API built upon ZeroMQ's asyncio API.
        * Implemented support for state-of-the-art asyncio event loop [`uvloop`](https://github.com/MagicStack/uvloop) at its backend.
        * Achieved Unmatchable high-speed and lag-free video streaming over the network with minimal resource constraint.
        * Added exclusive internal wrapper around VideoGear API for this API.
        * Implemented complete server-client handling and options to use variable protocols/patterns for this API.
        * Implemented support for  all four ZeroMQ messaging patterns: i.e `zmq.PAIR`, `zmq.REQ/zmq.REP`, `zmq.PUB/zmq.SUB`, and `zmq.PUSH/zmq.PULL`.
        * Implemented initial support for `tcp` and `ipc` protocols.
        * Added new Coverage CI tests for NetGear_Async Network Gear.
        * Added new Benchmark tests for benchmarking NetGear_Async against NetGear.
    - [x] **Asynchronous Enhancements:** 
        * Added `asyncio` package to for handling asynchronous APIs.
        * Moved WebGear API(webgear.py) to `asyncio` and created separate asyncio `helper.py` for it.
        * Various Performance tweaks for Asyncio APIs with concurrency within a single thread.
        * Moved `__main__.py` to asyncio for easier access to WebGear API through the terminal.
        * Updated `setup.py` with new dependencies and separated asyncio dependencies.
    - [x] **General Enhancements:**
        * Added new highly-precise Threaded FPS class for accurate benchmarking with `time.perf_counter` python module.
        * Added a new [Gitter](https://gitter.im/vidgear/community) community channel.
        * Added a new *Reducer* function to reduce the frame size on-the-go.
        * Add *Flake8* tests to Travis CI to find undefined names. (PR by @cclauss)
        * Added a new unified `logging handler` helper function for vidgear.

??? success "Updates/Improvements"
    - [x] Re-implemented and simplified logic for NetGear Async server-end.
    - [x] Added new dependencies for upcoming asyncio updates to `setup.py`.
    - [x] Added `retry` function and replaced `wget` with `curl` for Linux test envs. 
    - [x] Bumped OpenCV to latest `4.2.0-dev` for Linux test envs.
    - [x] Updated YAML files to reflect new changes to different CI envs.
    - [x] Separated each API logger with a common helper method to avoid multiple copies. 
    - [x] Limited Importing OpenCV API version check's scope to `helper.py` only.
    - [x] Implemented case for incorrect `color_space` value in ScreenGear API.
    - [x] Removed old conflicting logging formatter with a common method and expanded logging.
    - [x] Improved and added `shutdown` function for safely stopping frame producer threads in WebGear API.
    - [x] Re-implemented and simplified all CI tests with maximum code-coverage in mind.
    - [x] Replaced old `mkdir` function with new `mkdir_safe` helper function for creating directories safely.
    - [x] Updated ReadMe.md with updated diagrams, gifs and information.
    - [x] Improve, structured and Simplified the Contribution Guidelines.
    - [x] Bundled CI requirements in a single command.(Suggested by @cclauss)
    - [x] Replaced line endings CRLF with LF endings.
    - [x] Added dos2unix for Travis OSX envs.
    - [x] Bumped Codecov to maximum. 

??? danger "Breaking Updates/Changes"
    - [ ] **Dropped support for Python 3.5 and below legacies. (See [issue #99](https://github.com/abhiTronix/vidgear/issues/99))**
    - [ ] Dropped and replaced Python 3.5 matrices with new Python 3.8 matrices in all CI environments.
    - [ ] Implemented PEP-8 Styled [**Black**](https://github.com/psf/black) formatting throughout the source-code.
    - [ ] Limited protocols support to `tcp` and `ipc` only, in NetGear API.

??? bug "Bug-fixes"
    - [x] Fixed Major NetGear_Async bug where `__address` and `__port` are not set in async mode.(PR by @otter-in-a-suit) 
    - [x] Fixed Major PiGear Color-space Conversion logic bug.
    - [x] Workaround for `CAP_IMAGES` error in YouTube Mode.
    - [x] Replaced incorrect `terminate()` with `join()` in PiGear.
    - [x] Removed `uvloop` for windows as still [NOT yet supported](https://github.com/MagicStack/uvloop/issues/14).
    - [x] Refactored Asynchronous Package name `async` to `asyncio`, since it is used as Keyword in python>=3.7 *(raises SyntaxError)*.
    - [x] Fixed unfinished close of event loops bug in WebGear API.
    - [x] Fixed NameError in helper.py.
    - [x] Added fix for OpenCV installer failure on Linux test envs.
    - [x] Fixed undefined NameError in `helper.py` context. (@cclauss)
    - [x] Fixed incorrect logic while pulling frames from ScreenGear API.
    - [x] Fixed missing functions in `__main__.py`.
    - [x] Fixed Typos and definitions in docs.
    - [x] Added missing `camera_num` parameter to VideoGear.
    - [x] Added OpenSSL's [SSL: CERTIFICATE_VERIFY_FAILED] bug workaround for macOS envs.
    - [x] Removed `download_url` meta from setup.py.
    - [x] Removed PiGear from CI completely due to hardware emulation limitation.
    - [x] Removed VideoCapture benchmark tests for macOS envs.
    - [x] Removed trivial `__main__.py` from codecov.
    - [x] Removed several redundant `try-catch` loops.
    - [x] Renamed `youtube_url_validation` as `youtube_url_validator`.
    - [x] Several minor wrong/duplicate variable definitions and various bugs fixed.
    - [x] Fixed, Improved & removed many Redundant CI tests for various APIs.


??? question "Pull Requests"
    * PR #88
    * PR #91
    * PR #93
    * PR #95
    * PR #98
    * PR #101
    * PR #114
    * PR #118
    * PR #124

??? new "New Contributors"
    * @cclauss
    * @chollinger93


&nbsp; 

&nbsp; 

## v0.1.6 (2020-01-01)

??? tip "New Features"
    - [x] **NetGear API:**
        * Added powerful ZMQ Authentication & Data Encryption features for NetGear API:
            + Added exclusive `secure_mode` param for enabling it.
            + Added support for two most powerful `Stonehouse` & `Ironhouse` ZMQ security mechanisms.
            + Added smart auth-certificates/key generation and validation features.
        * Implemented Robust Multi-Servers support for NetGear API:
            + Enables Multiple Servers messaging support with a single client.
            + Added exclusive `multiserver_mode` param for enabling it.
            + Added support for `REQ/REP` &  `PUB/SUB` patterns for this mode.
            + Added ability to send additional data of any datatype along with the frame in realtime in this mode.
        * Introducing exclusive Bidirectional Mode for bidirectional data transmission:
            + Added new `return_data` parameter to `recv()` function.
            + Added new `bidirectional_mode` attribute for enabling this mode.
            + Added support for `PAIR` & `REQ/REP` patterns for this mode
            + Added support for sending data of any python datatype.
            + Added support for `message` parameter for non-exclusive primary modes for this mode.
        * Implemented compression support with on-the-fly flexible frame encoding for the Server-end:
            + Added initial support for `JPEG`, `PNG` & `BMP` encoding formats .
            + Added exclusive options attribute `compression_format` & `compression_param` to tweak this feature.
            + Client-end will now decode frame automatically based on the encoding as well as support decoding flags.
        * Added `force_terminate` attribute flag for handling force socket termination at the Server-end if there's latency in the network. 
        * Implemented new *Publish/Subscribe(`zmq.PUB/zmq.SUB`)* pattern for seamless Live Streaming in NetGear API.
    - [x] **PiGear API:**
        * Added new threaded internal timing function for PiGear to handle any hardware failures/frozen threads.
        * PiGear will not exit safely with `SystemError` if Picamera ribbon cable is pulled out to save resources.
        * Added support for new user-defined `HWFAILURE_TIMEOUT` options attribute to alter timeout.
    - [x] **VideoGear API:** 
        * Added `framerate` global variable and removed redundant function.
        * Added `CROP_N_ZOOM` attribute in Videogear API for supporting Crop and Zoom stabilizer feature.
    - [x] **WriteGear API:** 
        * Added new `execute_ffmpeg_cmd` function to pass a custom command to its FFmpeg pipeline.
    - [x] **Stabilizer class:** 
        * Added new Crop and Zoom feature.
            + Added `crop_n_zoom` param for enabling this feature.
        * Updated docs.
    - [x] **CI & Tests updates:**
        * Replaced python 3.5 matrices with latest python 3.8 matrices in Linux environment.
        * Added full support for **Codecov** in all CI environments.
        * Updated OpenCV to v4.2.0-pre(master branch). 
        * Added various Netgear API tests.
        * Added initial Screengear API test.
        * More test RTSP feeds added with better error handling in CamGear network test.
        * Added tests for ZMQ authentication certificate generation.
        * Added badge and Minor doc updates.
    - [x] Added VidGear's official native support for MacOS environments.
    

??? success "Updates/Improvements"
    - [x] Replace `print` logging commands with python's logging module completely.
    - [x] Implemented encapsulation for class functions and variables on all gears.
    - [x] Updated support for screen casting from multiple/all monitors in ScreenGear API.
    - [x] Updated ScreenGear API to use *Threaded Queue Mode* by default, thereby removed redundant `THREADED_QUEUE_MODE` param.
    - [x] Updated bash script path to download test dataset in `$TMPDIR` rather than `$HOME` directory for downloading testdata.
    - [x] Implemented better error handling of colorspace in various videocapture APIs.
    - [x] Updated bash scripts, Moved FFmpeg static binaries to `github.com`.
    - [x] Updated bash scripts, Added additional flag to support un-secure apt sources.
    - [x] CamGear API will now throw `RuntimeError` if source provided is invalid.
    - [x] Updated threaded Queue mode in CamGear API for more robust performance.
    - [x] Added new `camera_num` to support multiple Picameras.
    - [x] Moved thread exceptions to the main thread and then re-raised.
    - [x] Added alternate github mirror for FFmpeg static binaries auto-installation on windows oses.
    - [x] Added `colorlog` python module for presentable colored logging.
    - [x] Replaced `traceback` with `sys.exc_info`.
    - [x] Overall APIs Code and Docs optimizations.
    - [x] Updated Code Readability and Wiki Docs.
    - [x] Updated ReadMe & Changelog with the latest changes.
    - [x] Updated Travis CI Tests with support for macOS environment.
    - [x] Reformatted & implemented necessary MacOS related changes and dependencies in `travis.yml`.

??? danger "Breaking Updates/Changes"
    - [ ] Python 2.7 legacy support dropped completely.
    - [ ] Source-code Relicensed to Apache 2.0 License.
    - [ ] Python 3+ are only supported legacies for installing v0.1.6 and above.
    - [ ] Python 2.7 and 3.4 legacies support dropped from CI tests.

??? bug "Bug-fixes"
    - [x] Reimplemented `Pub/Sub` pattern for smoother performance on various networks.
    - [x] Fixed Assertion error in CamGear API during colorspace manipulation.
    - [x] Fixed random freezing in `Secure Mode` and several related performance updates
    - [x] Fixed `multiserver_mode` not working properly over some networks.
    - [x] Fixed assigned Port address ignored bug (commit 073bca1).
    - [x] Fixed several wrong definition bugs from NetGear API(commit 8f7153c).
    - [x] Fixed unreliable dataset video URL(rehosted file on `github.com`).
    - [x] Disabled `overwrite_cert` for client-end in NetGear API.
    - [x] Disabled Universal Python wheel builds in `setup.cfg `file.
    - [x] Removed duplicate code to import MSS(@BoboTiG) from ScreenGear API.
    - [x] Eliminated unused redundant code blocks from library.
    - [x] Fixed Code indentation in `setup.py` and updated new release information.
    - [x] Fixed code definitions & Typos.
    - [x] Fixed several bugs related to `secure_mode` & `multiserver_mode` Modes.
    - [x] Fixed various macOS environment bugs.

??? question "Pull Requests"
    - [x] PR #39
    - [x] PR #42
    - [x] PR #44
    - [x] PR #52
    - [x] PR #55
    - [x] PR #62
    - [x] PR #67
    - [x] PR #72
    - [x] PR #77
    - [x] PR #78
    - [x] PR #82
    - [x] PR #84

??? new "New Contributors"
    * @BoboTiG

&nbsp; 

&nbsp; 

## v0.1.5 (2019-07-24)

??? tip "New Features"
    - [x] Added new ScreenGear API, supports Live ScreenCasting.
    - [x] Added new NetGear API, aids real-time frame transfer through messaging(ZmQ) over network.
    - [x] Added new new Stabilizer Class, for minimum latency Video Stabilization with OpenCV.
    - [x] Added Option to use API's standalone.
    - [x] Added Option to use VideoGear API as internal wrapper around Stabilizer Class.
    - [x] Added new parameter `stabilize` to API, to enable or disable Video Stabilization.
    - [x] Added support for `**option` dict attributes to update VidGear's video stabilizer parameters directly. 
    - [x] Added brand new logo and functional block diagram (`.svg`) in readme.md
    - [x] Added new pictures and GIFs for improving readme.md readability 
    - [x] Added new `contributing.md` and `changelog.md` for reference.
    - [x] Added `collections.deque` import in Threaded Queue Mode for performance consideration
    - [x] Added new `install_opencv.sh` bash scripts for Travis cli, to handle OpenCV installation.
    - [x] Added new Project Issue & PR Templates
    - [x] Added new Sponsor Button(`FUNDING.yml`)

??? success "Updates/Improvements"
    - [x] Updated New dependencies: `mss`, `pyzmq` and rejected redundant ones.
    - [x] Revamped and refreshed look for `readme.md` and added new badges.
    - [x] Updated Releases Documentation completely.
    - [x] Updated CI tests for new changes
    - [x] Updated Code Documentation.
    - [x] Updated bash scripts and removed redundant information
    - [x] Updated `Youtube video` URL in tests
    - [x] Completely Reformatted and Updated Wiki Docs with new changes.

??? danger "Breaking Updates/Changes"
    - [ ] Implemented experimental Threaded Queue Mode(_a.k.a Blocking Mode_) for fast, synchronized, error-free multi-threading.
    - [ ] Renamed bash script `pre-install.sh` to `prepare_dataset.sh` - [x] downloads opensourced test datasets and static FFmpeg binaries for debugging.
    - [ ] Changed `script` folder location to `bash/script`.
    - [ ] `Python 3.4` removed from Travis CI tests.

??? bug "Bug-fixes"
    - [x] Temporarily fixed Travis CI bug: Replaced `opencv-contrib-python` with OpenCV built from scratch as dependency.
    - [x] Fixed CI Timeout Bug: Disable Threaded Queue Mode for CI Tests
    - [x] Fixes** `sys.stderr.close()` throws ValueError bug: Replaced `sys.close()` with `DEVNULL.close()`
    - [x] Fixed Youtube Live Stream bug that return `NonType` frames in CamGear API.
    - [x] Fixed `NoneType` frames bug in  PiGear class on initialization.
    - [x] Fixed Wrong function definitions
    - [x] Removed `/xe2` unicode bug from Stabilizer class.
    - [x] Fixed `**output_params` _KeyError_ bug in WriteGear API
    - [x] Fixed subprocess not closing properly on exit in WriteGear API.
    - [x] Fixed bugs in ScreenGear: Non-negative `monitor` values
    - [x] Fixed missing import, typos, wrong variable definitions
    - [x] Removed redundant hack from `setup.py`
    - [x] Fixed Minor YouTube playback Test CI Bug 
    - [x] Fixed new Twitter Intent
    - [x] Fixed bug in bash script that not working properly due to changes at server end.

??? question "Pull Requests"
    - [x] PR #17
    - [x] PR #21
    - [x] PR #22
    - [x] PR #27
    - [x] PR #31
    - [x] PR #32
    - [x] PR #33
    - [x] PR #34

&nbsp; 

&nbsp; 

## v0.1.4 (2019-05-11)

??? tip "New Features"
    - [x] Added new WriteGear API: for enabling lossless video encoding and compression(built around FFmpeg and OpenCV Video Writer)
    - [x] Added YouTube Mode for direct Video Pipelining from YouTube in CamGear API
    - [x] Added new `y_tube` to access _YouTube Mode_ in CamGear API.
    - [x] Added flexible Output file Compression control capabilities in compression-mode(WriteGear).
    - [x] Added `-output_dimensions` special parameter to WriteGear API.
    - [x] Added new `helper.py` to handle special helper functions.
    - [x] Added feature to auto-download and configure FFmpeg Static binaries(if not found) on Windows platforms.
    - [x] Added `-input_framerate` special parameter to WriteGear class to change/control output constant framerate in compression mode(WriteGear).
    - [x] Added new Direct Video colorspace Conversion capabilities in CamGear and PiGear API.
    - [x] Added new `framerate` class variable for CamGear API, to retrieve input framerate.
    - [x] Added new parameter `backend` - [x] changes the backend of CamGear's API
    - [x] Added automatic required prerequisites installation ability, when installation from source.
    - [x] Added Travis CI Complete Integration for Linux-based Testing for VidGear.
    - [x] Added and configured `travis.yml`
    - [x] Added Appveyor CI Complete Integration for Windows-based Testing in VidGear.
    - [x] Added and configured new `appveyor.yml`
    - [x] Added new bash script `pre-install.sh` to download opensourced test datasets and static FFmpeg binaries for debugging.
    - [x] Added several new Tests(including Benchmarking Tests) for each API for testing with `pytest`.
    - [x] Added license to code docs.
    - [x] Added `Say Thank you!` badge to `Readme.md`.

??? success "Updates/Improvements"
    - [x] Removed redundant dependencies
    - [x] Updated `youtube-dl` as a dependency, as required by `pafy`'s backend.
    - [x] Updated common VideoGear API with new parameter.
    - [x] Update robust algorithm to auto-detect FFmpeg executables and test them, if failed, auto fallback to OpenCV's VideoWriter API. 
    - [x] Improved system previously installed OpenCV detection in setup.py.
    - [x] Updated setup.py with hack to remove bullets from pypi description. 
    - [x] Updated Code Documentation
    - [x] Reformatted & Modernized readme.md with new badges.
    - [x] Reformatted and Updated Wiki Docs.

??? danger "Breaking Updates/Changes"
    - [ ] Removed `-height` and `-width` parameter from CamGear API.
    - [ ] Replaced dependency `opencv-python` with `opencv-contrib-python` completely

??? bug "Bug-fixes"
    - [x] Windows Cross-Platform fix: replaced dependency `os` with `platform` in setup.py.
    - [x] Fixed Bug: Arises due to spaces in input `**options`/`**output_param` dictionary keys.
    - [x] Fixed several wrong/missing variable & function definitions.
    - [x] Fixed code uneven indentation.
    - [x] Fixed several typos in docs.

??? question "Pull Requests"
    - [x] PR #7
    - [x] PR #8
    - [x] PR #10
    - [x] PR #12



&nbsp; 

&nbsp; 

## v0.1.3 (2019-04-07)

??? bug "Bug-fixes"
    - [x] Patched Major PiGear Bug: Incorrect import of PiRGBArray function in PiGear Class
    - [x] Several Fixes for backend `picamera` API handling during frame capture(PiGear)
    - [x] Fixed missing frame variable initialization.
    - [x] Fixed minor typos

??? question "Pull Requests"
    - [x] PR #6
    - [x] PR #5

&nbsp; 

&nbsp; 

## v0.1.2 (2019-03-27)

??? tip "New Features"
    - [x] Added easy Source manipulation feature in CamGear API, to control features like `resolution, brightness, framerate etc.`
    - [x] Added new `**option` parameter to CamGear API, provides the flexibility to manipulate input stream directly.
    - [x] Added new parameters for Camgear API for time delay and logging.
    - [x] Added new Logo to readme.md
    - [x] Added new Wiki Documentation.

??? success "Updates/Improvements"
    - [x] Reformatted readme.md.
    - [x] Updated Wiki Docs with new changes.


??? bug "Bug-fixes"
    - [x] Improved Error Handling in CamGear & PiGear API.
    - [x] Fixed minor typos in docs.

??? question "Pull Requests"
    - [x] PR #4

&nbsp;

&nbsp;


## v0.1.1 (2019-03-24)

??? tip "New Features"
    - [x] Release ViGear binaries on the Python Package Index (PyPI)
    - [x] Added new and configured `setup.py` & `setup.cfg`

??? bug "Bug-fixes"
    - [x] Fixed PEP bugs: added and configured properly `__init__.py` in each folder 
    - [x] Fixed PEP bugs: improved code Indentation
    - [x] Fixed wrong imports: replaced `distutils.core` with `setuptools`
    - [x] Fixed readme.md

&nbsp;

&nbsp;

## v0.1.0 (2019-03-17)

??? tip "New Features"
    - [x] Initial Release
    - [x] Converted [my `imutils` PR](https://github.com/jrosebr1/imutils/pull/105) into Python Project.
    - [x] Renamed conventions and reformatted complete source-code from scratch.
    - [x] Added support for both python 2.7 and 3 legacies
    - [x] Added new multi-threaded CamGear, PiGear, and VideoGear APIs
    - [x] Added multi-platform compatibility
    - [x] Added robust & flexible control over the source in PiGear API.