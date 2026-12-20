"""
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
"""

# import the necessary packages

import logging as log
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from importlib.resources import files
from os.path import expanduser
from pathlib import Path

import cv2
import numpy as np
import pytest
from mpegdash.parser import MPEGDASHParser

from tests.backend.utils.helpers import (
    get_testing_dir,
    return_static_ffmpeg,
    return_testvideo_path,
)
from vidgear.gears.asyncio.helper import generate_webdata, validate_webdata
from vidgear.gears.helper import (
    Backend,
    _stop_process,
    capPropId,
    check_gstreamer_support,
    check_output,
    create_blank_frame,
    delete_ext_safe,
    delete_file_safe,
    dict2Args,
    extract_time,
    generate_auth_certificates,
    get_supported_demuxers,
    get_supported_resolution,
    get_valid_ffmpeg_path,
    get_video_bitrate,
    import_dependency_safe,
    is_valid_url,
    logger_handler,
    mkdir_safe,
    reducer,
    retrieve_best_interpolation,
    run_ffmpeg,
    validate_audio,
    validate_ffmpeg,
    validate_video,
    zmq_endpoint,
)

# define test logger
logger = log.getLogger("Test_helper")
logger.propagate = False
logger.addHandler(logger_handler())
logger.setLevel(log.DEBUG)


# define machine os
_windows = os.name == "nt"


def check_valid_mpd(file="", exp_reps=1):
    """
    checks if given file is a valid MPD(MPEG-DASH Manifest file)
    """
    if not file or not os.path.isfile(file):
        return False
    try:
        mpd = MPEGDASHParser.parse(file)
        all_reprs = []
        for period in mpd.periods:
            for adapt_set in period.adaptation_sets:
                for rep in adapt_set.representations:
                    all_reprs.append(rep)
    except Exception as e:
        logger.error(str(e))
        return False
    return len(all_reprs) >= exp_reps


def getframe():
    """
    returns empty numpy frame/array of dimensions: (500,800,3)
    """
    return np.zeros([500, 800, 3], dtype=np.uint8)


test_data = [
    ("XYZ", "raise", "Invalid", "0.0.0", "My message"),
    ("cv2", "raise", "opencv-python", "6.0.0", ""),
    ("cv2", "log", "opencv-python", "3.0.0", ""),
    ("cv2", "silent", "opencv-python", "6.0.0", ""),
    ("cv2", "unknown", "opencv-python", "6.0.0", ""),
    ("from cv2 import XYZ", "raise", "opencv-python", "3.0.0", ""),
    ("from xyz import XYZ", "raise", "Invalid", "0.0.0", "My message"),
    ("from cv2 import XYZ", "log", "opencv-python", "3.0.0", ""),
    ("from xyz import XYZ", "log", "Invalid", "0.0.0", "My message"),
]


@pytest.mark.parametrize("name, error, pkg_name, min_version, custom_message", test_data)
def test_import_dependency_safe(name, error, pkg_name, min_version, custom_message):
    """
    Testing import_dependency_safe helper function.
    """
    try:
        import_dependency_safe(name, error, pkg_name, min_version, custom_message)
    except Exception as e:
        if (error == "raise" and not isinstance(e, (ModuleNotFoundError, ImportError))) or (
            error == "unknown" and not isinstance(e, AssertionError)
        ):
            pytest.fail(str(e))


test_data = [
    {"-thread_queue_size": "512", "-f": "alsa", "-clones": 24},
    {
        "-thread_queue_size": "512",
        "-f": "alsa",
        "-clones": ["-map", "0:v:0", "-map", "1:a?"],
        "-ac": "1",
        "-ar": "48000",
        "-i": "plughw:CARD=CAMERA,DEV=0",
    },
    {
        "-thread_queue_size": "512",
        "-f": "alsa",
        "-ac": "1",
        "-ar": "48000",
        "-i": "plughw:CARD=CAMERA,DEV=0",
    },
]


@pytest.mark.parametrize("dictionary", test_data)
def test_dict2Args(dictionary):
    """
    Testing dict2Args helper function.
    """
    result = dict2Args(dictionary)
    if result and isinstance(result, list):
        logger.debug("dict2Args converted Arguments are: {}".format(result))
    else:
        pytest.fail("Failed to complete this test!")


def test_dict2Args_valueless_flag():
    """
    Testing `None` value emits flag only.
    """
    assert dict2Args({"-shortest": None, "-crf": 18}) == ["-shortest", "-crf", "18"]


@pytest.mark.parametrize("paths", ["wrong_test_path", return_static_ffmpeg()])
def test_validate_ffmpeg(paths):
    """
    Testing downloaded FFmpeg Static binaries validation on Windows OS
    """
    try:
        output = validate_ffmpeg(paths, logging=True)
        if paths != "wrong_test_path":
            assert bool(output), "Validation Test failed at path: {}".format(paths)
    except Exception as e:
        if paths == "wrong_test_path":
            pass
        else:
            pytest.fail(str(e))


test_data = [
    ("", True),
    ("wrong_test_path", False),
    (return_static_ffmpeg(), True),
    (os.path.dirname(return_static_ffmpeg()), True),
]


@pytest.mark.parametrize("paths, results", test_data)
def test_get_valid_ffmpeg_path(paths, results):
    """
    Testing FFmpeg excutables validation and correction:
    """
    output = get_valid_ffmpeg_path(custom_ffmpeg=paths, is_windows=_windows, logging=True)
    assert bool(output) == results, (
        "FFmpeg excutables validation and correction Test failed at path: {}".format(paths)
    )


test_data = [
    (os.path.join(expanduser("~"), ".vidgear"), False, True),
    ("test_folder", False, True),
    (os.path.join(get_testing_dir(), "temp_ffmpeg"), False, True),
    (os.path.join(get_testing_dir(), "temp_ffmpeg"), True, True),
]


@pytest.mark.parametrize("paths, overwrite_cert, results", test_data)
def test_generate_auth_certificates(paths, overwrite_cert, results):
    """
    Testing auto-Generation and auto-validation of CURVE ZMQ keys/certificates
    """
    try:
        if overwrite_cert:
            logger.warning("Overwriting ZMQ Authentication certificates over previous ones!")
        output = generate_auth_certificates(paths, overwrite=overwrite_cert, logging=True)
        assert bool(output) == results
    except Exception as e:
        pytest.fail(str(e))


@pytest.mark.parametrize(
    "args, expected",
    [
        (("tcp", None, 5555, True), "tcp://*:5555"),
        (("tcp", None, "5555", False), "tcp://localhost:5555"),
        (("tcp", "10.0.0.5", 5454, False), "tcp://10.0.0.5:5454"),
        (
            ("ipc", None, 5555, True),
            "ipc://" + os.path.join(tempfile.gettempdir(), "vidgear-5555.ipc"),
        ),
        (("ipc", "/tmp/x.ipc", 5555, False), "ipc:///tmp/x.ipc"),
        (("ipc", "/tmp/x.ipc", 5556, True, True), "ipc:///tmp/x.ipc-5556"),
    ],
)
def test_zmq_endpoint(args, expected):
    """
    Same endpoint on both ends: tcp defaults per side, ipc paths shared
    """
    assert zmq_endpoint(*args) == expected


test_data = [
    (expanduser("~"), False, True),
    (os.path.join(expanduser("~"), ".vidgear"), True, True),
    ("test_folder", False, True),
]


@pytest.mark.parametrize("paths, overwrite_default, results", test_data)
def test_generate_webdata(paths, overwrite_default, results):
    """
    Testing auto-Generation and auto-validation of WebGear data files
    """
    output = generate_webdata(paths, overwrite_default=overwrite_default, logging=True)
    assert bool(output) == results


@pytest.mark.parametrize("c_name", ["webgear", "webgear_rtc"])
def test_generate_webdata_bundled(tmp_path, c_name):
    """
    Testing bundled data files are copied offline, kept unless overwritten, and extra files left untouched
    """
    path = generate_webdata(str(tmp_path), c_name=c_name, logging=True)
    bundled = Path(str(files("vidgear.gears.asyncio") / "webdata" / c_name))
    names = [p.relative_to(bundled) for p in bundled.rglob("*") if p.is_file()]
    assert len(names) >= 7
    for name in names:
        assert (Path(path) / name).read_bytes() == (bundled / name).read_bytes()
    index = Path(path, "templates", "index.html")
    extra = index.with_name("extra.html")
    index.write_text("custom")
    extra.write_text("extra")
    generate_webdata(str(tmp_path), c_name=c_name)
    assert index.read_text() == "custom"
    generate_webdata(str(tmp_path), c_name=c_name, overwrite_default=True)
    assert index.read_bytes() == (bundled / "templates" / "index.html").read_bytes()
    assert extra.read_text() == "extra"


@pytest.mark.parametrize("c_name", ["webgear", "webgear_rtc"])
def test_generate_webdata_logging(tmp_path, monkeypatch, caplog, c_name):
    """
    First run is silent with `logging=False`, but replacing existing files is always logged
    """
    monkeypatch.setattr(log.getLogger("Helper_Async"), "handlers", [caplog.handler])
    path = generate_webdata(str(tmp_path), c_name=c_name)
    assert not caplog.records
    # an incomplete folder is refilled, which replaces user's other files too
    Path(path, "templates", "404.html").unlink()
    generate_webdata(str(tmp_path), c_name=c_name)
    assert [r.levelname for r in caplog.records] == ["CRITICAL"]
    # new folder with logging enabled
    caplog.clear()
    generate_webdata(str(tmp_path / "new"), c_name=c_name, logging=True)
    assert [r.levelname for r in caplog.records] == ["INFO"]


@pytest.mark.xfail(raises=Exception)
def test_validate_webdata():
    """
    Testing validation function of WebGear API
    """
    validate_webdata(
        os.path.join(expanduser("~"), ".vidgear"),
        files=["im_not_a_file1", "im_not_a_file2", "im_not_a_file3"],
        logging=True,
    )


@pytest.mark.xfail(raises=Exception)
def test_check_output():
    """
    Testing validation function of WebGear API
    """
    check_output(["ffmpeg", "-Vv"])


def test_check_output_timeout():
    """
    Testing `check_output` stops a never-ending FFmpeg on `timeout` and returns its output
    """
    ffmpeg = "ffmpeg" if platform.system() == "Linux" else return_static_ffmpeg()
    start = time.time()
    check_output(
        [ffmpeg, "-re", "-f", "lavfi", "-i", "testsrc", "-f", "null", "-"],
        timeout=1,
    )
    assert time.time() - start < 5


@pytest.mark.skipif(os.name != "nt", reason="Console windows are Windows-only")
def test_check_output_no_window(monkeypatch):
    """
    Testing `check_output` never opens a console window
    """
    flags = []

    class Popen(subprocess.Popen):
        def __init__(self, *args, **kwargs):
            flags.append(kwargs.get("creationflags", 0))
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", Popen)
    assert check_output([sys.executable, "-c", "print('ok')"]).strip() == b"ok"
    assert flags == [subprocess.CREATE_NO_WINDOW]


@pytest.mark.skipif(os.name != "nt", reason="Launcher shims are Windows-only")
def test_stop_process_tree():
    """
    Testing `_stop_process` also stops the real process behind a launcher shim (e.g. Chocolatey's FFmpeg)
    """
    real = "import time; print('running', flush=True); time.sleep(30)"
    shim = "import subprocess, sys; subprocess.run([sys.executable, '-c', {!r}])".format(real)
    with subprocess.Popen([sys.executable, "-c", shim], stdout=subprocess.PIPE) as process:
        assert process.stdout.readline().strip() == b"running"
        start = time.time()
        _stop_process(process)
        # pipe reaches EOF only once the real process, which inherited it, is gone
        assert process.stdout.read() == b""
        assert time.time() - start < 10


def test_run_ffmpeg():
    """
    Testing `run_ffmpeg` exit code, stderr tail, progress, timeout and cancellation
    """
    ffmpeg = "ffmpeg" if platform.system() == "Linux" else return_static_ffmpeg()
    endless = [ffmpeg, "-re", "-f", "lavfi", "-i", "testsrc", "-f", "null", "-"]
    # success with progress
    progress = []
    result = run_ffmpeg(
        [ffmpeg, "-f", "lavfi", "-i", "testsrc=d=2", "-f", "null", "-"],
        progress=lambda done, total: progress.append(done),
    )
    assert result.returncode == 0 and "time=" in result.stderr
    assert progress and progress[-1] == pytest.approx(
        2.0, abs=0.1
    )  # last frame pts on older FFmpeg
    # failure keeps stderr tail
    result = run_ffmpeg([ffmpeg, "-i", "non_existent_file.mp4"])
    assert result.returncode != 0 and "non_existent_file.mp4" in result.stderr
    # timeout
    with pytest.raises(subprocess.TimeoutExpired):
        run_ffmpeg(endless, timeout=1)
    # cancellation
    cancel = threading.Event()
    threading.Timer(1, cancel.set).start()
    start = time.time()
    assert run_ffmpeg(endless, cancel=cancel).returncode != 0
    assert time.time() - start < 5


@pytest.mark.parametrize(
    "frame , percentage, interpolation, result",
    [
        (getframe(), 85, cv2.INTER_AREA, True),
        (None, 80, cv2.INTER_AREA, False),
        (getframe(), 95, cv2.INTER_AREA, False),
        (getframe(), 80, "invalid", False),
        (getframe(), 80, 797, False),
    ],
)
def test_reducer(frame, percentage, interpolation, result):
    """
    Testing frame size reducer function
    """
    if frame is not None:
        org_size = frame.shape[:2]
    try:
        reduced_frame = reducer(frame, percentage, interpolation)
        logger.debug(reduced_frame.shape)
        assert reduced_frame is not None
        reduced_frame_size = reduced_frame.shape[:2]
        assert 100 * reduced_frame_size[0] // (100 - percentage) == org_size[0]  # cross-check width
        assert (
            100 * reduced_frame_size[1] // (100 - percentage) == org_size[1]
        )  # cross-check height
    except Exception as e:
        if not (result):
            pytest.xfail(str(e))
        else:
            pytest.fail(str(e))


@pytest.mark.parametrize(
    "URL, result",
    [
        ("rtmp://live.twitch.tv/", True),
        (None, False),
        ("unknown://invalid.com/", False),
    ],
)
def test_is_valid_url(URL, result):
    """
    Testing is_valid_url function
    """
    try:
        result_url = is_valid_url(return_static_ffmpeg(), url=URL, logging=True)
        assert result_url == result, "URL validity test Failed!"
    except Exception as e:
        pytest.fail(str(e))


@pytest.mark.parametrize(
    "path, result",
    [
        (return_testvideo_path(), True),
        ("https://gitlab.com/abhiTronix/Imbakup/-/raw/master/Images/input.mp4", True),
        (None, False),
    ],
)
def test_validate_video(path, result):
    """
    Testing validate_video function
    """
    try:
        # Use static ffmpeg if not on Linux
        ffmpeg_path = "ffmpeg" if platform.system() == "Linux" else return_static_ffmpeg()
        results = validate_video(ffmpeg_path, video_path=path)
        if result:
            assert results is not None, "Video path validity test Failed!"
    except Exception as e:
        pytest.fail(str(e))


@pytest.mark.parametrize(
    "path, result",
    [
        (return_testvideo_path(), True),
        (return_testvideo_path(fmt="vo"), False),
        (None, False),
    ],
)
def test_validate_audio(path, result):
    """
    Testing validate_audio function
    """
    try:
        results = validate_audio(return_static_ffmpeg(), source=path)
        if result:
            assert results, "Audio path validity test Failed!"
    except Exception as e:
        pytest.fail(str(e))


@pytest.mark.parametrize(
    "audio_line, expected_suffix",
    [
        # std le/be: regex hit
        (b"Stream #0:1: Audio: pcm_s16le, 44100 Hz, stereo, s16, 1411 kb/s", "k"),
        # planar float fltp: fallback → 32
        (b"Stream #0:1: Audio: aac, 48000 Hz, stereo, fltp", "k"),
        # planar s16p: fallback → 16
        (b"Stream #0:1: Audio: mp3, 22050 Hz, mono, s16p", "k"),
        # planar u8p: fallback → 8
        (b"Stream #0:1: Audio: pcm_u8, 8000 Hz, mono, u8p", "k"),
        # unknown fmt no digits: no bit_depth → ""
        (b"Stream #0:1: Audio: foo, 48000 Hz, stereo, xyz", ""),
    ],
)
def test_validate_audio_bit_depth_fallback(audio_line, expected_suffix, monkeypatch):
    """
    Test bit_depth fallback for planar/non-le-be sample formats.
    Regression: re.findall(...)[0][1] used to IndexError on fltp/s16p.
    """
    from vidgear.gears import helper as _helper

    def fake_check_output(*args, **kwargs):
        return b"Input #0, foo, from 'x':\n  " + audio_line + b"\n"

    monkeypatch.setattr(_helper, "check_output", fake_check_output)
    out = _helper.validate_audio("ffmpeg", source="dummy")
    if expected_suffix:
        assert out.endswith(expected_suffix) and out[:-1].isdigit(), (
            f"bit_depth fallback failed: got {out!r}"
        )
    else:
        assert out == "", f"expected empty on unparseable fmt, got {out!r}"


def test_get_supported_demuxers_flattens_aliases(monkeypatch):
    """
    Regression: comma-separated demuxer aliases (e.g. "matroska,webm",
    "mov,mp4,m4a,3gp,3g2,mj2") were collapsed to last alias only.
    """
    from vidgear.gears import helper as _helper

    fake = (
        b"Demuxers:\n"
        b" D. = Demuxing supported\n"
        b" --\n"
        b" D  matroska,webm    Matroska / WebM\n"
        b" D  mov,mp4,m4a,3gp,3g2,mj2  QuickTime / MOV\n"
        b" D  rtsp             RTSP input\n"
        b"\n"
    )
    monkeypatch.setattr(_helper, "check_output", lambda *a, **k: fake)
    out = get_supported_demuxers("ffmpeg")
    for alias in ("matroska", "webm", "mov", "mp4", "m4a", "3gp", "3g2", "mj2", "rtsp"):
        assert alias in out, f"missing alias {alias!r} in {out!r}"


@pytest.mark.parametrize(
    "frame , text",
    [
        (getframe(), "ok"),
        (cv2.cvtColor(getframe(), cv2.COLOR_BGR2BGRA), "ok"),
        (None, ""),
        (cv2.cvtColor(getframe(), cv2.COLOR_BGR2GRAY), 123),
    ],
)
def test_create_blank_frame(frame, text):
    """
    Testing create_blank_frame function
    """
    try:
        text_frame = create_blank_frame(frame=frame, text=text, logging=True)
        logger.debug(text_frame.shape)
        assert text_frame is not None
    except Exception as e:
        if frame is not None:
            pytest.fail(str(e))


@pytest.mark.parametrize(
    "value, result",
    [
        ("Duration: 00:00:08.44, start: 0.000000, bitrate: 804 kb/s", 8.44),
        ("Duration: 00:07:08 , start: 0.000000, bitrate: 804 kb/s", 428),
        ("", False),
    ],
)
def test_extract_time(value, result):
    """
    Testing extract_time function
    """
    try:
        results = extract_time(value)
        assert results == result, "Extract time function test Failed!"
    except Exception as e:
        pytest.fail(str(e))


@pytest.mark.parametrize(
    "value, result",
    [
        ("360P", "360p"),
        ("720p", "720p"),
        ("invalid", "best"),
    ],
)
def test_get_supported_resolution(value, result):
    """
    Testing get_supported_resolution function
    """
    try:
        results = get_supported_resolution(value, logging=True)
        assert results == result, "get_supported_resolution function Failed!"
    except Exception as e:
        pytest.fail(str(e))


def test_get_video_bitrate():
    """
    Testing get_video_bitrate function
    """
    try:
        get_video_bitrate(640, 480, 60.0, 0.1)
    except Exception as e:
        pytest.fail(str(e))


def test_check_gstreamer_support():
    """
    Testing check_gstreamer_support function agrees with OpenCV build information (pip wheels have no GStreamer)
    """
    expected = re.search(r"GStreamer:\s+YES", cv2.getBuildInformation()) is not None
    assert check_gstreamer_support(logging=True) == expected


@pytest.mark.parametrize("logging", [True, False])
def test_check_gstreamer_support_logging(monkeypatch, caplog, logging):
    """
    Missing GStreamer is only logged with `logging=True`
    """
    monkeypatch.setattr(cv2, "getBuildInformation", lambda: "GStreamer:                   NO")
    monkeypatch.setattr(log.getLogger("Helper"), "handlers", [caplog.handler])
    assert check_gstreamer_support(logging=logging) is False
    assert ("GStreamer not found!" in caplog.text) == logging


@pytest.mark.parametrize(
    "name, valid",
    [
        ("CAP_PROP_FPS", True),
        ("COLOR_BGR2GRAY", True),
        ("VideoCapture", False),
        ("__version__", False),
        ("im_wrong", False),
        (None, False),
    ],
)
def test_capPropId(name, valid):
    """
    Testing capPropId only returns integer OpenCV constants
    """
    value = capPropId(name)
    assert type(value) is int if valid else value is None


@pytest.mark.parametrize(
    "ext, result",
    [
        ([".m4s", ".mpd"], True),
        ([], False),
    ],
)
def test_delete_ext_safe(ext, result):
    """
    Testing delete_ext_safe function
    """
    try:
        path = os.path.join(expanduser("~"), "test_mpd")
        if ext:
            mkdir_safe(path, logging=True)
            # re-create directory for more coverage
            mkdir_safe(path, logging=True)
            mpd_file_path = os.path.join(path, "dash_test.mpd")
            from vidgear.gears import StreamGear

            stream_params = {
                "-video_source": return_testvideo_path(),
            }
            streamer = StreamGear(output=mpd_file_path, **stream_params)
            streamer.transcode_source()
            streamer.close()
            assert check_valid_mpd(mpd_file_path)
        delete_ext_safe(path, ext, logging=True)
        assert not os.listdir(path), "`delete_ext_safe` Test failed!"
        # cleanup
        if os.path.isdir(path):
            shutil.rmtree(path)
    except Exception as e:
        if result:
            pytest.fail(str(e))


@pytest.mark.parametrize(
    "interpolations",
    [
        "invalid",
        ["invalid", "invalid2", "INTER_LANCZOS4"],
        ["INTER_NEAREST_EXACT", "INTER_LINEAR_EXACT", "INTER_LANCZOS4"],
    ],
)
def test_retrieve_best_interpolation(interpolations):
    """
    Testing retrieve_best_interpolation method
    """
    try:
        output = retrieve_best_interpolation(interpolations)
        if interpolations != "invalid":
            assert output, "Test failed"
    except Exception as e:
        pytest.fail(str(e))


def test_delete_file_safe():
    """
    Testing delete_file_safe method
    """
    try:
        delete_file_safe(os.path.join(expanduser("~"), "invalid"))
    except Exception as e:
        pytest.fail(str(e))


def test_backend_enum_members():
    """
    All three Backend members must exist with the expected string values.
    """
    assert Backend.CAMGEAR.value == "camgear"
    assert Backend.PIGEAR.value == "pigear"
    assert Backend.FFGEAR.value == "ffgear"


def test_backend_enum_completeness():
    """
    Backend enum must contain exactly three members — catches accidental deletions.
    """
    assert set(Backend) == {Backend.CAMGEAR, Backend.PIGEAR, Backend.FFGEAR}


@pytest.mark.parametrize("member", list(Backend))
def test_backend_enum_is_enum(member):
    """
    Every Backend member must be an instance of Backend.
    """
    assert isinstance(member, Backend)


@pytest.mark.parametrize(
    "banner, expected",
    [
        # cover art first is skipped, rotation (8.1+ `Display Matrix` spelling), AAC audio
        (
            b"  Stream #0:0: Video: png, rgb24, 600x600, 90k tbr, 90k tbn (attached pic)\n"
            b"  Stream #0:1: Video: h264 (High), yuv420p(progressive), 1280x720 [SAR 1:1 DAR 16:9], 25 fps, 25 tbr\n"
            b"      Display Matrix: rotation of -90.00 degrees\n"
            b"  Stream #0:2: Audio: aac (LC), 44100 Hz, stereo, fltp, 128 kb/s\n",
            {
                "resolution": ("1280", "720"),
                "framerate": "25",
                "rotation": -90.0,
                "dar": (16, 9),
                "hdr": False,
                "audio_codec": "aac",
            },
        ),
        # HDR (PQ), anamorphic, `displaymatrix:` spelling, no audio
        (
            b"  Stream #0:0: Video: hevc (Main 10), yuv420p10le(tv, bt2020nc/bt2020/smpte2084), 1440x1080 [SAR 4:3 DAR 16:9], 29.97 fps\n"
            b"      displaymatrix: rotation of 90.00 degrees\n",
            {
                "resolution": ("1440", "1080"),
                "framerate": "29.97",
                "rotation": 90.0,
                "dar": (16, 9),
                "hdr": True,
                "audio_codec": "",
            },
        ),
        # audio only
        (b"  Stream #0:0: Audio: pcm_s16le, 44100 Hz, mono, s16, 705 kb/s\n", None),
    ],
)
def test_validate_video_banner(banner, expected, monkeypatch):
    """
    Testing validate_video parses geometry, rotation, DAR, HDR and audio codec from FFmpeg's banner
    """
    from vidgear.gears import helper as _helper

    monkeypatch.setattr(
        _helper, "check_output", lambda *a, **k: b"Input #0, foo, from 'x':\n" + banner
    )
    assert _helper.validate_video("ffmpeg", video_path="dummy") == expected


def test_has_muxer_option():
    """
    Testing has_muxer_option detects muxers and their options
    """
    from vidgear.gears.helper import has_muxer_option, is_number, to_float

    assert has_muxer_option(return_static_ffmpeg(), "dash", "-seg_duration")
    assert not has_muxer_option(return_static_ffmpeg(), "dash", "-no_such_option")
    assert not has_muxer_option(return_static_ffmpeg(), "no_such_muxer", "-seg_duration")
    assert is_number(2.5) and not is_number(True) and not is_number("2")
    assert to_float("2.5") == 2.5 and to_float("x") == 0.0 and to_float(True) == 0.0
