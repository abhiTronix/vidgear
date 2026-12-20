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
import platform
import queue
import subprocess
import time

import cv2
import pytest

from tests.backend.utils.helpers import (
    get_free_port,
    return_static_ffmpeg,
    return_testvideo_path,
)
from vidgear.gears import CamGear
from vidgear.gears.helper import check_gstreamer_support, logger_handler
from vidgear.gears.yt_backend import YT_backend

# define test logger
logger = log.getLogger("Test_camgear")
logger.propagate = False
logger.addHandler(logger_handler())
logger.setLevel(log.DEBUG)


def return_total_frame_count():
    """
    simply counts the total frames in a given video
    """
    stream = cv2.VideoCapture(return_testvideo_path())
    num_cv = 0
    while True:
        (grabbed, _) = stream.read()
        if not grabbed:
            logger.debug("Total frames: {}".format(num_cv))
            break
        num_cv += 1
    stream.release()
    return num_cv


test_data = [
    (
        return_testvideo_path(),
        {
            "THREAD_TIMEOUT": 300,
            "CAP_PROP_FRAME_WIDTH ": 320,
            "CAP_PROP_FRAME_HEIGHT": 240,
        },
    ),
    (
        return_testvideo_path(),
        {"THREAD_TIMEOUT": "wrong", "im_wrong": True, "THREADED_QUEUE_MODE": False},
    ),
    ("im_not_a_source.mp4", {"THREADED_QUEUE_MODE": "invalid"}),
]


@pytest.mark.parametrize("source, options", test_data)
def test_threaded_queue_mode(source, options):
    """
    Test for the Thread Queue Mode in CamGear API
    """
    try:
        stream_camgear = CamGear(
            source=source, backend=cv2.CAP_FFMPEG, logging=True, **options
        ).start()
        camgear_frames_num = 0
        while True:
            frame = stream_camgear.read()
            if frame is None:
                logger.debug("VidGear Total frames: {}".format(camgear_frames_num))
                break

            time.sleep(0.2)  # dummy computational task

            camgear_frames_num += 1
        stream_camgear.stop()
        actual_frame_num = return_total_frame_count()
        if "THREADED_QUEUE_MODE" in options and not options["THREADED_QUEUE_MODE"]:
            # emulate frame skipping
            assert camgear_frames_num < actual_frame_num
        else:
            assert camgear_frames_num == actual_frame_num
    except Exception as e:
        if isinstance(e, RuntimeError) and source == "im_not_a_source.mp4":
            pass
        else:
            pytest.fail(str(e))


@pytest.mark.parametrize(
    "url, quality, parameters",
    [
        ("https://youtu.be/kAooGXtX8Bo", "720p", {}),  # 1280x718 (not exactly 16:9)
        ("https://youtu.be/QDia3e12czc", "best", {"js_runtimes": {"node": {}}}),
        ("https://youtu.be/kAooGXtX8Bo", "invalid", "invalid"),  # reverts to `best`
    ],
)
def test_stream_mode_valid(url, quality, parameters):
    """
    Testing Stream Mode Playback capabilities of CamGear
    """
    try:
        options = {"STREAM_RESOLUTION": quality, "STREAM_PARAMS": parameters}
        stream = CamGear(source=url, stream_mode=True, logging=True, **options).start()
    except ValueError as e:
        # only an extraction error from yt-dlp (network, site changes) is acceptable here
        if isinstance(e.__cause__, RuntimeError):
            pytest.xfail(str(e))
        raise
    except RuntimeError as e:
        # YouTube intermittently refuses to open the extracted stream
        if "Source is invalid" in str(e):
            pytest.xfail(str(e))
        raise
    frame = stream.read()
    stream.stop()
    assert frame is not None and frame.ndim == 3
    logger.debug("WIDTH: {} HEIGHT: {} FPS: {}".format(*frame.shape[1::-1], stream.framerate))
    if quality == "720p":
        assert abs(frame.shape[0] - 720) <= 0.02 * 720


@pytest.mark.parametrize(
    "url",
    [
        "https://www.youtube.com/playlist?list=PLXsatjadpxK5wpQVrWKSxu4_ItvpwfCby",
        "im_not_a_url",
    ],
)
def test_stream_mode_invalid(url):
    """
    Testing Stream Mode with invalid/unsupported URLs
    """
    with pytest.raises(ValueError):
        CamGear(source=url, stream_mode=True, logging=True)


@pytest.mark.parametrize(
    "width, height, label",
    [
        (1280, 718, "720p"),
        (1920, 1078, "1080p"),
        (640, 480, "480p"),
        (1920, 800, "1080p"),
        (1080, 1920, "1080p"),
        (608, 1080, None),
    ],
)
def test_yt_backend_labels(monkeypatch, width, height, label):
    """
    Testing YT_backend stream labelling offline, with a stubbed yt-dlp
    """
    formats = [
        {"width": 256, "height": 144, "url": "worst", "protocol": "https", "vcodec": "avc1"},
        {"width": width, "height": height, "url": "test", "protocol": "https", "vcodec": "avc1"},
    ]
    for f in formats:
        f["resolution"] = "{}x{}".format(f["width"], f["height"])
    monkeypatch.setattr(
        "vidgear.gears.yt_backend.YoutubeDL.extract_info",
        lambda *_, **__: {"id": "id", "title": "title", "formats": formats},
    )
    backend = YT_backend("https://example.com/video", std_headers={"Referer": "x"})
    assert backend.ydl_opts["http_headers"]["Referer"] == "x"  # yt-dlp merges its defaults in
    assert backend.streams["best"] == "test" and backend.streams["worst"] == "worst"
    assert set(backend.streams) == {"144p", "best", "worst"} | ({label} if label else set())
    assert label is None or backend.streams[label] == "test"


def test_network_playback():
    """
    Testing Direct Network Video Playback capabilities of CamGear, with a stream served locally by FFmpeg
    """
    url = "tcp://127.0.0.1:{}".format(get_free_port())
    ffmpeg = "ffmpeg" if platform.system() == "Linux" else return_static_ffmpeg()
    server = subprocess.Popen(
        [
            ffmpeg,
            "-loglevel",
            "error",
            "-re",
            "-i",
            return_testvideo_path(),
            "-an",
            "-c:v",
            "copy",
            "-f",
            "mpegts",
            url + "?listen=1",
        ]
    )
    try:
        time.sleep(1)  # let FFmpeg start listening
        stream = CamGear(source=url, logging=True).start()
        frames = [stream.read() for _ in range(10)]
        stream.stop()
        assert all(f is not None and f.shape[:2] > (50, 50) for f in frames)
    finally:
        server.kill()
        server.wait()


@pytest.mark.parametrize("conversion", ["COLOR_BGR2GRAY", "COLOR_BGR2INVALID", "COLOR_BGR2BGRA"])
def test_colorspaces(conversion):
    """
    Testing different colorspace with CamGear API.
    """
    try:
        # Open stream
        options = {"THREAD_TIMEOUT": 300}
        stream = CamGear(
            source=return_testvideo_path(), colorspace=conversion, logging=True, **options
        ).start()
        while True:
            frame = stream.read()
            # check if frame is None
            if frame is None:
                # if True break the infinite loop
                break
            if conversion == "COLOR_BGR2INVALID":
                # test invalid color_space value
                stream.color_space = conversion
                conversion = "COLOR_BGR2INVALID2"
            if conversion == "COLOR_BGR2INVALID2":
                # test wrong color_space value
                stream.color_space = 1546755546
                conversion = ""
        stream.stop()
    except Exception as e:
        if not isinstance(e, (AssertionError, queue.Empty)):
            pytest.fail(str(e))
        else:
            logger.exception(str(e))


def test_options_handling():
    """
    Testing open-time properties, unsupported/invalid options and colorspace names with CamGear API.
    """
    path = return_testvideo_path()
    options = {
        "CAP_PROP_N_THREADS": 1,  # open-time only property
        "CAP_PROP_FRAME_WIDTH": 320,  # unsupported on a file
        "CAP_PROP_POS_FRAMES": "10",  # invalid value type
        "VideoCapture": 1,  # not a property
        "im_wrong": True,
    }
    stream = CamGear(
        source=path, backend=cv2.CAP_FFMPEG, colorspace="CAP_PROP_FPS", logging=True, **options
    )
    assert stream.stream.get(cv2.CAP_PROP_N_THREADS) == 1
    assert stream.color_space is None
    frame = stream.start().read()
    stream.stop()
    assert frame.shape == (720, 1280, 3)
    # rejected open-time property must not stop the source from opening
    stream = CamGear(
        source=path,
        backend=cv2.CAP_FFMPEG,
        CAP_PROP_VIDEO_STREAM=0,
        CAP_PROP_OPEN_TIMEOUT_MSEC="wrong",
    )
    assert stream.read() is not None
    stream.stop()


def test_colorspace_invalid_for_frame():
    """
    Testing colorspace that is invalid for the frames is discarded, not raised.
    """
    with CamGear(source=return_testvideo_path(), colorspace="COLOR_YUV2BGR_NV12") as stream:
        frame = stream.read()
    assert stream.color_space is None and frame.shape[2] == 3


def test_lifecycle():
    """
    Testing context-manager, and `stop()` without `start()` releases the source.
    """
    stream = CamGear(source=return_testvideo_path())
    stream.stop()
    assert not stream.stream.isOpened()
    with CamGear(source=return_testvideo_path()) as stream:
        assert stream.read() is not None
    assert stream.read() is None


@pytest.mark.skipif(not check_gstreamer_support(), reason="OpenCV built without GStreamer")
def test_gstreamer_pipeline():
    """
    Testing raw GStreamer pipeline with CamGear API, where GStreamer rejects `CAP_PROP_N_THREADS`.
    """
    pipeline = (
        "videotestsrc num-buffers=10 ! video/x-raw,width=320,height=240 ! videoconvert ! appsink"
    )
    with CamGear(source=pipeline, backend=cv2.CAP_GSTREAMER, CAP_PROP_N_THREADS=2) as stream:
        assert stream.stream.getBackendName() == "GSTREAMER"
        assert stream.read().shape == (240, 320, 3)
