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
import sys
import time

import pytest

from vidgear.gears import pigear as pigear_mod
from vidgear.gears.helper import logger_handler

from ..utils import fake_picamera2

# define test logger
logger = log.getLogger("Test_pigear")
logger.propagate = False
logger.addHandler(logger_handler())
logger.setLevel(log.DEBUG)

# real picamera2 + camera available (Raspberry Pi hardware run)
hardware = pytest.mark.skipif(
    pigear_mod.picamera2 is None, reason="needs Raspberry Pi with picamera2 + camera"
)


def _close(stream):
    if stream is not None:
        stream.stop()


# ---------------------------------------------------------------- legacy picamera (fake) backend


def _legacy(**kw):
    """Force the legacy backend, whatever is installed."""
    return pigear_mod.PiGear(enforce_legacy_picamera=True, logging=True, **kw)


def test_pigear_playback():
    """
    Tests PiGear's playback capabilities (legacy backend, fake picamera)
    """
    stream = _legacy(colorspace="COLOR_BGR2GRAY").start()
    try:
        for _ in range(10):
            assert stream.read() is not None
    finally:
        stream.stop()


test_data = [
    ("invalid", (640, 480), 30, 0, {}, None, None),  # camera_num: warns, defaults to 0
    (0, "invalid", 30, 0, {}, None, ValueError),
    (0, (640, -480), 30, 0, {}, None, ValueError),
    (0, (640, 480), "invalid", 0, {}, None, ValueError),
    (0, (640, 480), 60, 0, {"HWFAILURE_TIMEOUT": 15.0}, None, ValueError),
    (0, (640, 480), 60, "invalid", {"HWFAILURE_TIMEOUT": "invalid"}, "COLOR_BGR2INVALID", None),
    (0, (640, 480), 60, 1, {"create_bug": True}, None, RuntimeError),
    (0, (640, 480), 60, 0, {"create_bug": "fail"}, None, RuntimeError),
    (-1, (640, 480), 60, 0, {"create_bug": ["fail"]}, None, ValueError),  # bad option now raises
    (
        0,
        (640, 480),
        60,
        0,
        {"HWFAILURE_TIMEOUT": 1.5, "create_bug": 5},
        "COLOR_BGR2GRAY",
        SystemError,
    ),
]


@pytest.mark.parametrize(
    "camera_num, resolution, framerate, time_delay, options, colorspace, exception_type",
    test_data,
)
def test_pigear_parameters(
    camera_num, resolution, framerate, time_delay, options, colorspace, exception_type
):
    """
    Tests PiGear's options and colorspace (legacy backend, fake picamera).
    """

    def run():
        stream = _legacy(
            camera_num=camera_num,
            resolution=resolution,
            framerate=framerate,
            time_delay=time_delay,
            **options,
        ).start()
        # deadline, not a fixed count: the fake's frame generation is slow on a Pi
        deadline = time.time() + (15 if exception_type else 2)
        try:
            i = 0
            while time.time() < deadline:
                if stream.read() is None:
                    break
                time.sleep(0.1)
                i += 1
                if i == 10:
                    stream.color_space = 1546755 if colorspace == "COLOR_BGR2INVALID" else "red"
        finally:
            stream.stop()

    if exception_type is None:
        run()
    else:
        with pytest.raises(exception_type):
            run()


# ---------------------------------------------------------------- picamera2 backend (fake)


@pytest.fixture
def fake2(monkeypatch):
    """Route PiGear's picamera2 backend to the fake, restored after the test."""
    monkeypatch.setattr(pigear_mod, "picamera2", fake_picamera2, raising=False)
    monkeypatch.setattr(pigear_mod, "Picamera2", fake_picamera2.Picamera2, raising=False)
    monkeypatch.setattr(pigear_mod, "Transform", fake_picamera2.Transform, raising=False)
    monkeypatch.setattr(fake_picamera2.Picamera2, "hang_after", None)
    return fake_picamera2


@pytest.fixture
def records():
    msgs = []
    handler = log.Handler()
    handler.emit = lambda r: msgs.append(r.getMessage())
    log.getLogger("PiGear").addHandler(handler)
    yield msgs
    log.getLogger("PiGear").removeHandler(handler)


def test_framerate_reaches_camera_config(fake2):
    stream = pigear_mod.PiGear(framerate=10)
    try:
        assert stream.stream.controls.get("FrameRate") == 10
    finally:
        _close(stream)


def test_usb_camera_skips_framerate(fake2):
    stream = pigear_mod.PiGear(camera_num=1, framerate=10, colorspace="COLOR_RGB2BGR")
    try:
        assert "FrameRate" not in stream.stream.controls
        assert 30 < stream.framerate < 70  # measured (fake runs ~60 fps), not the requested 10
    finally:
        _close(stream)


def test_sensor_output_size_keeps_resolution(fake2):
    stream = pigear_mod.PiGear(resolution=(1280, 720), sensor={"output_size": (1296, 972)})
    try:
        assert stream.read().shape == (720, 1280, 3)
        assert stream.stream.camera_config["sensor"] == {"output_size": (1296, 972)}
    finally:
        _close(stream)


def test_invalid_config_raises(fake2):
    with pytest.raises(ValueError):
        pigear_mod.PiGear(format="FOO")


def test_backend_choice_is_per_instance(fake2):
    _legacy().stop()
    stream = pigear_mod.PiGear()
    try:
        assert pigear_mod.picamera2 is fake2
        assert isinstance(stream.stream, fake2.Picamera2)
    finally:
        _close(stream)


@pytest.mark.parametrize("started", [True, False])
def test_stop_releases_camera(fake2, started):
    stream = pigear_mod.PiGear()
    started and stream.start()
    camera = stream.stream
    stream.stop()
    assert not camera.is_open
    assert stream.read() is None


def test_watchdog_does_not_spin(fake2):
    stream = pigear_mod.PiGear().start()
    try:
        time.sleep(0.2)
        c0, t0 = time.process_time(), time.time()
        time.sleep(1.0)
        assert (time.process_time() - c0) / (time.time() - t0) < 0.6
    finally:
        _close(stream)


def test_hardware_failure_raises_systemerror(fake2, monkeypatch):
    monkeypatch.setattr(fake2.Picamera2, "hang_after", 5)
    stream = pigear_mod.PiGear(HWFAILURE_TIMEOUT=1.5).start()
    t0 = time.time()
    with pytest.raises(SystemError):
        while time.time() - t0 < 8:
            stream.read()
            time.sleep(0.05)
    t1 = time.time()
    stream.stop()
    assert time.time() - t1 < 3.0


def test_metadata_follows_frames(fake2):
    stream = pigear_mod.PiGear().start()
    try:
        time.sleep(0.3)
        assert "SensorTimestamp" in stream.metadata
        frame, metadata = stream.read(return_metadata=True)
        assert frame is not None and "SensorTimestamp" in metadata
    finally:
        _close(stream)
    assert stream.read(return_metadata=True) == (None, None)


def test_custom_format_warning(fake2, records):
    _close(pigear_mod.PiGear(format="YUV420"))
    assert any("Custom Output" in m for m in records)
    records.clear()
    _close(pigear_mod.PiGear(format="RGB888", colorspace="COLOR_BGR2GRAY"))
    assert not any("Custom Output" in m for m in records)


def test_invalid_camera_num_warning_names_value(fake2, records):
    _close(pigear_mod.PiGear(camera_num=-3))
    assert any("`-3`" in m for m in records)


@pytest.mark.parametrize(
    "camera_num, options, warning",
    [
        (0, {"transform": "flip"}, "`transform` value is of invalid type"),
        (0, {"sensor": "1296x972"}, "`sensor` value is of invalid type"),
        (0, {"sensor": {"output_size": (1296, 972), "foo": 1}}, "Discarding sensor properties"),
        (0, {"controls": "bright"}, "`controls` value is of invalid type"),
        (0, {"controls": {"Brightness": 0.5, "Foo": 1}}, "Discarding control properties"),
        (0, {"buffer_count": 0}, "`buffer_count` value is of invalid type"),
        (0, {"queue": "yes"}, "`queue` value is of invalid type"),
        (0, {"iso": 100}, "Discarding invalid options"),
        (1, {"controls": {"Brightness": 0.5}, "queue": False}, "for USB camera is NOT supported"),
        (1, {"format": "RGB888"}, "only available formats for USB camera"),
        (1, {"format": "MJPEG"}, "frames are NOT BGR"),
        (1, {}, "USB camera detected"),
    ],
)
def test_option_warnings(fake2, records, camera_num, options, warning):
    """Bad or unsupported options are discarded with a warning, and the camera still runs."""
    stream = pigear_mod.PiGear(camera_num=camera_num, logging=True, **options).start()
    try:
        assert stream.read() is not None
    finally:
        _close(stream)
    assert any(warning in m for m in records)


def test_valid_options_reach_config(fake2):
    stream = pigear_mod.PiGear(
        resolution=(650, 480),
        logging=True,
        transform=fake2.Transform(hflip=1),
        controls={"Brightness": 0.5},
        buffer_count=6,
        queue=False,
        auto_align_output_size=True,
        enable_verbose_logs=True,
    )
    try:
        config = stream.stream.camera_config
        assert config["main"]["size"] == (640, 480)  # aligned
        assert config["buffer_count"] == 6 and config["queue"] is False
        assert config["transform"].hflip == 1
        assert stream.stream.controls == {"FrameRate": 30, "Brightness": 0.5}
    finally:
        _close(stream)


def test_capture_error_raises_runtimeerror(fake2):
    stream = pigear_mod.PiGear()

    def broken(wait=None):
        raise OSError("dma heap gone")

    stream.stream.capture_request = broken
    stream.start()
    t0 = time.time()
    with pytest.raises(RuntimeError, match="dma heap gone"):
        while time.time() - t0 < 3:
            stream.read()
            time.sleep(0.05)
    stream.stop()


def test_init_failure_releases_camera(fake2, monkeypatch):
    opened = []
    monkeypatch.setattr(fake2.Picamera2, "start", lambda self: opened.append(self) or 1 / 0)
    with pytest.raises(RuntimeError, match="failed to initialize"):
        pigear_mod.PiGear()
    assert not opened[0].is_open


def test_enforce_legacy_without_picamera(fake2, monkeypatch):
    monkeypatch.setattr(pigear_mod, "picamera", None)
    monkeypatch.delitem(sys.modules, "picamera", raising=False)  # hide the injected fake
    with pytest.raises(ImportError):
        pigear_mod.PiGear(enforce_legacy_picamera=True)


# ---------------------------------------------------------------- real hardware (Raspberry Pi only)


def _fps(camera):
    return 1e6 / [camera.capture_metadata()["FrameDuration"] for _ in range(5)][-1]


@hardware
def test_hw_framerate_applied():
    stream = pigear_mod.PiGear(framerate=10).start()
    try:
        time.sleep(1)
        assert abs(_fps(stream.stream) - 10) < 1
    finally:
        _close(stream)


@hardware
def test_hw_sensor_output_size_keeps_resolution():
    stream = pigear_mod.PiGear(resolution=(1280, 720), sensor={"output_size": (1296, 972)}).start()
    try:
        assert stream.read().shape == (720, 1280, 3)
    finally:
        _close(stream)


@hardware
def test_hw_invalid_config_raises():
    with pytest.raises(ValueError):
        pigear_mod.PiGear(format="FOO")
    _close(pigear_mod.PiGear())  # camera was released by the failed init


@hardware
def test_hw_reopen_after_stop():
    first = pigear_mod.PiGear().start()
    first.stop()
    _close(pigear_mod.PiGear())  # `first` is still referenced


@hardware
def test_hw_consumer_gets_camera_rate():
    # fixed exposure: auto-exposure would drop the camera to ~12 fps in a dark scene
    stream = pigear_mod.PiGear(controls={"ExposureTime": 10000}).start()
    try:
        time.sleep(1)
        camera_fps = _fps(stream.stream)
        last, n, t0 = stream.read(), 0, time.time()
        while time.time() - t0 < 3:
            frame = stream.read()
            if frame is not last:
                n, last = n + 1, frame
            time.sleep(0.002)
        assert n / 3 > 0.8 * camera_fps
    finally:
        _close(stream)


@hardware
def test_hw_slow_framerate_no_false_failure():
    stream = pigear_mod.PiGear(framerate=0.4).start()  # 2.5 s/frame > default 2.0 s timeout
    try:
        t0 = time.time()
        while time.time() - t0 < 6:
            stream.read()
            time.sleep(0.1)
    finally:
        _close(stream)


@hardware
def test_hw_usb_camera():
    usb = [c["Num"] for c in pigear_mod.Picamera2.global_camera_info() if "usb" in c["Id"]]
    if not usb:
        pytest.skip("needs a USB camera")
    stream = pigear_mod.PiGear(camera_num=usb[0], colorspace="COLOR_RGB2BGR").start()
    try:
        assert stream.framerate > 1
        frame, metadata = stream.read(return_metadata=True)
        assert frame.shape == (480, 640, 3) and "SensorTimestamp" in metadata
    finally:
        _close(stream)
