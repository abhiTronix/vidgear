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
import os
import platform
import time
from importlib.util import find_spec

import numpy as np
import pytest

from vidgear.gears import ScreenGear

pytestmark = pytest.mark.skipif(
    platform.system() == "Linux"
    and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")),
    reason="needs a display (run under xvfb-run on CI)",
)

DIMS = {"top": 40, "left": 0, "width": 100, "height": 60}
# on Windows with dxcam installed, `monitor` is a dxcam output index (0 = primary), else mss (1 = primary)
DXCAM = platform.system() == "Windows" and find_spec("dxcam") is not None
PRIMARY = 0 if DXCAM else 1
mss_only = pytest.mark.skipif(DXCAM, reason="`monitor` selects dxcam on Windows")
# pyscreenshot is optional (`backend=` only)
needs_pysct = pytest.mark.skipif(find_spec("pyscreenshot") is None, reason="needs pyscreenshot")


def first_frame(**kw):
    stream = ScreenGear(**kw).start()
    try:
        time.sleep(0.2)
        return stream.read()
    finally:
        stream.stop()


@pytest.mark.parametrize(
    "kw",
    [
        pytest.param({}, id="default"),
        pytest.param({"backend": "mss"}, id="pyscreenshot-mss", marks=needs_pysct),
        pytest.param({"monitor": PRIMARY}, id="monitor"),
    ],
)
def test_full_screen_is_bgr(kw):
    frame = first_frame(**kw)
    assert frame.ndim == 3 and frame.shape[2] == 3 and frame.dtype == np.uint8


@pytest.mark.parametrize(
    "kw",
    [
        pytest.param({"backend": "mss"}, id="pyscreenshot-mss", marks=needs_pysct),
        pytest.param({"monitor": PRIMARY}, id="monitor"),
    ],
)
def test_capture_area_size(kw):
    # height x width x BGR
    assert first_frame(**kw, **DIMS).shape == (60, 100, 3)


@mss_only
def test_monitor_zero_is_all_screens():
    from mss import MSS

    with MSS() as sct:
        m = sct.monitors[0]
    assert first_frame(monitor=0).shape[:2] == (m["height"], m["width"])


def test_incomplete_dims_fall_back_to_full_screen():
    full = first_frame(monitor=PRIMARY)
    assert first_frame(monitor=PRIMARY, width=100, height=60).shape == full.shape


@pytest.mark.parametrize("monitor", [99, -5, True, "1", (1, 2, 3)])
def test_invalid_monitor_raises(monitor):
    with pytest.raises(ValueError):
        ScreenGear(monitor=monitor)


@needs_pysct
def test_unsupported_backend_raises():
    with pytest.raises(ValueError):
        ScreenGear(backend="jil")


@mss_only
def test_bad_dims_raise_valueerror_with_logging():
    with pytest.raises(ValueError, match="ScreenShotError"):
        ScreenGear(monitor=1, logging=True, top=0, left=0, width=0, height=10)


def test_read_none_after_stop():
    stream = ScreenGear(monitor=PRIMARY).start()
    assert stream.read() is not None
    stream.stop()
    assert stream.read() is None


@pytest.mark.skipif(platform.system() != "Linux", reason="X11 only")
def test_no_display_raises_systemerror(monkeypatch):
    monkeypatch.delenv("DISPLAY", raising=False)
    with pytest.raises(SystemError):
        ScreenGear()


def test_stop_without_start():
    ScreenGear(monitor=PRIMARY).stop()


def test_colorspace_and_invalid_runtime_colorspace():
    stream = ScreenGear(monitor=PRIMARY, colorspace="COLOR_BGR2GRAY").start()
    try:
        time.sleep(0.2)
        assert stream.read().ndim == 2
        stream.color_space = 1546755  # invalid -> reverts to BGR
        time.sleep(0.3)
        assert stream.color_space is None
        assert stream.read().ndim == 3
    finally:
        stream.stop()


@pytest.mark.skipif(platform.system() != "Windows", reason="dxcam is Windows only")
def test_dxcam():
    pytest.importorskip("dxcam")
    assert first_frame(**DIMS).shape == (60, 100, 3)
    assert first_frame(monitor=0).shape[2] == 3  # output index on GPU 0
    assert first_frame(monitor=(0, 0), dxcam_target_fps=30).shape[2] == 3
    # recreate with a different region: singleton must be released
    assert first_frame(top=0, left=0, width=50, height=50).shape == (50, 50, 3)


@pytest.mark.skipif(not DXCAM, reason="dxcam is Windows only")
def test_dxcam_monitor_in_use():
    first = ScreenGear().start()
    try:
        shape = first.read().shape
        # same monitor, by default and by index
        for kw in ({}, {"monitor": (0, 0)}):
            with pytest.raises(RuntimeError, match="already in use"):
                ScreenGear(**kw, **DIMS)
        time.sleep(0.2)
        # first instance is unaffected
        assert first.read().shape == shape
    finally:
        first.stop()
    # monitor is free again
    assert first_frame(**DIMS).shape == (60, 100, 3)
