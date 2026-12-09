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

# Minimal fake of the picamera2 0.3.x surface PiGear uses. It mirrors the upstream
# behaviours (picamera2/picamera2.py) that PiGear depends on:
#
# - configure() REPLACES controls with config["controls"] (set_controls() before it is lost)
# - main stream defaults to 640x480 XBGR8888 when `size`/`format` are absent
# - start() without a successful configure() silently configures the default preview
# - capture_request(wait=secs) raises TimeoutError when no frame arrives in time

import time

import numpy as np

DEFAULT_MAIN = {"format": "XBGR8888", "size": (640, 480)}
CHANNELS = {"RGB888": 3, "BGR888": 3, "XRGB8888": 4, "XBGR8888": 4}


class Transform:
    def __init__(self, hflip=0, vflip=0):
        self.hflip, self.vflip = hflip, vflip


class _Request:
    def __init__(self, frame, metadata):
        self._frame, self._metadata, self.released = frame, metadata, False

    def make_array(self, name):
        return self._frame

    def get_metadata(self):
        return self._metadata

    def release(self):
        self.released = True


class Picamera2:
    DEBUG, WARNING = 10, 30
    # tests flip this to emulate a pulled cable: frames stop after N captures
    hang_after = None
    cameras = [
        {"Model": "ov5647", "Id": "/base/soc/i2c0mux/i2c@1/ov5647@36", "Num": 0},
        {"Model": "uvcvideo", "Id": "/base/scb/pcie@7d500000/usb@0/1-1.2:1.0-046d:0825", "Num": 1},
    ]

    @staticmethod
    def global_camera_info():
        return [dict(c) for c in Picamera2.cameras]

    @staticmethod
    def set_logging(level):
        pass

    def __init__(self, camera_num=0):
        if camera_num >= len(self.cameras):
            raise RuntimeError(f"No camera number {camera_num} found")
        self.is_usb = "usb" in self.cameras[camera_num]["Id"]
        self.is_open, self.started = True, False
        self.camera_config = {}
        self.controls = {}
        self.captures = 0

    @property
    def camera_controls(self):
        if self.is_usb:
            return {"Brightness": (-1.0, 1.0, 0.0)}
        return {
            "Brightness": (-1.0, 1.0, 0.0),
            "ExposureTime": (130, 3066985, 20000),
            "FrameDurationLimits": (16971, 3066985, 33333),
        }

    @property
    def sensor_modes(self):
        return (
            [{"format": "YUYV"}, {"format": "MJPEG"}]
            if self.is_usb
            else [{"format": "SGBRG10_CSI2P"}]
        )

    def set_controls(self, controls):
        self.controls.update(controls)

    def create_preview_configuration(self, main=None, raw={}, controls=None, **kw):  # noqa: B006 (upstream default)
        main = main or {}
        bad = set(main) - {"format", "size", "stride", "preserve_ar"}
        if bad:
            raise ValueError(f"Bad key {bad}")
        return {"main": DEFAULT_MAIN | main, "raw": raw, "controls": dict(controls or {}), **kw}

    @staticmethod
    def align_configuration(config, optimal=True):
        w, h = config["main"]["size"]
        config["main"]["size"] = (w - w % 32, h)

    def configure(self, config):
        if config["main"]["format"] not in CHANNELS and config["main"]["format"] not in (
            "YUV420",
            "YUYV",
            "MJPEG",
        ):
            raise RuntimeError("Bad format {} in stream main".format(config["main"]["format"]))
        self.camera_config = config
        self.controls = dict(config["controls"])  # upstream: overwrite whatever is there

    def camera_configuration(self):
        return self.camera_config

    def start(self):
        if not self.camera_config:
            self.configure(self.create_preview_configuration())
        self.started = True

    def _frame(self):
        if not self.started:
            raise RuntimeError("Camera not started")
        self.captures += 1
        if self.hang_after is not None and self.captures > self.hang_after:
            time.sleep(3.0)  # bounded "hang" so a buggy stop() can't block the suite forever
        time.sleep(1 / 60)
        fmt, (w, h) = self.camera_config["main"]["format"], self.camera_config["main"]["size"]
        if fmt == "YUV420":
            return np.zeros((h * 3 // 2, w), np.uint8)
        return np.zeros((h, w, CHANNELS.get(fmt, 3)), np.uint8)

    def capture_array(self, name="main"):
        return self._frame()

    def capture_request(self, wait=None):
        t0 = time.time()
        frame = self._frame()
        if wait is not None and time.time() - t0 > wait:
            raise TimeoutError()
        metadata = {"SensorTimestamp": self.captures * 1_000_000_000 // 60}  # 60 fps sensor clock
        # upstream: USB (uvcvideo) cameras report only `SensorTimestamp`
        self.is_usb or metadata.update({"FrameDuration": 33333})
        return _Request(frame, metadata)

    def capture_metadata(self, wait=None):
        return self.capture_request(wait).get_metadata()

    def cancel_all_and_flush(self):
        pass

    def stop(self):
        self.started = False

    def close(self):
        self.stop()
        self.is_open = False
