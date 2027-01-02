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
from threading import Event, Lock, Thread
from typing import Any, Self
from weakref import WeakSet

import cv2
import numpy as np
from numpy.typing import NDArray

# import helper packages
from .helper import (
    capPropId,
    import_dependency_safe,
    logcurr_vidgear_ver,
    logger_handler,
)

# safe import critical Class modules
mss = import_dependency_safe("from mss import MSS", error="silent")
if mss is not None:
    from mss.exception import ScreenShotError
else:
    ScreenShotError = ()  # `isinstance(e, ())` is always False
pysct = import_dependency_safe("pyscreenshot", error="silent")
dxcam = import_dependency_safe("dxcam", error="silent")

# define logger
logger = log.getLogger("ScreenGear")
logger.propagate = False
logger.addHandler(logger_handler())
logger.setLevel(log.DEBUG)

# dxcam shares one camera per monitor, so track the ones ScreenGear instances already own
_dxcam_cameras = WeakSet()
_dxcam_lock = Lock()


class ScreenGear:
    """
    ScreenGear is designed exclusively for targeting rapid Screencasting Capabilities, which means it can
    grab frames from your monitor in real-time, either by defining an area on the computer screen or full-screen,
    at the expense of inconsiderable latency. ScreenGear also seamlessly support frame capturing from multiple
    monitors as well as supports multiple backends.

    ScreenGear API implements a multi-threaded wrapper around dxcam, pyscreenshot, python-mss python library,
    and also flexibly supports its internal parameter.
    """

    def __init__(
        self,
        monitor: int | tuple[int, int] | None = None,
        backend: str | None = None,
        colorspace: str | None = None,
        logging: bool = False,
        **options: Any,
    ):
        """
        This constructor method initializes the object state and attributes of the ScreenGear class.

        Parameters:
            monitor (int): sets the index of the monitor screen (`0` = all, defaults to primary).
            backend (str): opts into `pyscreenshot` with this backend (e.g. for Wayland).
            colorspace (str): selects the colorspace of the input stream.
            logging (bool): enables/disables logging.
            options (dict): provides the flexibility to easily alter backend library parameters. Such as, manually set the dimensions of capture screen area etc.
        """
        # enable logging if specified
        self.__logging = logging if isinstance(logging, bool) else False

        # print current version
        logcurr_vidgear_ver(logging=self.__logging)

        # validate monitor instance (`0` is valid: all monitors with mss)
        if not (
            monitor is None
            or (isinstance(monitor, int) and not isinstance(monitor, bool))
            or (
                isinstance(monitor, tuple)
                and len(monitor) == 2
                and all(isinstance(x, int) for x in monitor)
            )
        ):
            raise ValueError("[ScreenGear:ERROR] :: Invalid `monitor` value detected!")

        # initialize backend
        if backend and monitor is None:
            self.__backend = backend.lower().strip()
        else:
            backend and logger.warning("Backends are disabled for Monitor Indexing(monitor>=0)!")
            # enforce `dxcam` for Windows machines if undefined (or monitor is defined)
            self.__backend = "dxcam" if platform.system() == "Windows" and dxcam else None
        # mss is the default, pyscreenshot is used only for an explicit `backend`
        if self.__backend is None and monitor is None:
            monitor = 1  # primary monitor

        # capture area as PIL-style `(left, top, right, bottom)` box, shared by all backends
        dims = {
            k.strip(): v
            for k, v in options.items()
            if k.strip() in ("top", "left", "width", "height")
        }
        bbox = None
        if len(dims) == 4:
            bbox = (
                dims["left"],
                dims["top"],
                dims["left"] + dims["width"],
                dims["top"] + dims["height"],
            )
            self.__logging and logger.debug(
                "Setting Capture-Area (left, top, right, bottom): {}".format(bbox)
            )
        elif dims:
            logger.warning(
                "Ignoring incomplete Capture-Area dimensions {}, all of `top`, `left`, `width`, `height` are required!".format(
                    list(dims)
                )
            )

        # handle backends
        self.__monitor_instance = None
        self.__capture_area = bbox
        if self.__backend == "dxcam":
            # check if platform is windows
            if platform.system() != "Windows":
                raise RuntimeError("`dxcam` backend is only available for Windows Machines.")
            # raise error(s) for critical Class imports
            import_dependency_safe("dxcam" if dxcam is None else "")
            # target fps, paces the capture thread
            self.__target_fps = options.pop("dxcam_target_fps", 60)
            if not (isinstance(self.__target_fps, (int, float)) and self.__target_fps > 0):
                self.__target_fps = 60
            self.__target_fps = int(self.__target_fps)
            self.__logging and logger.debug("Setting Target FPS: {}".format(self.__target_fps))
            # `monitor` is output index, or `(device_idx, output_idx)` tuple
            device_idx, output_idx = (
                monitor if isinstance(monitor, tuple) else (0, monitor)  # `None` = primary output
            )
            # negative indexes would wrap around in dxcam's lists
            if device_idx < 0 or (output_idx is not None and output_idx < 0):
                raise ValueError(
                    "[ScreenGear:ERROR] :: Invalid `monitor` value {}, indexes must be >= 0. See `dxcam.output_info()`.".format(
                        monitor
                    )
                )
            try:
                with _dxcam_lock:
                    camera = dxcam.create(
                        device_idx=device_idx,
                        output_idx=output_idx,
                        region=bbox,
                        output_color="BGR",
                    )
                    if camera in _dxcam_cameras:
                        raise RuntimeError(
                            "[ScreenGear:ERROR] :: This monitor is already in use by another ScreenGear instance, `stop()` it first. `dxcam` allows only one per monitor."
                        )
                    _dxcam_cameras.add(camera)
                self.__capture_object = camera
            except IndexError as e:
                raise ValueError(
                    "[ScreenGear:ERROR] :: Invalid `monitor` value {}, no such GPU/monitor. See `dxcam.output_info()`.".format(
                        monitor
                    )
                ) from e
        elif monitor is None:
            # raise error(s) for critical Class imports
            import_dependency_safe("pyscreenshot" if pysct is None else "")
            # check if valid backend
            if self.__backend not in pysct.backends():
                raise ValueError("Unsupported backend {} provided!".format(backend))
            # create capture object
            self.__capture_object = pysct
        else:
            if not isinstance(monitor, int):
                raise ValueError(
                    "[ScreenGear:ERROR] :: Invalid `monitor` value must be integer with mss backend."
                )
            # raise error(s) for critical Class imports
            import_dependency_safe("from mss import MSS" if mss is None else "", pkg_name="mss")
            # create capture object
            try:
                self.__capture_object = mss()
            except ScreenShotError as e:
                raise SystemError(
                    "[ScreenGear:ERROR] :: Unable to connect to display, Are you running headless? On Wayland, set a pyscreenshot `backend` (e.g. `grim`, `freedesktop_dbus`)."
                ) from e
            monitors = self.__capture_object.monitors
            if not 0 <= monitor < len(monitors):
                self.__capture_object.close()
                raise ValueError(
                    "[ScreenGear:ERROR] :: Invalid `monitor` index {}, valid range is 0 (all screens) to {}.".format(
                        monitor, len(monitors) - 1
                    )
                )
            self.__monitor_instance = monitors[monitor]
            if bbox:
                # region is relative to selected monitor
                x, y = self.__monitor_instance["left"], self.__monitor_instance["top"]
                self.__capture_area = (bbox[0] + x, bbox[1] + y, bbox[2] + x, bbox[3] + y)
            else:
                self.__capture_area = self.__monitor_instance

        # log backend
        self.__backend and self.__logging and logger.debug(
            "Setting Backend: {}".format(self.__backend.upper())
        )

        # assigns special parameter to global variable and clear
        # separately handle colorspace value to int conversion
        if colorspace:
            colorspace = colorspace.strip()
            # only `COLOR_*` constants are colorspaces
            self.color_space = capPropId(colorspace) if colorspace.startswith("COLOR_") else None
            self.__logging and self.color_space is not None and logger.debug(
                "Enabling `{}` colorspace for this video stream!".format(colorspace)
            )
        else:
            self.color_space = None

        try:
            # extract global frame from instance
            self.frame = self.__grab()
            # render colorspace if defined
            if self.color_space is not None:
                self.frame = cv2.cvtColor(self.frame, self.color_space)
        except Exception as e:
            self.__release()
            if isinstance(e, ScreenShotError):
                self.__logging and logger.error(e.details)
                raise ValueError(
                    "[ScreenGear:ERROR] :: ScreenShotError caught, Wrong dimensions passed to python-mss, Kindly Refer Docs!"
                ) from e
            raise SystemError(
                "[ScreenGear:ERROR] :: Unable to grab any instance on this system, Are you running headless?"
            ) from e
        # thread initialization
        self.__thread = None
        # initialize termination flag
        self.__terminate = Event()

    def __grab(self) -> NDArray:
        """
        Grabs one BGR frame from the selected backend.
        """
        if self.__backend == "dxcam":
            # reuses last frame on a static screen, where dxcam's `start()` buffer never fills
            frame = self.__capture_object.grab(new_frame_only=False)
        elif self.__monitor_instance is not None:
            frame = cv2.cvtColor(
                np.asarray(self.__capture_object.grab(self.__capture_area)),
                cv2.COLOR_BGRA2BGR,
            )
        else:
            # some backends return RGBA images
            img = self.__capture_object.grab(
                bbox=self.__capture_area,
                childprocess=False,
                backend=self.__backend,
            ).convert("RGB")
            frame = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
        if frame is None or frame.size == 0:
            raise RuntimeError("[ScreenGear:ERROR] :: Failed to retrieve valid frame!")
        return frame

    def __release(self) -> None:
        """
        Releases backend resources.
        """
        if self.__monitor_instance is not None:
            self.__capture_object.close()
        elif self.__backend == "dxcam":
            # `release()` drops dxcam's cached singleton, `del` does not
            with _dxcam_lock:
                self.__capture_object.release()

    def start(self) -> Self:
        """
        Launches the internal *Threaded Frames Extractor* daemon

        **Returns:** A reference to the ScreenGear class object.
        """
        self.__thread = Thread(target=self.__update, name="ScreenGear", args=())
        self.__thread.daemon = True
        self.__thread.start()
        return self

    def __update(self):
        """
        A **Threaded Frames Extractor**, that keeps grabbing frames from the selected backend,
        until the thread is terminated, or grabbing fails.
        """
        # keep looping infinitely until the thread is terminated
        while not self.__terminate.is_set():
            try:
                frame = self.__grab()
            except Exception as e:
                if not self.__terminate.is_set():
                    logger.error(e.details if isinstance(e, ScreenShotError) else e)
                break

            if self.color_space is not None:
                # apply colorspace to frames
                try:
                    frame = cv2.cvtColor(frame, self.color_space)
                except Exception as e:
                    # Catch if any error occurred
                    self.color_space = None
                    self.__logging and logger.exception(str(e))
                    logger.warning("Assigned colorspace value is invalid. Discarding!")
            self.frame = frame
            # pace dxcam, wakes immediately on `stop()`
            self.__backend == "dxcam" and self.__terminate.wait(1 / self.__target_fps)

        # indicate immediate termination
        self.__terminate.set()
        # finally release resources
        self.__release()

    def read(self) -> NDArray | None:
        """
        Returns the latest frame, or `None` once the stream is terminated.

        **Returns:** A n-dimensional numpy array.
        """
        return None if self.__terminate.is_set() else self.frame

    def stop(self) -> None:
        """
        Safely terminates the thread, and release the resources.
        """
        self.__logging and logger.debug("Terminating ScreenGear Processes.")

        # indicate that the thread should be terminate
        self.__terminate.set()
        # wait until stream resources are released (producer thread might be still grabbing frame)
        if self.__thread is not None:
            self.__thread.join()
        else:
            # never started
            self.__release()
