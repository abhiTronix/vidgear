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
import sys
import time
from contextlib import suppress
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as pkg_version
from threading import Thread
from typing import Self

import cv2
from numpy.typing import NDArray
from packaging.version import parse

# import helper packages
from .helper import (
    capPropId,
    import_dependency_safe,
    logcurr_vidgear_ver,
    logger_handler,
)

# safe import critical Class modules
### LEGACY picamera API ###
picamera = import_dependency_safe("picamera", error="silent")
if picamera is not None:
    from picamera import PiCamera
    from picamera.array import PiRGBArray

### NEW picamera2 API ###
picamera2 = import_dependency_safe("picamera2", error="silent")
if picamera2 is not None:
    from libcamera import Transform
    from picamera2 import Picamera2

# define logger
logger = log.getLogger("PiGear")
logger.propagate = False
logger.addHandler(logger_handler())
logger.setLevel(log.DEBUG)


class PiGear:
    """
    PiGear implements a seamless and robust wrapper around the [picamera2](https://github.com/raspberrypi/picamera2) python library, simplifying integration with minimal code changes and ensuring a
    smooth transition for developers already familiar with the Picamera2 API. PiGear leverages the `libcamera` API under the hood with multi-threading, providing high-performance :fire:, enhanced
    control and functionality for Raspberry Pi camera modules.

    PiGear handles common configuration parameters and non-standard settings for various camera types, simplifying the integration process. PiGear currently supports picamera2 API parameters such as
    `sensor`, `controls`, `transform`, `format`, `buffer_count` and `queue`, with internal type and sanity checks for robust performance.

    While primarily focused on Raspberry Pi camera modules, PiGear also provides basic functionality for USB webcams only with Picamera2 API, along with the ability to accurately differentiate between
    USB and Raspberry Pi cameras using metadata.

    ???+ info "Backward compatibility with `picamera` library"
        PiGear seamlessly switches to the legacy [picamera](https://picamera.readthedocs.io/en/release-1.13/index.html) library if the `picamera2` library is unavailable, ensuring seamless backward
        compatibility. For this, PiGear also provides a flexible multi-threaded framework around complete `picamera` API, allowing developers to effortlessly exploit a wide range of parameters, such
        as `brightness`, `saturation`, `sensor_mode`, `iso`, `exposure`, and more.

    Furthermore, PiGear supports the use of multiple camera modules, including those found on Raspberry Pi Compute Module IO boards and USB cameras _(only with Picamera2 API)_.

    ??? new "Hardware-failure detection :material-camera-timer:"
        PiGear ensures proper resource release during the termination of the API, preventing potential issues or resource leaks. PiGear API silently keeps active
        track of any frozen-threads or hardware-failures _(through picamera2's own capture timeout, or a ==Threaded Internal Timer== on legacy picamera)_ and exits
        safely if any do occur. This means that if you're running the PiGear API in your script and someone accidentally pulls the Camera-Module cable out,
        instead of going into a possible kernel panic, the API will exit safely to save resources.

    !!! failure "Make sure to [enable Raspberry Pi hardware-specific settings](https://picamera.readthedocs.io/en/release-1.13/quickstart.html) prior using this API, otherwise nothing will work."
    """

    def __init__(
        self,
        camera_num: int = 0,
        resolution: tuple[int, int] = (640, 480),
        framerate: int | float = 30,
        colorspace: str | None = None,
        logging: bool = False,
        time_delay: int = 0,
        **options: dict,
    ):
        """
        This constructor method initializes the object state and attributes of the PiGear class.

        Parameters:
            camera_num (int): selects the camera module index which will be used as source.
            resolution (tuple): sets the resolution (i.e. `(width,height)`) of the source..
            framerate (int/float): sets the framerate of the source.
            colorspace (str): selects the colorspace of the input stream.
            logging (bool): enables/disables logging.
            time_delay (int): time delay (in sec) before start reading the frames.
            options (dict): provides ability to alter Source Tweak Parameters.
        """
        # enable logging if specified
        self.__logging = logging if isinstance(logging, bool) else False

        # print current version
        logcurr_vidgear_ver(logging=self.__logging)

        # reformat dict
        options = {str(k).strip(): v for k, v in options.items()}

        # backend is chosen per instance, never by mutating the module global
        self.__picamera2 = picamera2 is not None
        enforce_legacy_picamera = options.pop("enforce_legacy_picamera", False)
        if isinstance(enforce_legacy_picamera, bool) and enforce_legacy_picamera:
            if picamera is None:
                logger.error(
                    "`picamera` is unavailable or unsupported on this system, `enforce_legacy_picamera` cannot be honoured!"
                )
                import_dependency_safe("picamera")
            logger.critical(
                "Enforcing legacy picamera API for this run. picamera2 API access will be disabled!"
            )
            self.__picamera2 = False

        # raise error(s) for critical Class imports
        if self.__picamera2:
            # numeric `capture_request(wait=secs)` timeouts (replacing the watchdog) need picamera2>=0.3.20
            with suppress(PackageNotFoundError):
                if parse(pkg_version("picamera2")) < parse("0.3.20"):
                    raise ImportError(
                        "[PiGear:ERROR] :: picamera2 `0.3.20` or newer is required. Update it with `sudo apt install -y python3-picamera2` command."
                    )
            # log if picamera2
            self.__logging and logger.info("picamera2 API is currently being accessed.")
        elif picamera:
            # switch to picamera otherwise
            picamera2 is None and logger.critical(
                "picamera2 library not installed on this system. Defaulting to legacy picamera API."
            )
            logger.warning(
                "Legacy picamera is unmaintained and unsupported on 64-bit/Bookworm+ OS. Kindly migrate to picamera2!"
            )
        else:
            # raise error if none
            import_dependency_safe("picamera")

        # `assert` is stripped under `python -O`, so validate explicitly
        if not (isinstance(framerate, (int, float)) and framerate > 0.0):
            raise ValueError(
                "[PiGear:ERROR] :: Input framerate value `{}` is invalid! Kindly read docs.".format(
                    framerate
                )
            )
        if not (
            isinstance(resolution, (tuple, list))
            and len(resolution) == 2
            and all(isinstance(x, int) and x > 0 for x in resolution)
        ):
            raise ValueError(
                "[PiGear:ERROR] :: Input resolution value `{}` is invalid! Kindly read docs.".format(
                    resolution
                )
            )
        if not (isinstance(camera_num, int) and camera_num >= 0):
            logger.warning(
                "Input camera_num value `{}` is invalid, Defaulting to index 0!".format(camera_num)
            )
            camera_num = 0

        if self.__picamera2:
            # handle logging
            not (self.__logging) and not os.getenv("LIBCAMERA_LOG_LEVELS", False) and logger.info(
                "Kindly set `LIBCAMERA_LOG_LEVELS=2` environment variable to disable common libcamera API messages."
            )
            # collect metadata
            cameras_metadata = Picamera2.global_camera_info()
            # initialize the picamera stream at given index
            self.__camera = Picamera2(camera_num=camera_num)
            # extract metadata for current camera
            camera_metadata = next(x for x in cameras_metadata if x["Num"] == camera_num)
            # check connected camera is USB or I2C
            self.__camera_is_usb = "usb" in camera_metadata["Id"]
            # framerate is applied via config controls (configure() discards earlier set_controls)
            if self.__camera_is_usb:
                logger.warning(
                    "USB camera detected. Setting input framerate is NOT supported with Picamera2 API!"
                )
            # log
            self.__logging and logger.debug(
                "Activating Picamera2 API for `{}` camera at index: {} with resolution: {} & framerate: {}".format(
                    camera_metadata["Model"],
                    camera_num,
                    resolution if not self.__camera_is_usb else "default",
                    framerate,
                )
            )
        else:
            # initialize the picamera stream at given index
            self.__camera = PiCamera(camera_num=camera_num)
            self.__camera.resolution = tuple(resolution)
            self.__camera.framerate = framerate
            self.__logging and logger.debug(
                "Activating Picamera API at index: {} with resolution: {} & framerate: {}".format(
                    camera_num, resolution, framerate
                )
            )

        # initialize framerate (Read-only) variable
        self.framerate = framerate

        # initializing colorspace variable
        self.color_space = None

        # define timeout variable default value(handles hardware failures)
        self.__failure_timeout = options.pop("HWFAILURE_TIMEOUT", 2.0)
        if isinstance(self.__failure_timeout, (int, float)):
            if not (1.0 <= self.__failure_timeout <= 10.0):
                raise ValueError(
                    "[PiGear:ERROR] :: `HWFAILURE_TIMEOUT` value can only be between 1.0 ~ 10.0"
                )
            self.__logging and logger.debug(
                "Setting HW Failure Timeout: {} seconds".format(self.__failure_timeout)
            )
        else:
            # reset improper values
            self.__failure_timeout = 2.0
        # never time out between two legitimately slow frames
        self.__failure_timeout = max(self.__failure_timeout, 2.0 / framerate)

        # latest `(frame, metadata)`, swapped in one assignment so the pair always matches
        self.__latest = (None, None)

        try:
            if self.__picamera2:
                # define common supported picamera2 config parameters
                valid_config_options = [
                    "auto_align_output_size",  # internal
                    "enable_verbose_logs",  # internal
                    "format",
                    "sensor",
                ]

                # define non-USB supported picamera2 config parameters
                non_usb_options = [
                    "controls",  # not-supported on USB
                    "transform",  # not-working on USB
                    "buffer_count",  # not-supported on USB
                    "queue",  # not-supported on USB
                ]  # Less are supported (will be changed in future)

                # filter parameter supported with non-USB cameras only
                if self.__camera_is_usb:
                    unsupported_config_keys = set(options.keys()).intersection(set(non_usb_options))
                    unsupported_config_keys and logger.warning(
                        "Setting parameters: `{}` for USB camera is NOT supported with Picamera2 API!".format(
                            "`, `".join(unsupported_config_keys)
                        )
                    )
                else:
                    valid_config_options += non_usb_options

                # log all invalid keys
                invalid_config_keys = set(options.keys()) - set(valid_config_options)
                invalid_config_keys and logger.warning(
                    "Discarding invalid options NOT supported by Picamera2 API for current Camera Sensor: `{}`".format(
                        "`, `".join(invalid_config_keys)
                    )
                )
                # delete all unsupported options
                options = {x: y for x, y in options.items() if x in valid_config_options}

                # setting size, already defined
                options.update({"size": tuple(resolution)})

                # set 24-bit, BGR format by default
                if "format" not in options:
                    # auto defaults for USB cameras
                    not self.__camera_is_usb and options.update({"format": "RGB888"})
                elif self.__camera_is_usb:
                    # check the supported formats, if USB camera
                    avail_formats = [mode["format"] for mode in self.__camera.sensor_modes]
                    # handle unsupported formats
                    if options["format"] not in avail_formats:
                        logger.warning(
                            "Discarding `format={}`. `{}` are the only available formats for USB camera in use!".format(
                                options["format"], "`, `".join(avail_formats)
                            )
                        )
                        del options["format"]
                    else:
                        # no USB format is BGR: MJPEG decodes to RGB, YUYV is packed 2-channel
                        colorspace is None and logger.warning(
                            "USB camera `format={}` frames are NOT BGR (MJPEG -> RGB, YUYV -> packed 2-channel). It is advised to define `colorspace` parameter or handle this format manually in your code!".format(
                                options["format"]
                            )
                        )
                else:
                    # warn unless format is already BGR (RGB888) or BGRA (XRGB8888)
                    (
                        colorspace is None and options["format"] not in ["RGB888", "XRGB8888"]
                    ) and logger.warning(
                        "Custom Output frames `format={}` detected. It is advised to define `colorspace` parameter or handle this format manually in your code!".format(
                            options["format"]
                        )
                    )

                # enable verbose logging mode (handled by Picamera2 API)
                verbose = options.pop("enable_verbose_logs", False)
                if self.__logging and isinstance(verbose, bool) and verbose:
                    Picamera2.set_logging(log.DEBUG)
                else:
                    # setup logging
                    Picamera2.set_logging(log.WARNING)

                # handle transformations, if specified
                transform = options.pop("transform", Transform())
                if not isinstance(transform, Transform):
                    logger.warning("`transform` value is of invalid type, Discarding!")
                    transform = Transform()

                # handle sensor configurations, if specified
                sensor = options.pop("sensor", {})
                if isinstance(sensor, dict):
                    # extract all valid sensor keys
                    valid_sensor = ["output_size", "bit_depth"]
                    # log all invalid keys
                    invalid_sensor_keys = set(sensor) - set(valid_sensor)
                    invalid_sensor_keys and logger.warning(
                        "Discarding sensor properties NOT supported by current Camera Sensor: `{}`. Only supported are: (`{}`)".format(
                            "`, `".join(invalid_sensor_keys),
                            "`, `".join(valid_sensor),
                        )
                    )
                    # delete all unsupported control keys
                    sensor = {x: y for x, y in sensor.items() if x in valid_sensor}
                    # `output_size` picks the sensor mode; the ISP still scales to `resolution`
                    "output_size" in sensor and self.__logging and logger.debug(
                        "Selecting sensor mode `output_size={}`; output frames stay at `{}`.".format(
                            sensor["output_size"], options["size"]
                        )
                    )
                else:
                    logger.warning("`sensor` value is of invalid type, Discarding!")
                    sensor = {}

                # handle controls, if specified
                controls = options.pop("controls", {})
                if isinstance(controls, dict):
                    # extract all valid control keys
                    valid_controls = self.__camera.camera_controls
                    # remove any fps controls, assigned already
                    valid_controls.pop("FrameDuration", None)
                    valid_controls.pop("FrameDurationLimits", None)
                    # log all invalid keys
                    invalid_control_keys = set(controls.keys()) - set(valid_controls.keys())
                    invalid_control_keys and logger.warning(
                        "Discarding control properties NOT supported by current Camera Sensor: `{}`. Only supported are: (`{}`)".format(
                            "`, `".join(invalid_control_keys),
                            "`, `".join(list(valid_controls.keys())),
                        )
                    )
                    # delete all unsupported control keys
                    controls = {x: y for x, y in controls.items() if x in valid_controls}
                else:
                    logger.warning("`controls` value is of invalid type, Discarding!")
                    controls = {}

                # handle buffer_count, if specified
                buffer_count = options.pop("buffer_count", 4)
                if not isinstance(buffer_count, int) or buffer_count < 1:  # must be greater than 1
                    logger.warning("`buffer_count` value is of invalid type, Discarding!")
                    # `create_preview_configuration` requests 4 sets of buffers
                    buffer_count = 4

                # handle queue, if specified
                queue = options.pop("queue", True)
                if not isinstance(queue, bool):
                    logger.warning("`queue` value is of invalid type, Discarding!")
                    queue = True

                # check if auto-align camera configuration is specified
                auto_align_output_size = options.pop("auto_align_output_size", False)

                # `FrameRate` is picamera2's virtual control for `FrameDurationLimits`
                if not self.__camera_is_usb:
                    controls = {"FrameRate": framerate} | controls

                # create default configuration for camera (keeps the raw stream: IMX500 helpers read its size)
                config = self.__camera.create_preview_configuration(
                    main=options,
                    transform=transform,
                    sensor=sensor,
                    controls=controls,
                    buffer_count=buffer_count,
                    queue=queue,
                )

                # auto-align camera configuration, if specified
                if isinstance(auto_align_output_size, bool) and auto_align_output_size:
                    self.__logging and logger.debug(
                        "Re-aligning Output frames to optimal size supported by current Camera Sensor."
                    )
                    self.__camera.align_configuration(config)

                # configure camera
                self.__camera.configure(config)
                self.__logging and logger.debug(
                    "Setting Picamera2 API Parameters: `{}`, controls: `{}`, sensor: `{}`, buffer_count: `{}`, and queue: `{}`.".format(
                        self.__camera.camera_configuration()["main"],
                        controls,
                        sensor,
                        buffer_count,
                        queue,
                    )
                )
            else:
                # apply attributes to source if specified
                for key, value in options.items():
                    self.__logging and logger.debug(
                        "Setting {} API Parameter for Picamera: `{}`".format(key, value)
                    )
                    setattr(self.__camera, key, value)
        except Exception as e:
            # fail loudly: a silent fallback runs picamera2's 640x480 XBGR8888 default
            self.__camera.close()
            raise ValueError("[PiGear:ERROR] :: Invalid camera configuration: {}".format(e)) from e

        # separately handle colorspace value to int conversion
        if colorspace is not None:
            colorspace = colorspace.strip()
            # only `COLOR_*` constants are colorspaces
            self.color_space = capPropId(colorspace) if colorspace.startswith("COLOR_") else None
            if self.__logging and self.color_space is not None:
                logger.debug(
                    "Enabling `{}` colorspace for this video stream!".format(colorspace.strip())
                )

        # enable rgb capture array thread and capture stream
        if not self.__picamera2:
            self.__rawCapture = PiRGBArray(self.__camera)
            self.stream = self.__camera.capture_continuous(
                self.__rawCapture, format="bgr", use_video_port=True
            )

        # initialize frame variable
        # with captured frame
        try:
            if self.__picamera2:
                # start camera thread
                self.__camera.start()
                # capture frame array; libcamera drops ~7 startup frames (AE/AWB), so wait longer
                frame, metadata = self.__capture(wait=self.__failure_timeout + 10.0 / framerate)
                # USB cameras ignore `framerate` and report no `FrameDuration`: measure it
                if self.__camera_is_usb:
                    ts = [
                        self.__camera.capture_metadata(wait=self.__failure_timeout)[
                            "SensorTimestamp"
                        ]
                        for _ in range(5)
                    ]
                    self.framerate = 4e9 / (ts[-1] - ts[0])
                    self.__logging and logger.debug(
                        "USB camera framerate measured: {:.2f}".format(self.framerate)
                    )
                # assign camera as stream for setting
                # parameters after starting the camera
                self.stream = self.__camera
            else:
                # capture frame array from stream
                stream = next(self.stream)
                frame, metadata = stream.array, None
                self.__rawCapture.seek(0)
                self.__rawCapture.truncate()
            # render colorspace if defined
            if frame is not None and self.color_space is not None:
                frame = cv2.cvtColor(frame, self.color_space)
            self.__latest = (frame, metadata)
        except Exception as e:
            self.__camera.close()
            raise RuntimeError("[PiGear:ERROR] :: Camera Module failed to initialize!") from e

        # applying time delay to warm-up picamera only if specified
        if time_delay and isinstance(time_delay, (int, float)):
            time.sleep(time_delay)

        # thread initialization
        self.__thread = None

        # timer thread initialization(Keeps check on frozen thread)
        self.__timer = None
        self.__t_elapsed = 0.0  # records time taken by thread

        # catching thread exceptions
        self.__exceptions = None

        # initialize termination flag
        self.__terminate = False

    def start(self) -> Self:
        """
        Launches the internal *Threaded Frames Extractor* daemon

        **Returns:** A reference to the PiGear class object.
        """
        # Start frame producer thread
        self.__thread = Thread(target=self.__update, name="PiGear", args=())
        self.__thread.daemon = True
        self.__thread.start()

        # picamera2 times out natively (`capture_request(wait=...)`), legacy needs a watchdog
        if not self.__picamera2:
            self.__timer = Thread(target=self.__timeit, name="PiTimer", args=())
            self.__timer.daemon = True
            self.__timer.start()

        return self

    def __timeit(self):
        """
        Threaded Internal Timer that keep checks on thread execution timing (legacy picamera only)
        """
        # assign current time
        self.__t_elapsed = time.time()

        # loop until terminated
        while not (self.__terminate):
            # check for frozen thread
            if time.time() - self.__t_elapsed > self.__failure_timeout:
                # log failure
                self.__logging and logger.critical("Camera Module Disconnected!")
                # prepare for clean exit
                self.__exceptions = True
                self.__terminate = True  # self-terminate
            # sleep, a busy loop holds the GIL and starves the capture thread
            time.sleep(0.1)

    def __update(self):
        """
        A **Threaded Frames Extractor**, that keeps grabbing the latest frame from the camera API
        until the thread is terminated, or frames run out.
        """
        # keep looping infinitely until the thread is terminated
        while not (self.__terminate):
            if self.__picamera2:
                try:
                    frame, metadata = self.__capture()
                except TimeoutError:
                    self.__logging and logger.critical("Camera Module Disconnected!")
                    self.__camera.cancel_all_and_flush()
                    self.__exceptions = True
                    break
                except Exception:
                    self.__exceptions = sys.exc_info()
                    break
            else:
                try:
                    # Try to iterate next frame from generator
                    stream = next(self.stream)
                except Exception:
                    # catch and save any exceptions
                    self.__exceptions = sys.exc_info()
                    break  # exit
                # __update timer
                self.__t_elapsed = time.time()
                frame, metadata = stream.array, None
                # clear the stream in preparation
                # for the next frame
                self.__rawCapture.seek(0)
                self.__rawCapture.truncate()

            # apply colorspace if specified
            if self.color_space is not None:
                # apply colorspace to frames
                color_frame = None
                try:
                    color_frame = cv2.cvtColor(frame, self.color_space)
                except Exception as e:
                    # Catch if any error occurred
                    color_frame = None
                    self.color_space = None
                    self.__logging and logger.exception(str(e))
                    logger.warning("Assigned colorspace value is invalid. Discarding!")
                frame = color_frame if color_frame is not None else frame
            self.__latest = (frame, metadata)

        # terminate processes
        self.__terminate = True

    def __capture(self, wait: float | None = None) -> tuple:
        """
        Captures one `(frame, metadata)` pair from the same Picamera2 request.
        """
        request = self.__camera.capture_request(wait=wait or self.__failure_timeout)
        try:
            return request.make_array("main"), request.get_metadata()
        finally:
            request.release()

    @property
    def frame(self) -> NDArray | None:
        """Latest frame grabbed (Read-only)."""
        return self.__latest[0]

    @property
    def metadata(self) -> dict | None:
        """Latest frame's Picamera2 metadata, e.g. IMX500 `CnnOutputTensor` (Read-only). `None` on legacy picamera."""
        return self.__latest[1]

    def read(self, return_metadata: bool = False) -> NDArray | tuple | None:
        """
        Returns the latest frame grabbed by the extractor thread. Non-blocking: consecutive calls
        may return the same frame. Returns `None` once the API is stopped.

        Parameters:
            return_metadata (bool): also return the frame's metadata, as a `(frame, metadata)` pair from the same capture.

        **Returns:** A n-dimensional numpy array, or a `(frame, metadata)` tuple if `return_metadata=True`.
        """
        # check if there are any thread exceptions
        if self.__exceptions is not None:
            # clear frame
            self.__latest = (None, None)
            if isinstance(self.__exceptions, bool):
                # notify user about hardware failure
                raise SystemError(
                    "[PiGear:ERROR] :: Hardware failure occurred, Kindly reconnect Camera Module and restart your Pi!"
                )
            else:
                # re-raise error for debugging
                error_msg = "[PiGear:ERROR] :: Camera Module API failure occurred: {}".format(
                    self.__exceptions[1]
                )
                raise RuntimeError(error_msg).with_traceback(self.__exceptions[2])
        # return the frame
        return self.__latest if return_metadata else self.__latest[0]

    def stop(self) -> None:
        """
        Safely terminates the threads, and releases the camera (also when `start()` was never called).
        """
        # log termination
        self.__logging and logger.debug("Terminating PiGear Processes.")

        # make sure that the threads should be terminated
        self.__terminate = True

        # wait for threads; capture is bounded by the failure timeout
        for thread in (self.__timer, self.__thread):
            thread is not None and thread.join(timeout=self.__failure_timeout + 1.0)
        self.__timer = self.__thread = None

        # release camera resources exactly once, here
        if not self.__picamera2:
            self.__rawCapture.close()
        self.__camera.close()
        self.__latest = (None, None)
