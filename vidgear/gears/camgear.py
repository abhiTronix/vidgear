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
import queue
import time
from threading import Event, Thread
from typing import Any, Self

import cv2
from numpy.typing import NDArray

# import helper packages
from .helper import (
    capPropId,
    get_supported_resolution,
    import_dependency_safe,
    logcurr_vidgear_ver,
    logger_handler,
)
from .yt_backend import YT_backend

# define logger
logger = log.getLogger("CamGear")
logger.propagate = False
logger.addHandler(logger_handler())
logger.setLevel(log.DEBUG)

yt_dlp = import_dependency_safe("yt_dlp", error="silent")

# VideoCapture properties that only work when given at open time (`set()` returns False afterwards)
_OPEN_ONLY_PROPS = (
    "CAP_PROP_HW_ACCELERATION",
    "CAP_PROP_HW_DEVICE",
    "CAP_PROP_HW_ACCELERATION_USE_OPENCL",
    "CAP_PROP_OPEN_TIMEOUT_MSEC",
    "CAP_PROP_READ_TIMEOUT_MSEC",
    "CAP_PROP_N_THREADS",
    "CAP_PROP_VIDEO_STREAM",
    "CAP_PROP_AUDIO_STREAM",
    "CAP_PROP_IMAGE_SEQ_START",
)


# Type variable `T` representing class `CamGear`.

class CamGear:
    """
    CamGear supports a diverse range of video streams which can handle/control video stream almost any IP/USB Cameras, multimedia video file format (upto 4k tested),
    any network stream URL such as http(s), rtp, rtsp, rtmp, mms, etc. It also supports Gstreamer's RAW pipelines.

    CamGear API provides a flexible, high-level multi-threaded wrapper around OpenCV's VideoCapture API with direct access to almost all of its available parameters.
    It relies on Threaded Queue mode for threaded, error-free and synchronized frame handling.

    CamGear internally supports `yt_dlp` backend class for seamlessly pipelining live video-frames and metadata from various streaming services like YouTube, Dailymotion,
    Twitch, and [many more ➶](https://github.com/yt-dlp/yt-dlp/blob/master/supportedsites.md#supported-sites)
    """

    def __init__(
        self,
        source: Any = 0,
        stream_mode: bool = False,
        backend: int = 0,
        colorspace: str | None = None,
        logging: bool = False,
        time_delay: int = 0,
        **options: dict
    ):
        """
        This constructor method initializes the object state and attributes of the CamGear class.

        Parameters:
            source (based on input): defines the source for the input stream.
            stream_mode (bool): controls the exclusive **Stream Mode** for handling streaming URLs.
            backend (int): selects the backend for OpenCV's VideoCapture class.
            colorspace (str): selects the colorspace of the input stream.
            logging (bool): enables/disables logging.
            time_delay (int): time delay (in sec) before start reading the frames.
            options (dict): provides ability to alter Source Tweak Parameters.
        """
        # enable logging if specified
        self.__logging = logging if isinstance(logging, bool) else False

        # print current version
        logcurr_vidgear_ver(logging=self.__logging)

        # initialize global
        self.ytv_metadata = {}

        # check if Stream-Mode is ON (True)
        if stream_mode:
            # TODO: check GStreamer backend support
            # gst_support = check_gstreamer_support(logging=self.__logging)
            # handle special Stream Mode parameters
            stream_resolution = get_supported_resolution(
                options.pop("STREAM_RESOLUTION", "best"), logging=self.__logging
            )
            # handle Stream-Mode
            if yt_dlp is not None:
                # extract user-defined params
                yt_stream_params = options.pop("STREAM_PARAMS", {})
                if isinstance(yt_stream_params, dict):
                    yt_stream_params = {
                        str(k).strip(): v for k, v in yt_stream_params.items()
                    }
                else:
                    yt_stream_params = {}
                try:
                    # Validate source for Yt_dlp backend
                    logger.info(
                        "Verifying Streaming URL using yt-dlp backend. Please wait..."
                    )
                    # initialize YT_backend
                    ytbackend = YT_backend(
                        source_url=source, logging=self.__logging, **yt_stream_params
                    )
                    if ytbackend:
                        # save video metadata
                        self.ytv_metadata = ytbackend.meta_data
                        # handle live-streams
                        # Throw warning for livestreams
                        ytbackend.is_livestream and logger.warning(
                            "Livestream URL detected. It is strongly recommended to use the GStreamer backend (`backend=cv2.CAP_GSTREAMER`) with these URLs."
                        )
                        # check whether stream-resolution was specified and available
                        if stream_resolution not in ytbackend.streams:
                            logger.warning(
                                "Specified stream-resolution `{}` is not available. Reverting to `best`!".format(
                                    stream_resolution
                                )
                            )
                            # revert to best
                            stream_resolution = "best"
                        else:
                            self.__logging and logger.debug(
                                "Using `{}` resolution for streaming.".format(
                                    stream_resolution
                                )
                            )
                        # extract stream URL as source using stream-resolution
                        source = ytbackend.streams[stream_resolution]
                        # log progress
                        self.__logging and logger.debug(
                            "YouTube source ID: `{}`, Title: `{}`, Quality: `{}`".format(
                                self.ytv_metadata["id"],
                                self.ytv_metadata["title"],
                                stream_resolution,
                            )
                        )
                except Exception as e:
                    # raise error if something went wrong
                    raise ValueError(
                        "[CamGear:ERROR] :: Stream Mode is enabled but Input URL is invalid: {}".format(
                            e
                        )
                    ) from e
            else:
                # raise import errors
                import_dependency_safe("yt_dlp")

        # assigns special parameter to global variable and clear
        # Threaded Queue Mode
        self.__threaded_queue_mode = options.pop("THREADED_QUEUE_MODE", True)
        if not isinstance(self.__threaded_queue_mode, bool):
            # reset improper values
            self.__threaded_queue_mode = True
        # Thread Timeout
        self.__thread_timeout = options.pop("THREAD_TIMEOUT", None)
        if self.__thread_timeout and isinstance(self.__thread_timeout, (int, float)):
            # set values
            self.__thread_timeout = float(self.__thread_timeout)
        else:
            # defaults to no timeout (blocks until a frame is available)
            self.__thread_timeout = None

        self.__queue = None
        # initialize queue for video files only
        if self.__threaded_queue_mode and isinstance(source, str):
            # define queue and assign it to global var
            self.__queue = queue.Queue(maxsize=96)  # max bufferlen 96 to check overflow
            # log it
            self.__logging and logger.debug(
                "Enabling Threaded Queue Mode for the current video source!"
            )
        else:
            # otherwise disable it
            self.__threaded_queue_mode = False
            # log it
            self.__logging and logger.warning(
                "Threaded Queue Mode is disabled for the current video source!"
            )

        self.__thread_timeout and logger.info(
            "Setting Video-Thread Timeout to {}s.".format(self.__thread_timeout)
        )

        # stream variable initialization
        self.stream = None

        options = {str(k).strip(): v for k, v in options.items()}
        # open-time only properties must go to the VideoCapture constructor
        open_params = []
        for key in [k for k in options if k in _OPEN_ONLY_PROPS]:
            property, value = capPropId(key), options.pop(key)
            try:
                property is not None and open_params.extend((property, int(value)))
            except (TypeError, ValueError):
                logger.warning(
                    "`{}` with value `{}` is invalid. Discarding!".format(key, value)
                )

        # select backend (`cv2.CAP_ANY` if invalid)
        backend = backend if type(backend) is int else cv2.CAP_ANY
        backend and logger.info("Setting backend `{}` for this source.".format(backend))
        if open_params:
            self.stream = cv2.VideoCapture(source, backend, open_params)
            if not self.stream.isOpened():
                # a backend that doesn't support one of these refuses to open at all (e.g. MSMF)
                logger.warning(
                    "Open-time properties are not supported by this source/backend. Discarding!"
                )
                self.stream = cv2.VideoCapture(source, backend)
        else:
            self.stream = cv2.VideoCapture(source, backend)

        # initializing colorspace variable
        self.color_space = None

        # apply attributes to source if specified
        for key, value in options.items():
            property = capPropId(key) if key.startswith("CAP_PROP_") else None
            try:
                applied = property is not None and self.stream.set(property, value)
            except (TypeError, cv2.error):
                applied = False
            applied or logger.warning(
                "`{}` with value `{}` is not supported by this source/backend. Discarding!".format(
                    key, value
                )
            )

        # handle colorspace value
        if colorspace is not None:
            colorspace = colorspace.strip()
            if colorspace.startswith("COLOR_"):
                self.color_space = capPropId(colorspace)
            if self.color_space is None:
                logger.warning(
                    "`{}` is not a valid colorspace. Discarding!".format(colorspace)
                )
            else:
                self.__logging and logger.debug(
                    "Enabling `{}` colorspace for this video stream!".format(colorspace)
                )

        # initialize and assign frame-rate variable
        self.framerate = 0.0
        _fps = self.stream.get(cv2.CAP_PROP_FPS)
        if _fps > 1.0:
            self.framerate = _fps

        # applying time delay to warm-up webcam only if specified
        time_delay and isinstance(time_delay, (int, float)) and time.sleep(time_delay)

        # frame variable initialization
        (grabbed, self.frame) = self.stream.read()

        # check if valid stream
        if grabbed:
            # render colorspace if defined
            self.frame = self.__apply_colorspace(self.frame)

            # initialize and append to queue
            self.__threaded_queue_mode and self.__queue.put(self.frame)
        else:
            raise RuntimeError(
                "[CamGear:ERROR] :: Source is invalid, CamGear failed to initialize stream on this source!"
            )

        # thread initialization
        self.__thread = None

        # initialize termination flag event
        self.__terminate = Event()

        # initialize stream read flag event
        self.__stream_read = Event()

    def __apply_colorspace(self, frame: NDArray) -> NDArray:
        """
        Converts frame to the assigned colorspace, and discards that colorspace if it is invalid for this frame.
        """
        if self.color_space is None:
            return frame
        try:
            return cv2.cvtColor(frame, self.color_space)
        except Exception as e:
            # Catch if any error occurred
            self.color_space = None
            self.__logging and logger.exception(str(e))
            logger.warning("Assigned colorspace value is invalid. Discarding!")
            return frame

    def __enter__(self) -> Self:
        """
        Launches the internal *Threaded Frames Extractor* daemon on entering the `with` block.
        """
        return self.start()

    def __exit__(self, *_) -> None:
        """
        Safely terminates the API on leaving the `with` block.
        """
        self.stop()

    def start(self) -> Self:
        """
        Launches the internal *Threaded Frames Extractor* daemon.

        **Returns:** A reference to the CamGear class object.
        """

        self.__thread = Thread(target=self.__update, name="CamGear", args=())
        self.__thread.daemon = True
        self.__thread.start()
        return self

    def __update(self):
        """
        A **Threaded Frames Extractor**, that keep iterating frames from OpenCV's VideoCapture API to a internal monitored queue,
        until the thread is terminated, or frames runs out.
        """

        # keep iterating infinitely
        # until the thread is terminated
        # or frames runs out
        # if the thread indicator variable is set, stop the thread
        try:
            while not self.__terminate.is_set():
                # stream not read yet
                self.__stream_read.clear()

                # otherwise, read the next frame from the stream
                (grabbed, frame) = self.stream.read()

                # stream read completed
                self.__stream_read.set()

                # check for valid frame if received
                if not grabbed:
                    # no frames received, then safely exit
                    if self.__threaded_queue_mode:
                        if self.__queue.empty():
                            break
                        else:
                            continue
                    else:
                        break

                # apply colorspace to frames if valid
                self.frame = self.__apply_colorspace(frame)

                # append to queue
                self.__threaded_queue_mode and self.__queue.put(self.frame)
        except Exception as e:
            # an error from OpenCV must not leave `read()` blocked forever
            logger.exception(str(e))
            logger.critical("Failed to read frames from the source. Terminating!")
        finally:
            # signal queue we're done
            self.__threaded_queue_mode and self.__queue.put(None)
            self.__threaded_queue_mode = False

            # indicate immediate termination
            self.__terminate.set()
            self.__stream_read.set()

            # release resources
            self.stream.release()

    def read(self) -> NDArray | None:
        """
        Extracts frames synchronously from monitored queue, while maintaining a fixed-length frame buffer in the memory,
        and blocks the thread if the queue is full.

        **Returns:** A n-dimensional numpy array.
        """
        while self.__threaded_queue_mode and not self.__terminate.is_set():
            return self.__queue.get(timeout=self.__thread_timeout)
        # return current frame
        # only after stream is read
        return (
            self.frame
            if not self.__terminate.is_set()  # check if already terminated
            and self.__stream_read.wait(timeout=self.__thread_timeout)  # wait for it
            else None
        )

    def stop(self) -> None:
        """
        Safely terminates the thread, and release the multi-threaded resources.
        """
        self.__logging and logger.debug("Terminating processes.")
        # terminate Threaded queue mode separately
        self.__threaded_queue_mode = False

        # indicate that the thread
        # should be terminated immediately
        self.__stream_read.set()
        self.__terminate.set()

        # wait until stream resources are released (producer thread might be still grabbing frame)
        if self.__thread is not None:
            if self.__queue is not None:
                while not self.__queue.empty():
                    try:
                        self.__queue.get_nowait()
                    except queue.Empty:
                        continue
                    self.__queue.task_done()
            self.__thread.join()
        else:
            # thread never started, so nothing else releases the source
            self.stream.release()
