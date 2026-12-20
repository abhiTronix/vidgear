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
import pathlib
import platform
import re
import subprocess as sp
import time
from collections import deque
from threading import Thread

import cv2
from numpy.typing import NDArray

# import helper packages
from .helper import (
    _pump_stderr,
    _stop_process,
    capPropId,
    check_gstreamer_support,
    check_WriteAccess,
    dict2Args,
    get_supported_pixfmts,
    get_supported_vencoders,
    get_valid_ffmpeg_path,
    is_valid_url,
    logcurr_vidgear_ver,
    logger_handler,
    run_ffmpeg,
)

# define logger
logger = log.getLogger("WriteGear")
logger.propagate = False
logger.addHandler(logger_handler())
logger.setLevel(log.DEBUG)

# chroma subsampling of stacked-plane YUV pixel formats, as (width, height) divisors
_CHROMA_DIVS = {
    "420": (2, 2),
    "422": (2, 1),
    "440": (1, 2),
    "411": (4, 1),
    "410": (4, 4),
    "nv12": (2, 2),
    "nv21": (2, 2),
    "nv16": (2, 1),
    "nv20": (2, 1),
    "p0": (2, 2),
    "p2": (2, 1),
}

# FFmpeg parameters (w/o stream specifier) WriteGear applies to the output, wherever they sit around `-i`.
# NOTE: ones also valid for inputs (`-f`, `-ac`, `-ar`, `-r`, `-s`, `-t`, `-ss`, `-acodec`, etc.) keep their position
_OUTPUT_ONLY_KEYS = frozenset(
    [
        "-vcodec",
        "-pix_fmt",
        "-crf",
        "-preset",
        "-tune",
        "-profile",
        "-level",
        "-b",
        "-minrate",
        "-maxrate",
        "-bufsize",
        "-qp",
        "-q",
        "-qscale",
        "-g",
        "-bf",
        "-keyint_min",
        "-sc_threshold",
        "-force_key_frames",
        "-x264-params",
        "-x264opts",
        "-x265-params",
        "-map",
        "-vf",
        "-af",
        "-filter",
        "-aspect",
        "-fps_mode",
        "-frames",
        "-vframes",
        "-shortest",
        "-movflags",
        "-metadata",
    ]
)


class WriteGear:
    """
    WriteGear handles various powerful Video-Writer Tools that provide us the freedom to do almost anything imaginable with multimedia data.

    WriteGear API provides a complete, flexible, and robust wrapper around FFmpeg, a leading multimedia framework. WriteGear can process real-time frames into a
    compressed video-file with any suitable specification (such as bitrate, codec, framerate, resolution, subtitles, etc.). It is powerful enough to perform complex tasks such as
    Live-Streaming (such as for Twitch) and Multiplexing Video-Audio with real-time frames in way fewer lines of code.

    Best of all, WriteGear grants users the complete freedom to play with any FFmpeg parameter with its exclusive Custom Commands function without relying on any
    third-party API.

    In addition to this, WriteGear also provides flexible access to OpenCV's VideoWriter API tools for video-frames encoding without compression.

    ??? tip "Modes of Operation"

        WriteGear primarily operates in following modes:

        * **Compression Mode**: In this mode, WriteGear utilizes powerful **FFmpeg** inbuilt encoders to encode multimedia files.
                                This mode provides us the ability to exploit almost any parameter available within FFmpeg, effortlessly and flexibly.

        * **Non-Compression Mode**: In this mode, WriteGear utilizes basic **OpenCV's inbuilt VideoWriter API** tools. This mode also supports all
                                    parameters manipulation available within VideoWriter API, but it lacks the ability to manipulate encoding parameters
                                    and other important features like video compression, audio encoding, etc.

    """

    def __init__(
        self,
        output: str = "",
        compression_mode: bool = True,
        custom_ffmpeg: str = "",
        logging: bool = False,
        **output_params: dict,
    ):
        """
        This constructor method initializes the object state and attributes of the WriteGear class.

        Parameters:
            output (str): sets the valid filename/path/URL for encoding.
            compression_mode (bool): selects the WriteGear's Primary Mode of Operation.
            custom_ffmpeg (str): assigns the location of custom path/directory for custom FFmpeg executables.
            logging (bool): enables/disables logging.
            output_params (dict): provides the flexibility to control supported internal parameters and FFmpeg properties.
        """
        # enable logging if specified
        self.__logging = logging if isinstance(logging, bool) else False

        # print current version
        logcurr_vidgear_ver(logging=self.__logging)

        # check if user not using depreciated `output_filename` parameter
        if "output_filename" in output_params:
            raise ValueError(
                "[WriteGear:ERROR] :: The `output_filename` parameter has been renamed to `output`. Refer Docs for more info."
            )

        # assign parameter values to class variables
        # enables compression if enabled
        self.__compression = compression_mode if isinstance(compression_mode, bool) else False
        # specifies if machine in-use is running Windows OS or not
        self.__os_windows = os.name == "nt"

        # initialize various important class variables
        self.__output_parameters = {}  # handles output parameters
        self.__inputheight = None  # handles input frames height
        self.__inputrows = None  # handles input frames rows (differs for stacked YUV planes)
        self.__inputwidth = None  # handles input frames width
        self.__inputchannels = None  # handles input frames channels
        self.__inputdtype = None  # handles input frames dtype
        self.__process = None  # handles Encoding class/process
        self.__ffmpeg = ""  # handles valid FFmpeg binaries location
        self.__initiate_process = True  # handles initiate one-time process for generating pipeline
        self.__ffmpeg_window_disabler_patch = (
            False  # handles disabling window for ffmpeg subprocess on Windows
        )
        self.__out_file = None  # handles output
        gstpipeline_mode = False  # handles GStreamer Pipeline Mode
        self.__stderr = None  # handles captured FFmpeg stderr tail
        self.__stderr_reader = None  # handles stderr reader thread
        self.returncode = None  # FFmpeg exit code (set on close)

        # handles output
        if not output:
            # raise error otherwise
            raise ValueError(
                "[WriteGear:ERROR] :: Kindly provide a valid `output` value. Refer Docs for more info."
            )
        else:
            # validate output is a system file/directory
            # and Whether WriteGear has the write rights
            # to specified file/directory or not
            abs_path = os.path.abspath(output)
            # URLs, devices and GStreamer pipelines are classified later
            is_url_or_device = (
                "://" in output
                or (platform.system() == "Linux" and pathlib.Path(output).is_char_device())
                or (not self.__compression and output_params.get("-gst_pipeline_mode") is True)
            )
            if not is_url_or_device and check_WriteAccess(
                os.path.dirname(abs_path),
                is_windows=self.__os_windows,
                logging=self.__logging,
            ):
                # check if given path is directory
                if os.path.isdir(abs_path):
                    # then, auto-assign valid name and adds it to path
                    abs_path = os.path.join(
                        abs_path,
                        "VidGear-{}.mp4".format(time.strftime("%Y%m%d-%H%M%S")),
                    )
                # assign output file absolute
                # path to class variable if valid
                self.__out_file = abs_path
            elif not is_url_or_device:
                # log note otherwise
                logger.info("`{}` isn't a valid system path or directory. Skipped!".format(output))

        # cleans and reformat output parameters
        self.__output_parameters = {
            str(k).strip(): (v.strip() if isinstance(v, str) else v)
            for k, v in output_params.items()
        }
        # log it if specified
        self.__logging and logger.debug("Output Parameters: `{}`".format(self.__output_parameters))

        # handles FFmpeg binaries validity
        # in Compression mode
        if self.__compression:
            # log it if specified
            self.__logging and logger.debug(
                "Compression Mode is enabled therefore checking for valid FFmpeg executable."
            )

            # FFmpeg is no longer auto-downloaded on Windows
            if self.__output_parameters.pop("-ffmpeg_download_path", ""):
                logger.warning(
                    "`-ffmpeg_download_path` is deprecated and ignored since v0.4.0, as FFmpeg is no longer auto-downloaded on Windows. Install FFmpeg on system `PATH`, or use `custom_ffmpeg` parameter instead!"
                )

            # handle user-defined output resolution (must be a tuple or list)
            # in Compression Mode only.
            self.__output_dimensions = self.__output_parameters.pop("-output_dimensions", None)
            # check if value is valid
            if not isinstance(self.__output_dimensions, (list, tuple)):
                # reset improper values
                self.__output_dimensions = None

            # handle user defined input framerate of encoding pipeline
            # in Compression Mode only.
            self.__inputframerate = self.__output_parameters.pop("-input_framerate", 0.0)
            # check if value is valid
            if not isinstance(self.__inputframerate, (float, int)):
                # reset improper values
                self.__inputframerate = 0.0
            else:
                # must be float
                self.__inputframerate = float(self.__inputframerate)

            # handle user-defined input frames pixel-format in Compression Mode only.
            self.__inputpixfmt = self.__output_parameters.pop("-input_pixfmt", None)
            # check if value is valid
            if not isinstance(self.__inputpixfmt, str):
                # reset improper values
                self.__inputpixfmt = None
            else:
                # must be exact
                self.__inputpixfmt = self.__inputpixfmt.strip()

            # handle user-defined FFmpeg command pre-headers(must be a list)
            # in Compression Mode only.
            self.__ffmpeg_preheaders = self.__output_parameters.pop("-ffpreheaders", [])
            # check if value is valid
            if not isinstance(self.__ffmpeg_preheaders, list):
                # reset improper values
                self.__ffmpeg_preheaders = []

            # forced-termination is gone: extra inputs now get `-shortest` instead
            if "-disable_force_termination" in self.__output_parameters:
                self.__output_parameters.pop("-disable_force_termination")
                logger.warning(
                    "`-disable_force_termination` is deprecated and has no effect, since WriteGear no longer force-terminates FFmpeg."
                )

            # FFmpeg's stderr tail is now always captured
            self.__output_parameters.pop("-capture_stderr", None)

            # handles disabling window for ffmpeg subprocess on Windows OS (only for Compression mode)
            # this patch prevents ffmpeg creation window from opening when building exe files
            ffmpeg_window_disabler_patch = self.__output_parameters.pop(
                "-disable_ffmpeg_window", None
            )
            # check if value is valid
            if ffmpeg_window_disabler_patch is None:
                pass
            elif not self.__os_windows or logging:
                logger.warning(
                    "Optional `-disable_ffmpeg_window` flag is only available on Windows OS with `logging=False`. Discarding!"
                )
            else:
                self.__ffmpeg_window_disabler_patch = ffmpeg_window_disabler_patch is True

            # validate the FFmpeg path/binaries and returns valid executable FFmpeg
            # location/path
            self.__ffmpeg = get_valid_ffmpeg_path(
                custom_ffmpeg,
                self.__os_windows,
                logging=self.__logging,
            )
            # check if valid executable FFmpeg location/path
            if self.__ffmpeg:
                # log it if found
                self.__logging and logger.debug(
                    "Found valid FFmpeg executable: `{}`.".format(self.__ffmpeg)
                )
            else:
                # otherwise disable Compression Mode
                # and switch to Non-compression mode
                logger.warning(
                    "Disabling Compression Mode since no valid FFmpeg executable found on this machine! Install FFmpeg on system `PATH`, or provide a valid custom FFmpeg binary path via `custom_ffmpeg` parameter. See: https://abhitronix.github.io/vidgear/latest/installation/ffmpeg_install/"
                )
                # compression mode disabled
                self.__compression = False
        else:
            # handle GStreamer Pipeline Mode (only for Non-compression mode)
            gst_value = self.__output_parameters.get("-gst_pipeline_mode", False)
            if gst_value is True:
                if not check_gstreamer_support(logging=logging):
                    raise RuntimeError(
                        "[WriteGear:ERROR] :: GStreamer Pipeline Mode requires OpenCV built with GStreamer support!"
                    )
                gstpipeline_mode = True
                self.__logging and logger.debug("GStreamer Pipeline Mode successfully activated!")
            elif gst_value is not False:
                # log improper values
                logger.warning(
                    "Invalid `-gst_pipeline_mode` value: `{}`. Discarding!".format(gst_value)
                )

        # handle output differently in Compression/Non-compression Modes
        if self.__compression and self.__ffmpeg:
            # check if output falls in exclusive cases
            if self.__out_file is None:
                if platform.system() == "Linux" and pathlib.Path(output).is_char_device():
                    # check whether output is a Linux video device path (such as `/dev/video0`)
                    self.__logging and logger.debug(
                        "Path:`{}` is a valid Linux Video Device path.".format(output)
                    )
                    self.__out_file = output
                elif is_valid_url(self.__ffmpeg, url=output, logging=self.__logging):
                    # check whether output is a valid URL instead
                    self.__logging and logger.debug(
                        "URL:`{}` is valid and successfully configured for streaming.".format(
                            output
                        )
                    )
                    self.__out_file = output
                else:
                    # raise error otherwise
                    raise ValueError(
                        "[WriteGear:ERROR] :: output value:`{}` is not supported in Compression Mode."
                        " It must be a path in an existing writable directory, a supported URL, or a device.".format(
                            output
                        )
                    )
            # log Compression is enabled
            self.__logging and logger.debug(
                "Compression Mode with FFmpeg backend is configured properly."
            )
        else:
            # raise error if not valid input
            if self.__out_file is None and not gstpipeline_mode:
                raise ValueError(
                    "[WriteGear:ERROR] :: output value:`{}` is not supported in Non-Compression Mode."
                    " It must be a path in an existing writable directory.".format(output)
                )

            # check if GStreamer Pipeline Mode is enabled
            if gstpipeline_mode:
                # enforce GStreamer backend
                self.__output_parameters["-backend"] = "CAP_GSTREAMER"
                # enforce original output value
                self.__out_file = output
                # log it
                self.__logging and logger.debug(
                    "Non-Compression Mode is successfully configured in GStreamer Pipeline Mode."
                )

            # log if Compression is disabled
            logger.critical("Compression Mode is disabled, Activating OpenCV built-in Writer!")

    def write(self, frame: NDArray, rgb_mode: bool = False) -> None:
        """
        Pipelines `ndarray` frames to respective API _(**FFmpeg** in Compression Mode & **OpenCV's VideoWriter API** in Non-Compression Mode)_.

        Parameters:
            frame (ndarray): a valid numpy frame
            rgb_mode (boolean): enable this flag to activate RGB mode _(i.e. specifies that incoming frames are of RGB format(instead of default BGR)_.

        """
        if frame is None:  # None-Type frames will be skipped
            return
        if self.__process is None and not self.__initiate_process:
            raise RuntimeError("[WriteGear:ERROR] :: Can't write, WriteGear is closed!")

        # get height, width, number of channels, and dtype of current frame
        height, width = frame.shape[:2]
        channels = frame.shape[-1] if frame.ndim == 3 else 1
        dtype = frame.dtype

        # assign values to class variables on first run
        if self.__initiate_process:
            # anything else gets written as garbage
            if dtype.kind != "u" or dtype.itemsize > 2:
                raise ValueError(
                    "[WriteGear:ERROR] :: Frames must be `uint8` or `uint16`, not `{}`. Convert them first,"
                    " e.g. `(frame * 255).astype(np.uint8)`.".format(dtype)
                )
            self.__inputheight = self.__inputrows = height
            self.__inputwidth = width
            self.__inputchannels = channels
            self.__inputdtype = dtype
            self.__logging and logger.debug(
                "InputFrame => Height:{} Width:{} Channels:{} Datatype:{}".format(
                    self.__inputheight,
                    self.__inputwidth,
                    self.__inputchannels,
                    self.__inputdtype,
                )
            )

        # validate frame size
        if height != self.__inputrows or width != self.__inputwidth:
            raise ValueError("[WriteGear:ERROR] :: All video-frames must have same size!")
        # validate number of channels in frame
        if channels != self.__inputchannels:
            raise ValueError(
                "[WriteGear:ERROR] :: All video-frames must have same number of channels!"
            )
        # validate frame datatype
        if dtype != self.__inputdtype:
            raise ValueError("[WriteGear:ERROR] :: All video-frames must have same datatype!")

        # checks if compression mode is enabled
        if self.__compression:
            # initiate FFmpeg process on first run
            if self.__initiate_process:
                # start pre-processing of FFmpeg parameters, and initiate process
                self.__PreprocessFFParams(channels, dtype=dtype, rgb=rgb_mode)
            try:
                # try writing the frame bytes to the subprocess pipeline
                self.__process.stdin.write(frame.tobytes())
            except OSError as e:
                # let the reader drain FFmpeg's last words
                self.__stderr_reader.join(1.0)
                raise ValueError(
                    "[WriteGear:ERROR] :: FFmpeg pipe broke (returncode: {}), likely wrong `output_params`"
                    " or output. FFmpeg's last words:\n{}".format(
                        self.__process.poll(), "\n".join(self.stderr_tail)
                    )
                ) from e
        else:
            # otherwise initiate OpenCV's VideoWriter Class process
            if self.__initiate_process:
                # start VideoWriter Class process
                self.__start_CVProcess()
                # log one-time OpenCV warning
                self.__logging and logger.info(
                    "RGBA and 16-bit grayscale video frames are not supported by OpenCV yet. Kindly switch on `compression_mode` to use them!"
                )
            # write frame directly to
            # VideoWriter Class process
            self.__process.write(frame)

    def __PreprocessFFParams(self, channels, dtype=None, rgb=False):
        """
        Internal method that pre-processes FFmpeg Parameters before beginning to pipeline frames.

        Parameters:
            channels (int): Number of channels in input frame.
            dtype (str): Datatype of input frame.
            rgb (boolean): Whether to activate `RGB mode`?
        """
        # turn off initiate flag
        self.__initiate_process = False
        pixfmts = get_supported_pixfmts(self.__ffmpeg)
        bpp = pixfmts.get(self.__inputpixfmt)
        # sample depth from pixfmt name (e.g. `9` for `yuv420p9le`, `10` for `p010le`), else 8-bit
        depth = re.search(r"([1-9]\d?)[lb]e$", str(self.__inputpixfmt))
        depth = 10 if str(self.__inputpixfmt).startswith("nv20") else int(depth[1]) if depth else 8
        # samples per pixel in eighths, rounded as `-pix_fmts` floors bpp (13 for `yuv420p9le`)
        spp8 = round((bpp or 0) * 8 / depth)
        padding = 1  # stored bits per sample over real depth, as `-pix_fmts` bpp excludes padding
        # 2D planar/semi-planar YUV frames stack their planes as rows (e.g. `(H*1.5, W)` for
        # 4:2:0, deffcode's `-enforce_cv_patch` layout), so derive the real height from them
        if (
            spp8
            and channels == 1
            and dtype.itemsize == -(-depth // 8)
            and self.__inputpixfmt.startswith(("yuv", "nv", "p0", "p2", "p4"))
            and (self.__inputheight * 8) % spp8 == 0
        ):
            self.__inputheight = self.__inputheight * 8 // spp8
            padding = dtype.itemsize * 8 / depth
            # FFmpeg rounds odd chroma plane sizes up, so stacked planes only line up when
            # frame size divides by the chroma subsampling (e.g. even width for 4:2:0)
            key = re.search(r"4[124][0-4](?=p)|^nv\d\d|^p\d", self.__inputpixfmt)
            wdiv, hdiv = _CHROMA_DIVS.get(key[0], (1, 1)) if key else (1, 1)
            if self.__inputwidth % wdiv or self.__inputheight % hdiv:
                raise ValueError(
                    "[WriteGear:ERROR] :: Frames ({}x{}) don't match `-input_pixfmt` `{}`, which needs width divisible by {} and height by {}!".format(
                        self.__inputwidth, self.__inputheight, self.__inputpixfmt, wdiv, hdiv
                    )
                )
        # input size is always the real frame size (`-output_dimensions` scales on output)
        input_parameters = {"-s": "{}x{}".format(self.__inputwidth, self.__inputheight)}

        # handles user-defined and auto-assigned input pixel-formats
        if self.__inputpixfmt in pixfmts:
            # frame bytes must match the declared pixel-format, else FFmpeg mis-slices the pipe
            # ponytail: 10% tolerance absorbs chroma rounding on odd sizes; real mismatches are >= 25%
            pixels = self.__inputwidth * self.__inputheight
            frame_bits = self.__inputwidth * self.__inputrows * channels * dtype.itemsize * 8
            expected_bits = pixels * pixfmts[self.__inputpixfmt] * padding
            if expected_bits and abs(frame_bits - expected_bits) > expected_bits / 10:
                raise ValueError(
                    "[WriteGear:ERROR] :: Frames ({} channels, {}) don't match `-input_pixfmt` `{}`!".format(
                        channels, dtype, self.__inputpixfmt
                    )
                )
            # assign directly if valid
            input_parameters["-pix_fmt"] = self.__inputpixfmt
        else:
            self.__inputpixfmt is None or logger.warning(
                "Provided FFmpeg doesn't support `{}` pixel-format. Auto-deriving it from frames instead!".format(
                    self.__inputpixfmt
                )
            )
            # handles pix_fmt based on channels and dtype(HACK)
            if dtype.kind == "u" and dtype.itemsize == 2:
                # handle pix_fmt for frames with higher than 8-bit depth
                pix_fmt = None
                if channels == 1:
                    pix_fmt = "gray16"
                elif channels == 2:
                    pix_fmt = "ya16"
                elif channels == 3:
                    pix_fmt = "rgb48" if rgb else "bgr48"
                elif channels == 4:
                    pix_fmt = "rgba64" if rgb else "bgra64"
                else:
                    # raise error otherwise
                    raise ValueError(
                        "[WriteGear:ERROR] :: Frames with channels outside range 1-to-4 are not supported!"
                    )
                # Add endianness suffix (w.r.t byte-order)
                input_parameters["-pix_fmt"] = pix_fmt + ("be" if dtype.byteorder == ">" else "le")
            else:
                # handle pix_fmt for frames with exactly 8-bit depth(`uint8`)
                if channels == 1:
                    input_parameters["-pix_fmt"] = "gray"
                elif channels == 2:
                    input_parameters["-pix_fmt"] = "ya8"
                elif channels == 3:
                    input_parameters["-pix_fmt"] = "rgb24" if rgb else "bgr24"
                elif channels == 4:
                    input_parameters["-pix_fmt"] = "rgba" if rgb else "bgra"
                else:
                    # raise error otherwise
                    raise ValueError(
                        "[WriteGear:ERROR] :: Frames with channels outside range 1-to-4 are not supported!"
                    )

        # handles user-defined output video framerate
        if self.__inputframerate > 0.0:
            # assign input framerate if valid
            self.__logging and logger.debug(
                "Setting Input framerate: {}".format(self.__inputframerate)
            )
            input_parameters["-framerate"] = str(self.__inputframerate)

        # initiate FFmpeg process
        self.__start_FFProcess(
            input_params=input_parameters, output_params=self.__output_parameters
        )

    def __start_FFProcess(self, input_params, output_params):
        """
        An Internal method that launches FFmpeg subprocess pipeline in Compression Mode
        for pipelining frames to `stdin`.

        Parameters:
            input_params (dict): Input FFmpeg parameters
            output_params (dict): Output FFmpeg parameters
        """
        # convert input parameters to argument list
        input_parameters = dict2Args(input_params)

        # handle output video encoder.
        # get list of supported video-encoders
        supported_vcodecs = get_supported_vencoders(self.__ffmpeg)
        # dynamically select default encoder
        default_vcodec = next(
            (
                vcodec
                for vcodec in ["libx264", "libx265", "libxvid", "mpeg4"]
                if vcodec in supported_vcodecs
            ),
            "unknown",
        )
        # extract any user-defined encoder
        for alias in ("-codec:v", "-c:v"):
            if alias in output_params:
                # assign it to the pipeline
                output_params["-vcodec"] = output_params.pop(alias)
        if "-vcodec" not in output_params:
            # auto-assign default video-encoder (if not assigned by user).
            output_params["-vcodec"] = default_vcodec
        vcodec = output_params["-vcodec"]
        # check if user wants to discard `-vcodec` parameter entirely
        # (e.g. for GIF output, let FFmpeg auto-select best video encoder)
        if vcodec is None:
            output_params.pop("-vcodec", None)
            logger.critical(
                "Discarding `-vcodec` parameter from FFmpeg pipeline. FFmpeg will auto-select best video encoder for the given output."
            )
        elif vcodec != "copy" and vcodec not in supported_vcodecs:
            raise ValueError(
                "[WriteGear:ERROR] :: Provided FFmpeg doesn't support `{}` video-encoder! Use one listed by"
                " `ffmpeg -encoders`, or `copy`.".format(vcodec)
            )
        # assign optimizations based on selected video encoder(if any)
        elif vcodec in ["libx265", "libx264"]:
            output_params.setdefault("-crf", "18")
            output_params.setdefault("-preset", "fast")
        elif vcodec in ["libxvid", "mpeg4"]:
            output_params.setdefault("-qscale:v", "3")

        # handle output dimensions
        width, height = self.__output_dimensions or (
            self.__inputwidth,
            self.__inputheight,
        )
        # default to widely playable 4:2:0 (x264/x265 otherwise keep 4:4:4 from RGB input)
        if (
            vcodec in ["libx265", "libx264"]
            and "-pix_fmt" not in output_params
            and self.__inputdtype.itemsize == 1
        ):
            output_params["-pix_fmt"] = "yuv420p"
            # 4:2:0 needs even dimensions (skipped if user filters may change them)
            if (width | height) & 1 and not any(
                k in output_params for k in ["-vf", "-filter:v", "-filter_complex", "-lavfi"]
            ):
                if self.__output_dimensions:
                    width, height = width + (width & 1), height + (height & 1)
                else:
                    output_params["-vf"] = "pad=ceil(iw/2)*2:ceil(ih/2)*2"
        if self.__output_dimensions:
            output_params.setdefault("-s", "{}x{}".format(width, height))

        # FFmpeg applies anything above an extra `-i` to that input, so move output-only keys below it
        keys = list(output_params)
        last_input = max(
            (
                i
                for i, (k, v) in enumerate(output_params.items())
                if k == "-i" or (k == "-clones" and isinstance(v, list) and "-i" in v)
            ),
            default=0,
        )
        for key in keys[:last_input]:
            if key.split(":")[0] in _OUTPUT_ONLY_KEYS:
                self.__logging and logger.debug(
                    "Moving output parameter `{}` after the extra input.".format(key)
                )
                output_params[key] = output_params.pop(key)

        # convert output parameters to argument list
        output_parameters = dict2Args(output_params)

        # handle extra inputs (from output params, `-clones`, or pre-headers)
        pipe_index = self.__ffmpeg_preheaders.count("-i")
        inputs = pipe_index + 1 + output_parameters.count("-i")
        if inputs > 1:
            auto_map = not any(
                k in output_parameters for k in ["-map", "-filter_complex", "-lavfi"]
            )
            # keep piped video (extra inputs only add audio), unless user maps streams
            if auto_map:
                output_parameters += ["-map", "{}:v:0".format(pipe_index)]
                for i in range(inputs):
                    i != pipe_index and output_parameters.extend(["-map", "{}:a?".format(i)])
            # copied audio can't be padded, and `-shortest` would then cut the video
            if "copy" not in [output_params.get(k) for k in ["-acodec", "-c:a", "-codec:a"]]:
                # pad shorter audio with silence, so `-shortest` keeps every frame
                if auto_map and not any(k in output_parameters for k in ["-af", "-filter:a"]):
                    output_parameters += ["-af", "apad"]
                # end with piped video, since extra inputs may be infinite
                "-shortest" in output_parameters or output_parameters.append("-shortest")

        # format FFmpeg command
        cmd = [
            self.__ffmpeg,
            "-y",
            *self.__ffmpeg_preheaders,
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            *input_parameters,
            "-i",
            "-",
            *output_parameters,
            self.__out_file,
        ]
        # Launch the process with FFmpeg command
        self.__logging and logger.debug("Executing FFmpeg command: `{}`".format(" ".join(cmd)))
        # capture stderr tail (mirrored to console in logging mode)
        self.__stderr = deque(maxlen=50)
        self.__process = sp.Popen(
            cmd,
            stdin=sp.PIPE,
            stdout=sp.DEVNULL,
            stderr=sp.PIPE,
            creationflags=(  # this prevents ffmpeg creation window from opening when building exe files on Windows
                sp.CREATE_NO_WINDOW if self.__ffmpeg_window_disabler_patch else 0
            ),
        )
        self.__stderr_reader = Thread(
            target=_pump_stderr,
            args=(self.__process.stderr, self.__stderr, self.__logging),
            daemon=True,
        )
        self.__stderr_reader.start()

    def __enter__(self):
        """
        Handles entry with the `with` statement. See [PEP343 -- The 'with' statement'](https://peps.python.org/pep-0343/).

        **Returns:** Returns a reference to the WriteGear Class
        """
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """
        Handles exit with the `with` statement. See [PEP343 -- The 'with' statement'](https://peps.python.org/pep-0343/).
        """
        self.close()

    @property
    def stderr_tail(self) -> list[str]:
        """
        Last lines of FFmpeg's stderr _(Compression Mode only, else empty)_.
        """
        return list(self.__stderr or ())

    def execute_ffmpeg_cmd(
        self,
        command: list | None = None,
        check: bool = False,
        timeout: float | None = None,
    ) -> sp.CompletedProcess | None:
        """

        Executes user-defined FFmpeg Terminal command, formatted as a python list(in Compression Mode only).

        Parameters:
            command (list): inputs list data-type command.
            check (bool): raise `subprocess.CalledProcessError` _(with FFmpeg's stderr tail)_ on non-zero exit.
            timeout (float): seconds after which FFmpeg is stopped and `subprocess.TimeoutExpired` raised.

        **Returns:** A `subprocess.CompletedProcess` _(with `returncode` and FFmpeg's stderr tail as `stderr`)_, or `None` if command is empty.
        """
        # check if valid command
        if command is None or not (command):
            logger.warning("Input command is empty, Nothing to execute!")
            return None
        else:
            if not (isinstance(command, list)):
                raise ValueError(
                    "[WriteGear:ERROR] :: Invalid input command datatype! Kindly read docs."
                )

        # check if Compression Mode is enabled
        if not (self.__compression):
            # raise error otherwise
            raise RuntimeError(
                "[WriteGear:ERROR] :: Compression Mode is disabled, Kindly enable it to access this function."
            )

        # add configured FFmpeg path
        cmd = [self.__ffmpeg, *command]

        # log command in logging mode
        self.__logging and logger.debug("Executing FFmpeg command: `{}`".format(" ".join(cmd)))
        try:
            result = run_ffmpeg(
                cmd,
                timeout=timeout,
                echo=self.__logging,
                creationflags=(sp.CREATE_NO_WINDOW if self.__ffmpeg_window_disabler_patch else 0),
            )
        except OSError as e:
            # re-raise error
            raise ValueError(
                "BrokenPipeError caught, Wrong command passed to FFmpeg Pipe, Kindly Refer Docs!"
            ) from e
        if check and result.returncode:
            raise sp.CalledProcessError(result.returncode, cmd, stderr=result.stderr)
        return result

    def __start_CVProcess(self):
        """
        An Internal method that launches OpenCV VideoWriter process in Non-Compression
        Mode with given settings.
        """
        # turn off initiate flag
        self.__initiate_process = False

        # initialize essential variables
        FPS = 0
        BACKEND = ""
        FOURCC = 0
        PARAMS = []  # open-time `VIDEOWRITER_PROP_*` properties
        # OpenCV silently skips frames whose channels don't match `isColor`
        COLOR = self.__inputchannels != 1

        # pre-assign default parameters (if not assigned by user).
        if "-fourcc" not in self.__output_parameters:
            FOURCC = cv2.VideoWriter_fourcc(*"MJPG")
        if "-fps" not in self.__output_parameters:
            FPS = 25

        # auto-assign frame dimensions
        HEIGHT = self.__inputheight
        WIDTH = self.__inputwidth

        # assign dict parameter values to variables
        try:
            for key, value in self.__output_parameters.items():
                if key == "-fourcc":
                    FOURCC = cv2.VideoWriter_fourcc(*value)
                elif key == "-fps":
                    FPS = float(value)
                elif key == "-backend":
                    BACKEND = capPropId(value.upper())
                elif key == "-color" and isinstance(value, bool):
                    COLOR = value
                elif key.startswith("VIDEOWRITER_PROP_"):
                    property = capPropId(key)
                    property is not None and PARAMS.extend((property, int(value)))
        except Exception as e:
            # log and raise error if something is wrong
            self.__logging and logger.exception(str(e))
            raise ValueError(
                "[WriteGear:ERROR] :: Wrong Values passed to OpenCV Writer, Kindly Refer Docs!"
            )

        # log values for debugging
        self.__logging and logger.debug(
            "FILE_PATH: {}, FOURCC = {}, FPS = {}, WIDTH = {}, HEIGHT = {}, BACKEND = {}, PARAMS = {}".format(
                self.__out_file, FOURCC, FPS, WIDTH, HEIGHT, BACKEND, PARAMS
            )
        )
        # start OpenCV VideoWriter process (`cv2.CAP_ANY` if no/invalid backend)
        args = (self.__out_file, BACKEND or cv2.CAP_ANY, FOURCC, FPS, (WIDTH, HEIGHT))
        params = [cv2.VIDEOWRITER_PROP_IS_COLOR, int(COLOR)]
        self.__process = cv2.VideoWriter(*args, params + PARAMS)
        if PARAMS and not self.__process.isOpened():
            # a backend/encoder that doesn't support one of these refuses to open at all
            logger.warning(
                "`VIDEOWRITER_PROP_*` properties are not supported by this backend/codec. Discarding!"
            )
            self.__process = cv2.VideoWriter(*args, params)
        else:
            # some (e.g. `VIDEOWRITER_PROP_QUALITY`) are only applied by `set()` after opening
            for property, value in zip(PARAMS[::2], PARAMS[1::2], strict=True):
                self.__process.set(property, value)
        # check if OpenCV VideoWriter is opened successfully
        if not self.__process.isOpened():
            raise RuntimeError("[WriteGear:ERROR] :: Failed to initialize OpenCV Writer!")

    def close(self, timeout: float | None = None) -> None:
        """
        Safely terminates various WriteGear process.

        Parameters:
            timeout (float): seconds to wait for FFmpeg to finish, before stopping it forcefully _(Compression Mode only)_.
        """
        # log termination
        self.__logging and logger.debug("Terminating WriteGear Processes.")
        # no writes after close
        self.__initiate_process = False
        if self.__process is None:
            # return if no process initiated at first place
            return
        # handle termination separately
        if self.__compression:
            # close `stdin` (EOF lets FFmpeg finish encoding)
            try:
                self.__process.stdin.close()
            except OSError:
                pass  # FFmpeg already died, `write()` has reported it
            # wait if process is still processing
            try:
                self.__process.wait(timeout)
            except sp.TimeoutExpired:
                logger.warning(
                    "FFmpeg didn't exit within {}s. Stopping it forcefully!".format(timeout)
                )
                _stop_process(self.__process)
            self.__stderr_reader.join(1.0)
            self.returncode = self.__process.returncode
        else:
            # close it
            self.__process.release()
        # discard process
        self.__process = None
