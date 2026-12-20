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

# Contains all the support functions/modules required by Vidgear Asyncio packages

# import the necessary packages
import logging as log
import os
import shutil
from importlib.resources import files

import cv2
import numpy as np
from numpy.typing import NDArray

# import helper packages
from ..helper import logger_handler

# define logger
logger = log.getLogger("Helper_Async")
logger.propagate = False
logger.addHandler(logger_handler())
logger.setLevel(log.DEBUG)


def create_blank_frame(frame: NDArray = None, text: str = "", logging: bool = False) -> NDArray:
    """
    Create blank frames of given frame size with text

    Parameters:
        frame (numpy.ndarray): inputs numpy array(frame).
        text (str): Text to be written on frame.

    **Returns:**  A reduced numpy ndarray array.
    """
    # check if frame is valid
    if frame is None or not (isinstance(frame, np.ndarray)):
        raise ValueError("[Helper:ERROR] :: Input frame is invalid!")
    # grab the frame size
    height, width = frame.shape[:2]
    # create blank frame
    blank_frame = np.zeros(frame.shape, frame.dtype)
    # setup text
    if text and isinstance(text, str):
        if logging:
            logger.debug("Adding text: {}".format(text))
        # setup font
        font = cv2.FONT_HERSHEY_SCRIPT_COMPLEX
        # get boundary of this text
        fontScale = min(height, width) / (25 / 0.25)
        textsize = cv2.getTextSize(text, font, fontScale, 5)[0]
        # get coords based on boundary
        textX = (width - textsize[0]) // 2
        textY = (height + textsize[1]) // 2
        # put text
        cv2.putText(blank_frame, text, (textX, textY), font, fontScale, (125, 125, 125), 6)

    # return frame
    return blank_frame


async def reducer(
    frame: NDArray = None,
    percentage: int | float = 0,
    interpolation: int = cv2.INTER_LANCZOS4,
) -> NDArray:
    """
    Asynchronous method that reduces frame size by given percentage.

    Parameters:
        frame (numpy.ndarray): inputs numpy array(frame).
        percentage (int/float): inputs size-reduction percentage.
        interpolation (int): Change resize interpolation.

    **Returns:**  A reduced numpy ndarray array.
    """
    # check if frame is valid
    if frame is None:
        raise ValueError("[Helper:ERROR] :: Input frame cannot be NoneType!")

    # check if valid reduction percentage is given
    if not (percentage > 0 and percentage < 90):
        raise ValueError(
            "[Helper:ERROR] :: Given frame-size reduction percentage is invalid, Kindly refer docs."
        )

    if not (isinstance(interpolation, int)):
        raise ValueError("[Helper:ERROR] :: Given interpolation is invalid, Kindly refer docs.")

    # grab the frame size
    height, width = frame.shape[:2]

    # calculate the ratio of the width from percentage
    reduction = ((100 - percentage) / 100) * width
    ratio = reduction / float(width)
    # construct the dimensions
    dimensions = (int(reduction), int(height * ratio))

    # return the resized frame
    return cv2.resize(frame, dimensions, interpolation=interpolation)


async def h264_access_units(reader, chunk_size: int = 65536):
    """
    Asynchronous generator that splits a raw H.264 Annex-B byte-stream into complete access units (frames),
    so parameter sets (SPS/PPS), SEI and IDR slices travel together as one keyframe payload and multi-slice
    pictures are never split across payloads.

    Parameters:
        reader (asyncio.StreamReader): Annex-B byte-stream source (e.g. FFmpeg's stdout).
        chunk_size (int): bytes to read per iteration.

    **Yields:** Annex-B access unit as bytes.
    """
    start_code = b"\x00\x00\x01"
    buffer, unit, has_vcl = b"", [], False
    while True:
        data = await reader.read(chunk_size)
        buffer += data
        while buffer:
            # NAL ends where next start code begins (skip own start code + header byte)
            end = buffer.find(start_code, 4)
            if end < 0:
                if data:
                    break  # wait for more data
                end = len(buffer)  # EOF: flush tail
            elif buffer[end - 1] == 0:
                end -= 1  # keep 4-byte start code intact
            nal, buffer = buffer[:end], buffer[end:]
            header = nal.find(start_code) + 3
            if header < 3 or header >= len(nal):
                continue  # no NAL header
            nal_type = nal[header] & 0x1F
            is_vcl = nal_type in (1, 5)
            # new access unit starts on AUD/SEI/SPS/PPS, or on slice with `first_mb_in_slice == 0`
            # ponytail: AU end is only known when next AU starts (~1 frame latency), fine at >=15fps
            if has_vcl and (
                nal_type in (6, 7, 8, 9)
                or (is_vcl and len(nal) > header + 1 and nal[header + 1] & 0x80)
            ):
                yield b"".join(unit)
                unit, has_vcl = [], False
            unit.append(nal)
            has_vcl = has_vcl or is_vcl
        if not data:
            if unit:
                yield b"".join(unit)
            return


def generate_webdata(
    path: str,
    c_name: str = "webgear",
    overwrite_default: bool = False,
    logging: bool = False,
) -> str:
    """
    Auto-Generates, and Auto-validates default data for WebGear and WebGear_RTC APIs,
    by copying data-files bundled with vidgear package to given path.

    Parameters:
        path (string): path for generating data
        c_name (string): class name that is generating files
        overwrite_default (boolean): overwrite existing data or not?
        logging (bool): enables logging for its operations

    **Returns:** A valid data path as string.
    """
    # check if path corresponds to vidgear only
    if os.path.basename(path) != ".vidgear":
        path = os.path.join(path, ".vidgear")

    # parent directory, and its critical HTML templates & js static subdirs
    path = os.path.join(path, c_name)
    template_dir = os.path.join(path, "templates")
    js_static_dir = os.path.join(path, "static", "js")

    # WebGear additionally needs its H.264 WebCodecs decoder worker
    js_files = ["custom.js", "videoFrameDecoderWorker.js"] if c_name == "webgear" else ["custom.js"]

    # check if overwriting is enabled
    if (
        overwrite_default
        or not validate_webdata(template_dir, ["index.html", "404.html", "500.html"])
        or not validate_webdata(js_static_dir, js_files)
    ):
        # nothing to overwrite on a normal first run, so stay quiet
        if overwrite_default or os.path.isdir(path):
            logger.critical(
                "Overwriting existing {} data-files with bundled default data-files!".format(
                    c_name.capitalize()
                )
            )
        # copy default files bundled with vidgear, other files in `path` are left untouched
        logging and logger.info("Copying bundled default data-files to `{}`".format(path))
        # (`copyfile` skips permission bits, as read-only installs would make copies read-only too)
        shutil.copytree(
            files(__package__) / "webdata" / c_name,
            path,
            copy_function=shutil.copyfile,
            dirs_exist_ok=True,
        )
    else:
        # validate important data-files
        if logging:
            logger.debug("Found valid WebGear data-files successfully.")

    return path


def validate_webdata(path: str, files: list | None = None, logging: bool = False) -> bool:
    """
    Validates given list of data-files at given path.

    Parameters:
        path (string): path of data-files
        files (list): list of files to be validated
        logging (bool): enables logging for its operations

    **Returns:** A  boolean value, confirming whether tests passed, or not.
    """
    # check if valid path or directory empty
    if files is None:
        files = []
    if not (os.path.exists(path)) or not (os.listdir(path)):
        return False

    files_buffer = []
    # loop over files
    for file in os.listdir(path):
        if file in files:
            files_buffer.append(file)  # store them

    # return results
    if len(files_buffer) < len(files):
        if logging:
            logger.warning(
                "`{}` file(s) missing from data-files!".format(
                    " ,".join(list(set(files_buffer) ^ set(files)))
                )
            )
        return False
    else:
        return True
