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
from enum import Enum

from .asw import ASWStabilizer
from .base import _StabilizerBase
from .kalman import KalmanStabilizer


class StabilizerMode(Enum):
    """
    Selects the video stabilization algorithm.

    | Value | Backend | Notes |
    |:-----:|:--------|:------|
    | `StabilizerMode.ASW` | Average Sliding-Window stabilizer | **Default** |
    | `StabilizerMode.KALMAN` | Zero-latency Kalman-filter stabilizer | Real-time, no frame buffering |
    """

    ASW = "asw"  # Average Sliding-Window (default)
    KALMAN = "kalman"  # zero-latency Kalman filter


def Stabilizer(
    mode: StabilizerMode = StabilizerMode.ASW,
    **kwargs: dict,
) -> _StabilizerBase:
    """
    Factory that returns a stabilizer instance for the requested `mode`.

    !!! tip "FFGear also provides its own stabilizer through FFmpeg"
        For video files, FFGear's `-stabilize` option stabilizes frames with FFmpeg's `vid.stab` filters while
        decoding. It reads the whole source first, so use this class for live sources.

    Parameters:
        mode (StabilizerMode): selects the stabilization algorithm.
            Defaults to `StabilizerMode.ASW`.
        **kwargs: forwarded to the selected backend's constructor (e.g.
            `smoothing_radius` for ASW; `process_noise`, `measurement_noise`
            for KALMAN; `border_type`, `border_size`, `crop_n_zoom`, `logging`
            for both).

    Returns:
        An instance of the chosen stabilizer (subclass of `_StabilizerBase`).
    """
    if not isinstance(mode, StabilizerMode):
        raise TypeError(
            "[Stabilizer:ERROR] :: `mode` must be a `StabilizerMode` enum member, got `{}`.".format(
                type(mode).__name__
            )
        )

    if mode is StabilizerMode.ASW:
        return ASWStabilizer(**kwargs)

    if mode is StabilizerMode.KALMAN:
        return KalmanStabilizer(**kwargs)

    raise ValueError("[Stabilizer:ERROR] :: Unsupported stabilizer mode `{}`.".format(mode))


__all__ = ["ASWStabilizer", "KalmanStabilizer", "Stabilizer", "StabilizerMode"]
