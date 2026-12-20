<!--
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
-->

# Stabilizer Class

<div class="container">
  <div class="video">
    <div class="embed-responsive embed-responsive-16by9">
      <div id="player_stab" class="embed-responsive-item"></div>
    </div>
  </div>
</div>
<p align="middle">VidGear's Stabilizer in Action<br><i>(Video Credits <a href="http://liushuaicheng.org/SIGGRAPH2013/database.html" title="opensourced video samples database">@SIGGRAPH2013</a>)</i></p>

!!! info "This video is transcoded with [**StreamGear API**](../streamgear/introduction/) and hosted on [GitHub Repository](https://github.com/abhiTronix/vidgear-docs-additionals) and served with [raw.githack.com](https://raw.githack.com)"



## Overview

> Stabilizer is an auxiliary class that enables Video Stabilization for vidgear with minimalistic latency, and at the expense of little to no additional computational requirements. 

The basic idea behind it is to track salient features between consecutive frames, accumulate their motion into a camera trajectory, smooth that trajectory, and warp each frame onto the smoothed path to cancel out perturbations. Two backends are available:

- **Average Sliding-Window (ASW)** _(default)_: smooths the trajectory with a box filter over a queue of `smoothing_radius` frames. Relies on **bounded fixed-size deques** with memory capped at `O(smoothing_radius)`, at the cost of `smoothing_radius` frames of latency.
- **Kalman** : smooths the trajectory online with a vectorized Kalman filter, so every frame is stabilized immediately — **zero latency**, no frame buffering, `O(1)` memory. Ideal for live streams.

!!! tip "For more detailed information on Stabilizer working, See [this blogpost ➶](https://learnopencv.com/video-stabilization-using-point-feature-matching-in-opencv/)"

!!! tip "FFGear also provides its own stabilizer through FFmpeg"

    FFGear's [`-stabilize`](../ffgear/usage/#using-ffgear-with-video-stabilization) option stabilizes frames while decoding, with FFmpeg's `vid.stab` filters:

    | | Stabilizer Class | FFGear's `-stabilize` |
    |:--|:--|:--|
    | **Sources** | Any, including live ones | Files with a known duration |
    | **Delay** | None _(Kalman)_ or `smoothing_radius` frames _(ASW)_ | Reads the whole source before the first frame |
    | **Backend** | Any, or standalone with OpenCV | FFGear only |
    | **Requires** | OpenCV | `deffcode>=0.3.3` and FFmpeg with `libvidstab` |

    Use one of them, not both, or frames are stabilized twice.

???+ alert "Architecture changes in `v0.3.5`"

    Starting with `v0.3.5`, the Stabilizer module follows a flexible, plugin-style design. Different stabilization methods can plug into a shared foundation for easier extensibility and future improvements.

    The `Stabilizer` interface automatically selects the appropriate backend based on the [`mode`](params/#mode) parameter, keeping usage simple and consistent.

    **Available modes**:

    | Mode | Backend | Status |
    |:----:|:--------|:-------|
    | `StabilizerMode.ASW` | [`ASWStabilizer`](../../bonus/reference/stabilizer/#vidgear.gears.stabilizer.ASWStabilizer) — Average Sliding-Window | **Default** |
    | `StabilizerMode.KALMAN` | [`KalmanStabilizer`](../../bonus/reference/stabilizer/#vidgear.gears.stabilizer.KalmanStabilizer) — Zero-latency Kalman filter | Real-time |

    !!! success "The public `Stabilizer` API remains unchanged, so existing code continues to work as before while automatically using the default ASW backend."

&thinsp; 

## Features

- [x] _Real-time stabilization with low latency and no extra resources._

- [x] _Zero-latency Kalman backend for live streams._

- [x] _Works exceptionally well with low-frequency jitter._

- [x] _Integrated with [VideoGear](usage/#using-videogear-with-stabilizer-backend), therefore, can be applied to any incoming stream._

- [x] _Also seamlessly works standalone._


&thinsp;


!!! danger "Important" 

	- The stabilizer may not perform well against High-frequency jitter in video. Use at your own risk!

	- :warning: The stabilizer might be slower for High-Quality videos-frames.

	- It is advised to enable logging on the first run for easily identifying any runtime errors.

&thinsp; 

## Usage Examples

<div>
<a href="usage/">See here 🚀</a>
</div>

!!! example "After going through Stabilizer Class Usage Examples, Checkout more of its advanced configurations [here ➶](../../help/stabilizer_ex/)"


## Parameters

<div>
<a href="params/">See here 🚀</a>
</div>

## References

<div>
<a href="../../bonus/reference/stabilizer/">See here 🚀</a>
</div>


## FAQs

<div>
<a href="../../help/stabilizer_faqs/">See here 🚀</a>
</div>  

&thinsp; 