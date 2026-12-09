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

# PiGear FAQs

&thinsp;

## What is PiGear API and what does it do?

**Answer:** PiGear is a specialized API similar to the [CamGear API](../gears/camgear/) but optimized for **Raspberry Pi Boards**, offering comprehensive **support for camera modules** _(e.g., OmniVision OV5647, Sony IMX219)_, along with **limited compatibility for USB cameras**. _For more info. see [PiGear doc ➶](../gears/pigear/)_

&thinsp;

## I'm only familiar with OpenCV, how to get started with PiGear API?

**Answer:** First, refer to the [Switching from OpenCV](../switch_from_cv/#switching-the-videocapture-apis) guide, then go through [PiGear documentation](../gears/pigear/). If you still have doubts, ask us on [Gitter ➶](https://gitter.im/vidgear/community) Community channel.

&thinsp;

## Why my camera module is not detected by PiGear?

**Answer:** Make sure to [complete Raspberry Pi Camera Hardware-specific settings](https://www.raspberrypi.com/documentation/accessories/camera.html#installing-a-raspberry-pi-camera) prior using PiGear API. Also, recheck/change your Camera Module's ribbon-cable and Camera Module itself, if it damaged or got broken somehow.

&thinsp;

## How to select camera index on Pi Compute IO board with two Cameras attached?

**Answer:** Refer [this Bonus Example ➶](../help/pigear_ex/#accessing-multiple-camera-through-its-index-in-pigear-api)

&thinsp;

## Why PiGear is throwing `SystemError`?

**Answer:** PiGear raises `SystemError` when no new frame arrives within [`HWFAILURE_TIMEOUT`](../gears/pigear/params/#b-user-defined-parameters) seconds. This usually means your Raspberry Pi CSI ribbon-cable is not connected properly to your Camera Module, or damaged, or even both. The timeout is never shorter than two frame intervals, so slow framerates _(long exposures, timelapses)_ don't trigger it.

&thinsp;

## How to assign various configurational settings for Camera Module with PiGear?

**Answer:** See [this usage example ➶](../gears/pigear/usage/#using-pigear-with-variable-camera-properties)

&thinsp;

## "Video output is too dark with PiGear", Why?

**Answer:** The camera configuration settings might be incorrect. Check [this usage example ➶](../gears/pigear/usage/#using-pigear-with-variable-camera-properties) and try tinkering parameters like `"controls": {"ExposureTime": ..., "AnalogueGain": ...}`, `"AeExposureMode"`, `"ExposureValue"` and `sensor` mode with the Picamera2 backend _(or `sensor_mode`, `shutter_speed`, and `exposure_mode` with the legacy Picamera backend)_. Additionally, if your `framerate` parameter value is too high, try lowering it.

&thinsp;


## How to dynamically adjust Raspberry Pi Camera Parameters at runtime with PiGear?

**Answer:** See [this Bonus Example ➶](../help/pigear_ex/#dynamically-adjusting-raspberry-pi-camera-parameters-at-runtime-in-pigear-api)

&thinsp;


## Is it possible to change output frames Pixel Format in PiGear API?

**Answer:** Yes it is possible with Picamera2 Backend. See [this Bonus Example ➶](../help/pigear_ex/#changing-output-pixel-format-in-pigear-api-with-picamera2-backend)

&thinsp;

## How to get per-frame metadata _(or AI Camera outputs)_ in PiGear API?

**Answer:** With Picamera2 Backend, use `read(return_metadata=True)` to get a `(frame, metadata)` tuple from the same capture. See [this Bonus Example ➶](../help/pigear_ex/#accessing-per-frame-metadata-in-pigear-api-with-picamera2-backend)

&thinsp;

## How to use Raspberry Pi AI Camera or AI Kit with PiGear API?

**Answer:** With Picamera2 Backend, the AI Camera _(IMX500)_ returns its network outputs in each frame's metadata, while the AI Kit/HAT+ _(Hailo)_ runs inference on the frames. See [AI Camera Bonus Examples ➶](../help/pigear_ex/#using-pigear-api-with-raspberry-pi-ai-camera-imx500) and [AI Kit Bonus Example ➶](../help/pigear_ex/#using-pigear-api-with-raspberry-pi-ai-kithat-hailo)

&thinsp;
