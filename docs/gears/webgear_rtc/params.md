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

# WebGear_RTC API Parameters 

!!! cite "WebGear_RTC provides a special internal wrapper around [VideoGear](../videogear/), which itself provides internal access to [CamGear](../camgear/), [PiGear](../pigear/), and [FFGear](../ffgear/) APIs and their parameters."

&thinsp;

## **`api`**

This parameter selects the underlying capture backend for WebGear_RTC using the [`Backend`](../../bonus/reference/helper/#vidgear.gears.helper.Backend) enum.

**Data-Type:** [`Backend`](../../bonus/reference/helper/#vidgear.gears.helper.Backend) enum

**Default Value:** `Backend.CAMGEAR`

**Accepted Values:**

| Value | Underlying Gear | Description |
|:-----:|:---------------:|:------------|
| `Backend.CAMGEAR` | [CamGear](../camgear/) | Multi-threaded OpenCV-backed capture for webcams, files, and network/streaming URLs |
| `Backend.PIGEAR` | [PiGear](../pigear/) | Raspberry Pi camera module capture via picamera2/picamera |
| `Backend.FFGEAR` | [FFGear](../ffgear/) | FFmpeg-powered hardware-accelerated decoding with filtergraph support |

**Usage:**

```python
from vidgear.gears.asyncio import WebGear_RTC
from vidgear.gears.helper import Backend

WebGear_RTC(source="foo.mp4", api=Backend.CAMGEAR)  # default — CamGear backend
WebGear_RTC(api=Backend.PIGEAR)                      # PiGear backend
WebGear_RTC(source="foo.mp4", api=Backend.FFGEAR)    # FFGear backend
```

!!! failure "WebGear_RTC will raise `TypeError` if `api` is not a valid `Backend` enum member."

&nbsp;

## **`enablePiCamera`** _(Deprecated)_

!!! danger "**Deprecated since v0.3.5** — use [`api=Backend.PIGEAR`](#api) instead. This parameter will be removed in a future release."

This parameter previously provided direct access to [PiGear](../pigear/) or [CamGear](../camgear/) APIs respectively. If `True`, the PiGear API was accessed; if `False`, the CamGear API was accessed.

**Data-Type:** Boolean

**Default Value:** `None`

**Migration:**

```python
# Old (deprecated)
WebGear_RTC(enablePiCamera=True)

# New
from vidgear.gears.helper import Backend
WebGear_RTC(api=Backend.PIGEAR)
```

&nbsp; 


## **`options`** 

This parameter can be used to pass user-defined parameter to WebGear_RTC API by formatting them as this parameter's attribute. 

**Data-Type:** Dictionary

**Default Value:** Its default value is `{}` 


### WebGear_RTC Specific attributes

* **`custom_stream`** _(class)_ : Can be used to easily define your own Custom Streaming Class with suitable custom source(such as OpenCV) that you want to use to transform your frames before sending them onto the browser. 

    !!! danger "Make sure your Custom Streaming Class at-least implements `read()` and `stop()` methods, otherwise WebGear_RTC will throw ValueError!"

    ??? new "New in v0.2.4" 
        This attribute was added in `v0.2.4`.

    ??? tip "Using Vidgear's VideoCapture APIs instead of OpenCV"
        You can directly replace Custom Streaming Class with any [VideoCapture APIs](../#a-videocapture-gears). These APIs implements `read()` and `stop()` methods by-default, so they're also supported out-of-the-box. 

        See this [example ➶](../../help/screengear_ex/#using-screengear-with-webgear_rtc) for more information.

    !!! example "Its complete usage example is given [here ➶](advanced/#using-webgear_rtc-with-a-custom-sourceopencv)."

    ```python
    # set CamGear as custom streaming class with adequate parameters
    options = {"custom_stream": CamGear(source="foo.mp4", logging=True)}
    # assign it
    WebGear_RTC(logging=True, **options)
    ```


* **`custom_data_location`** _(string)_ : Can be used to change/alter [*default location*](./#default-location) path to somewhere else. Its usage is as follows:

    ```python
    # set default location to '/home/foo/foo1'
    options = {"custom_data_location": "/home/foo/foo1"}
    # assign it
    WebGear_RTC(logging=True, **options)
    ```

* **`overwrite_default_files`** _(boolean)_ : Can be used to force trigger the [Auto-generation process](./#auto-generation-process) to overwrite existing data-files. Its usage is as follows:

    !!! danger "Remember only [bundled default files](./#auto-generation-process) will be overwritten in this process, and any other file/folder will NOT be affected/overwritten."

    ```python
    # force trigger the Auto-generation process
    options = {"overwrite_default_files": True}
    # assign it
    WebGear_RTC(logging=True, **options)
    ```

* **`frame_size_reduction`** _(int/float)_ : This attribute controls the size reduction _(in percentage)_ of the frame to be streamed on Server and it has the  most significant effect on performance. The value defaults to `20`, and must be lower than `90` _(higher values are faster, with max compression and barely visible frame-size)_ and no lower than `0` _(slowest, no compression, Original frame-size)_. Its recommended value is between `40-60`. Its usage is as follows:

    !!! info "Since `v0.3.7`, WebGear_RTC crops any odd width/height _(e.g. `339x254` from a reduction, or odd-sized sources)_ by one pixel to even dimensions, as H.264 encoders & decoders need them."

    ```python
    # frame-size will be reduced by 50%
    options = {"frame_size_reduction": 50} 
    # assign it
    WebGear_RTC(logging=True, **options)
    ```

* **`enable_live_broadcast`** _(boolean)_ : Can be used to turn WebGear_RTC into a never-ending live broadcast, by enforcing `enable_infinite_frames`, so the stream keeps running _(with "No Input" frames)_ even when the source disconnects, and newly joining peers always get a stream. Its default value is `False`. Its usage is as follows:

    !!! note "`enable_infinite_frames` is enforced by default when this attribute is enabled(`True`)."

    !!! info "Since `v0.3.7`, every peer connection _(with or without this attribute)_ gets every frame through aiortc's `MediaRelay`, so multiple browser tabs/clients work in both modes. Previously, without this attribute, multiple consumers silently split frames among themselves."

    !!! tip "For accessing WebGear_RTC on different Client Devices on the network, use `"0.0.0.0"` as host value instead of `"localhost"` on Host Machine. More information can be found [here ➶](../../help/webgear_rtc_faqs/#is-it-possible-to-stream-on-a-different-device-on-the-network-with-webgear_rtc)"

    ??? new "New in v0.2.2" 
        `enable_live_broadcast` attribute was added in `v0.2.2`.

    ```python
    # enable live boadcast to multiple consumers.
    options = {"enable_live_broadcast": True}
    # assign it
    WebGear_RTC(logging=True, **options)
    ```

    !!! example "Its complete usage example is given [here ➶](advanced/#using-webgear_rtc-as-real-time-broadcaster)."


* **`enable_infinite_frames`** _(boolean)_ : Can be used to continue streaming _(instead of terminating immediately)_ with emulated blank frames with text "No Input", whenever the input source disconnects. Its default value is `False`. Its usage is as follows:


    !!! warning "`enable_infinite_frames` is always enabled when `enable_live_broadcast` attribute is enabled(`True`)."

    !!! note "When stream ends without this attribute, WebGear_RTC refuses new peer connections with HTTP `503` _(Default Theme shows `ended` status)_. Restart the app to stream again."

    ??? new "New in v0.2.1" 
        `enable_infinite_frames` attribute was added in `v0.2.1`.

    ```python
    # emulate infinite frames
    options = {"enable_infinite_frames": True}
    # assign it
    WebGear_RTC(logging=True, **options)
    ```

* **`codec`** _(string)_ : Can be used to force the video codec negotiated with every peer. Accepted values are `"VP8"` and `"H264"` _(case-insensitive)_, these being the only video codecs supported by aiortc. By default, the codec is negotiated by the browser's preference _(usually VP8 on Chrome/Firefox, H.264 on Safari)_. Its usage is as follows:

    !!! warning "Peers that don't support the forced codec _(e.g. some Chromium builds without H.264)_ will be rejected with HTTP `400`."

    !!! info "aiortc encodes H.264 at `0.5-3 Mbps` and VP8 at `0.25-1.5 Mbps`, adapted by REMB feedback. These bitrate ranges aren't configurable via WebGear_RTC."

    ??? new "New in v0.3.7" 
        `codec` attribute was added in `v0.3.7`.

    ```python
    # force H.264 codec, for hardware-decoding on clients
    options = {"codec": "H264"}
    # assign it
    WebGear_RTC(logging=True, **options)
    ```

* **`ice_servers`** _(list of dicts)_ : Can be used to define STUN/TURN servers for ICE, used by both WebGear_RTC's server-side peers and the browser _(the Default Theme reads them from the homepage, as `data-ice-servers`)_. Each dict accepts aiortc's [`RTCIceServer`](https://aiortc.readthedocs.io/en/latest/api.html#aiortc.RTCIceServer) keys: `urls` _(string or list)_, `username`, and `credential`. Its default value is `[]` _(no ICE servers, enough for localhost and LAN)_. Its usage is as follows:

    !!! danger "ICE servers including TURN `username`/`credential` are sent to every browser visiting the homepage, so only use credentials meant for clients."

    !!! note "Since `v0.3.7`, the Default Theme no longer hard-codes Google's public STUN server. Set `ice_servers=[{"urls": "stun:stun.l.google.com:19302"}]` to restore previous behavior."

    ??? new "New in v0.3.7" 
        `ice_servers` attribute was added in `v0.3.7`.

    ```python
    # define STUN and TURN servers
    options = {
        "ice_servers": [
            {"urls": "stun:stun.l.google.com:19302"},
            {"urls": "turn:turn.example.org:3478", "username": "foo", "credential": "bar"},
        ]
    }
    # assign it
    WebGear_RTC(logging=True, **options)
    ```

&nbsp; 

&nbsp;


## Parameters for Stabilizer Backend


!!! summary "Enable this backend with [`stabilize=True`](#stabilize) in WebGear_RTC. Default is also `False`."


### **`stabilize`**

This parameter enable access to [Stabilizer Class](../stabilizer/) for stabilizing frames, i.e. can be set to `True`(_to enable_) or unset to `False`(_to disable_). 

**Data-Type:** Boolean

**Default Value:** Its default value is `False`. 

**Usage:**

```python
WebGear_RTC(stabilize=True) # enable stablization
```

!!! example "Its complete usage example is given [here ➶](../videogear/usage/#using-videogear-with-video-stabilizer-backend)."

&nbsp; 

### **`options`**

This parameter can be used in addition, to pass user-defined parameters supported by [Stabilizer Class](../stabilizer/). These parameters can be formatted as this parameter's attribute.

**Supported dictionary attributes for Stabilizer Class are:**

* **`STABILIZER_MODE`** (_[`StabilizerMode`](../../bonus/reference/stabilizer/#vidgear.gears.stabilizer.StabilizerMode) enum_): This attribute selects the underlying stabilization algorithm. 
    
    **Accepted values are:**
    
    - [x] `StabilizerMode.ASW` _(Average Sliding-Window — default)_
    - [x] `StabilizerMode.KALMAN` _(zero-latency Kalman filter — real-time, no frame buffering)_. 
    - [ ] Invalid values silently fall back to `StabilizerMode.ASW`. 

    You can easily pass this attribute as follows:

    ??? new "New in v0.3.5"
        The `STABILIZER_MODE` option and the `StabilizerMode` enum were added in `v0.3.5`. Omitting `STABILIZER_MODE` keeps the previous behavior — WebGear_RTC defaults to `StabilizerMode.ASW`.

    ```python
    from vidgear.gears.stabilizer import StabilizerMode
    options = {'STABILIZER_MODE': StabilizerMode.ASW}
    ```

* **`SMOOTHING_RADIUS`** (_integer_) : _(`StabilizerMode.ASW` only)_ This attribute can be used to alter averaging window size. It basically handles the quality of stabilization at the expense of latency and sudden panning. Larger its value, less will be panning, more will be latency and vice-versa. Its default value is `25`. You can easily pass this attribute as follows:

    ```python
    options = {'SMOOTHING_RADIUS': 30}
    ```

* **`PROCESS_NOISE`** (_float_) : _(`StabilizerMode.KALMAN` only)_ This attribute sets the Kalman filter's process noise covariance. Larger values follow intentional camera motion (panning) faster with less smoothing. Its default value is `4e-3`. You can easily pass this attribute as follows:

    ```python
    options = {'PROCESS_NOISE': 1e-3}
    ```

* **`MEASUREMENT_NOISE`** (_float_) : _(`StabilizerMode.KALMAN` only)_ This attribute sets the Kalman filter's measurement noise covariance. Larger values smooth harder at the cost of more lag on panning. Its default value is `0.25`. You can easily pass this attribute as follows:

    ```python
    options = {'MEASUREMENT_NOISE': 0.5}
    ```

* **`BORDER_SIZE`** (_integer_) : This attribute enables the feature to extend border size that compensates for stabilized output video frames motions. Its default value is `0`(no borders). You can easily pass this attribute as follows:

    ```python
    options = {'BORDER_SIZE': 10}
    ```

* **`CROP_N_ZOOM`**(_boolean_): This attribute enables the feature where it crops and zooms frames(to original size) to reduce the black borders from stabilization being too noticeable _(similar to the Stabilized, cropped and Auto-Scaled feature available in Adobe AfterEffects)_. It simply works in conjunction with the `BORDER_SIZE` attribute, i.e. when this attribute is enabled,  `BORDER_SIZE` will be used for cropping border instead of extending them. Its default value is `False`. You can easily pass this attribute as follows:

    ```python
    options = {'BORDER_SIZE': 10, 'CROP_N_ZOOM' : True}
    ```

* **`BORDER_TYPE`** (_string_) : This attribute can be used to change the extended border style. Valid border types are `'black'`, `'reflect'`, `'reflect_101'`, `'replicate'` and `'wrap'`, learn more about it [here](https://docs.opencv.org/3.1.0/d2/de8/group__core__array.html#ga209f2f4869e304c82d07739337eae7c5). Its default value is `'black'`. You can easily pass this attribute as follows:

    !!! warning "Altering `BORDER_TYPE` attribute is **Disabled** while `CROP_N_ZOOM` is enabled."

    ```python
    options = {'BORDER_TYPE': 'black'}
    ```


&nbsp;

&nbsp; 


## Parameters for CamGear backend

!!! summary "Enable this backend with [`api=Backend.CAMGEAR`](#api) in WebGear_RTC. This is the default."

### **`source`**

!!! warning "WebGear_RTC API will throw `RuntimeError` if `source` provided is invalid."

This parameter defines the source for the input stream.


**Data-Type:** Based on input.

**Default Value:** Its default value is `0`. 


Its valid input can be one of the following: 

- [x] **Index (*integer*):** _Valid index of the connected video device, for e.g `0`, or `1`, or `2` etc. as follows:_

    ```python
    WebGear_RTC(source=0)
    ```

- [x] **Filepath (*string*):** _Valid path of the video file, for e.g `"/home/foo.mp4"` as follows:_

    ```python
    WebGear_RTC(source='/home/foo.mp4')
    ```

- [x] **Streaming Services URL Address (*string*):** _Valid Video URL as input when Stream Mode is enabled(*i.e. `stream_mode=True`*)_ 

    CamGear internally supports `yt_dlp` backend class for pipelining live video-frames and metadata from various streaming services. For example Twitch URL can be used as follows:

    !!! info "Supported Streaming Websites"

        The complete list of all supported Streaming Websites URLs can be found [here ➶](https://github.com/yt-dlp/yt-dlp/blob/master/supportedsites.md#supported-sites)

    ```python
    CamGear(source='https://www.twitch.tv/shroud', stream_mode=True)
    ```

- [x] **Network Address (*string*):** _Valid (`http(s)`, `rtp`, `rtsp`, `rtmp`, `mms`, etc.) incoming network stream address such as `'rtsp://192.168.31.163:554/'` as input:_

    ```python
    WebGear_RTC(source='rtsp://192.168.31.163:554/')
    ```

- [x] **GStreamer Pipeline:** 
   
    CamGear API also supports GStreamer Pipeline.

    !!! warning "Requirements for GStreamer Pipelining"

        Successful GStreamer Pipelining needs your OpenCV to be built with GStreamer support. Checkout [this FAQ](../../help/camgear_faqs/#how-to-compile-opencv-with-gstreamer-support) for compiling OpenCV with GStreamer support.

        Thereby, You can easily check GStreamer support by running `print(cv2.getBuildInformation())` python command and see if output contains something similar as follows:

         ```sh
         Video I/O:
         ...
              GStreamer:                   YES (ver 1.8.3)
         ...
         ```

    Be sure convert video output into BGR colorspace before pipelining as follows:

    ```python
    WebGear_RTC(source='udpsrc port=5000 ! application/x-rtp,media=video,payload=96,clock-rate=90000,encoding-name=H264, ! rtph264depay ! decodebin ! videoconvert ! video/x-raw, format=BGR ! appsink')
    ```

&nbsp;

### **`stream_mode`**

This parameter controls the Stream Mode, .i.e if enabled(`stream_mode=True`), the CamGear API will interpret the given `source` input as YouTube URL address. 

!!! bug "Due to a [**FFmpeg bug**](https://github.com/abhiTronix/vidgear/issues/133#issuecomment-638263225) that causes video to freeze frequently in OpenCV, It is advised to always use [GStreamer backend](#backend) for any livestream videos. Checkout [this FAQ](../../help/camgear_faqs/#how-to-compile-opencv-with-gstreamer-support) for compiling OpenCV with GStreamer support."

**Data-Type:** Boolean

**Default Value:** Its default value is `False`. 

**Usage:**

!!! info "Supported Streaming Websites"

    The complete list of all supported Streaming Websites URLs can be found [here ➶](https://github.com/yt-dlp/yt-dlp/blob/master/supportedsites.md#supported-sites)

```python
WebGear_RTC(source='https://youtu.be/bvetuLwJIkA', stream_mode=True)
```

!!! example "Its complete usage example is given [here ➶](../camgear/usage/#using-camgear-with-youtube-videos)."


&nbsp;


### **`backend`**

This parameter manually selects the backend for OpenCV's VideoCapture class _(only if specified)_. 

**Data-Type:** Integer

**Default Value:** Its default value is `0` 


**Usage:**

!!! tip "All supported backends are listed [here ➶](https://docs.opencv.org/master/d4/d15/group__videoio__flags__base.html#ga023786be1ee68a9105bf2e48c700294d)"

Its value can be for e.g. `backend = cv2.CAP_DSHOW` for selecting Direct Show as backend:

```python
WebGear_RTC(source=0, backend = cv2.CAP_DSHOW)
```

&nbsp;

### **`options`** 

This parameter provides the ability to alter various **Source Tweak Parameters** available within OpenCV's [VideoCapture API properties](https://docs.opencv.org/master/d4/d15/group__videoio__flags__base.html#gaeb8dd9c89c10a5c63c139bf7c4f5704d). 

**Data-Type:** Dictionary

**Default Value:** Its default value is `{}` 

**Usage:**

!!! tip "All supported parameters are listed [here ➶](../camgear/advanced/source_params/)"

The desired parameters can be passed to WebGear_RTC API by formatting them as this parameter's attributes, as follows:

```python
# formatting parameters as dictionary attributes
options = {"CAP_PROP_FRAME_WIDTH":320, "CAP_PROP_FRAME_HEIGHT":240, "CAP_PROP_FPS":60}
# assigning it
WebGear_RTC(source=0, **options)
```

&nbsp; 

&nbsp;

## Parameters for PiGear backend 

!!! summary "Enable this backend with [`api=Backend.PIGEAR`](#api) in WebGear_RTC."

### **`camera_num`** 

This parameter selects the camera index to be used as the source, allowing you to drive these multiple cameras simultaneously from within a single Python session. Its value can only be zero or greater, otherwise, WebGear_RTC API will log a warning and use index `0` instead.

**Data-Type:** Integer

**Default Value:** Its default value is `0`. 

**Usage:**

```python
# select Camera Module at index `1`
WebGear_RTC(api=Backend.PIGEAR, camera_num=1)
```

!!! example "The complete usage example demonstrating the usage of the `camera_num` parameter is available [here ➶](../../help/pigear_ex/#accessing-multiple-camera-through-its-index-in-pigear-api)."

  
&nbsp;


### **`resolution`** 

This parameter controls the **resolution** - a tuple _(i.e. `(width,height)`)_ of two values giving the width and height of the output frames. 

!!! warning "Make sure both width and height values should be at least `64`."

!!! info "With the Picamera2 backend, the `output_size` property of the [`sensor`](#a-configurational-camera-parameters) configurational parameter only selects the sensor mode _(field of view, binning, max framerate)_. Output frames are still scaled to `resolution`."

**Data-Type:** Tuple

**Default Value:**  Its default value is `(640,480)`. 

**Usage:**

```python
WebGear_RTC(api=Backend.PIGEAR, resolution=(1280,720)) # sets 1280x720 resolution
```

&nbsp;

### **`framerate`** 


This parameter controls the framerate of the source.

**Data-Type:** integer/float

**Default Value:**  Its default value is `30`. 

**Usage:**

```python
WebGear_RTC(api=Backend.PIGEAR, framerate=60) # sets 60fps framerate
```

&nbsp;


### **`options`** 

This dictionary parameter in the internal PiGear API backend allows you to control various camera settings for both the `picamera2` and legacy `picamera` backends and some internal API tasks. These settings include:

#### A. Configurational Camera Parameters
- [x] These parameters are provided by the underlying backend library _(depending upon backend in use)_, and must be applied to the camera system before the camera can be started.
- [x] **These parameter include:** _Brightness, Contrast, Saturation, Exposure, Colour Temperature, Colour Gains, etc._ 
- [x] All supported parameters are listed in this [Usage example ➶](../pigear/usage/#using-pigear-with-variable-camera-properties)


#### B. User-defined Parameters
- [x] These user-defined parameters control specific internal behaviors of the API and perform certain tasks on the camera objects.
- [x] All supported User-defined Parameters are listed [here ➶](../pigear/params/#b-user-defined-parameters)

**Data-Type:** Dictionary

**Default Value:** Its default value is `{}` 

**Usage:**

!!! example "The complete usage example demonstrating the usage of the `options` parameter is available [here ➶](../pigear/usage/#using-pigear-with-variable-camera-properties)."

You can format these user-defined and configurational parameters as attributes of this `options` dictionary parameter as follows:

=== "New Picamera2 backend"

    ```python
    # formulate various Picamera2 API parameters
    options = {
        "queue": True,
        "buffer_count": 4,
        "controls": {"Brightness": 0.5, "ExposureValue": 2.0},
        "sensor": {"output_size": (480, 320)},  # picks sensor mode, frames still scaled to `resolution`
    }

    # open pi video stream with defined parameters
    web = WebGear_RTC(api=Backend.PIGEAR, resolution=(640, 480), framerate=60, logging=True, **options)
    ```

=== "Legacy Picamera backend"

    ```python
    # formulate various Picamera API parameters
    options = {
        "hflip": True,
        "exposure_mode": "auto",
        "iso": 800,
        "exposure_compensation": 15,
        "awb_mode": "horizon",
        "sensor_mode": 0,
    }

    # open pi video stream with defined parameters
    web = WebGear_RTC(api=Backend.PIGEAR, resolution=(640, 480), framerate=60, logging=True, **options)
    ```

&nbsp;

&nbsp;

## Parameters for FFGear backend

!!! summary "Enable this backend with [`api=Backend.FFGEAR`](#api) in WebGear_RTC."

!!! info "FFGear parameters are a subset of the [FFGear API parameters](../ffgear/params/). `colorspace` and `time_delay` are **not** forwarded to FFGear."

### **`source`**

!!! warning "WebGear_RTC API will throw `RuntimeError` if `source` provided is invalid or unreadable."

Defines the source for FFGear input. Passed directly to [FFdecoder API](https://abhitronix.github.io/deffcode/latest/reference/ffdecoder/params/#source).

**Data-Type:** Any

**Default Value:** `None`

Valid inputs: device index, filepath, network URL (`http(s)`, `rtsp`, `rtp`, `rtmp`), image-sequence glob, or streaming URL _(with `stream_mode=True`)_.

```python
from vidgear.gears.helper import Backend
WebGear_RTC(api=Backend.FFGEAR, source="myvideo.mp4")
WebGear_RTC(api=Backend.FFGEAR, source="rtsp://192.168.1.10:554/stream")
```

&nbsp;

### **`stream_mode`**

Enables `yt_dlp`-backed Stream Mode for streaming service URLs.

**Data-Type:** Boolean

**Default Value:** `False`

```python
from vidgear.gears.helper import Backend
WebGear_RTC(api=Backend.FFGEAR, source="https://youtu.be/bvetuLwJIkA", stream_mode=True)
```

&nbsp;

### **`source_demuxer`**

Specifies the FFmpeg demuxer for the source. Required when the source type cannot be auto-detected.

**Data-Type:** String or `None`

**Default Value:** `None` _(auto-detect)_

| Platform | Demuxer |
|:--------:|:--------|
| :fontawesome-brands-windows: Windows | `dshow` |
| :material-linux: Linux | `v4l2` |
| :material-apple: macOS | `avfoundation` |

```python
from vidgear.gears.helper import Backend
WebGear_RTC(api=Backend.FFGEAR, source="/dev/video0", source_demuxer="v4l2")
```

&nbsp;

### **`frame_format`**

Specifies the pixel layout for decoded frames. WebGear_RTC streams `"bgr24"`, `"rgb24"`, `"bgra"`, `"rgba"` and `"gray"` frames _(channels are mapped correctly for RGB layouts)_, and logs a warning for any other FFmpeg pixel format _(e.g. planar `"yuv420p"`)_, which can't be streamed.

**Data-Type:** String

**Default Value:** `"bgr24"`

```python
from vidgear.gears.helper import Backend
WebGear_RTC(api=Backend.FFGEAR, source="myvideo.mp4", frame_format="gray")
```


&nbsp;

### **`custom_ffmpeg`**

Path to a custom FFmpeg executable. Useful when FFmpeg is not on `PATH`.

**Data-Type:** String

**Default Value:** `""` _(uses system FFmpeg)_

```python
from vidgear.gears.helper import Backend
WebGear_RTC(api=Backend.FFGEAR, source="myvideo.mp4", custom_ffmpeg="/opt/ffmpeg/bin/ffmpeg")
```

&nbsp;

### **`options`**

Passes additional FFdecoder parameters and FFGear queue-tuning parameters. See [FFGear options ➶](../ffgear/params/#options) for full details.

**Data-Type:** Dictionary

**Default Value:** `{}`

```python
from vidgear.gears.helper import Backend
options = {"-vf": "scale=1280:720", "QUEUE_SIZE": 128}
WebGear_RTC(api=Backend.FFGEAR, source="myvideo.mp4", **options)
```

&nbsp;

&nbsp;


## Common Parameters

!!! summary "These are common parameters that works with every backend in WebGear_RTC."

### **`colorspace`**

!!! warning "Not supported with `api=Backend.FFGEAR`. Applies to CamGear and PiGear backends only."

This parameter selects the colorspace of the source stream. 

**Data-Type:** String

**Default Value:** Its default value is `None`. 

**Usage:**

!!! tip "All supported `colorspace` values are given [here ➶](../../bonus/colorspace_manipulation/)"

```python
WebGear_RTC(colorspace="COLOR_BGR2HSV")
```

!!! example "Its complete usage example is given [here ➶](../videogear/usage/#using-videogear-with-colorspace-manipulation)"

&nbsp;


### **`logging`**

This parameter enables logging _(if `True`)_, essential for debugging. 

**Data-Type:** Boolean

**Default Value:** Its default value is `False`.

**Usage:**

```python
WebGear_RTC(logging=True)
```

&nbsp;

### **`time_delay`** 

!!! warning "Not supported with `api=Backend.FFGEAR`. Applies to CamGear and PiGear backends only."

This parameter set the time delay _(in seconds)_ before the WebGear_RTC API start reading the frames. This delay is only required if the source required some warm-up delay before starting up. 

**Data-Type:** Integer

**Default Value:** Its default value is `0`.

**Usage:**

```python
WebGear_RTC(time_delay=1)  # set 1 seconds time delay
```

&nbsp; 
