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

# WebGear API Parameters 

!!! cite "WebGear provides a special internal wrapper around [VideoGear](../videogear/), which itself provides internal access to [CamGear](../camgear/), [PiGear](../pigear/), and [FFGear](../ffgear/) APIs and their parameters."

&thinsp;

## **`api`**

This parameter selects the underlying capture backend for WebGear using the [`Backend`](../../bonus/reference/helper/#vidgear.gears.helper.Backend) enum.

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
from vidgear.gears.asyncio import WebGear
from vidgear.gears.helper import Backend

WebGear(source="foo.mp4", api=Backend.CAMGEAR)  # default — CamGear backend
WebGear(api=Backend.PIGEAR)                      # PiGear backend
WebGear(source="foo.mp4", api=Backend.FFGEAR)    # FFGear backend
```

!!! failure "WebGear will raise `TypeError` if `api` is not a valid `Backend` enum member."

&nbsp;

## **`enablePiCamera`** _(Deprecated)_

!!! danger "**Deprecated since v0.3.5** — use [`api=Backend.PIGEAR`](#api) instead. This parameter will be removed in a future release."

This parameter previously provided direct access to [PiGear](../pigear/) or [CamGear](../camgear/) APIs respectively. If `True`, the PiGear API was accessed; if `False`, the CamGear API was accessed.

**Data-Type:** Boolean

**Default Value:** `None`

**Migration:**

```python
# Old (deprecated)
WebGear(enablePiCamera=True)

# New
from vidgear.gears.helper import Backend
WebGear(api=Backend.PIGEAR)
```

&nbsp; 


## **`streaming_mode`**

This parameter selects WebGear's [Mode of Operation ➶](./#modes-of-operation).

??? new "New in v0.3.7"
    `streaming_mode` parameter was added in `v0.3.7`.

**Data-Type:** String

**Default Value:** Its default value is `"mjpeg"`.

**Accepted Values:**

- `"mjpeg"`: Only streams JPEG-encoded frames over HTTP at `/video` endpoint _(classic behavior)_.
- `"h264"`: Additionally encodes frames into low-latency H.264 _(Annex-B)_ with FFmpeg, and streams one complete access unit _(frame)_ per binary message over a WebSocket at `/ws/video` endpoint. The `/video` MJPEG endpoint remains available as fallback, which WebGear's Default Theme uses automatically whenever WebCodecs is unavailable or WebSocket fails.

!!! failure "Any other value is discarded with a warning, and WebGear falls back to `"mjpeg"` mode."

!!! warning "H.264 mode requires a valid [`source`](#source) and a FFmpeg executable with `libx264` encoder _(or any other H.264 encoder set via [`h264_options`](#webgear-specific-attributes))_. Otherwise, WebGear falls back to `"mjpeg"` mode. Custom Sources _(i.e. `config["generator"]`)_ always use MJPEG, since they yield ready-made JPEG bytes."

!!! info "In `"h264"` mode, every connected viewer starts its own FFmpeg encoder process, so server CPU usage grows with the number of viewers. WebGear uses `ffmpeg` from the system `PATH` _(or [`custom_ffmpeg`](#custom_ffmpeg))_ on every OS. See [FFmpeg Installation ➶](../../installation/ffmpeg_install/)."

!!! danger "Browsers only expose WebCodecs in [Secure Contexts](https://developer.mozilla.org/en-US/docs/Web/Security/Secure_Contexts), i.e. `https://` or `http://localhost`. Plain `http://` on other devices in the network falls back to MJPEG, unless WebGear is served over HTTPS _(e.g. `uvicorn.run(..., ssl_keyfile=..., ssl_certfile=...)`)_."

**Usage:**

```python
WebGear(source="foo.mp4", streaming_mode="h264")  # low-latency H.264 over WebSockets
WebGear(source="foo.mp4", streaming_mode="mjpeg")  # default — MJPEG over HTTP
```

&nbsp;


## **`options`** 

This parameter can be used to pass user-defined parameter to WebGear API by formatting them as this parameter's attribute. 

**Data-Type:** Dictionary

**Default Value:** Its default value is `{}` 


### WebGear Specific attributes

* **`custom_data_location`** _(string)_ : Can be used to change/alter [*default location*](./#default-location) path to somewhere else. Its usage is as follows:

    ```python
    # set default location to '/home/foo/foo1'
    options = {"custom_data_location": "/home/foo/foo1"}
    # assign it
    WebGear(logging=True, **options)
    ```

* **`custom_video_endpoint`** _(string)_ : Can be used to change/alter default `/video` video endpoint path to any alphanumeric string value. Its usage is as follows:

    ??? new "New in v0.3.1"
        `custom_video_endpoint` attribute was added in `v0.3.1`.

    !!! failure "Only alphanumeric string with no space in between are allowed as `custom_video_endpoint` value. Any other value will be discarded."

	!!! info "WebGear's Default Theme _(v0.2.0+)_ automatically follows the customized video endpoint path. In H.264 streaming mode, the WebSocket endpoint becomes `/ws/<custom_video_endpoint>` _(e.g. `/ws/xyz`)_."

	```py
	# custom alphanumeric video endpoint string
	options = {"custom_video_endpoint": "xyz"}
	# initialize WebGear app and assign it
	web = WebGear(logging=True, **options)
	```
	Hence, default video endpoint will now be available at `/xyz` path.

* **`h264_options`** _(dict)_ : Overrides FFmpeg's H.264 output parameters used in `"h264"` [`streaming_mode`](#streaming_mode). It accepts any FFmpeg output parameter as dictionary attributes, which are merged over the following defaults:

    ??? new "New in v0.3.7"
        `h264_options` attribute was added in `v0.3.7`.

    ```python
    {
        "-c:v": "libx264",
        "-preset": "ultrafast",
        "-tune": "zerolatency",
        "-profile:v": "baseline",
        "-pix_fmt": "yuv420p",
        "-g": 2 * framerate,  # keyframe every 2 seconds
    }
    ```

    !!! tip "Encoder must not emit B-frames _(i.e. keep `-tune zerolatency` or `-bf 0`)_, and output pixel format must stay `yuv420p` for maximum browser compatibility. The browser derives its codec string from the stream itself, so other H.264 profiles/levels work too."

    ```python
    # lower bandwidth with higher CRF, and keyframe every 30 frames
    options = {"h264_options": {"-crf": 28, "-g": 30}}
    # assign it
    WebGear(source="foo.mp4", streaming_mode="h264", logging=True, **options)
    ```

* **`overwrite_default_files`** _(boolean)_ : Can be used to force trigger the [Auto-generation process](./#auto-generation-process) to overwrite existing data-files. Its usage is as follows:

    !!! danger "Remember only [bundled default files](./#auto-generation-process) will be overwritten in this process, and any other file/folder will NOT be affected/overwritten."

    ```python
    # force trigger the Auto-generation process
    options = {"overwrite_default_files": True}
    # assign it
    WebGear(logging=True, **options)
    ```

* **`frame_size_reduction`** _(int/float)_ : This attribute controls the size reduction _(in percentage)_ of the frame to be streamed on Server and it has the  most significant effect on performance. The value defaults to `25`, and must be lower than `90` _(higher values are faster, with max compression and barely visible frame-size)_ and no lower than `0` _(slowest, no compression, Original frame-size)_. Its recommended value is between `40-60`. Its usage is as follows:

    ```python
    # frame-size will be reduced by 50%
    options = {"frame_size_reduction": 50} 
    # assign it
    WebGear(logging=True, **options)
    ```

* **`jpeg_compression_quality`**: _(int/float)_ This attribute controls the JPEG quantization factor. Its value varies from `10` to `100` (the higher is the better quality but performance will be lower). Its default value is `90`. Its usage is as follows:

    ??? new "New in v0.2.2" 
        `jpeg_compression_quality` attribute was added in `v0.2.2`.

    ```python
    # activate jpeg encoding and set quality 95%
    options = {"jpeg_compression_quality": 95}
    # assign it
    WebGear(logging=True, **options)
    ```

* **`jpeg_compression_fastdct`**: _(bool)_ This attribute if True, WebGear API uses fastest DCT method that speeds up decoding by 4-5% for a minor loss in quality. Its default value is also `True`, and its usage is as follows:

    ??? new "New in v0.2.2" 
        `jpeg_compression_fastdct` attribute was added in `v0.2.2`.

    ```python
    # activate jpeg encoding and enable fast dct
    options = {"jpeg_compression_fastdct": True}
    # assign it
    WebGear(logging=True, **options)
    ```

* **`jpeg_compression_fastupsample`**: _(bool)_ This attribute if True, WebGear API use fastest color upsampling method. Its default value is `False`, and its usage is as follows:

    ??? new "New in v0.2.2" 
        `jpeg_compression_fastupsample` attribute was added in `v0.2.2`.

    ```python
    # activate jpeg encoding and enable fast upsampling
    options = {"jpeg_compression_fastupsample": True}
    # assign it
    WebGear(logging=True, **options)
    ```

 * **`jpeg_compression_colorspace`**: _(str)_ This internal attribute is used to specify incoming frames colorspace with compression. Its usage is as follows:

    !!! info "Supported `jpeg_compression_colorspace` colorspace values are `RGB`, `BGR`, `RGBX`, `BGRX`, `XBGR`, `XRGB`, `GRAY`, `RGBA`, `BGRA`, `ABGR`, `ARGB`, `CMYK`. More information can be found [here ➶](https://gitlab.com/jfolz/simplejpeg)"

    ??? new "New in v0.2.2" 
        `jpeg_compression_colorspace` attribute was added in `v0.2.2`.

    ```python
    # Specify incoming frames are `grayscale`
    options = {"jpeg_compression": "GRAY"}
    # assign it
    WebGear(logging=True, **options)
    ```

* **`enable_infinite_frames`** _(boolean)_ : Can be used to continue streaming _(instead of terminating immediately)_ with emulated blank frames with text "No Input", whenever the input source disconnects. Its default value is `False`. Its usage is as follows:

    ??? new "New in v0.2.1" 
        `enable_infinite_frames` attribute was added in `v0.2.1`.

    ```python
    # emulate infinite frames
    options = {"enable_infinite_frames": True}
    # assign it
    WebGear(logging=True, **options)
    ```

* **`skip_generate_webdata`** _(boolean)_ : Can be used to completely disable Data-Files Auto-Generation WorkFlow in WebGear API, and thereby no default data files will be copied or validated during its initialization. Its default value is `False`. Its usage is as follows:

    ??? new "New in v0.3.0"
        `skip_generate_webdata` attribute was added in `v0.3.0`.

    ```python
    # completely disable Data-Files Auto-Generation WorkFlow
    options = {"skip_generate_webdata": True}
    # assign it
    WebGear(logging=True, **options)
    ```

&nbsp; 

&nbsp;


## Parameters for Stabilizer Backend


!!! summary "Enable this backend with [`stabilize=True`](#stabilize) in WebGear."


### **`stabilize`**

This parameter enable access to [Stabilizer Class](../stabilizer/) for stabilizing frames, i.e. can be set to `True`(_to enable_) or unset to `False`(_to disable_). 

**Data-Type:** Boolean

**Default Value:** Its default value is `False`. 

**Usage:**

```python
WebGear(stabilize=True) # enable stablization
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
        The `STABILIZER_MODE` option and the `StabilizerMode` enum were added in `v0.3.5`. Omitting `STABILIZER_MODE` keeps the previous behavior — WebGear defaults to `StabilizerMode.ASW`.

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

!!! summary "Enable this backend with [`api=Backend.CAMGEAR`](#api) in WebGear. This is the default."

### **`source`**

!!! warning "WebGear API will throw `RuntimeError` if `source` provided is invalid."

This parameter defines the source for the input stream.


**Data-Type:** Based on input.

**Default Value:** Its default value is `0`. 


Its valid input can be one of the following: 

- [x] **Index (*integer*):** _Valid index of the connected video device, for e.g `0`, or `1`, or `2` etc. as follows:_

    ```python
    WebGear(source=0)
    ```

- [x] **Filepath (*string*):** _Valid path of the video file, for e.g `"/home/foo.mp4"` as follows:_

    ```python
    WebGear(source='/home/foo.mp4')
    ```

- [x] **Streaming Services URL Address (*string*):** _Valid Video URL as input when Stream Mode is enabled(*i.e. `stream_mode=True`*)_ 

    CamGear internally supports `yt_dlp` backend class for pipelining live video-frames and metadata from various streaming services. For example Twitch URL can be used as follows:

    !!! info "Supported Streaming Websites"

        The complete list of all supported Streaming Websites URLs can be found [here ➶](https://github.com/yt-dlp/yt-dlp/blob/master/supportedsites.md#supported-sites)

    ```python
    WebGear(source='https://www.twitch.tv/shroud', stream_mode=True)
    ```

- [x] **Network Address (*string*):** _Valid (`http(s)`, `rtp`, `rtsp`, `rtmp`, `mms`, etc.) incoming network stream address such as `'rtsp://192.168.31.163:554/'` as input:_

    ```python
    WebGear(source='rtsp://192.168.31.163:554/')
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
    WebGear(source='udpsrc port=5000 ! application/x-rtp,media=video,payload=96,clock-rate=90000,encoding-name=H264, ! rtph264depay ! decodebin ! videoconvert ! video/x-raw, format=BGR ! appsink')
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
WebGear(source='https://youtu.be/bvetuLwJIkA', stream_mode=True)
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
WebGear(source=0, backend = cv2.CAP_DSHOW)
```

&nbsp;

### **`options`** 

This parameter provides the ability to alter various **Source Tweak Parameters** available within OpenCV's [VideoCapture API properties](https://docs.opencv.org/master/d4/d15/group__videoio__flags__base.html#gaeb8dd9c89c10a5c63c139bf7c4f5704d). 

**Data-Type:** Dictionary

**Default Value:** Its default value is `{}` 

**Usage:**

!!! tip "All supported parameters are listed [here ➶](../camgear/advanced/source_params/)"

The desired parameters can be passed to WebGear API by formatting them as this parameter's attributes, as follows:

```python
# formatting parameters as dictionary attributes
options = {"CAP_PROP_FRAME_WIDTH":320, "CAP_PROP_FRAME_HEIGHT":240, "CAP_PROP_FPS":60}
# assigning it
WebGear(source=0, **options)
```

&nbsp; 

&nbsp;

## Parameters for PiGear backend 

!!! summary "Enable this backend with [`api=Backend.PIGEAR`](#api) in WebGear."

### **`camera_num`** 

This parameter selects the camera index to be used as the source, allowing you to drive these multiple cameras simultaneously from within a single Python session. Its value can only be zero or greater, otherwise, WebGear API will log a warning and use index `0` instead.

**Data-Type:** Integer

**Default Value:** Its default value is `0`. 

**Usage:**

```python
# select Camera Module at index `1`
WebGear(enablePiCamera=True, camera_num=1)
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
WebGear(enablePiCamera=True, resolution=(1280,720)) # sets 1280x720 resolution
```

&nbsp;

### **`framerate`** 


This parameter controls the framerate of the source.

**Data-Type:** integer/float

**Default Value:**  Its default value is `30`. 

**Usage:**

```python
WebGear(enablePiCamera=True, framerate=60) # sets 60fps framerate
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
    stream = WebGear(enablePiCamera=True, resolution=(640, 480), framerate=60, logging=True, **options).start()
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
    stream = WebGear(enablePiCamera=True, resolution=(640, 480), framerate=60, logging=True, **options).start()
    ```

&nbsp;

&nbsp;

## Parameters for FFGear backend

!!! summary "Enable this backend with [`api=Backend.FFGEAR`](#api) in WebGear."

!!! info "FFGear parameters are a subset of the [FFGear API parameters](../ffgear/params/). `colorspace` and `time_delay` are **not** forwarded to FFGear."

### **`source`**

!!! warning "WebGear API will throw `RuntimeError` if `source` provided is invalid or unreadable."

Defines the source for FFGear input. Passed directly to [FFdecoder API](https://abhitronix.github.io/deffcode/latest/reference/ffdecoder/params/#source).

**Data-Type:** Any

**Default Value:** `None`

Valid inputs: device index, filepath, network URL (`http(s)`, `rtsp`, `rtp`, `rtmp`), image-sequence glob, or streaming URL _(with `stream_mode=True`)_.

```python
from vidgear.gears.helper import Backend
WebGear(api=Backend.FFGEAR, source="myvideo.mp4")
WebGear(api=Backend.FFGEAR, source="rtsp://192.168.1.10:554/stream")
```

&nbsp;

### **`stream_mode`**

Enables `yt_dlp`-backed Stream Mode for streaming service URLs.

**Data-Type:** Boolean

**Default Value:** `False`

```python
from vidgear.gears.helper import Backend
WebGear(api=Backend.FFGEAR, source="https://youtu.be/bvetuLwJIkA", stream_mode=True)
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
WebGear(api=Backend.FFGEAR, source="/dev/video0", source_demuxer="v4l2")
```

&nbsp;

### **`frame_format`**

Specifies the pixel layout for decoded frames. Accepts any FFmpeg-supported pixel format string.

**Data-Type:** String

**Default Value:** `"bgr24"`

```python
from vidgear.gears.helper import Backend
WebGear(api=Backend.FFGEAR, source="myvideo.mp4", frame_format="gray")
```

!!! tip "Run `ffmpeg -pix_fmts` to list all supported pixel formats."

&nbsp;

### **`custom_ffmpeg`**

Path to a custom FFmpeg executable. Useful when FFmpeg is not on `PATH`. This executable is also used for encoding in H.264 [`streaming_mode`](#streaming_mode) with any backend.

**Data-Type:** String

**Default Value:** `""` _(uses system FFmpeg)_

```python
from vidgear.gears.helper import Backend
WebGear(api=Backend.FFGEAR, source="myvideo.mp4", custom_ffmpeg="/opt/ffmpeg/bin/ffmpeg")
```

&nbsp;

### **`options`**

Passes additional FFdecoder parameters and FFGear queue-tuning parameters. See [FFGear options ➶](../ffgear/params/#options) for full details.

**Data-Type:** Dictionary

**Default Value:** `{}`

```python
from vidgear.gears.helper import Backend
options = {"-vf": "scale=1280:720", "QUEUE_SIZE": 128}
WebGear(api=Backend.FFGEAR, source="myvideo.mp4", **options)
```

&nbsp;

&nbsp;


## Common Parameters

!!! summary "These are common parameters that works with every backend in WebGear."

### **`colorspace`**

!!! warning "Not supported with `api=Backend.FFGEAR`. Applies to CamGear and PiGear backends only."

This parameter selects the colorspace of the source stream. 

**Data-Type:** String

**Default Value:** Its default value is `None`. 

**Usage:**

!!! tip "All supported `colorspace` values are given [here ➶](../../bonus/colorspace_manipulation/)"

```python
WebGear(colorspace="COLOR_BGR2HSV")
```

!!! example "Its complete usage example is given [here ➶](../videogear/usage/#using-videogear-with-colorspace-manipulation)"

&nbsp;


### **`logging`**

This parameter enables logging _(if `True`)_, essential for debugging. 

**Data-Type:** Boolean

**Default Value:** Its default value is `False`.

**Usage:**

```python
WebGear(logging=True)
```

&nbsp;

### **`time_delay`** 

!!! warning "Not supported with `api=Backend.FFGEAR`. Applies to CamGear and PiGear backends only."

This parameter set the time delay _(in seconds)_ before the WebGear API start reading the frames. This delay is only required if the source required some warm-up delay before starting up. 

**Data-Type:** Integer

**Default Value:** Its default value is `0`.

**Usage:**

```python
WebGear(time_delay=1)  # set 1 seconds time delay
```

&nbsp; 
