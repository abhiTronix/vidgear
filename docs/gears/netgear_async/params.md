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

# NetGear_Async API Parameters

!!! cite "NetGear_Async provides a special internal wrapper around [VideoGear](../videogear/), which itself provides internal access to [CamGear](../camgear/), [PiGear](../pigear/), and [FFGear](../ffgear/) APIs and their parameters."

&thinsp;

## **`api`**

This parameter selects the underlying capture backend for NetGear_Async using the [`Backend`](../../bonus/reference/helper/#vidgear.gears.helper.Backend) enum.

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
from vidgear.gears.asyncio import NetGear_Async
from vidgear.gears.helper import Backend

NetGear_Async(source="foo.mp4", api=Backend.CAMGEAR)  # default — CamGear backend
NetGear_Async(api=Backend.PIGEAR)                      # PiGear backend (no `source` needed)
NetGear_Async(source="foo.mp4", api=Backend.FFGEAR)    # FFGear backend
```

!!! failure "NetGear_Async will raise `TypeError` if `api` is not a valid `Backend` enum member and a `source` is given. Without any `source` _(and `api` other than `Backend.PIGEAR`)_, NetGear_Async uses a [custom generator](usage/#using-netgear_async-with-a-custom-sourceopencv) instead, and ignores `api`."

&nbsp;

## **`enablePiCamera`** _(Deprecated)_

!!! danger "**Deprecated since v0.3.5** — use [`api=Backend.PIGEAR`](#api) instead. This parameter will be removed in a future release."

This parameter previously provided direct access to [PiGear](../pigear/) or [CamGear](../camgear/) APIs respectively. If `True`, the PiGear API was accessed; if `False`, the CamGear API was accessed.

**Data-Type:** Boolean

**Default Value:** `None`

**Migration:**

```python
# Old (deprecated)
NetGear_Async(enablePiCamera=True)

# New
from vidgear.gears.helper import Backend
NetGear_Async(api=Backend.PIGEAR)
```

&nbsp; 


## **`address`**

This parameter sets the valid network address of the Server/Client. Network addresses unique identifiers across the network. 

!!! info "In NetGear_Async, the Receiver _(Client)_ binds to this address and the Sender _(Server)_ connects to it. Thereby, on both ends this address should be the Receiver's _(Client's)_ IP address, or `'*'` at the Receiver's end to bind on all interfaces."

!!! tip "With [`protocol='ipc'`](#protocol), this parameter is a filesystem path _(for e.g. `/tmp/vidgear.ipc`)_ instead, and its default value is `<tempdir>/vidgear-<port>.ipc` on both ends."

**Data-Type:** String

**Default Value:** Its default value is based on selected primary mode, _i.e `'localhost'` for Send Mode and `'*'` for Receive Mode._

**Usage:**

```python
NetGear_Async(address="192.168.0.145")
```

&nbsp; 


## **`port`**

This parameter sets the valid Network Port of the Server/Client. A network port is a number that identifies one side of a connection between two devices on the network and is used determine to which process or application a message should be delivered. 

**Data-Type:** String

**Default Value:** Its default value is `'5555'`

**Usage:**

```python
NetGear_Async(port="5575")
```

&nbsp; 


## **`protocol`** 


This parameter sets the valid messaging protocol between Server/Client. A network protocol is a set of established rules that dictates how to format, transmit and receive data so computer network devices - from servers and routers to endpoints - can communicate regardless of the differences in their underlying infrastructures, designs or standards. Supported protocol are: `'tcp'` and `'ipc'`.

!!! warning "Any invalid value will be discarded with a warning, and NetGear_Async will fall back to `'tcp'`."

!!! info "With `'ipc'` protocol _(same machine only)_, the [`address`](#address) parameter is a filesystem path instead, and its default value works on both ends."

**Data-Type:** String

**Default Value:** Its default value is `'tcp'`

**Usage:**

```python
NetGear_Async(protocol="ipc")
```

&nbsp; 


## **`pattern`**

This parameter sets the supported messaging pattern(flow of communication) between Server/Client. Messaging patterns are the network-oriented architectural pattern that describes the flow of communication between interconnecting systems. NetGear provides access to ZeroMQ's pre-optimized sockets which enables you to take advantage of these patterns.

**Data-Type:** Integer

**Default Value:** Its default value is `0` (_i.e `zmq.PAIR`_). Any invalid value will be discarded with a warning, and NetGear_Async will fall back to `0`.

**All supported ZMQ patterns for NetGear_Async are:**

   * **`0` (_.i.e. zmq.PAIR_):** In this pattern, the communication is bidirectional. There is no specific state stored within the socket. There can only be one connected peer. The server listens on a certain port and a client connects to it.
   * **`1` (_.i.e. zmq.REQ/zmq.REP_):** In this pattern, it employs `ZMQ REQ` sockets that can connect to many servers. The requests will be interleaved or distributed to both the servers. socket `zmq.REQ` will block send unless it has successfully received a reply back and socket `zmq.REP` will block on recv() unless it has received a request.
   * **`2` (_.i.e. zmq.PUB/zmq.SUB_):** It is an another classic pattern where senders of messages, called _publishers_, do not program the messages to be sent directly to specific receivers, called _subscribers_. Messages are published without the knowledge of what or if any subscriber of that knowledge exists. A `ZMQ.SUB` can connect to multiple `ZMQ.PUB` (publishers). No single publisher overwhelms the subscriber. The messages from both publishers are interleaved.
   * **`3` (_.i.e. zmq.PUSH/zmq.PULL_):** Its sockets let you distribute messages to multiple workers, arranged in a pipeline. A Push socket will distribute sent messages to its Pull clients evenly. This is equivalent to the producer/consumer model but the results computed by the consumer are not sent upstream but downstream to another pull/consumer socket. The Server buffers up to [`send_hwm`](#options) frames, and its `task` raises `TimeoutError` after [`timeout`](#timeout) if no Client takes them.

!!! info "In `zmq.PUB/zmq.SUB` & `zmq.PUSH/zmq.PULL` patterns, the Server doesn't wait for any reply from the Client. Also in `zmq.PUB/zmq.SUB` pattern, the termination signal is delivered on a best-effort basis, so the Client may exit with `TimeoutError` instead. To make its delivery much more likely, the Server waits 0.5 seconds before sending it on `close()`/`aclose()`."

**Usage:**

```python
NetGear_Async(pattern=1) # sets zmq.REQ/zmq.REP pattern
```

&nbsp; 


## **`receive_mode`** 

This parameter select the NetGear_Async's Mode of operation. It basically activates `Receive Mode`(_if `True`_) and `Send Mode`(_if `False`_). Furthermore, `recv_generator()` method will only work when this flag is enabled(_i.e. `Receive Mode`_), whereas `config["generator"]`, `launch()` and its `task` attribute will only work when this flag is disabled(_i.e.`Send Mode`_). In Receive Mode, `launch()` does nothing _(and just returns the instance)_, so iterate `recv_generator()` instead. 

**Data-Type:** Boolean

**Default Value:** Its default value is `False`(_i.e. Send Mode is activated by default_).

**Usage:**

```python
NetGear_Async(receive_mode=True) # activates Recieve Mode
```

&nbsp; 

## **`timeout`**

In NetGear_Async, the Receiver-end keeps tracks if frames are received from Server-end within this specified timeout value _(in seconds)_, Otherwise `TimeoutError` will be raised from `recv_generator()`, which helps to close the Receiver-end safely if the Server has lost connection prematurely. This parameter controls that  timeout value _(i.e. the maximum waiting time (in seconds))_ after which Client exit itself with a `TimeoutError` to save resources. 

This timeout also bounds the Server's waits for the Client's replies in synchronous patterns _(`zmq.PAIR` & `zmq.REQ/zmq.REP`, raising `TimeoutError` from the Server's `task`)_, its wait for a full queue in `zmq.PUSH/zmq.PULL` pattern _(see [`send_hwm`](#options), also raising `TimeoutError`)_, and each step of the termination handshake in `close()`/`aclose()`. On the Receiver-end, it bounds the Client's replies too, as the Server may be gone by then. It cannot be disabled. Its value must be greater than `0`, otherwise it will be discarded with a warning and default value will be used.

**Data-Type:** Float/Integer

**Default Value:** Its default value is `15.0`.

**Usage:**

```python
NetGear_Async(timeout=5.0) # sets 5secs timeout
```

## **`options`** 

This parameter provides the flexibility to alter various NetGear_Async API's internal properties and modes.

**Data-Type:** Dictionary

**Default Value:** Its default value is `{}`

**Usage:**


!!! abstract "Supported dictionary attributes for NetGear_Async API"

    * **`bidirectional_mode`** (_boolean_) : This internal attribute activates the exclusive [**Bidirectional Mode**](advanced/bidirectional_mode/), if enabled(`True`). Enabling it with `zmq.PUB/zmq.SUB` or `zmq.PUSH/zmq.PULL` [`pattern`](#pattern), or with any [`source`](#source), raises `ValueError`. Its default value is `False`, and non-boolean values are discarded with an error log.

    * **`send_hwm`** (_integer_) : This internal attribute sets the maximum number of frames buffered at the Server-end in `zmq.PUSH/zmq.PULL` [`pattern`](#pattern), while the Client isn't taking them. Once full, the Server waits up to [`timeout`](#timeout) seconds and then raises `TimeoutError` from its `task`. Its value can be any integer greater than or equal to `1`, other values are discarded with a warning. Its default value is `4`.

    * **`secure_mode`** (_integer_) : This internal attribute enables ZMQ CURVE encryption and authentication, same as NetGear's [**Secure Mode**](../netgear/advanced/secure_mode/). Its possible values are: `0`_(i.e. Grassland(no security))_ _(default)_ or `1`_(i.e. StoneHouse)_ or `2`_(i.e. IronHouse, also authenticates the Server's public key)_. Other values are discarded with a warning. Both ends must use the same value and the same keys.

    * **`custom_cert_location`** (_string_) : In Secure Mode, This internal attribute sets the directory for generating/storing the CURVE keys. Its default value is `~/.vidgear`. Both ends on the same machine share this directory; on different machines, copy the generated keys over _(see [Secure Mode](../netgear/advanced/secure_mode/))_.

    * **`overwrite_cert`** (_boolean_) : In Secure Mode, This internal attribute regenerates the CURVE keys, ==at the Server-end only==. Its default value is `False`.

        The desired attributes can be passed to NetGear_Async API as follows:

        ```python
        # formatting parameters as dictionary attributes
        options = {
            "bidirectional_mode": True,
            "secure_mode": 2,
        }
        # assigning it
        NetGear_Async(logging=True, **options)
        ```


&nbsp; 

&nbsp;


## Parameters for Stabilizer Backend

!!! summary "Enable this backend with [`stabilize=True`](#stabilize) in NetGear_Async."

### **`stabilize`**

This parameter enable access to [Stabilizer Class](../stabilizer/) for stabilizing frames, i.e. can be set to `True`(_to enable_) or unset to `False`(_to disable_). 

**Data-Type:** Boolean

**Default Value:** Its default value is `False`. 

**Usage:**

```python
NetGear_Async(stabilize=True) # enable stablization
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
        The `STABILIZER_MODE` option and the `StabilizerMode` enum were added in `v0.3.5`. Omitting `STABILIZER_MODE` keeps the previous behavior — NetGear_Async defaults to `StabilizerMode.ASW`.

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

!!! summary "Enable this backend with [`api=Backend.CAMGEAR`](#api) in NetGear_Async. This is the default."

### **`source`**

!!! warning "NetGear_Async API will throw `RuntimeError` if `source` provided is invalid."


This parameter defines the source for the input stream.


**Data-Type:** Based on input.

**Default Value:** Its default value is `None` _(i.e. [Custom Source](usage/#using-netgear_async-with-a-custom-sourceopencv) mode, where you assign your own asynchronous generator to `config["generator"]`)_. 


Its valid input can be one of the following: 

- [x] **Index (*integer*):** _Valid index of the connected video device, for e.g `0`, or `1`, or `2` etc. as follows:_

    ```python
    NetGear_Async(source=0)
    ```

- [x] **Filepath (*string*):** _Valid path of the video file, for e.g `"/home/foo.mp4"` as follows:_

    ```python
    NetGear_Async(source='/home/foo.mp4')
    ```

- [x] **Streaming Services URL Address (*string*):** _Valid Video URL as input when Stream Mode is enabled(*i.e. `stream_mode=True`*)_ 

    CamGear internally supports `yt_dlp` backend class for pipelining live video-frames and metadata from various streaming services. For example Twitch URL can be used as follows:

    !!! info "Supported Streaming Websites"

        The complete list of all supported Streaming Websites URLs can be found [here ➶](https://github.com/yt-dlp/yt-dlp/blob/master/supportedsites.md#supported-sites)

    ```python
    NetGear_Async(source='https://www.twitch.tv/shroud', stream_mode=True)
    ```

- [x] **Network Address (*string*):** _Valid (`http(s)`, `rtp`, `rtsp`, `rtmp`, `mms`, etc.) incoming network stream address such as `'rtsp://192.168.31.163:554/'` as input:_

    ```python
    NetGear_Async(source='rtsp://192.168.31.163:554/')
    ```

- [x] **GStreamer Pipeline:** 
   
    NetGear_Async (via CamGear) also supports GStreamer Pipeline.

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
    NetGear_Async(source='udpsrc port=5000 ! application/x-rtp,media=video,payload=96,clock-rate=90000,encoding-name=H264, ! rtph264depay ! decodebin ! videoconvert ! video/x-raw, format=BGR ! appsink')
    ```

&nbsp;


### **`stream_mode`**

This parameter controls the Stream Mode, i.e. if enabled(`stream_mode=True`), the CamGear/FFGear API will interpret the given `source` input as a streaming service URL. 

!!! bug "Due to a [**FFmpeg bug**](https://github.com/abhiTronix/vidgear/issues/133#issuecomment-638263225) that causes video to freeze frequently in OpenCV, It is advised to always use [GStreamer backend](#backend) for any livestream videos. Checkout [this FAQ](../../help/camgear_faqs/#how-to-compile-opencv-with-gstreamer-support) for compiling OpenCV with GStreamer support."

**Data-Type:** Boolean

**Default Value:** Its default value is `False`. 

**Usage:**

!!! info "Supported Streaming Websites"

    The complete list of all supported Streaming Websites URLs can be found [here ➶](https://github.com/yt-dlp/yt-dlp/blob/master/supportedsites.md#supported-sites)


```python
NetGear_Async(source='https://youtu.be/bvetuLwJIkA', stream_mode=True)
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
NetGear_Async(source=0, backend = cv2.CAP_DSHOW)
```

&nbsp;

### **`options`** 

This parameter provides the ability to alter various **Source Tweak Parameters** available within OpenCV's [VideoCapture API properties](https://docs.opencv.org/master/d4/d15/group__videoio__flags__base.html#gaeb8dd9c89c10a5c63c139bf7c4f5704d). 

**Data-Type:** Dictionary

**Default Value:** Its default value is `{}` 

**Usage:**

!!! tip "All supported parameters are listed [here ➶](../camgear/advanced/source_params/)"

The desired parameters can be passed to NetGear_Async API by formatting them as this parameter's attributes, as follows:

```python
# formatting parameters as dictionary attributes
options = {"CAP_PROP_FRAME_WIDTH":320, "CAP_PROP_FRAME_HEIGHT":240, "CAP_PROP_FPS":60}
# assigning it
NetGear_Async(source=0, **options)
```

&nbsp; 

&nbsp;

## Parameters for PiGear backend 

!!! summary "Enable this backend with [`api=Backend.PIGEAR`](#api) in NetGear_Async."

### **`camera_num`** 

This parameter selects the camera index to be used as the source, allowing you to drive these multiple cameras simultaneously from within a single Python session. Its value can only be zero or greater, otherwise, NetGear_Async API will log a warning and use index `0` instead.

**Data-Type:** Integer

**Default Value:** Its default value is `0`. 

**Usage:**

```python
from vidgear.gears.helper import Backend
# select Camera Module at index `1`
NetGear_Async(api=Backend.PIGEAR, camera_num=1)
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
from vidgear.gears.helper import Backend
NetGear_Async(api=Backend.PIGEAR, resolution=(1280,720)) # sets 1280x720 resolution
```

&nbsp;

### **`framerate`** 


This parameter controls the framerate of the source.

**Data-Type:** integer/float

**Default Value:**  Its default value is `25`. 

**Usage:**

```python
from vidgear.gears.helper import Backend
NetGear_Async(api=Backend.PIGEAR, framerate=60) # sets 60fps framerate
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


&nbsp;

&nbsp;


## Parameters for FFGear backend

!!! summary "Enable this backend with [`api=Backend.FFGEAR`](#api) in NetGear_Async."

!!! info "FFGear parameters are a subset of the [FFGear API parameters](../ffgear/params/). `colorspace` and `time_delay` are **not** forwarded to FFGear."

### **`source`**

!!! warning "NetGear_Async API will throw `RuntimeError` if `source` provided is invalid or unreadable."

Defines the source for FFGear input. Passed directly to [FFdecoder API](https://abhitronix.github.io/deffcode/latest/reference/ffdecoder/params/#source).

**Data-Type:** Any

**Default Value:** `None`

Valid inputs: device index, filepath, network URL (`http(s)`, `rtsp`, `rtp`, `rtmp`), image-sequence glob, or streaming URL _(with `stream_mode=True`)_.

```python
from vidgear.gears.helper import Backend
NetGear_Async(api=Backend.FFGEAR, source="myvideo.mp4")
NetGear_Async(api=Backend.FFGEAR, source="rtsp://192.168.1.10:554/stream")
```

&nbsp;

### **`stream_mode`**

Enables `yt_dlp`-backed Stream Mode for streaming service URLs.

**Data-Type:** Boolean

**Default Value:** `False`

```python
from vidgear.gears.helper import Backend
NetGear_Async(api=Backend.FFGEAR, source="https://youtu.be/bvetuLwJIkA", stream_mode=True)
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
NetGear_Async(api=Backend.FFGEAR, source="/dev/video0", source_demuxer="v4l2")
```

&nbsp;

### **`frame_format`**

Specifies the pixel layout for decoded frames. Accepts any FFmpeg-supported pixel format string.

**Data-Type:** String

**Default Value:** `"bgr24"`

```python
from vidgear.gears.helper import Backend
NetGear_Async(api=Backend.FFGEAR, source="myvideo.mp4", frame_format="gray")
```

!!! tip "Run `ffmpeg -pix_fmts` to list all supported pixel formats."

&nbsp;

### **`custom_ffmpeg`**

Path to a custom FFmpeg executable. Useful when FFmpeg is not on `PATH`.

**Data-Type:** String

**Default Value:** `""` _(uses system FFmpeg)_

```python
from vidgear.gears.helper import Backend
NetGear_Async(api=Backend.FFGEAR, source="myvideo.mp4", custom_ffmpeg="/opt/ffmpeg/bin/ffmpeg")
```

&nbsp;

### **`options`**

Passes additional FFdecoder parameters and FFGear queue-tuning parameters. See [FFGear options ➶](../ffgear/params/#options) for full details.

**Data-Type:** Dictionary

**Default Value:** `{}`

```python
from vidgear.gears.helper import Backend
options = {"-vf": "scale=1280:720", "QUEUE_SIZE": 128}
NetGear_Async(api=Backend.FFGEAR, source="myvideo.mp4", **options)
```

&nbsp;

&nbsp;


## Common Parameters

!!! summary "These are common parameters that works with every backend in NetGear_Async, except `colorspace` and `time_delay` which are **not** forwarded to the FFGear backend."

### **`colorspace`**

This parameter selects the colorspace of the source stream. 

**Data-Type:** String

**Default Value:** Its default value is `None`. 

**Usage:**

!!! tip "All supported `colorspace` values are given [here ➶](../../bonus/colorspace_manipulation/)"

```python
NetGear_Async(colorspace="COLOR_BGR2HSV")
```

!!! example "Its complete usage example is given [here ➶](../videogear/usage/#using-videogear-with-colorspace-manipulation)"

&nbsp;


### **`logging`**

This parameter enables logging _(if `True`)_, essential for debugging. 

**Data-Type:** Boolean

**Default Value:** Its default value is `False`.

**Usage:**

```python
NetGear_Async(logging=True)
```

&nbsp;

### **`time_delay`** 

This parameter set the time delay _(in seconds)_ before the NetGear_Async API start reading the frames. This delay is only required if the source required some warm-up delay before starting up. 

**Data-Type:** Integer

**Default Value:** Its default value is `0`.

**Usage:**

```python
NetGear_Async(time_delay=1)  # set 1 seconds time delay
```

&nbsp; 
