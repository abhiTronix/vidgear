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

# PiGear Bonus Examples

&thinsp; 

## Changing Output Pixel Format in PiGear API with Picamera2 Backend

> With the Picamera2 backend, you can also define a custom `format` _(format of output frame pixels)_ in PiGear API. 

??? info "Handling output frames with a custom pixel format correctly"
    While defining custom `format` as an optional parameter, it is advised to also define the [`colorspace`](../gears/pigear/params/#colorspace) parameter in the PiGear API. This is required only under **TWO** conditions:
    
    - Always for USB cameras, since none of their formats is **BGR**: `MJPEG` frames are decoded to **RGB** _(use `colorspace="COLOR_RGB2BGR"`)_, and `YUYV` frames are packed 2-channel _(use `colorspace="COLOR_YUV2BGR_YUYV"`)_.
    - If `format` value is not **BGR** _(i.e., `RGB888`)_ or **BGRA** _(i.e., `XRGB8888`)_ for Raspberry Pi camera modules.
    
    :warning: Otherwise, output frames might **NOT** be compatible with OpenCV functions, and you need to handle these frames manually!

??? failure "Picamera2 library has an unconventional naming convention for its pixel formats."
    Please note that, Picamera2 takes its pixel format naming from `libcamera`, which in turn takes them from certain underlying Linux components. The results are not always the most intuitive. For example, OpenCV users will typically want each pixel to be a (`B`, `G`, `R`) triple for which the `RGB888` format should be chosen, and not `BGR888`. Similarly, OpenCV users wanting an alpha channel should select `XRGB8888`. 
    
    For more information, refer [Picamera2 docs ➶](https://pip.raspberrypi.com/documents/RP-008156-DS)

=== "YUV420/YVU420"

    !!! abstract "For reducing the size of frames in memory it is advised to use the `YUV420` pixels format." 

    In this example we will be defining custom `YUV420` _(or `YVU420`)_ pixels format of output frame, and converting it back to `BGR` to be able to display with OpenCV.

    !!! tip "You could also instead define [`colorspace="COLOR_YUV420p2BGR"`](../gears/pigear/params/#colorspace) parameter in PiGear API for converting it back to `BGR` similarly."

    ```python linenums="1" hl_lines="8 27"
    # import required libraries
    from vidgear.gears import PiGear
    import cv2

    # formulate `format` Picamera2 API 
    # configurational parameters
    options = {
        "format": "YUV420" # or use `YVU420`
    }

    # open pi video stream with defined parameters
    stream = PiGear(resolution=(640, 480), framerate=60, logging=True, **options).start()

    # loop over
    while True:

        # read frames from stream
        yuv420_frame = stream.read()

        # check for frame if Nonetype
        if yuv420_frame is None:
            break

        # {do something with the `YUV420` frame here}

        # convert `YUV420` to `BGR`
        bgr = cv2.cvtColor(yuv420_frame, cv2.COLOR_YUV420p2BGR)

        # {do something with the `BGR` frame here}

        # Show output window
        cv2.imshow("Output Frame", bgr)

        # check for 'q' key if pressed
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

    # close output window
    cv2.destroyAllWindows()

    # safely close video stream
    stream.stop()
    ```

=== "YUYV"

    !!! abstract "`YUYV` is a one packed `4:2:2` YUV format that is popularly used by USB cameras." 

    !!! alert "Make sure `YUYV` pixel format is supported by your USB camera."

    In this example we will be defining custom `YUYV` pixels format of output frame, and converting it back to `BGR` to be able to display with OpenCV.

    !!! tip "You could also instead define [`colorspace="COLOR_YUV2BGR_YUYV"`](../gears/pigear/params/#colorspace) parameter in PiGear API for converting it back to `BGR` similarly."

    ```python linenums="1" hl_lines="8 27"
    # import required libraries
    from vidgear.gears import PiGear
    import cv2

    # formulate `format` Picamera2 API 
    # configurational parameters
    options = {
        "format": "YUYV"
    }

    # open pi video stream with defined parameters
    stream = PiGear(resolution=(640, 480), framerate=60, logging=True, **options).start()

    # loop over
    while True:

        # read frames from stream
        yuyv_frame = stream.read()

        # check for frame if Nonetype
        if yuyv_frame is None:
            break

        # {do something with the `YUYV` frame here}

        # convert `YUYV` to `BGR`
        bgr = cv2.cvtColor(yuyv_frame, cv2.COLOR_YUV2BGR_YUYV)

        # {do something with the `BGR` frame here}

        # Show output window
        cv2.imshow("Output Frame", bgr)

        # check for 'q' key if pressed
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

    # close output window
    cv2.destroyAllWindows()

    # safely close video stream
    stream.stop()
    ```

&thinsp;

## Dynamically Adjusting Raspberry Pi Camera Parameters at Runtime in PiGear API

=== "New Picamera2 backend"
    
    > With the `picamera2` backend, using `stream` global parameter in the PiGear API, you can change all camera **controls** _(except output **resolution** and **format**)_ at runtime after the camera has started.

    ??? tip "Accessing all available camera controls"
        A complete list of all the available camera controls can be found in the [`picamera2` docs ➶](https://pip.raspberrypi.com/documents/RP-008156-DS), and also by inspecting the `camera_controls` property of the Picamera2 object available with  `stream` global parameter in PiGear API:

        ```python
        # import required libraries
        from vidgear.gears import PiGear

        # open any pi video stream
        stream = PiGear()

        #display all available camera controls
        print(stream.stream.camera_controls)

        # safely close video stream
        stream.stop()
        ```

        This returns a dictionary with the control names as keys, and each value being a tuple of _(`min`, `max`, `default`)_ values for that control. :warning: _The default value should be interpreted with some caution as in many cases libcamera's default value will be overwritten by the camera tuning as soon as the camera is started._


    In this example, we will set the initial Camera Module's brightness value to `-0.5` _(dark)_, and will change it to `0.5` _(bright)_ when the ++"Z"++ key is pressed at runtime:

    !!! warning "Delay in setting runtime controls"
        There will be a delay of several frames before the controls take effect. This is because there is perhaps quite a large number of requests for camera frames already in flight, and for some controls _(`exposure time` and `analogue gain` specifically)_, the camera may actually take several frames to apply the updates.

    ??? info "Using `with` construct for Guaranteed Camera Control Updates at Runtime"

        While directly modifying using `set_controls` method might seem convenient, it doesn't guarantee that all camera control settings are applied within the same frame at runtime. The `with` construct provides a structured approach to managing camera control updates in real-time. Here's how to use it:

        ```python
        # import required libraries
        from vidgear.gears import PiGear

        # formulate initial configurational parameters
        options = {"controls": {"ExposureTime": 5000, "AnalogueGain": 1.0}}

        # open pi video stream with these parameters
        stream = PiGear(logging=True, **options).start() 
        
        # Enter context manager and set runtime controls
        # Within this block, the controls are guaranteed to be applied atomically
        with stream.stream.controls as controls:  
            controls.ExposureTime = 10000  # Set new exposure time
            controls.AnalogueGain = 1.0     # Set new analogue gain

        # ...rest of code goes here...

        # safely close video stream
        stream.stop()
        ```

    ```python linenums="1" hl_lines="7 37"
    # import required libraries
    from vidgear.gears import PiGear
    import cv2

    # formulate initial configurational parameters
    # set brightness to -0.5 (dark)
    options = {"controls": {"Brightness": -0.5}}

    # open pi video stream with these parameters
    stream = PiGear(logging=True, **options).start() 

    # loop over
    while True:

        # read frames from stream
        frame = stream.read()

        # check for frame if Nonetype
        if frame is None:
            break


        # {do something with the frame here}


        # Show output window
        cv2.imshow("Output Frame", frame)

        # check for 'q' key if pressed
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        
        # check for 'z' key if pressed
        if key == ord("z"):
            # change brightness to 0.5 (bright)
            stream.stream.set_controls({"Brightness": 0.5})

    # close output window
    cv2.destroyAllWindows()

    # safely close video stream
    stream.stop()
    ``` 

=== "Legacy Picamera backend"

    > You can also use the `stream` global parameter in PiGear with the`picamera` backend to feed any [`picamera`](https://picamera.readthedocs.io/en/release-1.10/api_camera.html) parameters at runtime after the camera has started.

    ???+ danger "PiGear API switches to the legacy `picamera`backend if the `picamera2` library is unavailable."
    
        It is advised to enable logging(`logging=True`) to see which backend is being used.

        !!! failure "The `picamera` library is built on the legacy camera stack that is NOT _(and never has been)_ supported on 64-bit OS builds."

        !!! note "You could also enforce the legacy picamera API backend in PiGear by using the [`enforce_legacy_picamera`](../gears/pigear/params/#options) optional parameter boolean attribute."

    In this example we will set initial Camera Module's `brightness` value `80` _(brighter)_, and will change it `30` _(darker)_ when ++"Z"++ key is pressed at runtime:

    ```python linenums="1" hl_lines="7 37"
    # import required libraries
    from vidgear.gears import PiGear
    import cv2

    # formulate initial configurational parameters 
    # set brightness to `80` (bright)
    options = {"brightness": 80} 

    # open pi video stream with these parameters
    stream = PiGear(logging=True, **options).start() 

    # loop over
    while True:

        # read frames from stream
        frame = stream.read()

        # check for frame if Nonetype
        if frame is None:
            break


        # {do something with the frame here}


        # Show output window
        cv2.imshow("Output Frame", frame)

        # check for 'q' key if pressed
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

        # check for 'z' key if pressed
        if key == ord("z"):
            # change brightness to `30` (darker)
            stream.stream.brightness = 30

    # close output window
    cv2.destroyAllWindows()

    # safely close video stream
    stream.stop()
    ``` 

## Accessing Multiple Camera through its Index in PiGear API 

> With the [`camera_num`](../gears/pigear/params/#camera_num) parameter in the PiGear API, you can easily select the camera index to be used as the source, allowing you to drive these multiple cameras simultaneously from within a single Python session. 

!!! failure "The `camera_num` value can only be zero or greater, otherwise, PiGear API will log a warning and use index `0` instead."

=== "New Picamera2 backend"

    With the `picamera2` backend, you can use the `camera_num` parameter in PiGear to select the camera index to be used as the source if you have multiple **Raspberry Pi camera modules _(such as CM4)_** and/or **USB cameras** connected simultaneously to your Raspberry Pi.

    ??? tip "Accessing metadata about connected cameras."
        You can call the `global_camera_info()` method of the Picamera2 object available with `stream` global parameter in PiGear API to find out what cameras are attached. This returns a list containing one dictionary for each camera, ordered according the camera number you would pass to the `camera_num` parameter in PiGear API to open that device. The dictionary contains:

        - `Model` : the model name of the camera, as advertised by the camera driver.
        - `Location` : a number reporting how the camera is mounted, as reported by `libcamera`.
        - `Rotation` : how the camera is rotated for normal operation, as reported by `libcamera`.
        - `Id` : an identifier string for the camera, indicating how the camera is connected. 

        You should always check this list to discover which camera is which as the order can change when the system boots or USB cameras are re-connected as follows:

        ```python
        # import required libraries
        from vidgear.gears import PiGear

        # open any pi video stream
        stream = PiGear()

        #display all available cameras metadata
        print(stream.stream.global_camera_info())

        # safely close video stream
        stream.stop()
        ```

    !!! info "The PiGear API can accurately differentiate between USB and Raspberry Pi camera modules by utilizing the camera's metadata."

    In this example, we will select the USB Camera connected at index `1` on the Raspberry Pi as the primary source for extracting frames in PiGear API:

    ??? failure "Limited support for USB Cameras"

        This example also works with USB Cameras, However:

        - Users should assume that features such as: **Camera controls** (`"controls"`), **Transformations** (`"transform"`), **Queue** (`"queue"`) , and **Buffer Count** (`"buffer_count"`) that are supported on Raspberry Pi cameras, and so forth, are not available on USB Cameras. 
        - Hot-plugging of USB cameras is also **NOT** supported - PiGear API should be completely shut down and restarted when cameras are added or removed.

    !!! alert "This example assumes a USB Camera is connected at index `1`, and some other camera connected at index `0` on your Raspberry Pi."

    ```python linenums="1" hl_lines="7 10-12"
    # import required libraries
    from vidgear.gears import PiGear
    import cv2

    # formulate `format` Picamera2 API configurational
    # parameter for USB camera (`MJPEG` frames are RGB)
    options = {"format": "MJPEG"}

    # open pi video stream at index `1` with defined parameters
    stream = PiGear(
        camera_num=1, resolution=(640, 480), colorspace="COLOR_RGB2BGR", logging=True, **options
    ).start()

    # loop over
    while True:

        # read frames from stream
        frame = stream.read()

        # check for frame if Nonetype
        if frame is None:
            break

        # {do something with the frame here}

        # Show output window
        cv2.imshow("Output Frame", frame)

        # check for 'q' key if pressed
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

    # close output window
    cv2.destroyAllWindows()

    # safely close video stream
    stream.stop()
    ``` 
=== "Legacy Picamera backend"

    !!! warning "With the Picamera backend, you should not change the `camera_num` parameter unless you are using the [**Raspberry Pi 3/3+/4 Compute Module IO Boards**](https://www.raspberrypi.org/documentation/hardware/computemodule/cmio-camera.md) or third party [**Arducam Camarray Multiple Camera Solutions**](https://www.arducam.com/arducam-camarray-solutions/), which supports attaching multiple camera modules to the same Raspberry Pi board using appropriate I/O connections."
    
    You can use the `camera_num` parameter in PiGear with the `picamera` backend to select the camera index to be used as the source if you have multiple Raspberry Pi camera modules connected.

    ???+ danger "PiGear API switches to the legacy `picamera`backend if the `picamera2` library is unavailable."

        It is advised to enable logging(`logging=True`) to see which backend is being used.

        !!! failure "The `picamera` library is built on the legacy camera stack that is NOT _(and never has been)_ supported on 64-bit OS builds."

        !!! note "You could also enforce the legacy picamera API backend in PiGear by using the [`enforce_legacy_picamera`](../gears/pigear/params/#options) optional parameter boolean attribute."

    In this example, we will select the Camera Module connected at index `1` on the Raspberry Pi as the primary source for extracting frames in PiGear API:

    !!! alert "This example assumes a Camera Module is connected at index `1` on your Raspberry Pi."

    ```python linenums="1" hl_lines="17"
    # import required libraries
    from vidgear.gears import PiGear
    import cv2

    # formulate various Picamera API 
    # configurational parameters
    options = {
        "hflip": True,
        "exposure_mode": "auto",
        "iso": 800,
        "exposure_compensation": 15,
        "awb_mode": "horizon",
        "sensor_mode": 0,
    }

    # open pi video stream at index `1` with defined parameters
    stream = PiGear(camera_num=1, resolution=(640, 480), framerate=60, logging=True, **options).start()

    # loop over
    while True:

        # read frames from stream
        frame = stream.read()

        # check for frame if Nonetype
        if frame is None:
            break

        # {do something with the frame here}

        # Show output window
        cv2.imshow("Output Frame", frame)

        # check for 'q' key if pressed
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

    # close output window
    cv2.destroyAllWindows()

    # safely close video stream
    stream.stop()
    ``` 

&thinsp;

&nbsp;

## Accessing Per-frame Metadata in PiGear API with Picamera2 Backend

> With the Picamera2 backend, every frame comes with its Picamera2 metadata _(such as `SensorTimestamp`, `ExposureTime`, `AnalogueGain`, `Lux`, AI Camera output tensors, etc.)_ as a dictionary. Use `read(return_metadata=True)` to get a `(frame, metadata)` tuple from the same capture. The `metadata` attribute also holds the latest frame's metadata. Metadata is `None` with the legacy Picamera backend.

!!! tip "Prefer `read(return_metadata=True)` over reading `frame` and `metadata` separately, since a newer frame can arrive between two separate reads."

!!! note "USB cameras only report `SensorTimestamp`."

In this example, we will print the timestamp and exposure time of each frame:

```python linenums="1" hl_lines="11"
# import required libraries
from vidgear.gears import PiGear

# open pi video stream with default parameters
stream = PiGear(logging=True).start()

# loop over
for _ in range(100):

    # read frames and their metadata from stream
    frame, metadata = stream.read(return_metadata=True)

    # check for frame if Nonetype
    if frame is None:
        break

    # print metadata of this frame
    print(metadata["SensorTimestamp"], metadata["ExposureTime"])

    # {do something with the frame here}

# safely close video stream
stream.stop()
```

&nbsp;

## Using PiGear API with Raspberry Pi AI Camera _(IMX500)_

> The [Raspberry Pi AI Camera](https://www.raspberrypi.com/documentation/accessories/ai-camera.html) runs neural network models on the IMX500 sensor itself. The output tensors come back in each frame's metadata, so with the Picamera2 backend you can get them with `read(return_metadata=True)` and decode them with Picamera2's `IMX500` helper class. These examples are adapted from the official [picamera2-examples ➶](https://github.com/raspberrypi/picamera2-examples/tree/main/examples/imx500) for PiGear API.

??? info "Prerequisites"

    Install the IMX500 firmware, models and example dependencies as follows:

    ```sh
    sudo apt update && sudo apt full-upgrade
    sudo apt install imx500-all python3-opencv python3-munkres
    sudo reboot
    ```

    Models are installed in `/usr/share/imx500-models/`.

!!! warning "Important"

    - The `IMX500` object must be created **before** PiGear opens the camera, since it loads the network firmware onto the sensor.
    - The first run uploads the network firmware to the camera, which can take a minute or more. Call `imx500.show_network_fw_progress_bar()` before PiGear to see progress.
    - PiGear's underlying `Picamera2` object is available as `stream.stream`. The `IMX500` helpers that need it, such as `convert_inference_coords()`, take `stream.stream`.
    - Upstream examples use `buffer_count=12` and the network's `inference_rate` as framerate, and so do these examples.

=== "Object Detection"

    In this example, we will detect objects with the MobileNet SSD model and draw labelled boxes on the frames:

    ```python linenums="1"
    # import required libraries
    from vidgear.gears import PiGear
    from picamera2.devices import IMX500
    from picamera2.devices.imx500 import NetworkIntrinsics
    import cv2

    # load object detection model (before opening the camera)
    imx500 = IMX500("/usr/share/imx500-models/imx500_network_ssd_mobilenetv2_fpnlite_320x320_pp.rpk")
    intrinsics = imx500.network_intrinsics or NetworkIntrinsics()
    intrinsics.task = "object detection"
    if intrinsics.labels is None:
        # COCO labels from https://github.com/raspberrypi/picamera2-examples/blob/main/examples/imx500/assets/coco_labels.txt
        with open("coco_labels.txt", "r") as f:
            intrinsics.labels = f.read().splitlines()
    intrinsics.update_with_defaults()
    labels = [l for l in intrinsics.labels if l and l != "-"] if intrinsics.ignore_dash_labels else intrinsics.labels

    # show firmware upload progress, then open AI camera stream
    imx500.show_network_fw_progress_bar()
    stream = PiGear(
        camera_num=imx500.camera_num,
        resolution=(640, 480),
        framerate=intrinsics.inference_rate,
        buffer_count=12,
        logging=True,
    ).start()
    if intrinsics.preserve_aspect_ratio:
        imx500.set_auto_aspect_ratio()

    # loop over
    while True:

        # read frames and their metadata from stream
        frame, metadata = stream.read(return_metadata=True)

        # check for frame if Nonetype
        if frame is None:
            break

        # read output tensors (`None` until the network is running)
        outputs = imx500.get_outputs(metadata, add_batch=True)
        if outputs is not None:
            boxes, scores, classes = outputs[0][0], outputs[1][0], outputs[2][0]
            if intrinsics.bbox_normalization:
                boxes = boxes / imx500.get_input_size()[1]
            if intrinsics.bbox_order == "xy":
                boxes = boxes[:, [1, 0, 3, 2]]
            for box, score, category in zip(boxes, scores, classes):
                if score > 0.55:
                    # scale box from model input to output frame
                    x, y, w, h = imx500.convert_inference_coords(box, metadata, stream.stream)
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    label = "{} ({:.2f})".format(labels[int(category)], score)
                    cv2.putText(frame, label, (x + 5, y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

        # show output window
        cv2.imshow("Output Frame", frame)

        # check for 'q' key if pressed
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

    # close output window
    cv2.destroyAllWindows()

    # safely close video stream
    stream.stop()
    ```

=== "Image Classification"

    In this example, we will classify frames with the MobileNet V2 model and print the top 3 labels:

    ```python linenums="1"
    # import required libraries
    from vidgear.gears import PiGear
    from picamera2.devices import IMX500
    from picamera2.devices.imx500 import NetworkIntrinsics
    from picamera2.devices.imx500.postprocess import softmax
    import numpy as np
    import cv2

    # load classification model (before opening the camera)
    imx500 = IMX500("/usr/share/imx500-models/imx500_network_mobilenet_v2.rpk")
    intrinsics = imx500.network_intrinsics or NetworkIntrinsics()
    intrinsics.task = "classification"
    if intrinsics.labels is None:
        # ImageNet labels from https://github.com/raspberrypi/picamera2-examples/blob/main/examples/imx500/assets/imagenet_labels.txt
        with open("imagenet_labels.txt", "r") as f:
            intrinsics.labels = f.read().splitlines()
    intrinsics.update_with_defaults()
    labels = intrinsics.labels

    # show firmware upload progress, then open AI camera stream
    imx500.show_network_fw_progress_bar()
    stream = PiGear(
        camera_num=imx500.camera_num,
        framerate=intrinsics.inference_rate,
        buffer_count=12,
        logging=True,
    ).start()

    # loop over
    while True:

        # read frames and their metadata from stream
        frame, metadata = stream.read(return_metadata=True)

        # check for frame if Nonetype
        if frame is None:
            break

        # read output tensor (`None` until the network is running)
        outputs = imx500.get_outputs(metadata)
        if outputs is not None:
            scores = softmax(outputs[0]) if intrinsics.softmax else outputs[0]
            if len(scores) == 1000 and len(labels) == 1001:
                labels = labels[1:]  # drop background label
            top3 = np.argsort(-scores)[:3]
            for i, idx in enumerate(top3):
                text = "{}: {:.3f}".format(labels[idx], scores[idx])
                cv2.putText(frame, text, (5, 15 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

        # show output window
        cv2.imshow("Output Frame", frame)

        # check for 'q' key if pressed
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

    # close output window
    cv2.destroyAllWindows()

    # safely close video stream
    stream.stop()
    ```

!!! example "For pose estimation and segmentation, see the `imx500_pose_estimation_higherhrnet_demo.py` and `imx500_segmentation_demo.py` scripts in [picamera2-examples ➶](https://github.com/raspberrypi/picamera2-examples/tree/main/examples/imx500). Their output tensor handling works the same way with `read(return_metadata=True)`."

&nbsp;

## Using PiGear API with Raspberry Pi AI Kit/HAT+ _(Hailo)_

> The [Raspberry Pi AI Kit and AI HAT+](https://www.raspberrypi.com/documentation/computers/ai.html) run neural networks on a Hailo accelerator. Unlike the AI Camera, inference runs on the frames themselves, so PiGear frames are resized to the model's input size and passed to Picamera2's `Hailo` helper class. This example is adapted from the official [picamera2-examples ➶](https://github.com/raspberrypi/picamera2-examples/blob/main/examples/hailo/detect.py) for PiGear API.

??? info "Prerequisites"

    Install the Hailo runtime and models as follows:

    ```sh
    sudo apt update && sudo apt full-upgrade
    sudo apt install hailo-all python3-opencv
    sudo reboot
    ```

    Models are installed in `/usr/share/hailo-models/`. Labels for COCO models are in [`coco.txt` ➶](https://github.com/raspberrypi/picamera2-examples/blob/main/examples/hailo/coco.txt).

!!! note "PiGear frames are BGR, while Hailo models expect RGB input. The example converts each frame with `cv2.cvtColor()` before inference."

In this example, we will detect objects with a YOLOv8 model and draw labelled boxes on the frames:

```python linenums="1"
# import required libraries
from vidgear.gears import PiGear
from picamera2.devices import Hailo
import cv2

# load the YOLOv8 model (use `/usr/share/hailo-models/yolov8m_h10.hef` on Hailo-10H devices)
with Hailo("/usr/share/hailo-models/yolov8s_h8l.hef") as hailo:
    model_h, model_w, _ = hailo.get_input_shape()
    with open("coco.txt", "r", encoding="utf-8") as f:
        class_names = f.read().splitlines()

    # open pi video stream at 1280x960
    stream = PiGear(resolution=(1280, 960), framerate=30, logging=True).start()

    # loop over
    while True:

        # read frames from stream
        frame = stream.read()

        # check for frame if Nonetype
        if frame is None:
            break

        # run inference on a resized RGB copy of the frame
        model_input = cv2.cvtColor(cv2.resize(frame, (model_w, model_h)), cv2.COLOR_BGR2RGB)
        results = hailo.run(model_input)

        # draw detections, scaled from normalized coordinates to the frame size
        h, w = frame.shape[:2]
        for class_id, detections in enumerate(results):
            for y0, x0, y1, x1, score in detections:
                if score >= 0.5:
                    p0, p1 = (int(x0 * w), int(y0 * h)), (int(x1 * w), int(y1 * h))
                    cv2.rectangle(frame, p0, p1, (0, 255, 0), 2)
                    label = "{} {}%".format(class_names[class_id], int(score * 100))
                    cv2.putText(frame, label, (p0[0] + 5, p0[1] + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        # show output window
        cv2.imshow("Output Frame", frame)

        # check for 'q' key if pressed
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

    # close output window
    cv2.destroyAllWindows()

    # safely close video stream
    stream.stop()
```

&nbsp;
