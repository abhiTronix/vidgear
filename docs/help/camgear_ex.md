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

# CamGear Bonus Examples

&thinsp; 

## Synchronizing Two Sources in CamGear

In this example both streams and corresponding frames will be processed synchronously i.e. with no delay:

!!! danger "Using same source with more than one instances of CamGear can lead to [Global Interpreter Lock (GIL)](https://wiki.python.org/moin/GlobalInterpreterLock#:~:text=In%20CPython%2C%20the%20global%20interpreter,conditions%20and%20ensures%20thread%20safety.&text=The%20GIL%20can%20degrade%20performance%20even%20when%20it%20is%20not%20a%20bottleneck.) that degrades performance even when it is not a bottleneck."

```python linenums="1"
# import required libraries
from vidgear.gears import CamGear
import cv2
import time

# define and start the stream on first source ( For e.g #0 index device)
stream1 = CamGear(source=0, logging=True).start() 

# define and start the stream on second source ( For e.g #1 index device)
stream2 = CamGear(source=1, logging=True).start() 

# infinite loop
while True:
    
    frameA = stream1.read()
    # read frames from stream1

    frameB = stream2.read()
    # read frames from stream2

    # check if any of two frame is None
    if frameA is None or frameB is None:
        #if True break the infinite loop
        break
    
    # do something with both frameA and frameB here
    cv2.imshow("Output Frame1", frameA)
    cv2.imshow("Output Frame2", frameB)
    # Show output window of stream1 and stream 2 separately

    key = cv2.waitKey(1) & 0xFF
    # check for 'q' key-press
    if key == ord("q"):
        #if 'q' key-pressed break out
        break

    if key == ord("w"):
        #if 'w' key-pressed save both frameA and frameB at same time
        cv2.imwrite("Image-1.jpg", frameA)
        cv2.imwrite("Image-2.jpg", frameB)
        #break   #uncomment this line to break out after taking images

cv2.destroyAllWindows()
# close output window

# safely close both video streams
stream1.stop()
stream2.stop()
```

&thinsp;

## Using variable `yt_dlp` parameters in CamGear

CamGear provides exclusive attributes `STREAM_RESOLUTION` _(for specifying stream resolution)_ & `STREAM_PARAMS` _(for specifying underlying API(e.g. `yt_dlp`) parameters)_ with its [`options`](../gears/camgear/params/#options) dictionary parameter. 

The complete usage example is as follows: 

!!! tip "More information on `STREAM_RESOLUTION` & `STREAM_PARAMS` attributes can be found [here ➶](../gears/camgear/advanced/source_params/#exclusive-camgear-attributes)"

```python linenums="1" hl_lines="6"
# import required libraries
from vidgear.gears import CamGear
import cv2

# specify attributes
options = {"STREAM_RESOLUTION": "720p", "STREAM_PARAMS": {"nocheckcertificate": True}}

# Add YouTube Video URL as input source (for e.g https://youtu.be/bvetuLwJIkA)
# and enable Stream Mode (`stream_mode = True`)
stream = CamGear(
    source="https://youtu.be/bvetuLwJIkA", stream_mode=True, logging=True, **options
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
    cv2.imshow("Output", frame)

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


## Using CamGear for capturing RTSP/RTMP URLs

You can open any network stream _(such as RTSP/RTMP)_ just by providing its URL directly to CamGear's [`source`](../gears/camgear/params/#source) parameter. 

Here's a high-level wrapper code around CamGear API to enable auto-reconnection during capturing: 

??? new "New in v0.2.2" 
    This example was added in `v0.2.2`.

??? tip "Enforcing UDP stream"
    
    You can easily enforce UDP for RTSP streams inplace of default TCP, by putting following lines of code on the top of your existing code:

    ```python
    # import required libraries
    import os

    # enforce UDP
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;udp"
    ```

    Finally, use [`backend`](../gears/camgear/params/#backend) parameter value as `backend=cv2.CAP_FFMPEG` in CamGear.


```python linenums="1"
from vidgear.gears import CamGear
import cv2
import datetime
import time


class Reconnecting_CamGear:
    def __init__(self, cam_address, reset_attempts=50, reset_delay=5):
        self.cam_address = cam_address
        self.reset_attempts = reset_attempts
        self.reset_delay = reset_delay
        self.source = CamGear(source=self.cam_address).start()
        self.running = True

    def read(self):
        if self.source is None:
            return None
        if self.running and self.reset_attempts > 0:
            frame = self.source.read()
            if frame is None:
                self.source.stop()
                self.reset_attempts -= 1
                print(
                    "Re-connection Attempt-{} occured at time:{}".format(
                        str(self.reset_attempts),
                        datetime.datetime.now().strftime("%m-%d-%Y %I:%M:%S%p"),
                    )
                )
                time.sleep(self.reset_delay)
                self.source = CamGear(source=self.cam_address).start()
                # return previous frame
                return self.frame
            else:
                self.frame = frame
                return frame
        else:
            return None

    def stop(self):
        self.running = False
        self.reset_attempts = 0
        self.frame = None
        if not self.source is None:
            self.source.stop()


if __name__ == "__main__":
    # open any valid video stream
    stream = Reconnecting_CamGear(
        cam_address="rtsp://wowzaec2demo.streamlock.net/vod/mp4:BigBuckBunny_115k.mov",
        reset_attempts=20,
        reset_delay=5,
    )

    # loop over
    while True:

        # read frames from stream
        frame = stream.read()

        # check for frame if None-type
        if frame is None:
            break

        # {do something with the frame here}

        # Show output window
        cv2.imshow("Output", frame)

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


## Using CamGear with Deep Learning models in OpenCV

CamGear can feed frames to OpenCV's deep-learning and computer-vision APIs directly. The following examples work with both OpenCV 4.x and 5.x, and use models from the [OpenCV Zoo ➶](https://github.com/opencv/opencv_zoo).

!!! warning "Removed in OpenCV 5.x"

    OpenCV 5.x wheels no longer provide Haar/LBP cascades (`cv2.CascadeClassifier`), `cv2.HOGDescriptor`, the `cv2.ml` module, and the Caffe, Darknet and TensorFlow importers of `cv2.dnn`. Use ONNX models with `cv2.dnn.readNetFromONNX`, or the model-based APIs below, instead.

??? tip "Downloading the models"

    Download the models from `https://github.com/opencv/opencv_zoo/raw/main/models/<model>`, where `<model>` is:

    - `face_detection_yunet/face_detection_yunet_2023mar.onnx` _(Face detection)_
    - `object_detection_yolox/object_detection_yolox_2022nov.onnx` _(Object detection)_
    - `object_tracking_vittrack/object_tracking_vittrack_2023sep.onnx` _(Object tracking)_

=== "Face detection (YuNet)"

    !!! info "`cv2.FaceDetectorYN` requires OpenCV 4.5.4 or newer."

    ```python
    # import required libraries
    from vidgear.gears import CamGear
    import cv2

    # open any valid video stream(for e.g `myvideo.mp4` file)
    stream = CamGear(source="myvideo.mp4").start()
    detector = None

    # loop over
    while True:

        # read frames from stream
        frame = stream.read()

        # check for frame if Nonetype
        if frame is None:
            break

        if detector is None:
            # input size must match the frame size (width, height)
            detector = cv2.FaceDetectorYN.create(
                "face_detection_yunet_2023mar.onnx", "", (frame.shape[1], frame.shape[0]), 0.8
            )

        # `faces` is None when nothing is found
        _, faces = detector.detect(frame)
        for x, y, w, h in [] if faces is None else faces[:, :4].astype(int):
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # Show output window
        cv2.imshow("Faces", frame)

        # check for 'q' key if pressed
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    # close output window
    cv2.destroyAllWindows()

    # safely close video stream
    stream.stop()
    ```

=== "Object detection (YOLOX)"

    ```python
    # import required libraries
    from vidgear.gears import CamGear
    import numpy as np
    import cv2

    SIZE = 640
    net = cv2.dnn.readNetFromONNX("object_detection_yolox_2022nov.onnx")

    # grid offsets and strides for decoding YOLOX outputs
    grids, strides = [], []
    for s in (8, 16, 32):
        xv, yv = np.meshgrid(np.arange(SIZE // s), np.arange(SIZE // s))
        grids.append(np.stack((xv, yv), 2).reshape(-1, 2))
        strides.append(np.full((grids[-1].shape[0], 1), s))
    grids, strides = np.concatenate(grids), np.concatenate(strides)


    def detect(frame, conf=0.5, nms=0.5):
        # letterbox to SIZE x SIZE (YOLOX expects BGR, 0-255, no scaling)
        r = min(SIZE / frame.shape[0], SIZE / frame.shape[1])
        resized = cv2.resize(frame, (int(frame.shape[1] * r), int(frame.shape[0] * r)))
        padded = np.full((SIZE, SIZE, 3), 114, np.uint8)
        padded[: resized.shape[0], : resized.shape[1]] = resized
        net.setInput(cv2.dnn.blobFromImage(padded))
        out = np.asarray(net.forward()).reshape(-1, 85).astype(np.float32)
        out[:, :2] = (out[:, :2] + grids) * strides
        out[:, 2:4] = np.exp(out[:, 2:4]) * strides
        scores = out[:, 4:5] * out[:, 5:]
        boxes = np.column_stack(
            (out[:, 0] - out[:, 2] / 2, out[:, 1] - out[:, 3] / 2, out[:, 2], out[:, 3])
        ) / r
        keep = cv2.dnn.NMSBoxes(boxes.tolist(), scores.max(1).tolist(), conf, nms)
        return [
            (boxes[i].astype(int), int(scores[i].argmax()), float(scores[i].max()))
            for i in np.asarray(keep).flatten().astype(int)
        ]


    # open any valid video stream(for e.g `myvideo.mp4` file)
    stream = CamGear(source="myvideo.mp4").start()

    # loop over
    while True:

        # read frames from stream
        frame = stream.read()

        # check for frame if Nonetype
        if frame is None:
            break

        # `class_id` is a COCO class index
        for (x, y, w, h), class_id, score in detect(frame):
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(
                frame, "{}: {:.2f}".format(class_id, score), (x, y - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2,
            )

        # Show output window
        cv2.imshow("Objects", frame)

        # check for 'q' key if pressed
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    # close output window
    cv2.destroyAllWindows()

    # safely close video stream
    stream.stop()
    ```

=== "Object tracking (VitTrack)"

    !!! info "`cv2.TrackerVit` requires OpenCV 4.9 or newer."

    ```python
    # import required libraries
    from vidgear.gears import CamGear
    import cv2

    params = cv2.TrackerVit_Params()
    params.net = "object_tracking_vittrack_2023sep.onnx"
    tracker = cv2.TrackerVit.create(params)

    # open any valid video stream(for e.g `myvideo.mp4` file)
    stream = CamGear(source="myvideo.mp4").start()

    # initialize tracker with (x, y, w, h) box on the first frame, or use cv2.selectROI
    tracker.init(stream.read(), (540, 260, 200, 200))

    # loop over
    while True:

        # read frames from stream
        frame = stream.read()

        # check for frame if Nonetype
        if frame is None:
            break

        located, (x, y, w, h) = tracker.update(frame)
        if located:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # Show output window
        cv2.imshow("Tracking", frame)

        # check for 'q' key if pressed
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    # close output window
    cv2.destroyAllWindows()

    # safely close video stream
    stream.stop()
    ```

=== "Motion detection (MOG2)"

    !!! info "This example uses background subtraction, and needs no model file."

    ```python
    # import required libraries
    from vidgear.gears import CamGear
    import numpy as np
    import cv2

    # open any valid video stream(for e.g `myvideo.mp4` file)
    stream = CamGear(source="myvideo.mp4").start()
    subtractor = cv2.createBackgroundSubtractorMOG2(history=100, varThreshold=25, detectShadows=False)
    kernel = np.ones((5, 5), np.uint8)

    # loop over
    while True:

        # read frames from stream
        frame = stream.read()

        # check for frame if Nonetype
        if frame is None:
            break

        mask = cv2.morphologyEx(subtractor.apply(frame), cv2.MORPH_OPEN, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            if cv2.contourArea(contour) > 1500:
                x, y, w, h = cv2.boundingRect(contour)
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)

        # Show output window
        cv2.imshow("Motion", frame)

        # check for 'q' key if pressed
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    # close output window
    cv2.destroyAllWindows()

    # safely close video stream
    stream.stop()
    ```

&thinsp;
