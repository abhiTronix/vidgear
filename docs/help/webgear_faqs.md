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

# WebGear FAQs

&thinsp;

## What is WebGear API and what does it do?

**Answer:** WebGear is a powerful [ASGI](https://asgi.readthedocs.io/en/latest/) Video-Broadcaster API ideal for transmitting [Motion-JPEG](https://en.wikipedia.org/wiki/Motion_JPEG)-frames from a single source to multiple recipients via the browser. _For more info. see [WebGear doc ➶](../gears/webgear/)_

&thinsp;

## How to get started with WebGear API?

**Answer:** First, refer to the [Switching from OpenCV](../switch_from_cv/#switching-the-videocapture-apis) guide, then go through [WebGear documentation](../gears/webgear/). If you still have doubts, ask us on [Gitter ➶](https://gitter.im/vidgear/community) Community channel.

&thinsp;

## "WebGear is throwing `ModuleNotFoundError` on importing", Why?

**Answer:** This error means, VidGear is installed **WITHOUT asyncio package support** on your machine. For this support, see [Requirements ➶](../gears/webgear/usage/#requirements).

&thinsp;

## Can WebGear always need Active Internet Connection?

**Answer:** No. Since vidgear `v0.3.9`, default data-files are bundled with vidgear package itself, and its [Auto-Generation Process ➶](../gears/webgear/#auto-generation-process) just copies them locally, so WebGear works fully offline. You can also copy files manually from [**vidgear repository**](https://github.com/abhiTronix/vidgear/tree/master/vidgear/gears/asyncio/webdata/webgear), otherwise you can also add [your own custom files](../gears/webgear/advanced/#rules-for-altering-webgear-files-and-folders). _For more information see [Data-Files Auto-Generation WorkFlow ➶](../gears/webgear/#data-files-auto-generation-workflow-for-webgear)_

&thinsp;

## Is it possible to stream on a different device on the network with WebGear?

!!! alert "If you set `"0.0.0.0"` as host value instead of `"localhost"` on Host Machine, then you must still use http://localhost:8000/ to access stream on that same host machine browser."

For accessing WebGear on different Client Devices on the network, use `"0.0.0.0"` as host value instead of `"localhost"` on Host Machine. Then type the IP-address of source machine followed by the defined `port` value in your desired Client Device's browser (for e.g. http://192.27.0.101:8000) to access the stream.

&thinsp;

## Can I manually place default files for WebGear?

**Answer:** Yes, you can either copy default files from [vidgear repository](https://github.com/abhiTronix/vidgear/tree/master/vidgear/gears/asyncio/webdata/webgear), and manually place at [default location](../gears/webgear/#default-location), OR, you can yourself create the require three critical files _(i.e `index.html`, `404.html` & `500.html`)_  inside `templates` folder, and two script files _(i.e `custom.js` & `videoFrameDecoderWorker.js`)_ inside `static/js` folder at the [default location](../gears/webgear/#default-location). _For more information see [Data-Files Auto-Generation WorkFlow ➶](../gears/webgear/#data-files-auto-generation-workflow-for-webgear)_

&thinsp;

## How to send OpenCV frames directly to Webgear Server?

**Answer:** See [this usage example ➶](../gears/webgear/advanced/#using-webgear-with-a-custom-sourceopencv).

&thinsp;

## How can I add my custom WebPage to WebGear?

**Answer:** See [this usage example ➶](../gears/webgear/advanced/#using-webgear-with-custom-webpage-routes).

&thinsp;

## How can to add CORS headers to WebGear?

**Answer:** See [this usage example ➶](../gears/webgear/advanced/#using-webgear-with-middlewares).

&thinsp;

## Can I change the default location?

**Answer:** Yes, you can use WebGear's [`custom_data_location`](../gears/webgear/params/#webgear-specific-attributes) attribute of `option` parameter in WebGear API, to change [default location](../gears/webgear/#default-location) to somewhere else.

&thinsp;

## Can I delete/rename the WebGear default data?

**Answer:** Yes, but you've to follow [these rules ➶](../gears/webgear/advanced/#rules-for-altering-webgear-files-and-folders)

&thinsp;

## What Web browser are supported by WebGear API?

**Answer:** All modern browser with Javascript support are supported by WebGear in MJPEG mode. Low-latency [H.264 streaming](../gears/webgear/usage/#bare-minimum-usage-with-low-latency-h264-streaming) additionally needs [WebCodecs](https://developer.mozilla.org/en-US/docs/Web/API/WebCodecs_API) support _(Chrome/Edge 94+, Safari 16.4+, Firefox 130+)_, otherwise WebGear's Default Theme automatically falls back to MJPEG. If not, then discuss with us on [Gitter ➶](https://gitter.im/vidgear/community) Community channel.

&thinsp;

## How to stream low-latency H.264 video with WebGear?

**Answer:** Set [`streaming_mode="h264"`](../gears/webgear/params/#streaming_mode) parameter, and make sure FFmpeg with `libx264` is installed. See [this usage example ➶](../gears/webgear/usage/#bare-minimum-usage-with-low-latency-h264-streaming).

&thinsp;

## Why does WebGear show MJPEG instead of H.264 on other devices in my network?

**Answer:** Browsers only expose the WebCodecs API in [Secure Contexts](https://developer.mozilla.org/en-US/docs/Web/Security/Secure_Contexts) _(i.e. `https://` or `http://localhost`)_. Accessing WebGear via plain `http://<ip-address>:8000` from another device therefore falls back to MJPEG _(HUD shows `fallback` status, and browser console logs the reason)_. Serve WebGear over HTTPS with Uvicorn's `ssl_keyfile`/`ssl_certfile` parameters to use H.264 on the network.

&thinsp;

## Is `enablePiCamera` parameter still supported in WebGear?

**Answer:** `enablePiCamera` is **deprecated** in WebGear. Use `api=Backend.PIGEAR` instead. Example:

```python
from vidgear.gears.asyncio import WebGear
from vidgear.gears.helper import Backend

# ✅ new way
web = WebGear(api=Backend.PIGEAR, ...)

# ❌ old/deprecated way
web = WebGear(enablePiCamera=True, ...)
```

&thinsp;

## How do I use the FFGear backend with WebGear?

**Answer:** Pass `api=Backend.FFGEAR` to WebGear to use [FFGear](../gears/ffgear/) for hardware-accelerated FFmpeg-powered decoding. See [Bonus Examples ➶](../help/webgear_ex/#using-webgear-with-ffgear-backend) for usage.

&thinsp;
