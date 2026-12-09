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

# WebGear_RTC FAQs

&thinsp;

## What is WebGear_RTC API and what does it do?

**Answer:** WebGear_RTC utilizes [WebRTC](https://webrtc.org/) technology under the hood, which makes it suitable for building powerful video-streaming solutions for all modern browsers as well as native clients available on all major platforms. _For more info. see [WebGear_RTC doc ➶](../gears/webgear_rtc/)_

&thinsp;

## How to get started with WebGear_RTC API?

**Answer:** First, refer to the [Switching from OpenCV](../switch_from_cv/#switching-the-videocapture-apis) guide, then go through [WebGear_RTC documentation](../gears/webgear_rtc/). If you still have doubts, ask us on [Gitter ➶](https://gitter.im/vidgear/community) Community channel.

&thinsp;

## How WebGear_RTC is different to WebGear API, which should I choose?

**Answer:** WebGear_RTC is similar to [WeGear API](../gears/webgear/) in many aspects but utilizes [WebRTC](https://webrtc.org/) technology under the hood instead of Motion JPEG. You can choose any API according to your application, but the quality would be better on WebGear API, on-the-other-hand latency would be better on WebGear_RTC API. Also, WebRTC protocol accepts a wide range of devices, whereas WebGear is limited only to modern browsers. 

&thinsp;

## "WebGear_RTC is throwing `ModuleNotFoundError` on importing", Why?

**Answer:** This error means, VidGear is installed **WITHOUT asyncio package support** on your machine. For this support, see [Requirements ➶](../gears/webgear_rtc/usage/#requirements).

&thinsp;

## Can WebGear_RTC always need Active Internet Connection?

**Answer:** No. Since vidgear `v0.3.9`, default data-files are bundled with vidgear package itself, and its [Auto-Generation Process ➶](../gears/webgear_rtc/#auto-generation-process) just copies them locally. Also since Default Theme `v0.2.0`, the page itself loads no third-party fonts, icons or scripts, and no public STUN server is used unless you define one with [`ice_servers`](../gears/webgear_rtc/params/#webgear_rtc-specific-attributes), so streaming works fully offline on localhost & LAN. You can also copy files manually from [**vidgear repository**](https://github.com/abhiTronix/vidgear/tree/master/vidgear/gears/asyncio/webdata/webgear_rtc), otherwise you can also add [your own custom files](../gears/webgear_rtc/advanced/#rules-for-altering-webgear_rtc-files-and-folders). _For more information see [Data-Files Auto-Generation WorkFlow ➶](../gears/webgear_rtc/#data-files-auto-generation-workflow-for-webgear_rtc)_

&thinsp;

## Is it possible to stream on a different device on the network with WebGear_RTC?

!!! note "If you set `"0.0.0.0"` as host value instead of `"localhost"` on Host Machine, then you must still use http://localhost:8000/ to access stream on your host machine browser."

For accessing WebGear_RTC on different Client Devices on the network, use `"0.0.0.0"` as host value instead of `"localhost"` on Host Machine. Then type the IP-address of source machine followed by the defined `port` value in your desired Client Device's browser (for e.g. http://192.27.0.101:8000) to access the stream.

&thinsp;

## Can I manually place default files for WebGear_RTC?

**Answer:** Yes, you can either copy default files from [vidgear repository](https://github.com/abhiTronix/vidgear/tree/master/vidgear/gears/asyncio/webdata/webgear_rtc), and manually place at [default location](../gears/webgear_rtc/#default-location), OR, you can yourself create the require critical files _(i.e `index.html`, `404.html` & `500.html` inside `templates` folder, and `custom.js` inside `static/js` folder)_ at the [default location](../gears/webgear_rtc/#default-location). _For more information see [Data-Files Auto-Generation WorkFlow ➶](../gears/webgear_rtc/#data-files-auto-generation-workflow-for-webgear_rtc)_

&thinsp;

## How to stream Webgear_RTC Server output to multiple clients?

**Answer:** See [this usage example ➶](../gears/webgear_rtc/advanced/#using-webgear_rtc-as-real-time-broadcaster).

&thinsp;

## How to send OpenCV frames directly to Webgear_RTC Server?

**Answer:** See [this usage example ➶](../gears/webgear_rtc/advanced/#using-webgear_rtc-with-a-custom-sourceopencv).

&thinsp;

## How can I add my custom WebPage to WebGear_RTC?

**Answer:** See [this usage example ➶](../gears/webgear_rtc/advanced/#using-webgear_rtc-with-custom-webpage-routes).

&thinsp;

## How can to add CORS headers to WebGear_RTC?

**Answer:** See [this usage example ➶](../gears/webgear_rtc/advanced/#using-webgear_rtc-with-middlewares).

&thinsp;


## Can I change the default location?

**Answer:** Yes, you can use WebGear_RTC's [`custom_data_location`](../gears/webgear_rtc/params/#webgear_rtc-specific-attributes) attribute of `option` parameter in WebGear_RTC API, to change [default location](../gears/webgear_rtc/#default-location) to somewhere else.

&thinsp;

## Can I delete/rename the WebGear_RTC default data?

**Answer:** Yes, but you've to follow [these rules ➶](../gears/webgear_rtc/advanced/#rules-for-altering-webgear_rtc-files-and-folders)

&thinsp;

## Is `enablePiCamera` parameter still supported in WebGear_RTC?

**Answer:** `enablePiCamera` is **deprecated** in WebGear_RTC. Use `api=Backend.PIGEAR` instead. Example:

```python
from vidgear.gears.asyncio import WebGear_RTC
from vidgear.gears.helper import Backend

# ✅ new way
web = WebGear_RTC(api=Backend.PIGEAR, ...)

# ❌ old/deprecated way
web = WebGear_RTC(enablePiCamera=True, ...)
```

&thinsp;

## How do I use the FFGear backend with WebGear_RTC?

**Answer:** Pass `api=Backend.FFGEAR` to WebGear_RTC to use [FFGear](../gears/ffgear/) for hardware-accelerated FFmpeg-powered decoding. See [Bonus Examples ➶](../help/webgear_rtc_ex/#using-webgear_rtc-with-ffgear-backend) for usage.

&thinsp;
