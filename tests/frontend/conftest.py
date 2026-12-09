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

# Serves vidgear's bundled WebGear & WebGear_RTC default themes through real vidgear servers
# (WebGear: H.264 & MJPEG modes, WebGear_RTC: default & live-broadcast) for Playwright frontend tests.

import subprocess
import sys
import time
import urllib.request

import pytest

SERVER = """
import sys, uvicorn
from vidgear.gears.asyncio import WebGear
source, mode, data, port = sys.argv[1:]
web = WebGear(source=source, streaming_mode=mode, custom_data_location=data,
              enable_infinite_frames=True, frame_size_reduction=0, logging=True)
uvicorn.run(web(), host="127.0.0.1", port=int(port), log_level="warning")
"""

RTC_SERVER = """
import sys, uvicorn
from vidgear.gears.asyncio import WebGear_RTC
source, live, data, port = sys.argv[1:]
web = WebGear_RTC(source=source, enable_live_broadcast=live == "live", custom_data_location=data,
                  enable_infinite_frames=True, frame_size_reduction=0, logging=True)
uvicorn.run(web(), host="127.0.0.1", port=int(port), log_level="warning")
"""


@pytest.fixture(scope="session")
def browser_type_launch_args(browser_type_launch_args):
    """
    exposes plain host ICE candidates (no mDNS `.local` names) for loopback WebRTC
    """
    args = browser_type_launch_args.get("args", [])
    return {
        **browser_type_launch_args,
        "args": [*args, "--disable-features=WebRtcHideLocalIpsWithMdns"],
    }


@pytest.fixture(scope="session")
def video(tmp_path_factory):
    """
    120s 640x360@25 test clip
    """
    video = tmp_path_factory.mktemp("video") / "testsrc.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=640x360:rate=25",
            "-t",
            "120",
            "-pix_fmt",
            "yuv420p",
            str(video),
        ],
        check=True,
    )
    return video


def serve(tmp, script, video, specs):
    """
    starts one server per `(port, arg)` spec, each copying bundled theme files to its own empty data dir, yields {arg: base_url}
    """
    procs, urls = [], {}
    for port, arg in specs:
        data = tmp / arg
        data.mkdir()
        procs.append(
            subprocess.Popen([sys.executable, "-c", script, str(video), arg, str(data), str(port)])
        )
        urls[arg] = "http://127.0.0.1:{}".format(port)
    try:
        for url in urls.values():
            deadline = time.time() + 90
            while True:
                try:
                    urllib.request.urlopen(url + "/static/css/custom.css", timeout=2)
                    break
                except OSError:
                    if time.time() > deadline:
                        raise
                    time.sleep(0.5)
        yield urls
    finally:
        for proc in procs:
            proc.terminate()
            proc.wait(timeout=30)


@pytest.fixture(scope="session")
def servers(tmp_path_factory, video):
    """
    Starts one WebGear server per streaming mode, using bundled theme files: {mode: base_url}
    """
    yield from serve(
        tmp_path_factory.mktemp("webgear"), SERVER, video, ((8701, "h264"), (8702, "mjpeg"))
    )


@pytest.fixture(scope="session")
def rtc_servers(tmp_path_factory, video):
    """
    Starts default & live-broadcast WebGear_RTC servers, using bundled theme files: {kind: base_url}
    """
    yield from serve(
        tmp_path_factory.mktemp("webgear_rtc"),
        RTC_SERVER,
        video,
        ((8703, "default"), (8704, "live")),
    )
