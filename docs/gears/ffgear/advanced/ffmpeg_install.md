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

# FFmpeg Installation Instructions

<figure>
  <a href="http://ffmpeg.org/"><img src="../../../assets/images/ffmpeg.png" loading="lazy" alt="FFmpeg"/></a>
</figure>

FFGear API **MUST** have a valid FFmpeg executable installed for its core functions. You can following machine-specific instructions for its installation:


!!! warning "FFGear API will throw **RuntimeError**, if it fails to detect valid FFmpeg executables on your system."
!!! tip "Enable logging _([`logging=True`](../params/#logging))_ for debugging FFmpeg validation process."
!!! info "FFmpeg `6.0` or newer is recommended, as it reports richer source metadata _(rotation, color, aspect ratio)_ that FFGear relies on."

&thinsp;

## :material-linux: Linux FFmpeg Installation

The FFGear API supports _Auto-Detection_ and _Manual Configuration_ methods on a Linux machine:

### A. Auto-Detection 

!!! quote "This is a recommended approach on Linux Machines"

If FFGear API not receives any input from the user on [**`custom_ffmpeg`**](../params/#custom_ffmpeg) parameter, then on Linux system, it tries to **auto-detects** the required FFmpeg installed binaries through validation test that employs `subprocess` python module. 

**Installation:** You can install easily install official FFmpeg according to your Linux Distro by following [this post ➶](https://www.tecmint.com/install-ffmpeg-in-linux/)


### B. Manual Configuration

* **Download:** You can also manually download the latest Linux Static Binaries(*based on your machine arch(x86/x64)*) from the link below:

    *Linux Static Binaries:* http://johnvansickle.com/ffmpeg/

* **Assignment:** Then, you can easily assign the custom path to the folder containing FFmpeg executables(`for e.g 'ffmpeg/bin'`)  or path of `ffmpeg` executable itself to the [**`custom_ffmpeg`**](../params/#custom_ffmpeg) parameter in the FFGear API.

    !!! warning "If binaries were not found at the manually specified path, FFGear API will throw **RuntimeError**!"

&nbsp;

&nbsp;

## :fontawesome-brands-windows: Windows FFmpeg Installation

!!! danger "Breaking change in DeFFcode `v0.3.1`: FFmpeg is no longer auto-downloaded on Windows"

    FFGear API _(through DeFFcode `v0.3.1`+)_ no longer downloads FFmpeg Static Binaries on Windows machines. It now uses FFmpeg from the system `PATH`, or the binaries assigned through the [**`custom_ffmpeg`**](../params/#custom_ffmpeg) parameter, just like on Linux and MacOS machines. If neither is valid, then FFGear API will throw **RuntimeError**!

    * Binaries auto-downloaded by older versions _(e.g. `C:\Temp\ffmpeg-static-win64-gpl\bin`)_ are no longer used automatically. Assign that folder to the `custom_ffmpeg` parameter, or install FFmpeg as explained below.
    * The `-ffmpeg_download_path` parameter is deprecated, and ignored with a warning.

The FFGear API supports _Auto-Detection_ and _Manual Configuration_ methods on Windows systems.

### A. Auto-Detection

!!! quote "This is a recommended approach on Windows Machines"

If FFGear API not receives any input from the user on [**`custom_ffmpeg`**](../params/#custom_ffmpeg) parameter, then on Windows system, it tries to **auto-detect** the required FFmpeg installed binaries on the system `PATH` through validation test that employs `subprocess` python module.

You can easily install FFmpeg on the system `PATH` of your Windows machine with any of these package managers:

* **[WinGet](https://winstall.app/apps/Gyan.FFmpeg):**

    ```sh
    winget install Gyan.FFmpeg
    ```

* **[Chocolatey](https://community.chocolatey.org/packages/ffmpeg):**

    ```sh
    choco install ffmpeg
    ```

* **[Scoop](https://bjansen.github.io/scoop-apps/main/ffmpeg-shared/):**

    ```sh
    scoop install main/ffmpeg-shared
    ```

!!! tip "Open a new terminal after installing, so that the updated system `PATH` is picked up."


### B. Manual Configuration

* **Download:** You can also manually download the latest Windows Static Binaries(*based on your machine arch(x86/x64)*) from the link below:
   
      *Windows Static Binaries:* https://ffmpeg.org/download.html#build-windows

*  **Assignment:** Then, you can easily assign the custom path to the folder containing FFmpeg executables(`for e.g 'C:/foo/Downloads/ffmpeg/bin'`) or path of `ffmpeg.exe` executable itself to the [**`custom_ffmpeg`**](../params/#custom_ffmpeg) parameter in the FFGear API.

    !!! warning "If binaries were not found at the manually specified path, FFGear API will throw **RuntimeError**!"


&nbsp;

&nbsp;

## :material-apple: MacOS FFmpeg Installation

The FFGear API supports _Auto-Detection_ and _Manual Configuration_ methods on a macOS machine.

### A. Auto-Detection

!!! quote "This is a recommended approach on MacOS Machines"

If FFGear API not receives any input from the user on [**`custom_ffmpeg`**](../params/#custom_ffmpeg) parameter, then on macOS system, it tries to **auto-detects** the required FFmpeg installed binaries through validation test that employs `subprocess` python module.

**Installation:** You can easily install FFmpeg on your macOS machine by following [this tutorial ➶](https://trac.ffmpeg.org/wiki/CompilationGuide/macOS)

### B. Manual Configuration

* **Download:** You can also manually download the latest macOS Static Binaries(*only x64 Binaries*) from the link below:
  
    *MacOS Static Binaries:* http://johnvansickle.com/ffmpeg/

* **Assignment:** Then, you can easily assign the custom path to the folder containing FFmpeg executables(`for e.g 'ffmpeg/bin'`) or path of `ffmpeg` executable itself to the [**`custom_ffmpeg`**](../params/#custom_ffmpeg) parameter in the FFGear API.


    !!! warning "If binaries were not found at the manually specified path, FFGear API will throw **RuntimeError**!"

   
&nbsp;

