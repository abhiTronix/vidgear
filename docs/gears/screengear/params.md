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

# ScreenGear API Parameters 

&thinsp;

## **`monitor`**

This parameter enforces [`dxcam`](https://github.com/ra1nty/DXcam) _(on Windows, if installed)_ and [`mss`](https://github.com/BoboTiG/python-mss) _(otherwise)_ usage, and it is suitable for selecting index of a specific screen/monitor device _(from where you want retrieve frames)_ in multi-monitor setup. For example, its value can be assign to `2`, to fetch frames from a secondary monitor screen.

!!! info "On Windows with `dxcam` installed, `monitor` selects a `dxcam` output instead: `0` is the first output _(not all screens)_. List them with `dxcam.output_info()`."

!!! warning "With `dxcam`, only one ScreenGear instance at a time can capture a monitor: another one in the same process raises `RuntimeError`, until you `stop()` the first. Don't use `dxcam.create()` directly on a monitor ScreenGear is capturing."

!!! warning "Implication of using `monitor` parameter"
    Any value on `monitor` parameter other than `None` in ScreenGear API: 
    
    * Will enforce `dxcam` library backend on Windows platform _(if installed)_, and `mss` library backend otherwise.
    * Will discard any value on its [`backend`](params/#backend) parameter.



**Data-Type:** Integer, Tuple _(only if `dxcam` backend on Windows)_

**Default Value:** Its default value is `None` _(i.e. primary monitor: `1` with `mss`, primary output with `dxcam`)_.

**Usage:**

=== "With `dxcam` on Windows :fontawesome-brands-windows:"

    ??? tip "Using GPU acceleration on Windows :fontawesome-brands-windows:"
        With  `dxcam` library backend, you can also assign which GPU devices ids to use along with monitor device ids as tuple `(gpu_idx, monitor_idx)`, i.e. dxcam's `(device_idx, output_idx)`. An integer value selects the monitor _(output)_ on GPU `0`:

        ```python
        # open video stream with defined parameters with 
        # GPU 0, monitor 1
        stream = ScreenGear(monitor=(0, 1), logging=True).start()
        ```
        
        !!! info "Getting a complete list of monitor devices and GPUs"

            To get a complete list of monitor devices and outputs(GPUs), you can use `dxcam` library itself:
            ```sh
            >>> import dxcam
            >>> dxcam.device_info()
            'Device[0]:<Device Name:NVIDIA GeForce RTX 3090 Dedicated VRAM:24348Mb VendorId:4318>\n'
            >>> dxcam.output_info()
            'Device[0] Output[0]: Res:(1920, 1080) Rot:0 Primary:True\nDevice[0] Output[1]: Res:(1920, 1080) Rot:0 Primary:False\n'
            ```

    !!! warning "Large capture areas at high [`dxcam_target_fps`](#options) can use most of a CPU core."

    ```python
    # open video stream with defined parameters 
    # with monitor at index `1` selected
    ScreenGear(monitor=1)
    ``` 

=== "With `mss` backend "

    !!! tip "With `mss` library backend, `monitor=0` captures all monitors combined _(as one virtual screen)_, whereas `1`, `2`, ... are single monitors."

    ```python
    # open video stream with defined parameters 
    # with monitor at index `1` selected
    ScreenGear(monitor=1)
    ``` 

&nbsp;

## **`backend`**

This parameter opts into [`pyscreenshot`](https://github.com/ponty/pyscreenshot) with the given backend, mainly for **Wayland** sessions, which `mss` cannot capture. Useful values are: `grim` _(wlroots compositors such as Sway)_, `freedesktop_dbus` _(XDG desktop portal)_ and `gnome-screenshot`. The full list is given by `pyscreenshot.backends()`.

!!! warning "`pyscreenshot` is an optional install: `pip install pyscreenshot`. Also remember to install the backend tool itself _(e.g. `grim`)_."

!!! danger "These Wayland backends shell out or go through D-Bus for every frame, so expect a few frames per second, not video rate. The portal may also prompt the user."

!!! failure "Any value on [`monitor`](#monitor) parameter will disable the `backend` parameter. You cannot use both parameters at same time."

!!! info "Without `backend`, ScreenGear uses `dxcam` on Windows _(if installed)_, otherwise `mss` on the primary monitor. `pyscreenshot` is used only when `backend` is set."

**Data-Type:** String

**Default Value:** Its default value is `None` _(i.e. `pyscreenshot` is not used)_.

**Usage:**

```python
ScreenGear(backend="grim") # to capture with `pyscreenshot`'s `grim` backend on Wayland.
```

&nbsp;

## **`colorspace`**

This parameter selects the colorspace of the source stream. 

**Data-Type:** String

**Default Value:** Its default value is `None`. 

**Usage:**

!!! tip "All supported `colorspace` values are given [here ➶](../../bonus/colorspace_manipulation/)."

```python
ScreenGear(colorspace="COLOR_BGR2HSV")
```

!!! example "Its complete usage example is given [here ➶](usage/#using-screengear-with-direct-colorspace-manipulation)"

&nbsp;


## **`options`** 

This parameter provides the flexibility to manually set the dimensions of capture screen area, and the `dxcam` capture rate. 

!!! warning "All four of `top`, `left`, `width` and `height` are required, otherwise the full screen is captured _(with a warning)_. With [`monitor`](#monitor), `left`/`top` are relative to the selected monitor."

!!! tip "`dxcam_target_fps` _(int, default `60`)_: capture rate for the `dxcam` backend _(Windows only)_."

!!! info "Supported Dimensional Attributes"

	ScreenGear API takes `left`, `top`, `width`, `height` coordinates of the bounding box of capture screen area(ROI), similar to [PIL.ImageGrab.grab](https://pillow.readthedocs.io/en/stable/reference/ImageGrab.html), defined below:

    <h2 align="center">
    <img src="../../assets/images/screengear_region.png" loading="lazy" alt="ScreenGear ROI region" width="80%"/>
    </h2>

	* **`left`:** the x-coordinate of the upper-left corner of the region
	* **`top`:** the y-coordinate of the upper-left corner of the region
	* **`width`:** the width of the complete region from left to the bottom-right corner of the region.
	* **`height`:** the height of the complete region from top to the bottom-right corner of the region.

**Data-Type:** Dictionary

**Default Value:** Its default value is `{}` 

**Usage:**

The desired dimensional coordinates parameters can be passed to ScreenGear API by formatting them as attributes, as follows:

```python
# formatting dimensional parameters as dictionary attributes
options = {'top': 40, 'left': 0, 'width': 100, 'height': 100}
# assigning it
ScreenGear(**options)
```

&nbsp;

## **`logging`**

This parameter enables logging _(if `True`)_, essential for debugging. 

**Data-Type:** Boolean

**Default Value:** Its default value is `False`.

**Usage:**

```python
ScreenGear(logging=True)
```

&nbsp;