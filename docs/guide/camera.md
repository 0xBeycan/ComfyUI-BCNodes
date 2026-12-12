# Camera

An image as a chosen device would have recorded it. The node needs no model of its own and no connected depth map.

## `BC_CameraLook` — Camera Look

`image` (`IMAGE`) → `image` (`IMAGE`). Picks apart the light of each frame (sun, overcast, indoor, night, very dark, flash), lets the chosen camera expose for it, and passes the frame through that camera's flash, lens, sensor noise, processing, colour and JPEG file.

| Widget | Default | Range | Meaning |
| --- | --- | --- | --- |
| `camera` | `phone/iphone14_main` | 43 devices, as `category/device` | The device. Categories: `phone`, `retro_phone`, `camera`, `instant`, `film`, `other` (action camera, drone, webcam). |
| `strength` | `1.0` | `0..1` | `0` original, `1` the full camera. The print frame and the file's compression stay at any strength. |
| `flash` | `auto` | `auto`, `on`, `off` | `auto` follows the device's own rule: phones keep it off in night mode, instant cameras always fire, a disposable fires indoors and at night. |
| `depth_of_field` | `1.0` | `0..4` | Times the lens's own background blur; `0` is none. Phones have none at any value. |
| `seed` | `0` | `0..0xffffffff` | Noise, grain, dust and light leak: the same seed gives the same result. Each frame of a batch gets its own. |
| `light` (advanced) | `auto` | `auto`, `day_sunny`, `overcast`, `indoor`, `night_lights`, `very_dark`, `flash` | `auto` reads the light from the picture. Another value forces it; `flash` means the picture is already lit by a flash. |
| `view` (advanced) | `full frame` | `full frame`, `100% crop` | `full frame`: the image is the whole photo, scaled down. `100% crop`: a piece of it at the sensor's own pixels, so its noise is stronger. |
| `config` (advanced) | empty | JSON | Merged over the camera's preset, below. |
| `device` (advanced) | `cpu` | `cpu`, `gpu` | Where the frames are processed. The colour look and the JPEG run on the CPU. |

The output has the input's size, with these exceptions: a camera with a format of its own crops the picture to it (the instant cameras, the 6x6 `film/holga_120n` and `film/hasselblad_500cm_portra400`, the 4:3 `camera/fuji_gfx100`, the 16:9 `other/laptop_webcam`); an instant camera adds its print frame around it; the half-frame cameras `film/half_frame_h35` and `film/olympus_pen_ee2` put two pictures on one strip; a camera phone with fewer pixels than the image gives its own, smaller file.

A frame whose flash fires, or whose background gets blurred, has its depth estimated with Depth Anything V2 Small, which is [downloaded on first use](image.md). Any other frame loads no model.

A film camera has one fixed exposure: without a flash in the dark its picture comes out nearly black, as from the real one, and the console says so. Set `flash` to `on`, or `light` to a brighter value.

### Config

A JSON object shaped like a preset in `pipelines/camera/presets.json`; only the keys it names change. A key the preset does not have stops the node, naming the valid ones. A list of exactly six values is one per light, in the order `day_sunny`, `overcast`, `indoor`, `night_lights`, `very_dark`, `flash`.

| Example | Effect |
| --- | --- |
| `{"isp": {"sharp_amt": 0.3}}` | less (or more) of the phone's sharpening |
| `{"encode": {"quality": 60}}` | a more compressed file; `{"encode": {"format": "none"}}` skips it |
| `{"film": {"date": "24 12 '98"}}` | a date printed in the corner |
| `{"film": {"variant": "expired"}}` | the film's other states, where the preset has them (`expired`, `cold`, `hot`) |
| `{"film": {"frame": false}}` | an instant camera's picture without its print frame |

The presets are estimates from published specifications and measurements, each with its sources in the file; they are not made or approved by the manufacturers. The lens numbers in `pipelines/camera/lensfun.json` come from the [Lensfun](https://github.com/lensfun/lensfun) database and stay under CC BY-SA 3.0.
