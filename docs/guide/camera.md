# Camera

An image or a video as a chosen device would have recorded it: the device's white balance, tone, colour, noise reduction, sharpening and sensor noise, for the light in the picture. It runs last in a chain, after an upscaler, and needs no model; the frame size never changes.

## `BC_CameraLook` — Camera Look

`image` (`IMAGE`) → `image` (`IMAGE`). Reads the light of the picture (day, overcast, indoor, night), takes the chosen camera's processing for that light and adds the noise its sensor leaves. A single image is processed as a photo; a video (a batch of frames) as the camera's video, with its decisions held over each shot so nothing flickers.

| Widget | Default | Range | Meaning |
| --- | --- | --- | --- |
| `camera` | `none` | `none` + the cameras below | The device. `none`: no device; only `clean` acts. |
| `strength` | `0.7` | `0..1` | The look: white balance, tone, colour, noise reduction, sharpening and, on a photo, the JPEG file. `0` none, `1` the camera's full processing. The noise is set by `noise` alone. |
| `clean` | `0.5` | `0..1` | Softens the over-sharp fine texture and sharpening halos an upscaler or a sampler leaves, keeping edges. `0` off. Acts with any `camera`, `none` included. |
| `noise` | `1.0` | `0..2` | The sensor noise: `1` the camera's own for the light and the view, `0` none, `2` twice it. |
| `seed` | `0` | `0..0xffffffff` | The noise: the same seed gives the same noise. |
| `batch_seed` | `increment` | `fixed`, `increment` | As PostFx Apply: `increment` gives each frame its own noise; `fixed` puts the same noise on every frame. |
| `light` (advanced) | `auto` | `auto`, `day`, `overcast`, `indoor`, `night` | `auto` reads the light from the picture; another value forces it. |
| `batch` (advanced) | `auto` | `auto`, `video`, `images` | How a batch is read. `video`: one shot. `images`: separate photos. `auto`: a new shot wherever a frame differs clearly from the one before it, so a batch of unrelated images is read as separate photos and a clip with cuts as several shots. |
| `config` (advanced) | empty | JSON | Merged over the camera's preset; see Config. |
| `device` (advanced) | `cpu` | `cpu`, `gpu` | Where the frames are processed. The JPEG runs on the CPU. |

**Order.** `clean`, then the look (blended with its input by `strength`), then the noise, then, on a photo, the JPEG file. The output is clipped to `0..1`. A half-precision input (float16 or bfloat16) is read a frame at a time and comes back in its own dtype, as with PostFx Apply.

**Photo or video.** A shot of one frame is a photo: the camera's still processing, its photo noise (fine grain, new for every image) and its JPEG file when the preset has one. A shot of two frames or more is a video: the camera's video processing and its video noise, which is weaker, coarser and changes slowly from frame to frame, as a phone's temporal noise reduction leaves it, instead of fresh grain on each frame (which boils) or the same grain on every frame (which looks stuck to the screen); no JPEG. The noise of a video starts again at each new shot.

**Held decisions.** Inside a shot the light is read on every frame and its median is used for the whole shot, so the processing cannot switch between, say, indoor and night halfway through a clip; the white balance follows the frames' colour smoothed over about half a second (12 frames). Photos in a batch are each read on their own.

**The view.** The image is read as the device's whole photo (or video frame) scaled to the image's size, so the noise is the amount that survives that scaling: at 1 megapixel a phone's 24-megapixel photo noise is about half as strong, and finer. Raise `noise` for an image that stands for a crop.

**Unchanged output.** With `camera` `none` and `clean` `0`, or `strength` `0`, `noise` `0` and `clean` `0`, the node returns its input, bit for bit.

### Cameras

| `camera` | Device | Photo | Video |
| --- | --- | --- | --- |
| `phone/iphone18pro_main` | iPhone 18 Pro, main (Fusion) camera | warm white balance, wide dynamic range, natural contrast, strong noise reduction, light sharpening; no file (the phone's HEIF is not reproduced) | very clean, the noise coarse and slow |
| `phone/iphone18pro_front` | iPhone 18 Pro, front (Center Stage) camera | warm in daylight, more noise reduction and noise than the main camera, no skin smoothing | as the photo, its noise coarse and slow |
| `phone/pixel11pro_main` | Pixel 11 Pro, main camera | strong local tone mapping, slightly high contrast, the lightest noise reduction, crisp edges; a night kept dark, more saturated; JPEG | the noisiest of the four in low light |
| `phone/galaxys26ultra_main` | Galaxy S26 Ultra, main camera | bright, strong shadow lift, flattened highlights, boosted colour, the strongest sharpening with halos, blotchy noise reduction; JPEG | strong low-light noise reduction, the noise coarse and slow |

The presets are estimates from the makers' published specifications, published papers on their processing and independent reviews, with the source of each part in its `evidence` in `pipelines/camera/presets.json`; no maker or reviewer publishes tone curves, sharpening or noise reduction strengths or noise levels, so those numbers are first guesses. They are not measured on the devices yet, and not made or approved by the makers.

### Config

A JSON object shaped like a preset in `pipelines/camera/presets.json`; only the keys it names change. A key the preset does not have stops the node, naming the valid ones. A value is one number, or a list of three, one per light: `[day, indoor, night]`, overcast falling between day and indoor. Keys under `video` apply to a video only.

| Example | Effect |
| --- | --- |
| `{"sharpen": {"amount": 0.3}}` | less (or more) of the camera's sharpening |
| `{"tone": {"saturation": [1.1, 1.05, 1.0]}}` | the colour saturation per light |
| `{"noise": {"luma_dn": [1, 2, 4]}}` | the photo noise per light, in 8-bit levels at mid grey at the device's own pixel size |
| `{"video": {"noise": {"rho": 0.95}}}` | a video noise that changes more slowly (`rho`: how much of a frame's noise the next one keeps) |
| `{"encode": {"format": "none"}}` | a photo without the JPEG file |
