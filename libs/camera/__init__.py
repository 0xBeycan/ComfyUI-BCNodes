"""Camera look ops, model-independent: one frame as a (3, H, W) float32 tensor on any device.

common   the blur every op shares (gauss_reflect with its sigma held inside the frame), luma
scene    classical scene analysis on a thumbnail: features, the light class cascade, EV100, the illuminant;
         the cut signature that splits a batch into shots
isp      white balance, local tone map, noise reduction, the black-holding contrast curve, black point,
         saturation, sharpening, and the spatial clean
noise    output-referred device noise: the view scale, a still's grain, a clip's slowly changing grain
encode   JPEG round trip with quality and chroma subsampling

Linear light where a function says so, sRGB otherwise. What the node does: docs/guide/camera.md."""
