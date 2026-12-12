"""Camera simulation ops, model-independent: one frame as a (3, H, W) float32 tensor on any device.

common   the blur every op shares (gauss_reflect with its sigma held inside the frame), luma, the
         radius grid
scene    classical scene analysis: features on a thumbnail, the class cascade, EV100, the virtual
         auto-exposure (phone, DSLR program, fixed film camera), the flash rule
noise    Poisson-Gaussian sensor noise in a linear camera space: a / b from full well and read noise,
         the view scale f, the Bayer factor, row noise, the multi-frame merge
optics   flash relight from depth, soft lens, point-light bloom and ghost, CCD smear, purple fringe,
         distortion + lateral CA in one resample, vignetting, light leak, handheld motion blur
bokeh    circle of confusion from relative inverse depth (thin lens), the focus plane, the layered
         far-to-near render
isp      luma / chroma noise reduction, local tone map, black clip, sharpening with halo, residual
         grain and chroma blotches, hue boost
film     instant print frame with its chemical marks, dust
encode   JPEG round trip with quality and chroma subsampling

Linear light unless a function says sRGB. Formulas and numbers: docs/camera.md, Sources."""
