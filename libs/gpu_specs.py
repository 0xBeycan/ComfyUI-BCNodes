"""What NVML cannot tell about a GPU, from NVIDIA's own figures, by the exact name NVML gives the card.

Everything the card reports itself (its default and current power limit, clocks, CUDA cores, memory bandwidth) is
read from it through NVML and is not here. Two things are: `power_w`, NVIDIA's power figure for the model (its total
graphics / board power), against which a card whose own default is lower (a lowered VBIOS) shows; and `ai_tops`,
NVIDIA's AI TOPS with the precision and sparsity they are quoted at (FP4 on Blackwell, FP8 on Ada: not comparable
across the two), a rough figure for what the card can take.

A row is keyed by the name exactly: an "RTX 5090 D", a laptop GPU, a Max-Q or Server Edition is another card. A card
not listed gets nothing from here; NVML's readings still show. A row is one line to add.
"""

# Where a product page and a datasheet disagree, the datasheet's figure (the RTX PRO 4000's page says 1290 TOPS, its
# two datasheets 1178). The names are the driver's own list
# (download.nvidia.com/XFree86/Linux-x86_64/620.85.02/README/supportedchips.html). The Server Editions' FP4 figures carry
# no sparsity note; at their boost clocks only sparse FP4 reaches them.
SPECS = {
    "NVIDIA GeForce RTX 5090": {  # nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5090/; whitepaper
        "power_w": 575, "ai_tops": 3352, "ai_tops_at": "FP4, sparse"},
    "NVIDIA GeForce RTX 4090": {  # nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4090/; whitepaper
        "power_w": 450, "ai_tops": 1321, "ai_tops_at": "FP8, sparse"},
    "NVIDIA RTX PRO 6000 Blackwell Workstation Edition": {  # product page; datasheet 5349469
        "power_w": 600, "ai_tops": 4000, "ai_tops_at": "FP4, sparse"},
    "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition": {  # product page; datasheet 5349650
        "power_w": 300, "ai_tops": 3511, "ai_tops_at": "FP4, sparse"},
    "NVIDIA RTX PRO 6000 Blackwell Server Edition": {  # product page, datasheet 4682150: up to 600 W, configurable
        "power_w": 600, "ai_tops": 4000, "ai_tops_at": "FP4, sparse"},
    "NVIDIA RTX PRO 4500 Blackwell": {  # product page; datasheet 5108623
        "power_w": 200, "ai_tops": 1617, "ai_tops_at": "FP4, sparse"},
    "NVIDIA RTX PRO 4500 Blackwell Server Edition": {  # product page; datasheet 5192801 (165 W, settable from 100)
        "power_w": 165, "ai_tops": 1600, "ai_tops_at": "FP4, sparse"},
    "NVIDIA RTX PRO 4000 Blackwell": {  # datasheet 5323450 (the product page: 40 TFLOPS, 1290 TOPS)
        "power_w": 145, "ai_tops": 1178, "ai_tops_at": "FP4, sparse"},
    "NVIDIA RTX PRO 4000 Blackwell SFF Edition": {  # product page; datasheet 5322500
        "power_w": 70, "ai_tops": 770, "ai_tops_at": "FP4, sparse"},
}


def spec_for(name):
    """NVIDIA's figures for the card NVML calls `name` (a copy), or None for a card not listed."""
    row = SPECS.get((name or "").strip())
    return dict(row) if row is not None else None
