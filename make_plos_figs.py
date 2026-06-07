"""Convert the paper figures to PLOS ONE submission format.

PLOS ONE figure spec: TIFF or EPS, 300-600 dpi, RGB/grayscale, LZW compression,
width 789-2250 px, height <= 2625 px, <= 10 MB, named Fig1.tif ... Fig5.tif.

The five source PNGs already sit within the PLOS pixel bounds and reproduce the
exact layout used in the compiled manuscript, so we re-container them as TIFF with
correct 300 dpi metadata (downscaling only if a dimension exceeds the cap).
"""
import os
from PIL import Image

SRC = "outputs/paper_figs"
DST = "outputs/plos_figs"
os.makedirs(DST, exist_ok=True)

# manuscript figure order -> PLOS file name
MAPPING = [
    ("Fig1_flowchart.png",        "Fig1.tif"),   # Fig 1: workflow
    ("FigA_RV_windows.png",       "Fig2.tif"),   # Fig 2: RV series + windows
    ("FigB_EEMD_decomposition.png", "Fig3.tif"),  # Fig 3: EEMD decomposition
    ("FigC_overlay_2008GFC.png",  "Fig4.tif"),   # Fig 4: 2008 overlay
    ("FigD_overlay_2020COVID.png", "Fig5.tif"),  # Fig 5: 2020 overlay
]

MAX_W, MAX_H = 2250, 2625

for src_name, dst_name in MAPPING:
    im = Image.open(os.path.join(SRC, src_name)).convert("RGB")
    w, h = im.size
    scale = min(MAX_W / w, MAX_H / h, 1.0)
    if scale < 1.0:
        im = im.resize((round(w * scale), round(h * scale)), Image.LANCZOS)
    out = os.path.join(DST, dst_name)
    im.save(out, format="TIFF", dpi=(300, 300), compression="tiff_lzw")
    px = im.size
    print(f"{dst_name}: {px[0]}x{px[1]} px @300dpi "
          f"({px[0]/300:.2f}x{px[1]/300:.2f} in), "
          f"{os.path.getsize(out)/1e6:.2f} MB")

print("PLOS figures written to", DST)
