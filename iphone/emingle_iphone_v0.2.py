#!/usr/bin/env python3
"""v0.2: stitch an iPhone screen recording into one long image, using Emingle's image_merger.py."""
import argparse, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("video")
ap.add_argument("-o", "--out", default="stitched.png")
ap.add_argument("--emingle", default=str(Path(__file__).resolve().parent.parent), help="folder holding image_merger.py")
ap.add_argument("--top", type=int, default=330, help="pixels of fixed header")
ap.add_argument("--bottom", type=int, default=400, help="pixels of floating bottom buttons")
ap.add_argument("--trim-end", type=float, default=1.2, help="seconds to drop from the end (Control Center)")
args = ap.parse_args()

sys.path.append(str(Path(args.emingle).resolve()))
from loguru import logger; logger.remove()
from image_merger import StreamingStitcher

with tempfile.TemporaryDirectory() as tmp:  # frames are deleted on exit
    dur = float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                         "-of", "csv=p=0", args.video]))
    subprocess.run(["ffmpeg", "-v", "error", "-i", args.video, "-t", str(dur - args.trim_end),
                    "-fps_mode", "passthrough", f"{tmp}/%06d.png"], check=True)
    stitcher = None
    lost = 0
    for path in sorted(Path(tmp).glob("*.png")):
        full = np.array(Image.open(path).convert("RGB"))
        body = full[args.top:full.shape[0] - args.bottom]
        if stitcher is None:
            head = full[:args.top]
            stitcher = StreamingStitcher(body, max_checkpoints=1)
            stitcher.keep_static_sides = True
        else:
            lost += stitcher.process_frame(body)["event"] == "lost"
    stitcher.flush_pending()
    tail = full[full.shape[0] - args.bottom:]
    image = Image.fromarray(np.vstack([head, np.array(stitcher.to_image()), tail]))
    image.save(args.out)
    print(f"{image.width} x {image.height} px, lost frames: {lost} -> {args.out}")
