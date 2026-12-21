# Emingle for iPhone recordings, v0.2

## Install (Ubuntu)
    sudo apt install ffmpeg python3-venv
    python3 -m venv venv
    venv/bin/pip install numpy pillow loguru

| Installed | Purpose |
|---|---|
| ffmpeg | splits the recording into frames |
| python3-venv | keeps the Python packages in this folder |
| numpy | frame matching |
| pillow | reads and writes images |
| loguru | logging library that image_merger.py needs |

The stitching code is image_merger.py in the folder above, unchanged, by esauvisky (MIT, see ../LICENSE).

## Use
1. iPhone: start a screen recording, scroll at a steady pace in one direction, then stop.
2. Copy the video to the server (AirDrop to the Mac and then scp, or a home network share).
3. In this folder: venv/bin/python emingle_iphone_v0.2.py recording.mp4 -o long.png

| Option | Default | Use |
|---|---|---|
| --top | 330 | header height in pixels, kept once |
| --bottom | 400 | floating buttons at the bottom, kept once |
| --trim-end | 1.2 | seconds cut from the end, to drop Control Center |

Defaults were set on one 1170x2532 recording of one app. Other apps may need other values.

## Privacy
Runs locally and makes no network calls. Extracted frames go to a temporary folder that is deleted afterwards.
The video and the output stay until you delete them.

## Changelog
- v0.2 (2026-12-21): finds image_merger.py in the repository root, so no separate copy is needed. v0.1 is kept; run it with --emingle ..
- v0.1 (2026-12-21): first version. Crops the fixed header and bottom buttons before matching so they appear once, and drops the end of the clip.

