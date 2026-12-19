# Emingle

Automatically stitches screenshots as you scroll. Because manually taking 47 screenshots and aligning them in GIMP is apparently how some people spend their weekends.

## Demo

https://github.com/user-attachments/assets/b8f0b0d3-06f3-4bb7-9b8d-35dc314afa10

## Download

[![Latest release](https://img.shields.io/github/v/release/esauvisky/emingle)](https://github.com/esauvisky/emingle/releases/latest)

- **Windows:** [emingle-windows.zip](https://github.com/esauvisky/emingle/releases/latest/download/emingle-windows.zip). Extract it somewhere permanent and run `emingle\emingle.exe`. The first time you open it, it asks for a keyboard shortcut (default `Ctrl+Alt+E`) and adds itself to the Start Menu; after that, press the shortcut to capture. If you move the folder, open `emingle.exe` once from the new place so the shortcut follows it. [emingle-debug-windows.zip](https://github.com/esauvisky/emingle/releases/latest/download/emingle-debug-windows.zip) opens a console with logs.
- **Linux** (X11, glibc 2.35+): [emingle-linux](https://github.com/esauvisky/emingle/releases/latest/download/emingle-linux), then `chmod +x emingle-linux && ./emingle-linux`

## Run from source

```bash
pip install -r requirements.txt
python emingle.py
```

## Releasing

Push a `v*` tag (`git tag v1.0.0 && git push origin v1.0.0`). GitHub Actions builds both binaries and attaches them to a release.

## Usage

1. Select area to capture. Everything else gets dimmed while capturing (untick "Dim outside the capture area" to turn it off)
2. Scroll, up or down, at your own pace. The image grows as you go, and the preview shows the whole strip, a close-up, and where your screen is inside it
3. Press **Done** (or Escape)
4. Image is copied to clipboard

If the marker turns red you jumped further than one screen: scroll back to the marker and it picks up again. Side panels that don't scroll are left out of the image; tick "Keep side panels that don't scroll" to keep them.

## Requirements

- Python 3.7+
- Working scroll wheel
- Linux: `sudo apt-get install copyq`

## Debug Mode

`python emingle.py --debug` (or `emingle-debug.exe --debug` / `./emingle-linux --debug`) for when things inevitably break.

`python emingle.py --record DIR` saves every captured frame into a new folder `DIR`. `python recording.py DIR` replays that session through the stitcher and writes `DIR/stitched.png`, so a capture that went wrong can be reproduced.
