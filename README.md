# Emingle

Automatically stitches screenshots as you scroll. Because manually taking 47 screenshots and aligning them in GIMP is apparently how some people spend their weekends.

## iPhone screen recordings

This fork can also stitch an iPhone screen recording on a Linux machine. See [iphone/GUIDE.md](iphone/GUIDE.md).

## Demo

https://github.com/user-attachments/assets/69c1abde-df27-4701-afae-4cd211f66bd1

## Features

- **Scroll however you like.** Up, down, fast flicks, Page Down, half-pixel smooth scrolling. Each frame is matched to the strip as it comes in, so there is no pausing between scrolls.
- **Sticky headers and footers appear once.** Bars that stay stuck to the top or bottom of the capture area (navigation bars, chat input boxes, cookie banners) are ignored while matching and printed once at the top and bottom of the image instead of repeating every screen. Headers that hide while you scroll down and come back when you scroll up are handled too.
- **Side panels are cropped out.** Columns that don't scroll with the page (sidebars, tables of contents, fixed side menus) are detected and cut from the image, leaving only the scrolling content. Tick "Keep side panels that don't scroll" to keep them.
- **Busy pages.** Animated GIFs, autoplaying videos, images that load in late, floating buttons, and rows that look almost the same (spreadsheets, terminals, chat logs) don't throw off the match.
- **Lost your place?** If you jump further than one screen, the marker turns red. Scroll back to it and capturing picks up again.
- **Undo** the last part of the strip if something went wrong.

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
3. Press **Done** (or Escape), or **Save** to also pick a file to save it to
4. Image is copied to clipboard

The options in the menu are remembered between runs.

## Requirements

- Python 3.7+
- Working scroll wheel
- Linux: one of `copyq`, `wl-clipboard` (Wayland) or `xclip` to copy the image to the clipboard

## Debug Mode

`python emingle.py --debug` (or `emingle-debug.exe --debug` / `./emingle-linux --debug`) for when things inevitably break.

`python emingle.py --record DIR` saves every captured frame into a new folder `DIR`. `python recording.py DIR` replays that session through the stitcher and writes `DIR/stitched.png`, so a capture that went wrong can be reproduced.
