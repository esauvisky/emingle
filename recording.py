#!/usr/bin/env python3
"""Save the frames of a capture session, and replay a saved session through the stitcher."""
import argparse
import collections
import os
import queue
import threading

import numpy as np
from PIL import Image

from image_merger import StreamingStitcher

MANIFEST = "frames.txt"


class FrameRecorder:
    """Writes every frame the stitcher is fed into a new directory, as PNGs plus a manifest listing them in order."""

    def __init__(self, directory):
        os.makedirs(directory)
        self._directory = directory
        self._manifest = open(os.path.join(directory, MANIFEST), "w", buffering=1)
        self._last = None
        self._count = 0
        # PNG encoding happens on its own thread so it never slows the capture loop
        self._queue = queue.Queue()
        self._writer = threading.Thread(target=self._write, daemon=True)
        self._writer.start()

    def add(self, frame):
        # Identical frames in a row share one file; the manifest still lists each, so a replay sees the same pauses
        if self._last is None or not np.array_equal(frame, self._last):
            self._count += 1
            self._last = frame
            self._queue.put((f"{self._count:06d}.png", frame))
        self._manifest.write(f"{self._count:06d}.png\n")

    def _write(self):
        while (item := self._queue.get()) is not None:
            name, frame = item
            Image.fromarray(np.ascontiguousarray(frame)).save(os.path.join(self._directory, name), compress_level=1)

    def close(self):
        self._queue.put(None)
        self._writer.join()
        self._manifest.close()


def replay(directory, tolerance=20.0):
    """Feed a recorded session to a fresh stitcher. Returns the stitcher and the event of every frame after the first."""
    with open(os.path.join(directory, MANIFEST)) as manifest:
        names = manifest.read().split()

    stitcher = StreamingStitcher(np.array(Image.open(os.path.join(directory, names[0]))))
    events = []
    loaded = names[0]
    frame = None
    for name in names[1:]:
        if name != loaded or frame is None:
            frame = np.array(Image.open(os.path.join(directory, name)))
            loaded = name
        events.append(stitcher.process_frame(frame, tolerance=tolerance)["event"])
    stitcher.flush_pending()
    return stitcher, events


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Replay a session saved with emingle.py --record")
    parser.add_argument("directory")
    parser.add_argument("--keep-static-sides", action="store_true")
    args = parser.parse_args()

    stitcher, events = replay(args.directory)
    stitcher.keep_static_sides = args.keep_static_sides
    output = os.path.join(args.directory, "stitched.png")
    stitcher.to_image().save(output)
    print(f"{len(events) + 1} frames, {dict(collections.Counter(events))}")
    print(f"frames that lost overlap: {[index + 2 for index, event in enumerate(events) if event == 'lost']}")
    print(f"{stitcher.width} x {stitcher.height} px -> {output}")
