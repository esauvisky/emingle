#!/usr/bin/env python3
import argparse
import ctypes
import os
import sys
import threading
import time

import mss
import numpy as np
import wx
from loguru import logger

from clipboard_manager import ClipboardManager
from image_merger import StreamingStitcher
from listeners import KeyboardListener
from live_preview import LivePreviewFrame
from recording import FrameRecorder
from region_selector import RegionSelector
from utils import Config, setup_logging

if sys.platform == "win32":
    from hotkey_shortcut import setup_hotkey_shortcut

setup_logging("DEBUG", {"function": True, "thread": True})


def _exit_on_thread_crash(args):
    # The wx main loop only exits when the capture thread tells it to; a dead worker would leave the app hung
    threading.__excepthook__(args)
    os._exit(1)


threading.excepthook = _exit_on_thread_crash

CAPTURE_INTERVAL = 0.04  # ~25 fps continuous capture
PREVIEW_REDRAW_INTERVAL = 0.05  # Cap UI repaints at 20 fps while streaming

IDLE_HINT = "Scroll the selected area at your own pace. Press Done or Esc when finished."

# Global session state
stitcher = None
state_lock = threading.Lock()
status_lock = threading.Lock()
status_state = {
    "capture_state": "idle",
    "last_result": "",
    "last_result_failed": False,
    "failure_hint": "",
    "recommendation": "",
}


def _grab_frame(sct, monitor):
    sct_img = sct.grab(monitor)
    return np.frombuffer(sct_img.bgra, dtype=np.uint8).reshape(sct_img.height, sct_img.width, 4)[:, :, 2::-1]


def publish_status(preview_window, keyboard_listener, **updates):
    with status_lock:
        status_state.update(updates)
        snapshot = dict(status_state)

    with state_lock:
        if stitcher is not None:
            snapshot["total_dimensions"] = f"{stitcher.width}x{stitcher.height}"
            snapshot["successful_merges"] = stitcher.merge_count
            snapshot["can_undo"] = stitcher.can_undo
        else:
            snapshot["total_dimensions"] = "0x0"
            snapshot["successful_merges"] = 0
            snapshot["can_undo"] = False

    snapshot["accepting_input"] = not keyboard_listener.exit_event
    wx.CallAfter(preview_window.update_status, snapshot)


def _ask_save_path(preview_window, settings):
    # The file dialog must run on the UI thread; the capture thread waits for the answer
    answered = threading.Event()
    answer = {}

    def ask():
        try:
            start_dir = settings.Read("save_dir", wx.StandardPaths.Get().GetUserDir(wx.StandardPaths.Dir_Pictures))
            name = time.strftime("emingle-%Y-%m-%d_%H-%M-%S.png")
            with wx.FileDialog(
                preview_window,
                "Save stitched image",
                defaultDir=start_dir,
                defaultFile=name,
                wildcard="PNG image (*.png)|*.png",
                style=wx.FD_SAVE | wx.FD_OVERWRITE_PROMPT,
            ) as dialog:
                answer["path"] = dialog.GetPath() if dialog.ShowModal() == wx.ID_OK else None
        except BaseException as exc:
            # Handed to the capture thread, which re-raises it and takes the app down with the trace
            answer["error"] = exc
        answered.set()

    wx.CallAfter(ask)
    answered.wait()
    if "error" in answer:
        raise answer["error"]
    return answer["path"]


def capture_loop(region, preview_window, keyboard_listener, recorder, settings):
    global stitcher

    publish_status(
        preview_window,
        keyboard_listener,
        capture_state="initializing",
        last_result="Preparing capture",
        last_result_failed=False,
        failure_hint="",
        recommendation="Wait for the preview to initialize",
    )

    paused_for_overlap = False
    # What the preview last drew: (stitch width, stitch height, screen position in the stitch, lost)
    shown = None
    lost_shown = False
    last_preview_push = 0.0
    last_debug_info = None

    with mss.MSS() as sct:
        while not keyboard_listener.exit_event:
            tick_start = time.perf_counter()

            if preview_window.overlaps_region(region):
                if not paused_for_overlap:
                    paused_for_overlap = True
                    publish_status(
                        preview_window,
                        keyboard_listener,
                        capture_state="paused",
                        last_result="Preview overlaps capture area",
                        last_result_failed=True,
                        failure_hint="Move the preview window outside the capture box to resume",
                        recommendation="Move the preview window outside the capture box to resume",
                    )
                time.sleep(0.1)
                continue

            if paused_for_overlap:
                paused_for_overlap = False
                publish_status(
                    preview_window,
                    keyboard_listener,
                    capture_state="ready",
                    last_result="Capture resumed",
                    last_result_failed=False,
                    failure_hint="",
                    recommendation=IDLE_HINT,
                )

            frame = _grab_frame(sct, region)
            # --record is a mode of the run: without it there is no recorder
            if recorder is not None:
                recorder.add(frame)

            if stitcher is None:
                with state_lock:
                    stitcher = StreamingStitcher(frame)
                    initial_snapshot = stitcher.snapshot()
                wx.CallAfter(preview_window.update_snapshot, initial_snapshot)
                shown = (initial_snapshot.width, initial_snapshot.height, initial_snapshot.viewport_top, False)
                last_preview_push = time.monotonic()
                publish_status(
                    preview_window,
                    keyboard_listener,
                    capture_state="ready",
                    last_result=f"{initial_snapshot.width} × {initial_snapshot.height} px",
                    last_result_failed=False,
                    failure_hint="",
                    recommendation=IDLE_HINT,
                )
                time.sleep(CAPTURE_INTERVAL)
                continue

            tolerance = preview_window.get_tolerance()
            now = time.monotonic()
            with state_lock:
                stitcher.keep_static_sides = preview_window.get_keep_static_sides()
                outcome = stitcher.process_frame(frame, tolerance=tolerance)
                current = (stitcher.width, stitcher.height, stitcher.viewport_top, stitcher.lost)
                redraw = current != shown and now - last_preview_push >= PREVIEW_REDRAW_INTERVAL
                snapshot = stitcher.snapshot() if redraw else None
                dims_label = f"{stitcher.width} × {stitcher.height} px"

            if outcome["height_added"] > 0:
                last_debug_info = {
                    "frame_ms": (time.perf_counter() - tick_start) * 1000.0,
                    "static_top": outcome["static_top"],
                    "static_bottom": outcome["static_bottom"],
                    "score": outcome["score"],
                }
            if redraw:
                wx.CallAfter(preview_window.update_snapshot, snapshot, last_debug_info)
                shown = current
                last_preview_push = now

            lost = current[3]
            if lost and not lost_shown:
                lost_shown = True
                publish_status(
                    preview_window,
                    keyboard_listener,
                    capture_state="lost overlap",
                    last_result="Scrolled too fast",
                    last_result_failed=True,
                    failure_hint="Scroll back to the red marker to reconnect",
                    recommendation="Scroll back to the red marker to reconnect",
                )
            elif not lost and (lost_shown or outcome["event"] == "merged"):
                lost_shown = False
                publish_status(
                    preview_window,
                    keyboard_listener,
                    capture_state="capturing",
                    last_result=dims_label,
                    last_result_failed=False,
                    failure_hint="",
                    recommendation=IDLE_HINT,
                )

            elapsed = time.perf_counter() - tick_start
            time.sleep(max(0.005, CAPTURE_INTERVAL - elapsed))

    if recorder is not None:
        recorder.close()

    final_image = None
    if keyboard_listener.exit_reason != "cancelled" and stitcher is not None:
        with state_lock:
            stitcher.flush_pending()
            if stitcher.merge_count > 0:
                final_image = stitcher.to_image()
                final_snapshot = stitcher.snapshot()
            else:
                final_snapshot = None

    if final_image is not None:
        wx.CallAfter(preview_window.update_snapshot, final_snapshot)
        result = "Copied stitched image to clipboard"
        # Cancelling the dialog still copies, so the capture is never lost
        if keyboard_listener.exit_reason == "save" and (path := _ask_save_path(preview_window, settings)):
            final_image.save(path)
            settings.Write("save_dir", os.path.dirname(path))
            settings.Flush()
            logger.info(f"Saved stitched image to {path}")
            result = f"Saved to {path} and copied"
        logger.info(f"Copying {final_image.width}x{final_image.height} image to clipboard...")
        publish_status(
            preview_window,
            keyboard_listener,
            capture_state="completed",
            last_result=result,
            last_result_failed=False,
            failure_hint="",
            recommendation="Done",
        )
        ClipboardManager.copy_image_to_clipboard(final_image)
        if Config["DEBUG_MODE"]:
            final_image.show()
    else:
        logger.info("Exiting without copying stitched output.")
        publish_status(
            preview_window,
            keyboard_listener,
            capture_state="cancelled" if keyboard_listener.exit_reason == "cancelled" else "stopped",
            last_result="Exited without copying stitched output",
            last_result_failed=False,
            failure_hint="",
            recommendation="Done",
        )

    wx.CallAfter(wx.GetApp().ExitMainLoop)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--record", metavar="DIR", help="save every captured frame to a new directory DIR, to replay with recording.py")
    args = parser.parse_args()
    Config["DEBUG_MODE"] = args.debug

    if sys.platform == "win32":
        ctypes.oledll.shcore.SetProcessDpiAwareness(2)
        if getattr(sys, "frozen", False) and not setup_hotkey_shortcut():
            return

    logger.info("Select region...")
    selector = RegionSelector()
    selection = selector.select_region()
    if not selection:
        return

    key_listener = KeyboardListener()
    key_listener.start()

    app = wx.App(False)
    settings = wx.Config("emingle")
    veil = selector.highlight_region(selection)

    def on_undo():
        with state_lock:
            if stitcher is None or not stitcher.undo():
                return
            restored = stitcher.snapshot()
            dims_label = f"{stitcher.width} × {stitcher.height} px"
        wx.CallAfter(preview.update_snapshot, restored)
        publish_status(
            preview,
            key_listener,
            capture_state="ready",
            last_result=f"Undid ({dims_label})",
            last_result_failed=False,
            failure_hint="",
            recommendation=IDLE_HINT,
        )

    def on_cancel():
        key_listener.request_exit("cancelled")
        publish_status(
            preview,
            key_listener,
            capture_state="cancelled",
            last_result="Cancelling",
            last_result_failed=False,
            failure_hint="",
            recommendation="Closing without copying the stitched image",
        )

    def on_save():
        key_listener.request_exit("save")
        publish_status(
            preview,
            key_listener,
            capture_state="finishing",
            last_result="Finishing",
            last_result_failed=False,
            failure_hint="",
            recommendation="Choose where to save the stitched image",
        )

    def on_done():
        key_listener.request_exit("done")
        publish_status(
            preview,
            key_listener,
            capture_state="finishing",
            last_result="Finishing",
            last_result_failed=False,
            failure_hint="",
            recommendation="Copying the stitched image to the clipboard",
        )

    preview = LivePreviewFrame(
        selection["height"],
        debug_mode=Config["DEBUG_MODE"],
        selection_region=selection,
        undo_callback=on_undo,
        cancel_callback=on_cancel,
        save_callback=on_save,
        done_callback=on_done,
        veil_callback=veil.Show,
        settings=settings,
    )

    worker_thread = threading.Thread(
        target=capture_loop,
        args=(selection, preview, key_listener, FrameRecorder(args.record) if args.record else None, settings),
        daemon=True,
    )
    wx.CallAfter(worker_thread.start)

    logger.info("System Ready. Scroll the selected region; press Done or Esc when finished.")
    app.MainLoop()


if __name__ == "__main__":
    main()
