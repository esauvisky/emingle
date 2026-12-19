import glob
import os

import numpy as np
import pytest
from PIL import Image

from image_merger import StreamingStitcher
from recording import FrameRecorder, replay
from test_hard_scenarios import glide, text_page, views

# A session saved with --record becomes a regression test once it sits in tests/recordings/<name>/ next to an
# expected.png holding the stitch it should produce
APPROVED = sorted(glob.glob(os.path.join(os.path.dirname(__file__), "recordings", "*", "expected.png")))


def test_recorded_session_replays_to_the_same_stitch(tmp_path):
    frames = views(text_page(1400, seed=30), glide(0, 600, 450, step=30))
    # Pauses, as the capture loop sees them: the same frame several times in a row
    session = [frame for frame in frames for _ in range(3)]

    recorder = FrameRecorder(str(tmp_path / "session"))
    for frame in session:
        recorder.add(frame)
    recorder.close()

    live = StreamingStitcher(session[0])
    events = [live.process_frame(frame)["event"] for frame in session[1:]]
    live.flush_pending()

    replayed, replayed_events = replay(str(tmp_path / "session"))
    assert replayed_events == events
    assert np.array_equal(np.array(replayed.to_image()), np.array(live.to_image()))
    assert len(glob.glob(str(tmp_path / "session" / "*.png"))) == len(frames)


@pytest.mark.parametrize("expected", APPROVED)
def test_approved_recording_still_stitches_the_same(expected):
    stitcher, _ = replay(os.path.dirname(expected))
    assert np.array_equal(np.array(stitcher.to_image()), np.array(Image.open(expected).convert("RGB")))
