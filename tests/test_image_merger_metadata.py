import numpy as np
from PIL import Image

from image_merger import StitchSnapshot, StreamingStitcher, detect_static_bounds, estimate_shift


def _make_page(height, width=400, seed=7):
    rng = np.random.default_rng(seed)
    page = np.full((height, width, 3), 245, dtype=np.uint8)
    for y in range(12, height - 16, 20):
        x0 = int(rng.integers(24, 60))
        length = int(rng.integers(100, width - x0 - 24))
        color = rng.integers(20, 140, size=3, dtype=np.uint8)
        page[y : y + 10, x0 : x0 + length] = color
        # Distinct word gaps so every line has a unique horizontal signature
        for gap in rng.integers(x0 + 10, x0 + length - 10, size=4):
            page[y : y + 10, gap : gap + 6] = 245
    return page


def _with_bars(body_slice, header=None, footer=None):
    frame = body_slice.copy()
    if header is not None:
        frame[: header.shape[0]] = header
    if footer is not None:
        frame[frame.shape[0] - footer.shape[0] :] = footer
    return frame


def test_smooth_continuous_scroll_matches_ground_truth_pixels():
    page = _make_page(1400, width=400)
    vp_h = 400
    stitcher = StreamingStitcher(page[:vp_h])

    # Small smooth steps (30px) below the 20% commit threshold, followed by settle frames
    for offset in range(30, 811, 30):
        stitcher.process_frame(page[offset : offset + vp_h])
    for _ in range(3):
        stitcher.process_frame(page[810 : 810 + vp_h])

    stitched = np.array(stitcher.to_image())
    assert stitched.shape == (810 + vp_h, 400, 3)
    assert np.array_equal(stitched, page[: 810 + vp_h])


def test_fast_large_jump_matches_accurately():
    page = _make_page(1000, width=400)
    vp_h = 400
    stitcher = StreamingStitcher(page[:vp_h])

    outcome = stitcher.process_frame(page[260 : 260 + vp_h])
    assert outcome["event"] == "merged"
    assert outcome["height_added"] == 260
    assert np.array_equal(np.array(stitcher.to_image()), page[: 260 + vp_h])


def test_sticky_header_and_footer_are_not_duplicated():
    rng = np.random.default_rng(11)
    page = _make_page(1200, width=400, seed=13)
    vp_h = 400
    header = rng.integers(30, 80, size=(50, 400, 3), dtype=np.uint8)
    footer = rng.integers(80, 140, size=(40, 400, 3), dtype=np.uint8)

    stitcher = StreamingStitcher(_with_bars(page[0:vp_h], header, footer))
    for offset in (120, 240, 360):
        outcome = stitcher.process_frame(_with_bars(page[offset : offset + vp_h], header, footer))
        assert outcome["event"] == "merged"

    stitched = np.array(stitcher.to_image())
    assert stitched.shape == (vp_h + 360, 400, 3)
    # Header at top, continuous dynamic content in middle, footer once at bottom
    assert np.array_equal(stitched[:50], header)
    assert np.array_equal(stitched[50 : vp_h + 360 - 40], page[50 : 360 + vp_h - 40])
    assert np.array_equal(stitched[-40:], footer)


def test_changing_progress_bar_above_sticky_header_still_stitches_cleanly():
    rng = np.random.default_rng(21)
    page = _make_page(1000, width=400, seed=22)
    vp_h = 400
    header = rng.integers(40, 90, size=(48, 400, 3), dtype=np.uint8)

    f0 = _with_bars(page[0:vp_h], header)
    f0[:2, :80] = (0, 120, 255)
    f1 = _with_bars(page[120 : 120 + vp_h], header)
    f1[:2, :200] = (0, 120, 255)

    # Top static scan stops at row 0 because the 2px progress bar grew
    assert detect_static_bounds(f0, f1)[0] == 0

    stitcher = StreamingStitcher(f0)
    outcome = stitcher.process_frame(f1)
    assert outcome["event"] == "merged"
    assert outcome["height_added"] == 120
    stitched = np.array(stitcher.to_image())
    # Dynamic content appended at the bottom never splices the header into the middle
    assert np.array_equal(stitched[vp_h:], page[vp_h : vp_h + 120])


def test_fixed_sidebar_and_moving_scrollbar_preserve_exact_shift():
    rng = np.random.default_rng(31)
    page = _make_page(900, width=500, seed=32)
    vp_h = 400
    sidebar = rng.integers(30, 70, size=(vp_h, 140, 3), dtype=np.uint8)

    f0 = page[0:vp_h].copy()
    f0[:, :140] = sidebar
    f0[20:90, -14:] = 100

    f1 = page[110 : 110 + vp_h].copy()
    f1[:, :140] = sidebar
    f1[60:130, -14:] = 100  # Scrollbar moved downward while content moved upward

    res = estimate_shift(f0, f1)
    assert res["status"] == "matched"
    assert res["dy"] == 110


def test_scrolling_up_prepends_rows_and_a_change_in_place_updates_the_stitch():
    page = _make_page(900, width=400, seed=41)
    vp_h = 400
    stitcher = StreamingStitcher(page[200 : 200 + vp_h])

    up = stitcher.process_frame(page[100 : 100 + vp_h])
    assert up["event"] == "merged"
    assert up["height_added"] == 100
    assert stitcher.viewport_top == 0
    assert np.array_equal(np.array(stitcher.to_image()), page[100 : 200 + vp_h])

    # Small localized change without scrolling, like a hover highlight: the stitch shows the page as it now looks
    hovered = page[100 : 100 + vp_h].copy()
    hovered[150:175, 80:180] = (200, 220, 255)
    hover_out = stitcher.process_frame(hovered)
    assert hover_out["event"] == "idle"
    assert stitcher.height == vp_h + 100
    assert np.array_equal(np.array(stitcher.to_image())[:vp_h], hovered)

    # The highlight goes away again
    stitcher.process_frame(page[100 : 100 + vp_h])
    assert np.array_equal(np.array(stitcher.to_image()), page[100 : 200 + vp_h])

    # Turning around extends the other end
    down = stitcher.process_frame(page[320 : 320 + vp_h])
    assert down["event"] == "merged"
    assert stitcher.viewport_top == 220
    assert np.array_equal(np.array(stitcher.to_image()), page[100 : 320 + vp_h])


def test_moving_inside_the_stitch_tracks_the_screen_without_growing():
    page = _make_page(1000, width=400, seed=43)
    vp_h = 400
    stitcher = StreamingStitcher(page[0:vp_h])
    stitcher.process_frame(page[300 : 300 + vp_h])
    assert stitcher.viewport_top == 300

    back = stitcher.process_frame(page[150 : 150 + vp_h])
    assert back["event"] == "moved"
    assert stitcher.viewport_top == 150

    nudge = stitcher.process_frame(page[130 : 130 + vp_h])
    assert nudge["event"] == "pending"
    assert stitcher.viewport_top == 130

    assert stitcher.snapshot().viewport_top == 130
    assert np.array_equal(np.array(stitcher.to_image()), page[: 300 + vp_h])


def test_sticky_bars_stay_at_the_edges_when_scrolling_up_then_down():
    rng = np.random.default_rng(45)
    page = _make_page(1300, width=400, seed=46)
    vp_h = 400
    header = rng.integers(30, 80, size=(50, 400, 3), dtype=np.uint8)
    footer = rng.integers(80, 140, size=(40, 400, 3), dtype=np.uint8)

    stitcher = StreamingStitcher(_with_bars(page[360 : 360 + vp_h], header, footer))
    for offset in (240, 120, 0, 130, 260, 390, 480):
        stitcher.process_frame(_with_bars(page[offset : offset + vp_h], header, footer))

    stitched = np.array(stitcher.to_image())
    assert stitched.shape == (480 + vp_h, 400, 3)
    assert np.array_equal(stitched[:50], header)
    assert np.array_equal(stitched[50:-40], page[50 : 480 + vp_h - 40])
    assert np.array_equal(stitched[-40:], footer)
    assert stitcher.viewport_top == 480


def test_lost_overlap_and_pending_auto_flush_on_acceleration():
    page = _make_page(1500, width=400, seed=51)
    vp_h = 400
    stitcher = StreamingStitcher(page[0:vp_h])

    # Small scroll held as pending (< 20% of 400 = 80px)
    p = stitcher.process_frame(page[60 : 60 + vp_h])
    assert p["event"] == "pending"
    assert stitcher.has_pending

    # Next frame jumps to 390 (390 from frontier 0 is too far -> lost against 0,
    # but 330 from pending 60 still has 70px overlap >= 60px min_overlap!)
    accel = stitcher.process_frame(page[390 : 390 + vp_h])
    assert accel["event"] == "merged"
    assert stitcher.height == 390 + vp_h

    # Jumping completely past overlap reports lost, then scrolling back reconnects
    lost = stitcher.process_frame(page[950 : 950 + vp_h])
    assert lost["event"] == "lost"

    reconnected = stitcher.process_frame(page[520 : 520 + vp_h])
    assert reconnected["event"] == "merged"
    assert stitcher.height == 520 + vp_h


def test_undo_restores_height_and_does_not_immediately_restitch_still_screen():
    page = _make_page(1200, width=400, seed=61)
    vp_h = 400
    stitcher = StreamingStitcher(page[0:vp_h])

    stitcher.process_frame(page[150 : 150 + vp_h])
    assert stitcher.height == vp_h + 150
    assert stitcher.can_undo

    assert stitcher.undo() is True
    assert stitcher.height == vp_h

    # Same screen still visible right after clicking Undo must stay idle, not immediately re-stitch
    still = stitcher.process_frame(page[150 : 150 + vp_h])
    assert still["event"] == "idle"
    assert stitcher.height == vp_h


def test_snapshot_render_region_handles_very_tall_overview_and_zoomed_crop():
    page = _make_page(1200, width=300, seed=71)
    strips = (page[0:300],) + (page[100:400],) * 35
    snap = StitchSnapshot(
        strips=strips, left=0, padding=(0, 0), fill=(0, 0, 0), width=300, height=10800, viewport_top=0, viewport_height=300, lost=False
    )

    overview = snap.render_region((0, 0, 300, snap.height), (20, 720), Image.Resampling.BOX)
    assert overview.size == (20, 720)
    assert overview.mode == "RGB"

    zoomed = snap.render_region((50, 5000, 250, 5300), (200, 300), Image.Resampling.NEAREST)
    assert zoomed.size == (200, 300)
    assert zoomed.mode == "RGB"
