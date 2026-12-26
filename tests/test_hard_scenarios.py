"""Synthetic pages that are hard to stitch. Each test scrolls a generated page through a viewport, feeds the frames
to the stitcher the way the capture loop does, and compares the result with the page itself."""
import numpy as np
from PIL import Image

from image_merger import StreamingStitcher

W, VH = 480, 420
PAPER = 246


def write_line(page, y, rng, x0=16, x1=None, ink=(20, 130), height=11):
    """One line of text-like marks: words of random width and colour, so no two lines look alike."""
    x1 = x1 or page.shape[1] - 16
    end = int(rng.integers(x0 + 60, x1))
    x = x0
    while x < end:
        word = int(rng.integers(8, 48))
        page[y : y + height, x : min(x + word, end)] = rng.integers(*ink, size=3)
        x += word + 7


def text_page(height, seed, width=W, x0=16):
    rng = np.random.default_rng(seed)
    page = np.full((height, width, 3), PAPER, dtype=np.uint8)
    for y in range(8, height - 20, 20):
        write_line(page, y, rng, x0=x0)
    return page


def glide(*stops, step):
    """Scroll offsets visiting every stop in turn, moving at most `step` px per frame."""
    path = [stops[0]]
    for stop in stops[1:]:
        while path[-1] != stop:
            path.append(path[-1] + max(-step, min(step, stop - path[-1])))
    return path


def stitch(frames, **options):
    stitcher = StreamingStitcher(frames[0])
    for name, value in options.items():
        setattr(stitcher, name, value)
    events = [stitcher.process_frame(frame)["event"] for frame in frames[1:]]
    # The page rests on its last frame, as it does when the user stops scrolling
    events += [stitcher.process_frame(frames[-1])["event"] for _ in range(3)]
    stitcher.flush_pending()
    return np.array(stitcher.to_image()), events


def views(page, path, height=VH):
    return [page[offset : offset + height].copy() for offset in path]


def assert_same(actual, expected):
    assert actual.shape == expected.shape
    wrong = np.flatnonzero(np.any(actual != expected, axis=(1, 2)))
    assert wrong.size == 0, f"{wrong.size} rows differ, first at row {wrong[0]}, last at row {wrong[-1]}"


# --- Content that gives the matcher little to hold on to ---------------------------------------------------------


def test_table_of_identical_rows_told_apart_only_by_a_narrow_id_column():
    rng = np.random.default_rng(1)
    page = np.full((1800, W, 3), PAPER, dtype=np.uint8)
    for y in range(0, 1800, 24):
        page[y] = 200
        for x in (60, 170, 300, 400):
            page[y + 7 : y + 17, x : x + 70] = 90
        bits = rng.integers(0, 2, size=(5, 6), dtype=np.uint8)
        page[y + 7 : y + 17, 14:44] = np.kron(bits, np.ones((2, 5), dtype=np.uint8))[..., None] * 150 + 60

    for step in (30, 200):
        stitched, _ = stitch(views(page, glide(0, 1200, step=step)))
        assert_same(stitched, page[: 1200 + VH])


def test_dark_terminal_with_many_duplicate_lines():
    rng = np.random.default_rng(2)
    page = np.full((2000, W, 3), 30, dtype=np.uint8)
    prompt = np.full((11, W, 3), 30, dtype=np.uint8)
    write_line(prompt[None, ...].reshape(11, W, 3), 0, np.random.default_rng(99), ink=(150, 230))
    for y in range(4, 1980, 18):
        kind = rng.random()
        if kind < 0.3:
            page[y : y + 11] = prompt
        elif kind < 0.8:
            write_line(page, y, rng, ink=(150, 230))

    stitched, _ = stitch(views(page, glide(0, 1404, step=54)))
    assert_same(stitched, page[: 1404 + VH])


def test_sparse_page_with_one_short_paragraph_in_view():
    rng = np.random.default_rng(3)
    page = np.full((2000, W, 3), PAPER, dtype=np.uint8)
    for top in range(40, 1950, 300):
        for line in range(3):
            write_line(page, top + line * 20, rng)

    stitched, _ = stitch(views(page, glide(0, 1400, step=25)))
    assert_same(stitched, page[: 1400 + VH])


def test_blank_gap_taller_than_the_viewport_is_reported_instead_of_guessed():
    page = text_page(2400, seed=4)
    page[700:1400] = PAPER

    stitched, events = stitch(views(page, glide(0, 1800, step=40)))
    # Nothing on screen says how far a blank page moved, so the only honest outcomes are a correct stitch or "lost"
    if "lost" not in events:
        assert_same(stitched, page[: 1800 + VH])


def test_photo_taller_than_the_viewport():
    rng = np.random.default_rng(5)
    page = text_page(2200, seed=5)
    coarse = Image.fromarray(rng.integers(40, 220, size=(20, 12, 3), dtype=np.uint8))
    page[600:1400, 40:440] = np.array(coarse.resize((400, 800), Image.Resampling.BICUBIC))

    stitched, _ = stitch(views(page, glide(0, 1600, step=35)))
    assert_same(stitched, page[: 1600 + VH])


def test_small_capture_area():
    page = text_page(1200, seed=6, width=160)

    stitched, _ = stitch(views(page, glide(0, 900, step=10), height=140))
    assert_same(stitched, page[: 900 + 140])


# --- How the page moves -------------------------------------------------------------------------------------------


def test_fast_flick_that_speeds_up_and_slows_down():
    page = text_page(2600, seed=7)
    path = np.cumsum([0, 20, 60, 140, 240, 320, 340, 330, 200, 80, 20]).tolist()

    stitched, _ = stitch(views(page, path))
    assert_same(stitched, page[: path[-1] + VH])


def test_page_down_key_without_smooth_scrolling():
    page = text_page(2400, seed=23)

    stitched, _ = stitch(views(page, glide(0, 1480, step=370)))
    assert_same(stitched, page[: 1480 + VH])


def test_small_back_and_forth_moves_around_the_edge_of_the_stitch():
    page = text_page(2000, seed=8)

    stitched, _ = stitch(views(page, glide(0, 300, 250, 320, 260, 400, 380, 900, 860, 1200, step=14)))
    assert_same(stitched, page[: 1200 + VH])


def test_frame_captured_halfway_through_a_repaint():
    page = text_page(2000, seed=9)
    path = glide(0, 1000, step=100)
    frames = views(page, path)
    # Frame 4 is torn: the top three quarters already show the new position, the rest still shows the old one
    frames[4][VH * 3 // 4 :] = frames[3][VH * 3 // 4 :]

    stitched, _ = stitch(frames)
    assert_same(stitched, page[: 1000 + VH])


def test_scrolling_by_half_pixels():
    page = text_page(2000, seed=10).astype(np.float32)
    frames = []
    for index in range(80):
        whole, half = divmod(index * 25, 2)
        frame = page[whole : whole + VH]
        if half:
            frame = (frame + page[whole + 1 : whole + 1 + VH]) / 2
        frames.append(frame.astype(np.uint8))

    stitched, events = stitch(frames)
    assert "lost" not in events
    assert abs(stitched.shape[0] - (79 * 25 // 2 + VH)) <= 1


def test_noisy_pixels_from_a_video_stream_or_remote_desktop():
    rng = np.random.default_rng(11)
    page = text_page(2000, seed=11)
    frames = [
        np.clip(view.astype(np.int16) + rng.integers(-3, 4, size=view.shape), 0, 255).astype(np.uint8)
        for view in views(page, glide(0, 1200, step=30))
    ]

    stitched, events = stitch(frames)
    assert "lost" not in events
    assert stitched.shape == (1200 + VH, W, 3)
    assert np.abs(stitched.astype(np.int16) - page[: 1200 + VH]).max() <= 3


# --- Things on screen that do not scroll with the page -------------------------------------------------------------


def test_sticky_footer_whose_content_changes_every_frame():
    rng = np.random.default_rng(12)
    page = text_page(2000, seed=12)
    frames = views(page, glide(0, 1200, step=30))
    for frame in frames:
        frame[-44:] = 60
        frame[-32:-12, 20:100] = rng.integers(0, 2, size=(20, 80, 1)) * 180

    stitched, _ = stitch(frames)
    assert stitched.shape == (1200 + VH, W, 3)
    assert_same(stitched[:-44], page[: 1200 + VH - 44])
    assert_same(stitched[-44:], frames[-1][-44:])


def test_sticky_header_whose_content_changes_every_frame_while_scrolling_up():
    rng = np.random.default_rng(13)
    page = text_page(2000, seed=13)
    frames = views(page, glide(1200, 0, step=30))
    for frame in frames:
        frame[:48] = 60
        frame[14:34, 380:460] = rng.integers(0, 2, size=(20, 80, 1)) * 180

    stitched, _ = stitch(frames)
    assert stitched.shape == (1200 + VH, W, 3)
    assert_same(stitched[:48], frames[-1][:48])
    assert_same(stitched[48:], page[48 : 1200 + VH])


def test_header_that_hides_scrolling_down_and_returns_scrolling_up():
    rng = np.random.default_rng(14)
    page = text_page(2200, seed=14)
    header = np.full((48, W, 3), 60, dtype=np.uint8)
    write_line(header, 18, rng, ink=(180, 240))
    path = glide(900, 300, 1300, step=30)
    frames = views(page, path)
    for index in range(1, len(path)):
        if path[index] < path[index - 1]:
            frames[index][:48] = header

    stitched, _ = stitch(frames)
    # The upward scroll ended with the header showing, so the header tops the stitch and the page continues below it
    assert stitched.shape == (1300 + VH - 300, W, 3)
    assert_same(stitched[:48], header)
    assert_same(stitched[48:], page[348 : 1300 + VH])


def test_floating_button_appears_once():
    rng = np.random.default_rng(15)
    page = text_page(2000, seed=15)
    button = rng.integers(0, 2, size=(56, 56, 1), dtype=np.uint8) * 120 + np.array([40, 90, 200], dtype=np.uint8)
    frames = views(page, glide(0, 1200, step=45))
    for frame in frames:
        frame[-76:-20, -76:-20] = button

    stitched, _ = stitch(frames)
    expected = page[: 1200 + VH].copy()
    expected[-76:-20, -76:-20] = button
    assert_same(stitched, expected)


def test_row_highlight_under_a_resting_mouse_appears_at_most_once():
    page = text_page(2000, seed=16)
    frames = views(page, glide(0, 1200, step=30))
    for frame in frames:
        frame[200:220] = (frame[200:220] * 0.9).astype(np.uint8)

    stitched, _ = stitch(frames)
    assert stitched.shape == (1200 + VH, W, 3)
    assert np.count_nonzero(np.any(stitched != page[: 1200 + VH], axis=(1, 2))) <= 20


def test_fixed_background_watermark_behind_scrolling_text():
    rng = np.random.default_rng(17)
    page = text_page(2000, seed=17)
    text = np.any(page != PAPER, axis=2)
    backdrop = np.full((VH, W, 3), PAPER, dtype=np.uint8)
    backdrop[110:310, 140:340] -= rng.integers(0, 2, size=(10, 10, 1), dtype=np.uint8).repeat(20, 0).repeat(20, 1) * 18
    path = glide(0, 1200, step=30)
    frames = []
    for offset in path:
        frame = backdrop.copy()
        mask = text[offset : offset + VH]
        frame[mask] = page[offset : offset + VH][mask]
        frames.append(frame)

    stitched, events = stitch(frames)
    assert "lost" not in events
    assert stitched.shape == (1200 + VH, W, 3)
    mask = text[: 1200 + VH]
    assert np.array_equal(stitched[mask], page[: 1200 + VH][mask])


# --- Content that changes while it is on screen --------------------------------------------------------------------


def test_lazy_images_that_load_after_they_scroll_into_view():
    rng = np.random.default_rng(18)
    page = text_page(2400, seed=18)
    loaded = page.copy()
    slots = [450, 800, 1150, 1500]
    for top in slots:
        page[top : top + 140, 60:260] = 215
        loaded[top : top + 140, 60:260] = rng.integers(0, 255, size=(7, 10, 3), dtype=np.uint8).repeat(20, 0).repeat(20, 1)

    path = glide(0, 1500, step=30)
    first_seen = {}
    frames = []
    for index, offset in enumerate(path):
        current = page.copy()
        for top in slots:
            if top < offset + VH and top + 140 > offset:
                first_seen.setdefault(top, index)
            # Each image arrives six frames after its placeholder first shows
            if top in first_seen and index - first_seen[top] >= 6:
                current[top : top + 140, 60:260] = loaded[top : top + 140, 60:260]
        frames.append(current[offset : offset + VH].copy())

    stitched, _ = stitch(frames)
    assert_same(stitched, loaded[: 1500 + VH])


def test_animation_that_scrolls_with_the_page():
    rng = np.random.default_rng(19)
    page = text_page(2000, seed=19)
    path = glide(0, 1200, step=30)
    frames = []
    for offset in path:
        current = page.copy()
        current[640:700, 200:260] = rng.integers(0, 255, size=(60, 60, 3), dtype=np.uint8)
        frames.append(current[offset : offset + VH].copy())

    stitched, _ = stitch(frames)
    assert stitched.shape == (1200 + VH, W, 3)
    outside = np.ones((1200 + VH, W), dtype=bool)
    outside[640:700, 200:260] = False
    assert np.array_equal(stitched[outside], page[: 1200 + VH][outside])


# --- Side panels ---------------------------------------------------------------------------------------------------


def _with_contents_sidebar(page, path):
    """Left panel listing sections, the current one highlighted, the way documentation sites do."""
    rng = np.random.default_rng(20)
    sidebar = np.full((VH, 110, 3), 232, dtype=np.uint8)
    for entry in range(8):
        write_line(sidebar, 20 + entry * 30, rng, x0=10, x1=100)
    frames = views(page, path)
    for frame, offset in zip(frames, path):
        frame[:, :110] = sidebar
        current = offset // 250
        frame[14 + current * 30 : 38 + current * 30, :4] = (40, 90, 200)
    return frames


def test_contents_sidebar_is_left_out_of_the_stitch():
    page = text_page(2200, seed=20, x0=126)
    path = glide(0, 1500, step=30)

    stitched, _ = stitch(_with_contents_sidebar(page, path))
    assert_same(stitched, page[: 1500 + VH, 110:])


def test_contents_sidebar_is_kept_on_request():
    page = text_page(2200, seed=20, x0=126)
    path = glide(0, 1500, step=30)

    stitched, _ = stitch(_with_contents_sidebar(page, path), keep_static_sides=True)
    assert stitched.shape == (1500 + VH, W, 3)
    assert_same(stitched[:, 110:], page[: 1500 + VH, 110:])


def test_page_margins_are_not_mistaken_for_side_panels():
    page = np.full((2000, W, 3), 225, dtype=np.uint8)
    page[:, 80:400] = text_page(2000, seed=21, width=320)

    stitched, _ = stitch(views(page, glide(0, 1200, step=30)))
    assert_same(stitched, page[: 1200 + VH])


def test_wide_blank_right_side_keeps_only_the_chat_padding():
    page = np.full((1800, W, 3), 14, dtype=np.uint8)
    page[:, 16:250] = text_page(1800, seed=25, width=234)
    page[400:520, 360:400] = 15
    page[800:802] = 90
    frames = views(page, glide(1200, 0, step=30))

    stitched, _ = stitch(frames)
    assert_same(stitched, page[: 1200 + VH, :266])
    full, _ = stitch(frames, keep_static_sides=True)
    assert_same(full, page[: 1200 + VH])


def test_changing_header_and_footer_are_cropped_to_the_body_in_both_directions():
    page = np.full((1800, W, 3), 14, dtype=np.uint8)
    page[:, 16:250] = text_page(1800, seed=30, width=234)
    for path in (glide(0, 1200, step=100), glide(1200, 0, step=100)):
        frames = views(page, path)
        for i, frame in enumerate(frames):
            frame[:42] = 65
            frame[6:30, 380:456] = 100 + (i % 2) * 120
            frame[-38:] = 55
            frame[-32:-8, 380:456] = 100 + (i % 2) * 120

        stitched, _ = stitch(frames)
        expected = page[: 1200 + VH, :266].copy()
        expected[:42] = 65
        expected[-38:] = 55
        assert_same(stitched, expected)


def test_isolated_edge_toolbar_does_not_keep_a_wide_blank_gutter():
    page = np.full((1800, W, 3), 14, dtype=np.uint8)
    page[:, 16:230] = text_page(1800, seed=31, width=214)
    page[400:440, 340:] = 55
    page[410:430, 360:390] = 180
    page[410:430, 430:460] = 180

    stitched, _ = stitch(views(page, glide(0, 1200, step=100)))
    assert_same(stitched, page[: 1200 + VH, :246])


def test_short_full_width_message_is_not_an_edge_toolbar():
    page = np.full((1800, W, 3), 14, dtype=np.uint8)
    page[:, 16:250] = text_page(1800, seed=32, width=234)
    page[45:70, 16:450] = 180

    stitched, _ = stitch(views(page, glide(0, 1200, step=30)))
    assert_same(stitched, page[: 1200 + VH])


def test_repainted_overlay_does_not_keep_the_blank_right_side():
    page = np.full((1800, W, 3), 14, dtype=np.uint8)
    page[:, 16:250] = text_page(1800, seed=27, width=234)
    frames = views(page, glide(1200, 0, step=100))
    frames[1][50:80, 400:430] = 180

    stitched, _ = stitch(frames)
    assert_same(stitched, page[: 1200 + VH, :266])


def test_moving_scrollbar_does_not_keep_the_blank_right_side():
    page = np.full((1800, W, 3), 14, dtype=np.uint8)
    page[:, 16:250] = text_page(1800, seed=29, width=234)
    frames = views(page, glide(0, 1200, step=100))
    for i, frame in enumerate(frames):
        frame[20 * i : 20 * i + 80, -6:-2] = 80

    stitched, _ = stitch(frames)
    assert_same(stitched, page[: 1200 + VH, :266])


def test_undo_restores_the_crop_after_a_wider_message():
    page = np.full((1200, W, 3), 14, dtype=np.uint8)
    page[:, 16:250] = text_page(1200, seed=28, width=234)
    page[950:980, 300:450] = 180
    stitcher = StreamingStitcher(page[:VH])
    for offset in range(100, 601, 100):
        stitcher.process_frame(page[offset : offset + VH])

    assert stitcher.width == W
    assert stitcher.undo()
    assert stitcher.snapshot().width == 266
    assert_same(np.array(stitcher.to_image()), page[: 500 + VH, :266])


def test_wide_blank_right_side_preserves_a_single_wider_message():
    page = np.full((1800, W, 3), 14, dtype=np.uint8)
    page[:, 16:250] = text_page(1800, seed=26, width=234)
    page[45:70, 300:450] = 180

    stitched, _ = stitch(views(page, glide(0, 1200, step=30)))
    assert_same(stitched, page[: 1200 + VH])


def test_chat_window_scrolled_up_through_its_history():
    rng = np.random.default_rng(22)
    page = text_page(2200, seed=22, x0=136)
    sidebar = np.full((VH, 120, 3), 225, dtype=np.uint8)
    for entry in range(10):
        write_line(sidebar, 16 + entry * 36, rng, x0=10, x1=110)
    header = np.full((46, W, 3), 70, dtype=np.uint8)
    write_line(header, 17, rng, x0=136, ink=(190, 240))
    composer = np.full((56, W, 3), 238, dtype=np.uint8)
    composer[10:46, 136:464] = 255

    path = glide(1400, 200, step=35)
    frames = views(page, path)
    for index, frame in enumerate(frames):
        frame[:46] = header
        frame[-56:] = composer
        if index // 5 % 2 == 0:
            frame[-40:-16, 146:148] = 20  # Blinking text cursor
        frame[:, :120] = sidebar

    stitched, _ = stitch(frames)
    assert stitched.shape == (1400 + VH - 200, W - 120, 3)
    assert_same(stitched[:46], header[:, 120:])
    assert_same(stitched[46:-56], page[246 : 1400 + VH - 56, 120:])
    cursor_free = np.ones(W - 120, dtype=bool)
    cursor_free[26:28] = False
    assert_same(stitched[-56:][:, cursor_free], composer[:, 120:][:, cursor_free])


def test_side_panel_cut_right_at_the_content_gets_padding():
    rng = np.random.default_rng(24)
    page = text_page(2000, seed=24, x0=0)
    panel = np.full((VH, 90, 3), 60, dtype=np.uint8)
    for entry in range(8):
        write_line(panel, 20 + entry * 30, rng, x0=8, x1=82, ink=(180, 240))
    frames = views(page, glide(0, 1200, step=30))
    for frame in frames:
        frame[:, :90] = panel

    stitched, _ = stitch(frames)
    # The page's text runs right up to the panel, so the cut side gets 16 blank columns in the page's colour
    assert stitched.shape == (1200 + VH, W - 90 + 16, 3)
    assert np.all(stitched[:, :16] == PAPER)
    assert_same(stitched[:, 16:], page[: 1200 + VH, 90:])
