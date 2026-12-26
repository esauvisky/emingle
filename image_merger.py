from dataclasses import dataclass

import numpy as np
from PIL import Image
from loguru import logger


def _gap(a, b):
    """Per pixel, the largest channel difference between two equally sized int16 RGB blocks."""
    difference = np.abs(a - b)
    # Three elementwise maxima are several times faster than reducing over an axis of length three
    return np.maximum(np.maximum(difference[..., 0], difference[..., 1]), difference[..., 2])


def frames_differ(a, b, pixel_threshold=8, min_changed_ratio=0.0005):
    """Fast strided check to skip idle frames without touching every pixel."""
    if a.shape != b.shape:
        return True
    diff = _gap(a[::4, ::4].astype(np.int16), b[::4, ::4].astype(np.int16))
    return (np.count_nonzero(diff > pixel_threshold) / diff.size) >= min_changed_ratio


def detect_static_bounds(prev_arr, curr_arr, row_threshold=6.0):
    """Find unchanged sticky header and footer heights between two frames of the same size."""
    h, w = prev_arr.shape[:2]
    # Ignore outer 5% columns when wide enough so scrollbars and window shadows don't break header/footer detection
    margin = int(w * 0.05) if w >= 100 else 0
    inner_w = w - 2 * margin
    sx = max(1, inner_w // 250)
    a = prev_arr[:, margin : w - margin : sx]
    b = curr_arr[:, margin : w - margin : sx]

    row_diff = np.mean(np.abs(a.astype(np.int16) - b.astype(np.int16)), axis=(1, 2))
    max_static = h // 3

    top_changed = np.flatnonzero(row_diff[:max_static] >= row_threshold)
    top_static = int(top_changed[0]) if top_changed.size else max_static

    bottom_slice = row_diff[h - max_static :][::-1]
    bottom_changed = np.flatnonzero(bottom_slice >= row_threshold)
    bottom_static = int(bottom_changed[0]) if bottom_changed.size else max_static

    min_dynamic = max(64, h // 3)
    if h - top_static - bottom_static < min_dynamic:
        return 0, 0
    return top_static, bottom_static


def _row_error(a, b):
    """Per row, how far two equally sized int16 RGB blocks are apart: the mean over columns of the largest channel gap."""
    return _gap(a, b).mean(axis=1)


def _shift_scores(d_a, d_b):
    """
    Normalized cross-correlation of two stacks of vertical gradients at every vertical shift, by FFT.
    Returns (zero, down, up): the score of no shift, and arrays where down[k - 1] scores dy = k and up[k - 1] dy = -k.
    Each score only counts the rows the two frames share at that shift.
    """
    m, cols = d_a.shape
    n_fft = 1 << (2 * m - 1).bit_length()
    fa = np.fft.rfft(d_a, n=n_fft, axis=0)
    fb = np.fft.rfft(d_b, n=n_fft, axis=0)
    corr = np.fft.irfft(np.sum(fa * np.conj(fb), axis=1), n=n_fft)

    cs_a = np.concatenate(([0.0], np.cumsum(np.sum(d_a * d_a, axis=1, dtype=np.float64))))
    cs_b = np.concatenate(([0.0], np.cumsum(np.sum(d_b * d_b, axis=1, dtype=np.float64))))
    min_energy = 10.0 * cols

    def normalized(values, energy):
        return np.where(energy > min_energy, values / np.where(energy > min_energy, energy, 1.0), 0.0)

    shifts = np.arange(1, m)
    zero = float(normalized(corr[0], np.sqrt(cs_a[m] * cs_b[m])))
    down = normalized(corr[shifts], np.sqrt((cs_a[m] - cs_a[shifts]) * cs_b[m - shifts]))
    up = normalized(corr[n_fft - shifts], np.sqrt(cs_a[m - shifts] * (cs_b[m] - cs_b[shifts])))
    return zero, down, up


def _best_shifts(down, up, lo, hi, count=3):
    """The best scoring shifts with lo <= |dy| <= hi, up to `count` per direction, as (score, dy), best first."""
    found = []
    for scores, sign in ((down, 1), (up, -1)):
        window = scores[lo - 1 : hi].copy()
        for _ in range(count):
            if window.size == 0 or window.max() <= 0:
                break
            k = int(np.argmax(window))
            found.append((float(window[k]), sign * (lo + k)))
            window[max(0, k - 3) : k + 4] = 0
    # Stable, so equal scores keep the smaller shift first: more shared rows is the stronger evidence
    return sorted(found, key=lambda candidate: -candidate[0])


# Least blank space between a cut side panel and the content, in px
SIDE_PADDING = 16


def estimate_shift(prev_arr, curr_arr, tolerance=20.0):
    """
    Estimate the vertical scroll offset `dy` between two same-sized RGB frames.
    Positive `dy` means the page was scrolled down (content moved up: curr[y] == prev[y + dy]), negative means up.
    Status is 'matched' (dy != 0), 'static' (same position) or 'lost' (no overlap found).
    static_top and static_bottom are the heights of the bars stuck to the screen edges, which do not show the page.
    """
    if prev_arr.shape != curr_arr.shape:
        raise ValueError(f"Frame shape mismatch: {prev_arr.shape} vs {curr_arr.shape}")

    if not frames_differ(prev_arr, curr_arr):
        return {"status": "static", "dy": 0, "score": 1.0, "static_top": 0, "static_bottom": 0}

    h, w = prev_arr.shape[:2]
    static_top, static_bottom = detect_static_bounds(prev_arr, curr_arr)

    margin = int(w * 0.05) if w >= 100 else 0
    sx = max(1, (w - 2 * margin) // 160)
    a_s = prev_arr[static_top : h - static_bottom, margin : w - margin : sx]
    b_s = curr_arr[static_top : h - static_bottom, margin : w - margin : sx]

    # Exclude unchanged columns (static sidebars and uniform margins) when enough active columns remain
    col_diff = np.mean(np.abs(a_s[::4].astype(np.int16) - b_s[::4].astype(np.int16)), axis=(0, 2))
    active_cols = col_diff > 1.5
    if np.count_nonzero(active_cols) >= max(8, int(a_s.shape[1] * 0.15)):
        a_s = a_s[:, active_cols]
        b_s = b_s[:, active_cols]

    a16 = a_s.astype(np.int16)
    b16 = b_s.astype(np.int16)
    n, cols = a16.shape[:2]
    # Rows that look the same in both frames without any shift: bars stuck to the screen, but also blank page
    static_rows = _row_error(a16, b16) < 2.0
    follow_limit = tolerance * 0.5

    ga = a16 @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    gb = b16 @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    # Agreement is judged per cell: one row of one of four column bands. A change confined to part of the screen
    # (an image that finished loading, a sticky bar) then spoils only its own cells, and a cell with dense content
    # weighs no more than one with a single word.
    band_starts = np.linspace(0, cols, min(4, cols), endpoint=False).astype(int)
    band_sizes = np.diff(np.append(band_starts, cols))

    def textured(gray):
        # Cells carrying content; blank cells agree with any blank cell and prove nothing about a shift
        return np.maximum.reduceat(gray, band_starts, axis=1) - np.minimum.reduceat(gray, band_starts, axis=1) > 12

    textured_a, textured_b = textured(ga), textured(gb)

    def overlap(dy):
        """Slices of prev rows and of curr rows that show the same page rows if the shift is dy."""
        return (slice(dy, n), slice(0, n - dy)) if dy >= 0 else (slice(0, n + dy), slice(-dy, n))

    def agreement(dy, score, ignore_static):
        """Of the content cells the frames have in common at this shift, the share and number showing the same pixels."""
        prev_rows, curr_rows = overlap(dy)
        error = np.add.reduceat(_gap(a16[prev_rows], b16[curr_rows]), band_starts, axis=1) / band_sizes
        informative = textured_a[prev_rows] | textured_b[curr_rows]
        if ignore_static:
            informative = informative & ~static_rows[curr_rows][:, None]
        if np.count_nonzero(informative) < 16:
            # Next to nothing to compare: only a clean and confident match counts
            return (1.0, 0) if float(error.mean()) < 3.0 and (dy == 0 or score >= 0.85) else (0.0, 0)
        agreeing = error[informative] < follow_limit
        return float(np.mean(agreeing)), int(np.count_nonzero(agreeing))

    def result(status, dy, score, bars=(0, 0)):
        return {
            "status": status,
            "dy": dy,
            "score": score,
            "static_top": static_top + bars[0],
            "static_bottom": static_bottom + bars[1],
        }

    def stuck_bars(dy):
        """
        Rows at the top and bottom of the band that do not move with the page. Scanning in from each edge, a bar
        ends at the first row proven to be page content: one that changed in place and reappears `dy` rows away.
        A bar whose own content changes (a clock, a text cursor) is caught this way, and so is a floating button.
        """
        prev_rows, curr_rows = overlap(dy)
        follows = _row_error(a16[prev_rows], b16[curr_rows]) < follow_limit
        # Scrolling down, the top bar shows in curr's rows and the bottom bar in prev's; scrolling up, the reverse
        upper, lower = (curr_rows, prev_rows) if dy > 0 else (prev_rows, curr_rows)
        top_proven = follows & ~static_rows[upper]
        bottom_proven = follows & ~static_rows[lower]
        if not top_proven.any():
            return 0, 0
        return int(np.argmax(top_proven)), int(np.argmax(bottom_proven[::-1]))

    d_a = ga[1:] - ga[:-1]
    d_b = gb[1:] - gb[:-1]
    m = d_a.shape[0]
    usual_overlap = min(m // 2, max(30, int(n * 0.15)))
    least_overlap = min(m // 2, max(24, int(n * 0.06)))
    if m - usual_overlap < 1:
        return result("lost", 0, 0.0)

    def search(d_a, d_b, ignore_static):
        """
        The correlation only proposes shifts; the pixels decide. Among the proposals, the one whose shared cells
        agree best wins. Staying put competes with every shift.
        """
        zero, down, up = _shift_scores(d_a, d_b)
        # Shifts leaving the usual overlap first. Only when none of them holds, the big jumps that leave a sliver
        # in common (Page Down without smooth scrolling), where a chance resemblance is likelier and more is asked.
        for lo, hi, needed in ((1, m - usual_overlap, 0.5), (m - usual_overlap + 1, m - least_overlap, 0.8)):
            proposals = [(score, dy) for score, dy in _best_shifts(down, up, lo, hi) if score >= 0.2]
            if lo == 1:
                proposals.append((zero, 0))
            ranked = []
            for score, dy in sorted(proposals, key=lambda proposal: -proposal[0]):
                ranked.append((*agreement(dy, score, ignore_static), score, dy))
                # The usual case: the strongest proposal agrees everywhere, and the others need no look
                if ranked[-1][0] >= 0.98:
                    break
            if not ranked:
                continue
            ranked.sort(key=lambda proposal: (proposal[0], proposal[2], -abs(proposal[3])), reverse=True)
            share, agreeing, score, dy = ranked[0]
            runner_up = ranked[1][0] if len(ranked) > 1 else 0.0
            # Most shared cells agree. Or a large part of the screen changed between the frames (a big image
            # loaded, a video played) and the rest still singles out one shift: plenty of cells agree there and
            # next to none anywhere else. Repeating content cannot pass that way, its wrong shifts agree alike.
            stands_out = lo == 1 and agreeing >= 64 and share >= 0.1 and share >= 3 * runner_up
            if share >= needed or stands_out:
                return result("static", 0, score) if dy == 0 else result("matched", dy, score, stuck_bars(dy))
        return None

    found = search(d_a, d_b, False)
    if found is None and static_rows.any() and not static_rows.all():
        # Something that stays put (a sticky header under a moving progress bar) outweighs the moving content.
        # Search again without the rows that did not change in place.
        unchanged = (static_rows[:-1] & static_rows[1:])[:, None]
        found = search(np.where(unchanged, 0.0, d_a), np.where(unchanged, 0.0, d_b), True)
    return found if found is not None else result("lost", 0, 0.0)


@dataclass(frozen=True)
class StitchSnapshot:
    """Immutable view of the stitched strips for lock-free preview rendering."""

    strips: tuple
    # First column shown: side panels that don't scroll are left out
    left: int
    # Blank columns added left and right of a cut side so the content does not touch the edge, and their colour
    padding: tuple
    fill: tuple
    width: int
    height: int
    # Where the screen currently is inside the stitch, in stitch rows; the last known place while `lost`
    viewport_top: int
    viewport_height: int
    lost: bool

    @property
    def size(self):
        return (self.width, self.height)

    def render_region(self, src_box, out_size, resample):
        """Render `src_box` = (x0, y0, x1, y1) to `out_size` = (out_w, out_h) in O(out_w * out_h) time."""
        if self.padding == (0, 0):
            return self._render_strips(src_box, out_size, resample)
        x0, y0, x1, y1 = src_box
        # The part of the box that shows stitched pixels, in the strips' own columns; the rest is padding
        inner_x0 = max(0, x0 - self.padding[0])
        inner_x1 = min(self.width - sum(self.padding), x1 - self.padding[0])
        scale = out_size[0] / (x1 - x0)
        out = Image.new("RGB", out_size, self.fill)
        if inner_x1 > inner_x0:
            inner_size = (max(1, round((inner_x1 - inner_x0) * scale)), out_size[1])
            inner = self._render_strips((inner_x0, y0, inner_x1, y1), inner_size, resample)
            out.paste(inner, (round((inner_x0 + self.padding[0] - x0) * scale), 0))
        return out

    def _render_strips(self, src_box, out_size, resample):
        x0, y0, x1, y1 = src_box
        x0, x1 = x0 + self.left, x1 + self.left
        out_w, out_h = out_size
        src_w = max(1, x1 - x0)
        src_h = max(1, y1 - y0)

        offsets = np.empty(len(self.strips) + 1, dtype=np.int64)
        offsets[0] = 0
        for i, strip in enumerate(self.strips):
            offsets[i + 1] = offsets[i] + strip.shape[0]

        # When downscaling heavily, supersample rows directly from strips instead of vstacking full resolution
        if src_h > out_h * 4:
            sample_h = min(src_h, out_h * 3)
            ys = np.linspace(y0, y1 - 1, sample_h, dtype=np.int64)
            sx = max(1, src_w // max(1, out_w * 3))
            strip_indices = np.searchsorted(offsets, ys, side="right") - 1
            sampled_w = len(range(x0, x1, sx))
            buf = np.empty((sample_h, sampled_w, 3), dtype=np.uint8)
            for si in np.unique(strip_indices):
                mask = strip_indices == si
                buf[mask] = self.strips[si][ys[mask] - offsets[si], x0:x1:sx]
            return Image.fromarray(buf).resize((out_w, out_h), resample)

        # Near 1:1 or zoomed in: slice only the strips intersecting [y0, y1)
        first = max(0, int(np.searchsorted(offsets, y0, side="right")) - 1)
        last = min(len(self.strips) - 1, int(np.searchsorted(offsets, y1 - 1, side="right")) - 1)
        parts = []
        for si in range(first, last + 1):
            lo = max(0, y0 - int(offsets[si]))
            hi = min(self.strips[si].shape[0], y1 - int(offsets[si]))
            if hi > lo:
                parts.append(self.strips[si][lo:hi, x0:x1])
        cropped = parts[0] if len(parts) == 1 else np.vstack(parts)
        return Image.fromarray(cropped).resize((out_w, out_h), resample)


def _outcome(event, height_added, result):
    return {
        "event": event,
        "height_added": height_added,
        "score": result["score"],
        "static_top": result["static_top"],
        "static_bottom": result["static_bottom"],
    }


class StreamingStitcher:
    """
    Vertical stitcher for continuous screen capture that follows the screen in both directions.
    Every frame is matched only against the last tracked frame (constant O(viewport) time), which gives the
    screen's position on the page. Each tracked frame is then printed onto the canvas at that position, over what
    earlier frames left there, so the canvas shows every part of the page as it last looked on screen.
    Pixels live in immutable strips, so printing and undo checkpoints never copy the stitched image.
    """

    def __init__(self, initial_frame, *, max_checkpoints=20):
        frame = np.ascontiguousarray(initial_frame, dtype=np.uint8)
        self._strips = [frame]
        self._frame_height, self._frame_width = frame.shape[:2]
        # Per column, how many tracked moves showed it following the scroll and how many showed content staying put
        self._scroll_votes = np.zeros(self._frame_width, dtype=np.int32)
        self._static_votes = np.zeros(self._frame_width, dtype=np.int32)
        # Columns [left, right) that scroll; what lies outside is side panels showing content that never moves
        self._scrolling_columns = (0, self._frame_width)
        self._left_margin = 0
        self._strip_edges = {}
        self._content_right = self._frame_width
        self._side_padding = (0, 0)
        self._side_fill = (0, 0, 0)
        self._moves_noted = 0
        self.keep_static_sides = False
        # Page rows the canvas covers. The first frame sits at row 0, so the top goes negative once rows are prepended
        self._top = 0
        self._bottom = self._frame_height
        # Rows at each canvas edge showing a bar stuck to the screen edge instead of the page. Only a frame that
        # grows that edge prints over them, which moves the bar outwards with the canvas.
        self._top_static = 0
        self._bottom_static = 0
        # Bar heights of the last tracked move, reused when the screen changes without moving
        self._bars = (0, 0)
        # Last tracked frame and its page row; every new frame is located relative to it
        self._ref_frame = frame
        self._ref_y = 0
        self._view_y = 0
        self._last_seen_frame = frame
        self._pending = None
        self._still_frames = 0
        self._max_checkpoints = max_checkpoints
        self._checkpoints = []
        self._burst_checkpointed = False
        self._height_since_checkpoint = 0
        self.merge_count = 0
        self.lost = False

    def _update_right_edge(self, strips):
        left, right = self._scrolling_columns
        # A moving scrollbar can be separated from the page by an otherwise empty gutter.
        if right == self._frame_width:
            right -= min(SIDE_PADDING, right // 50)
        edges = {}
        offset = 0
        body_end = self.height - self._bottom_static
        for strip in strips:
            first = max(0, self._top_static - offset)
            last = min(len(strip), body_end - offset)
            offset += len(strip)
            if first >= last:
                continue
            key = (id(strip), first, last, right)
            if key not in self._strip_edges:
                pixels = strip[first:last, :right].astype(np.int16)
                edges[key] = np.count_nonzero(_gap(pixels, pixels[:, -1:]) > 1, axis=0)
            else:
                edges[key] = self._strip_edges[key]
        self._strip_edges = edges
        counts = sum(edges.values())
        detail = np.flatnonzero(counts)
        self._content_right = int(detail[-1]) + 1 if detail.size else 0

        # A short toolbar touching the right edge makes the whole gutter differ from the
        # reference pixel on the same few rows. Its controls are separated by toolbar background.
        frequent = np.flatnonzero(counts > (body_end - self._top_static) * 0.05)
        if not frequent.size:
            return
        end = int(frequent[-1]) + 1
        tail = counts[end : self._content_right]
        gutter_width = (right - left) // 5
        if np.any(np.diff(tail[gutter_width:]) > 0) and np.all(tail[:gutter_width] == tail.max()):
            self._content_right = end

    @property
    def _columns(self):
        if self.keep_static_sides:
            return 0, self._frame_width
        left, right = self._scrolling_columns
        # Keep normal and balanced page margins. Only trim a large excess on the right.
        excess = right - self._content_right - self._left_margin
        if self.merge_count and self._content_right > left and excess >= (right - left) / 4:
            right = min(right, self._content_right + SIDE_PADDING)
        return left, right

    @property
    def _padding(self):
        if self.keep_static_sides:
            return 0, 0
        if self._columns[1] < self._scrolling_columns[1]:
            return self._side_padding[0], 0
        return self._side_padding

    @property
    def width(self):
        left, right = self._columns
        return right - left + sum(self._padding)

    @property
    def height(self):
        return self._bottom - self._top

    @property
    def viewport_top(self):
        return self._view_y - self._top

    @property
    def can_undo(self):
        return bool(self._checkpoints)

    @property
    def has_pending(self):
        return self._pending is not None

    def _save_checkpoint(self):
        # Strip arrays are never mutated in place, so a shallow list copy is exact and O(num_strips) bytes
        self._checkpoints.append((
            list(self._strips),
            self._strip_edges,
            self._content_right,
            self._scrolling_columns,
            self._left_margin,
            self._side_padding,
            self._side_fill,
            self._top,
            self._bottom,
            self._top_static,
            self._bottom_static,
            self._bars,
            self._ref_frame,
            self._ref_y,
            self.merge_count,
        ))
        if len(self._checkpoints) > self._max_checkpoints:
            self._checkpoints.pop(0)
        self._burst_checkpointed = True
        self._height_since_checkpoint = 0

    def _paint(self, rows, y):
        """Print `rows` onto the canvas at page row y, over what is there, growing the canvas past either edge."""
        end = y + rows.shape[0]
        above, below = [], []
        offset = self._top
        for strip in self._strips:
            strip_end = offset + strip.shape[0]
            # What is left of a cut strip is copied, so the full frame it was a view of can be freed
            if offset < y:
                above.append(strip if strip_end <= y else strip[: y - offset].copy())
            if strip_end > end:
                below.append(strip if offset >= end else strip[end - offset :].copy())
            offset = strip_end
        strips = above + [rows] + below
        self._top = min(self._top, y)
        self._bottom = max(self._bottom, end)
        self._update_right_edge(strips)
        self._strips = strips

    def _note_columns(self, prev, curr, result):
        """Learn from one tracked move which columns scroll and which hold content that stays put."""
        dy = result["dy"]
        top, bottom = result["static_top"], self._frame_height - result["static_bottom"]
        # Rows of the scrolling band that both frames show: curr[rows] is the same page content as prev[rows + dy]
        rows = slice(top, bottom - dy, 4) if dy > 0 else slice(top - dy, bottom, 4)
        shifted = slice(rows.start + dy, rows.stop + dy, 4)
        now = curr[rows].astype(np.int16)
        in_place_gap = _gap(now, prev[rows].astype(np.int16))
        scroll_gap = _gap(now, prev[shifted].astype(np.int16))
        # Only rows that follow the scroll closely say anything about columns. A bar or a highlight band that stays
        # put would make every blank column beside it look like a side panel.
        page_rows = np.mean(scroll_gap > 4, axis=1) < 0.5
        if np.count_nonzero(page_rows) < 16:
            return
        in_place = np.mean(in_place_gap[page_rows] > 12, axis=0)
        along_scroll = np.mean(scroll_gap[page_rows] > 12, axis=0)
        self._moves_noted += 1
        self._scroll_votes += (in_place >= 0.01) & (along_scroll < in_place * 0.25)
        self._static_votes += (along_scroll >= 0.01) & (in_place < along_scroll * 0.25)

        scrolling = np.flatnonzero(self._scroll_votes > self._static_votes)
        if scrolling.size == 0:
            return
        # A panel shows its content on every move; one odd frame must not cut the image for the rest of the session
        static = (self._static_votes >= max(2, self._moves_noted // 2)) & (self._scroll_votes == 0)
        blank = (self._scroll_votes == 0) & ~static
        # Columns showing the page's own background: each row's typical colour among the scrolling columns. A page
        # margin looks like that, the blank part of a panel with its own background does not.
        band = curr[top:bottom:4].astype(np.int16)
        background = np.median(band[:, scrolling[0] : scrolling[-1] + 1 : 4], axis=1).astype(np.int16)
        like_page = np.median(_gap(band, background[:, None]), axis=0) < 2

        # Cut a side only when it holds static content, and keep the page's own margin next to the scrolling columns
        left, right = 0, self._frame_width
        if static[: scrolling[0]].any():
            left = scrolling[0]
            while left > 0 and blank[left - 1] and like_page[left - 1]:
                left -= 1
        if static[scrolling[-1] + 1 :].any():
            right = scrolling[-1] + 1
            while right < self._frame_width and blank[right] and like_page[right]:
                right += 1
        self._scrolling_columns = (int(left), int(right))
        self._left_margin = int(scrolling[0] - left)
        # Content cut right at a panel would touch the image edge: a cut side gets blank columns in the page's
        # colour, up to SIDE_PADDING counting the margin the page kept by itself
        self._side_padding = (
            max(0, SIDE_PADDING - int(scrolling[0] - left)) if left > 0 else 0,
            max(0, SIDE_PADDING - int(right - scrolling[-1] - 1)) if right < self._frame_width else 0,
        )
        self._side_fill = tuple(int(channel) for channel in np.median(background, axis=0))

    def _commit(self, frame, result):
        """Make `frame` the tracked frame and print it onto the canvas. Returns the rows the canvas grew by."""
        y = self._ref_y + result["dy"]
        below = y + self._frame_height - self._bottom
        above = self._top - y
        added = max(below, above, 0)

        if added > 0 and (not self._burst_checkpointed or self._height_since_checkpoint >= self._frame_height):
            self._save_checkpoint()
        if result["dy"] != 0:
            self._bars = (result["static_top"], result["static_bottom"])
            # The first move also identifies the bar on the edge that retains the initial frame.
            if self.merge_count == 0:
                self._top_static, self._bottom_static = self._bars
            self._note_columns(self._ref_frame, frame, result)

        # The frame's page rows lie between its bars and are printed clear of the bars at the canvas edges. Where
        # the frame grows the canvas it is printed to its own edge, bar included: the bar belongs at the new edge.
        top_bar, bottom_bar = self._bars
        if above > 0:
            first = 0
            self._top_static = top_bar
        else:
            first = max(top_bar, self._top + self._top_static - y)
        if below > 0:
            last = self._frame_height
            self._bottom_static = bottom_bar
        else:
            last = min(self._frame_height - bottom_bar, self._bottom - self._bottom_static - y)
        if last > first:
            self._paint(frame[first:last], y + first)

        self._ref_frame = frame
        self._ref_y = y
        self._pending = None
        if added > 0:
            self.merge_count += 1
            self._height_since_checkpoint += added
            logger.debug(
                f"Stitched +{added}px {'below' if below > 0 else 'above'} (total={self.height}px, "
                f"score={result['score']:.3f}, static_top={result['static_top']}, static_bottom={result['static_bottom']})"
            )
        return added

    def flush_pending(self):
        if self._pending is None:
            return 0
        return self._commit(*self._pending)

    def process_frame(self, frame, *, tolerance=20.0, settle_frames=2):
        """
        Feed the latest captured RGB frame into the stitcher.
        Returns a dict whose event is one of: 'merged' (the stitch grew), 'pending' (small move held until it
        settles), 'moved' (the screen moved inside what is already stitched), 'idle', 'lost'.
        """
        if not frames_differ(self._last_seen_frame, frame):
            self._still_frames += 1
            added = 0
            if self._pending is not None and self._still_frames >= settle_frames:
                result = self._pending[1]
                added = self.flush_pending()
            if self._still_frames >= max(settle_frames + 8, 10):
                self._burst_checkpointed = False
            if added > 0:
                return _outcome("merged", added, result)
            return {"event": "idle", "height_added": 0}

        frame = np.ascontiguousarray(frame)
        self._last_seen_frame = frame
        self._still_frames = 0

        result = estimate_shift(self._ref_frame, frame, tolerance=tolerance)
        added = 0
        if self._pending is not None:
            held = self._pending[1]["dy"]
            turned_back = result["dy"] < held if held > 0 else result["dy"] > held
            # A nearer matched frame is held back. Track from it when scrolling sped up past the tracked frame, and
            # print it before a change of direction leaves the furthest rows it reached unprinted.
            if result["status"] == "lost" or turned_back:
                added = self.flush_pending()
                result = estimate_shift(self._ref_frame, frame, tolerance=tolerance)

        if result["status"] == "lost":
            self.lost = True
            return _outcome("lost", added, result)

        self.lost = False
        self._pending = None
        self._view_y = self._ref_y + result["dy"]
        if result["status"] == "static":
            # Same place, new look (an image finished loading, a menu opened): the canvas takes the newer picture
            if frames_differ(self._ref_frame, frame):
                self._commit(frame, result)
            return _outcome("merged" if added > 0 else "idle", added, result)

        dynamic_height = self._frame_height - result["static_top"] - result["static_bottom"]
        if abs(result["dy"]) < max(25, min(220, int(dynamic_height * 0.20))):
            self._pending = (frame, result)
            return _outcome("merged" if added > 0 else "pending", added, result)

        added += self._commit(frame, result)
        return _outcome("merged" if added > 0 else "moved", added, result)

    def undo(self):
        if not self._checkpoints:
            return False
        (
            self._strips,
            self._strip_edges,
            self._content_right,
            self._scrolling_columns,
            self._left_margin,
            self._side_padding,
            self._side_fill,
            self._top,
            self._bottom,
            self._top_static,
            self._bottom_static,
            self._bars,
            self._ref_frame,
            self._ref_y,
            self.merge_count,
        ) = self._checkpoints.pop()
        self._view_y = self._ref_y
        self.lost = False
        # Keep _last_seen_frame untouched so the current still screen doesn't immediately re-stitch what was just undone
        self._pending = None
        self._still_frames = 0
        self._burst_checkpointed = False
        self._height_since_checkpoint = 0
        return True

    def snapshot(self):
        return StitchSnapshot(
            strips=tuple(self._strips),
            left=self._columns[0],
            padding=self._padding,
            fill=self._side_fill,
            width=self.width,
            height=self.height,
            viewport_top=self.viewport_top,
            viewport_height=self._frame_height,
            lost=self.lost,
        )

    def to_image(self):
        left, right = self._columns
        stitched = np.vstack([strip[:, left:right] for strip in self._strips])
        blank = [np.full((stitched.shape[0], columns, 3), self._side_fill, dtype=np.uint8) for columns in self._padding]
        return Image.fromarray(np.hstack((blank[0], stitched, blank[1])))
