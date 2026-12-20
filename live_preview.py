import itertools
import math

import wx
import wx.lib.buttons
from PIL import Image, ImageDraw


def clamp_preview_zoom(value, min_zoom=0.25, max_zoom=3.0):
    return max(min_zoom, min(max_zoom, round(value, 3)))


def next_preview_zoom(current_zoom, wheel_rotation, min_zoom=0.25, max_zoom=3.0):
    direction = 1 if wheel_rotation > 0 else -1
    factor = 1.15 if direction > 0 else (1 / 1.15)
    return clamp_preview_zoom(current_zoom * factor, min_zoom=min_zoom, max_zoom=max_zoom)


def compute_fit_scale(image_width, image_height, slot_width, slot_height, max_scale=1.0):
    """Always fit the entire stitched image inside the minimap slot so growing height visibly shrinks it."""
    return min(max_scale, slot_width / max(1, image_width), slot_height / max(1, image_height))


# Strip-chart recorder aesthetic: chart paper with pixel ruler, dark housing keys, pen carriage at the foot.
# The paper carries two prints of the stitch: a minimap of all of it beside the ruler, and a readable detail
# that follows the screen. A marker on both shows where the screen is inside the stitch.
PAPER = (223, 232, 214)
GRID_MAJOR = (159, 181, 154)
GRID_MINOR = (200, 214, 192)
SCALE_INK = wx.Colour(43, 58, 57)
HOUSING = wx.Colour(43, 52, 57)
KEY_FACE = wx.Colour(47, 55, 62)
KEY_EDGE = wx.Colour(86, 96, 107)
KEY_GO = wx.Colour(25, 130, 72)
HOUSING_TEXT = wx.Colour(236, 239, 234)
HOUSING_MUTED = wx.Colour(150, 156, 150)
PEN = (75, 45, 127)
EVENT = (192, 57, 43)
# Outline colour of the region selector and capture veil
ACCENT = (92, 164, 156)
PAD = 8
GAP = 4
GRID_COLUMN = 10  # Vertical paper rules, in window px
MARGIN_GAP = 16
MARGIN_RIGHT = 24
MINIMAP_W = 64
LENS_GAP = 20  # Between minimap and detail; holds the bracket marking the stretch the detail shows
LABEL_SPACING = 48  # Minimum window px between scale numerals
SCALE_STEPS = (10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000, 2500, 5000, 10000, 20000, 25000, 50000)
GRIP = 14  # Resize grip at the carriage's right end
MIN_WINDOW = (280, 340)
ZOOM_TIP = "Ctrl+scroll to zoom, double-click to reset"


def _style_key(button, face=KEY_FACE, widest_label=None):
    text_w, text_h = button.GetTextExtent(widest_label or button.GetLabel())
    button.SetMinSize((text_w + PAD * 3, text_h + PAD * 2))
    button.SetBezelWidth(1)
    button.SetBackgroundColour(face)
    button.SetForegroundColour(HOUSING_TEXT)

    def draw_edge(dc, x1, y1, x2, y2):
        dc.SetPen(wx.Pen(KEY_EDGE if button.up else wx.Colour(*PEN).ChangeLightness(160), 1))
        dc.SetBrush(wx.TRANSPARENT_BRUSH)
        dc.DrawRectangle(x1, y1, x2 - x1 + 1, y2 - y1 + 1)

    button.DrawBezel = draw_edge


def _scale_step(scale):
    return next((step for step in SCALE_STEPS if step * scale >= LABEL_SPACING), SCALE_STEPS[-1])


class LivePreviewFrame(wx.Frame):
    def __init__(
        self,
        screen_height,
        *,
        debug_mode,
        selection_region,
        undo_callback,
        cancel_callback,
        save_callback,
        done_callback,
        veil_callback,
        settings,
    ):
        self.initial_width = 380 if not debug_mode else 460
        self.initial_height = 800
        self.max_height = max(320, screen_height - 100)
        self.preview_margin = 16
        self.min_preview_width_ratio = 0.35
        self.max_preview_width_ratio = 0.60
        self.min_preview_image_height = 240
        self.capture_source_height = max(1, screen_height)
        self.capture_source_width = selection_region["width"] if selection_region else self.initial_width

        self._snapshot = None
        self.preview_zoom = 1.0
        self._zoom_origin = None
        self._view = None
        self._marks = None
        self._paper_bitmap = None
        self._carriage_text = ("", "")
        self._carriage_failed = False
        self._shown_status = None
        self._tolerance = 20
        self._keep_static_sides = settings.ReadBool("keep_static_sides", False)
        self._window_rect = (0, 0, 0, 0)

        style = wx.STAY_ON_TOP | wx.FRAME_TOOL_WINDOW | wx.BORDER_NONE
        super().__init__(None, title="Emingle", size=(self.initial_width, self.initial_height), style=style)

        self.debug_mode = debug_mode
        self.selection_region = selection_region
        self.undo_callback = undo_callback
        self.cancel_callback = cancel_callback
        self.save_callback = save_callback
        self.done_callback = done_callback
        self.veil_callback = veil_callback
        self.settings = settings

        self.panel = wx.Panel(self)
        self.panel.SetBackgroundColour(HOUSING)
        self._drag = None

        self.title_label = wx.StaticText(self.panel, label="Emingle")
        self.title_label.SetForegroundColour(HOUSING_TEXT)
        self.title_label.SetFont(self.title_label.GetFont().Larger().Bold())
        for widget in (self.panel, self.title_label):
            widget.Bind(wx.EVT_LEFT_DOWN, lambda evt, widget=widget: self._start_drag(widget, "move"))
            widget.Bind(wx.EVT_MOTION, self._on_drag_motion)
            widget.Bind(wx.EVT_LEFT_UP, self._end_drag)
            widget.Bind(wx.EVT_MOUSE_CAPTURE_LOST, self._on_drag_lost)
        self.sizer = wx.BoxSizer(wx.VERTICAL)

        self.undo_button = wx.lib.buttons.GenButton(self.panel, label="Undo")
        _style_key(self.undo_button)
        self.undo_button.Bind(wx.EVT_BUTTON, lambda evt: self.undo_callback())

        self.cancel_button = wx.lib.buttons.GenButton(self.panel, label="Cancel")
        _style_key(self.cancel_button)
        self.cancel_button.Bind(wx.EVT_BUTTON, lambda evt: self.cancel_callback())

        self.save_button = wx.lib.buttons.GenButton(self.panel, label="Save")
        _style_key(self.save_button)
        self.save_button.SetToolTip("Save the stitched image to a file, copy it and close")
        self.save_button.Bind(wx.EVT_BUTTON, lambda evt: self.save_callback())

        self.done_button = wx.lib.buttons.GenButton(self.panel, label="Done")
        _style_key(self.done_button, KEY_GO)
        self.done_button.SetToolTip("Copy the stitched image and close (Esc)")
        self.done_button.Bind(wx.EVT_BUTTON, lambda evt: self.done_callback())

        self.menu_button = wx.lib.buttons.GenBitmapButton(self.panel, bitmap=self._menu_glyph())
        _style_key(self.menu_button)
        self.menu_button.SetToolTip("Options")
        self.menu_button.Bind(wx.EVT_BUTTON, self._on_menu)

        self._keys = [
            self.undo_button,
            self.cancel_button,
            self.save_button,
            self.done_button,
            self.menu_button,
        ]
        self._key_rows = wx.BoxSizer(wx.VERTICAL)
        self.sizer.Add(self._key_rows, 0, wx.EXPAND | wx.ALL, PAD)
        self._key_layout = None
        self._arrange_keys(self._key_rows_for(self.initial_width))

        self.options_menu = wx.Menu()
        self.veil_item = self.options_menu.AppendCheckItem(wx.ID_ANY, "Dim outside the capture area")
        dim = settings.ReadBool("dim_outside", True)
        self.veil_item.Check(dim)
        self.veil_callback(dim)
        self.Bind(wx.EVT_MENU, self._on_veil_toggled, self.veil_item)
        self.static_sides_item = self.options_menu.AppendCheckItem(wx.ID_ANY, "Keep side panels that don't scroll")
        self.static_sides_item.Check(self._keep_static_sides)
        self.Bind(wx.EVT_MENU, self._on_static_sides_toggled, self.static_sides_item)

        if self.debug_mode:
            self.debug_panel = wx.Panel(self.panel)
            self.debug_panel.SetBackgroundColour(KEY_FACE)
            debug_sizer = wx.BoxSizer(wx.VERTICAL)

            self.debug_status = wx.StaticText(
                self.debug_panel, label="", style=wx.ST_ELLIPSIZE_END | wx.ST_NO_AUTORESIZE
            )
            self.debug_status.SetForegroundColour(HOUSING_TEXT)
            self.debug_status.SetFont(self.debug_status.GetFont().Bold())
            debug_sizer.Add(self.debug_status, 0, wx.ALL | wx.EXPAND, 2)

            self.debug_height = wx.StaticText(self.debug_panel, label="Total Height: 0px")
            self.debug_height.SetForegroundColour(HOUSING_MUTED)
            debug_sizer.Add(self.debug_height, 0, wx.ALL, 2)

            self.debug_frame_ms = wx.StaticText(self.debug_panel, label="Frame Time: 0.0ms")
            self.debug_frame_ms.SetForegroundColour(HOUSING_MUTED)
            debug_sizer.Add(self.debug_frame_ms, 0, wx.ALL, 2)

            self.debug_static = wx.StaticText(self.debug_panel, label="Static: top=0px, bottom=0px")
            self.debug_static.SetForegroundColour(HOUSING_MUTED)
            debug_sizer.Add(self.debug_static, 0, wx.ALL, 2)

            self.debug_score = wx.StaticText(self.debug_panel, label="Match Score: 1.000")
            self.debug_score.SetForegroundColour(HOUSING_MUTED)
            debug_sizer.Add(self.debug_score, 0, wx.ALL, 2)

            tolerance_label = wx.StaticText(self.debug_panel, label="Tolerance:")
            tolerance_label.SetForegroundColour(HOUSING_MUTED)
            debug_sizer.Add(tolerance_label, 0, wx.ALL, 2)

            self.tolerance_slider = wx.Slider(
                self.debug_panel,
                value=self._tolerance,
                minValue=5,
                maxValue=50,
                style=wx.SL_HORIZONTAL | wx.SL_LABELS,
            )
            self.tolerance_slider.Bind(wx.EVT_SLIDER, self._on_tolerance_changed)
            debug_sizer.Add(self.tolerance_slider, 0, wx.ALL | wx.EXPAND, 2)

            debug_frame = wx.BoxSizer(wx.VERTICAL)
            debug_frame.Add(debug_sizer, 1, wx.ALL | wx.EXPAND, PAD - 2)
            self.debug_panel.SetSizer(debug_frame)
            self.sizer.Add(self.debug_panel, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, PAD)

        self.paper = wx.Panel(self.panel)
        self.paper.SetBackgroundStyle(wx.BG_STYLE_PAINT)
        self.paper.SetMinSize((1, 1))
        self.paper.SetToolTip(ZOOM_TIP)
        self.paper.Bind(wx.EVT_PAINT, self._on_paper_paint)
        self.paper.Bind(wx.EVT_SIZE, self._on_paper_resize)
        self.paper.Bind(wx.EVT_MOUSEWHEEL, self._on_paper_mousewheel)
        self.paper.Bind(wx.EVT_LEFT_DCLICK, self._on_paper_reset_zoom)
        self.sizer.Add(self.paper, 1, wx.EXPAND)

        self._scale_font = wx.Font(
            wx.FontInfo(self.paper.GetFont().GetPointSize() - 1).Family(wx.FONTFAMILY_TELETYPE)
        )
        probe_dc = wx.ClientDC(self.paper)
        probe_dc.SetFont(self._scale_font)
        self._scale_w = probe_dc.GetTextExtent("88,888").width + GAP * 3 + 7
        self._redraw_timer = wx.Timer(self)
        self.Bind(wx.EVT_TIMER, lambda evt: self._draw_preview(), self._redraw_timer)

        self.carriage = wx.Panel(self.panel)
        self.carriage.SetBackgroundStyle(wx.BG_STYLE_PAINT)
        self.carriage.SetMinSize((-1, self.carriage.GetCharHeight() + PAD * 2 + GAP))
        self.carriage.Bind(wx.EVT_PAINT, self._on_carriage_paint)
        self.carriage.Bind(wx.EVT_SIZE, lambda evt: (self.carriage.Refresh(), evt.Skip()))
        self.carriage.Bind(wx.EVT_LEFT_DOWN, self._on_carriage_down)
        self.carriage.Bind(wx.EVT_MOTION, self._on_carriage_motion)
        self.carriage.Bind(wx.EVT_LEFT_UP, self._end_drag)
        self.carriage.Bind(wx.EVT_MOUSE_CAPTURE_LOST, self._on_drag_lost)
        self.sizer.Add(self.carriage, 0, wx.EXPAND)

        self.Bind(wx.EVT_MOVE, self._on_window_moved_or_sized)
        self.Bind(wx.EVT_SIZE, self._on_window_moved_or_sized)
        self.panel.Bind(wx.EVT_SIZE, self._on_panel_resize)
        self.panel.SetSizer(self.sizer)

        self.Show()
        self.panel.Layout()
        self._apply_initial_geometry()
        self._sync_window_rect()

    def _sync_window_rect(self):
        rect = self.GetScreenRect()
        self._window_rect = (rect.x, rect.y, rect.width, rect.height)

    def _on_window_moved_or_sized(self, event):
        event.Skip()
        self._sync_window_rect()

    def _on_tolerance_changed(self, event):
        self._tolerance = self.tolerance_slider.GetValue()

    def get_tolerance(self):
        return self._tolerance

    def _key_rows_for(self, width):
        keys = self._keys[:-1]
        widths = [key.GetMinSize().width + GAP for key in keys]
        lead = self.title_label.GetBestSize().width + PAD * 3
        tail = self.menu_button.GetMinSize().width
        available = width - PAD * 2
        for count in range(1, len(keys) + 1):
            best = None
            for cuts in itertools.combinations(range(1, len(keys)), count - 1):
                bounds = (0, *cuts, len(keys))
                row_widths = [sum(widths[a:b]) for a, b in zip(bounds, bounds[1:])]
                row_widths[0] += lead
                row_widths[-1] += tail
                if max(row_widths) <= available and (best is None or max(row_widths) < best[0]):
                    best = (max(row_widths), bounds)
            if best is not None:
                bounds = best[1]
                break
        else:
            bounds = tuple(range(len(keys) + 1))
        rows = [list(keys[a:b]) for a, b in zip(bounds, bounds[1:])]
        rows[0].insert(0, self.title_label)
        rows[-1].append(self.menu_button)
        return rows

    def _arrange_keys(self, rows):
        self._key_layout = [len(row) for row in rows]
        self._key_rows.Clear(delete_windows=False)
        for index, items in enumerate(rows):
            row = wx.BoxSizer(wx.HORIZONTAL)
            for item in items:
                if item is self.title_label:
                    row.Add(
                        item,
                        0,
                        wx.ALIGN_CENTER_VERTICAL | (wx.RIGHT if item is not items[-1] else 0),
                        PAD * 3,
                    )
                else:
                    row.Add(
                        item,
                        0 if item is self.menu_button else 1,
                        wx.EXPAND | (wx.RIGHT if item is not items[-1] else 0),
                        GAP,
                    )
            self._key_rows.Add(row, 0, wx.EXPAND | (wx.BOTTOM if index < len(rows) - 1 else 0), GAP)

    def _on_panel_resize(self, event):
        event.Skip()
        rows = self._key_rows_for(event.GetSize().width)
        if [len(row) for row in rows] != self._key_layout:
            self._arrange_keys(rows)
        self._fit_carriage(event.GetSize().width)

    def _start_drag(self, widget, mode):
        self._drag = {"mode": mode, "widget": widget, "origin": wx.GetMousePosition(), "rect": self.GetRect()}
        widget.CaptureMouse()

    def _on_drag_motion(self, event):
        event.Skip()
        if self._drag is None:
            return
        delta = wx.GetMousePosition() - self._drag["origin"]
        rect = self._drag["rect"]
        if self._drag["mode"] == "move":
            self.SetPosition(rect.GetTopLeft() + delta)
        else:
            self.SetSize(max(MIN_WINDOW[0], rect.width + delta.x), max(MIN_WINDOW[1], rect.height + delta.y))
        self._sync_window_rect()

    def _end_drag(self, event):
        if self._drag is not None and self._drag["widget"].HasCapture():
            self._drag["widget"].ReleaseMouse()
        self._drag = None

    def _on_drag_lost(self, event):
        self._drag = None

    def _in_grip(self, position):
        width, height = self.carriage.GetClientSize()
        return position.x >= width - GRIP - GAP and position.y >= height - GRIP - GAP

    def _on_carriage_down(self, event):
        if self._in_grip(event.GetPosition()):
            self._start_drag(self.carriage, "resize")
        else:
            self._start_drag(self.carriage, "move")

    def _on_carriage_motion(self, event):
        cursor = (
            wx.CURSOR_SIZENWSE
            if self._in_grip(event.GetPosition()) or (self._drag and self._drag["mode"] == "resize")
            else wx.CURSOR_ARROW
        )
        self.carriage.SetCursor(wx.Cursor(cursor))
        self._on_drag_motion(event)

    def _menu_glyph(self):
        size = self.GetCharHeight()
        bitmap = wx.Bitmap(size, size)
        dc = wx.MemoryDC(bitmap)
        dc.SetBackground(wx.Brush(KEY_FACE))
        dc.Clear()
        dc.SetPen(wx.TRANSPARENT_PEN)
        dc.SetBrush(wx.Brush(HOUSING_TEXT))
        radius = max(1, size // 10)
        for i in (-1, 0, 1):
            dc.DrawCircle(size // 2 + i * radius * 3, size // 2, radius)
        dc.SelectObject(wx.NullBitmap)
        return bitmap

    def _on_menu(self, event):
        button = self.menu_button
        self.PopupMenu(self.options_menu, button.GetPosition() + wx.Point(0, button.GetSize().height))

    def _on_static_sides_toggled(self, event):
        self._keep_static_sides = event.IsChecked()
        self.settings.WriteBool("keep_static_sides", self._keep_static_sides)
        self.settings.Flush()

    def get_keep_static_sides(self):
        # Read from the capture thread, so it returns a plain bool rather than querying a widget
        return self._keep_static_sides

    def _on_veil_toggled(self, event):
        self.veil_callback(event.IsChecked())
        self.settings.WriteBool("dim_outside", event.IsChecked())
        self.settings.Flush()
        self.Raise()

    def update_status(self, status_info):
        title, metrics, result, hint = self._format_status(status_info)
        failed = status_info["last_result_failed"]
        accepting = status_info["accepting_input"]
        can_undo = status_info["can_undo"]
        shown = (title, metrics, result, failed, hint, accepting, can_undo)
        if shown == self._shown_status:
            return
        self._shown_status = shown

        self._carriage_text = (result, hint)
        self._carriage_failed = failed
        self.carriage.SetToolTip(f"{result}\n{hint}" if result else hint)
        self._fit_carriage(self.panel.GetClientSize().width)
        self.carriage.Refresh()

        if self.debug_mode:
            self.debug_status.SetLabel(f"{title}  ·  {metrics}")

        self.undo_button.Enable(accepting and can_undo)
        self.cancel_button.Enable(accepting)
        self.save_button.Enable(accepting)
        self.done_button.Enable(accepting)

    def _format_status(self, status_info):
        capture_state = status_info["capture_state"]
        title = f"{capture_state[:1].upper()}{capture_state[1:]}"
        metrics = "  ·  ".join([
            f"{status_info['total_dimensions'].replace('x', ' × ')} px",
            f"{status_info['successful_merges']} strips",
        ])
        if status_info["last_result_failed"] and status_info["failure_hint"]:
            hint = status_info["failure_hint"]
        else:
            hint = status_info["recommendation"]
        return title, metrics, status_info["last_result"], hint

    def _carriage_layout(self, dc, available):
        result, hint = self._carriage_text
        regular, bold = self.carriage.GetFont(), self.carriage.GetFont().Bold()
        dc.SetFont(bold)
        result_w = dc.GetTextExtent(result).width
        dc.SetFont(regular)
        if result and result_w + PAD + dc.GetTextExtent(hint).width <= available:
            return [[(result, bold), (hint, regular)]]
        lines = [[(result, bold)]] if result else []
        current = ""
        for word in hint.split():
            candidate = f"{current} {word}".strip()
            if current and dc.GetTextExtent(candidate).width > available:
                lines.append([(current, regular)])
                current = word
            else:
                current = candidate
        if current:
            lines.append([(current, regular)])
        return lines

    def _carriage_text_area(self, width):
        pen_x = self._scale_w + MARGIN_GAP
        text_x = pen_x + self.carriage.GetCharHeight() // 2 + PAD
        return pen_x, text_x, max(1, width - GRIP - GAP * 2 - text_x)

    def _fit_carriage(self, width):
        dc = wx.ClientDC(self.carriage)
        lines = max(1, len(self._carriage_layout(dc, self._carriage_text_area(width)[2])))
        height = self.carriage.GetCharHeight() * lines + GAP * (lines - 1) + PAD * 2 + GAP
        if self.carriage.GetMinSize().height != height:
            self.carriage.SetMinSize((-1, height))
            self.panel.Layout()

    def _on_carriage_paint(self, event):
        dc = wx.AutoBufferedPaintDC(self.carriage)
        dc.SetBackground(wx.Brush(HOUSING))
        dc.Clear()
        width, height = self.carriage.GetClientSize()
        char_h = self.carriage.GetCharHeight()
        ink = wx.Colour(*(EVENT if self._carriage_failed else PEN))

        pen_x, text_x, available = self._carriage_text_area(width)
        top = PAD + GAP // 2
        half = max(3, char_h // 4)
        gc = wx.GraphicsContext.Create(dc)
        gc.SetPen(wx.TRANSPARENT_PEN)
        gc.SetBrush(wx.Brush(ink.ChangeLightness(140)))
        nib = gc.CreatePath()
        nib.MoveToPoint(pen_x, top)
        nib.AddLineToPoint(pen_x + half, top + char_h * 0.45)
        nib.AddLineToPoint(pen_x + half, top + char_h)
        nib.AddLineToPoint(pen_x - half, top + char_h)
        nib.AddLineToPoint(pen_x - half, top + char_h * 0.45)
        nib.CloseSubpath()
        gc.FillPath(nib)
        gc.SetPen(wx.Pen(HOUSING, 1))
        gc.StrokeLine(pen_x, top + 2, pen_x, top + char_h * 0.55)

        dc.SetPen(wx.Pen(KEY_EDGE, 1))
        for offset in (4, 8, 12):
            dc.DrawLine(width - GAP - offset, height - GAP, width - GAP, height - GAP - offset)

        for index, line in enumerate(self._carriage_layout(dc, available)):
            x = text_x
            y = top + index * (char_h + GAP)
            for text, font in line:
                dc.SetFont(font)
                bold = font.GetWeight() == wx.FONTWEIGHT_BOLD
                dc.SetTextForeground(ink.ChangeLightness(170) if bold and self._carriage_failed else HOUSING_TEXT)
                text = wx.Control.Ellipsize(text, dc, wx.ELLIPSIZE_END, max(1, text_x + available - x))
                dc.DrawText(text, x, y)
                x += dc.GetTextExtent(text).width + PAD

    def _detail_left(self):
        return self._scale_w + MARGIN_GAP + MINIMAP_W + LENS_GAP

    def _region_to_rect(self, region=None):
        region = region or self.selection_region
        if not region:
            return None
        return wx.Rect(region["left"], region["top"], region["width"], region["height"])

    def _get_display_bounds(self):
        rects = [wx.Display(idx).GetClientArea() for idx in range(wx.Display.GetCount())]
        if not rects:
            display_width, display_height = wx.DisplaySize()
            return wx.Rect(0, 0, display_width, display_height)
        min_x = min(rect.x for rect in rects)
        min_y = min(rect.y for rect in rects)
        max_right = max(rect.x + rect.width for rect in rects)
        max_bottom = max(rect.y + rect.height for rect in rects)
        return wx.Rect(min_x, min_y, max_right - min_x, max_bottom - min_y)

    def _get_frame_overhead(self):
        frame_size = self.GetSize()
        client_size = self.GetClientSize()
        frame_extra_w = max(0, frame_size.width - client_size.width) + self._detail_left() + MARGIN_RIGHT
        frame_extra_h = max(0, frame_size.height - client_size.height) + PAD * 2
        controls_height = self.sizer.CalcMin().height - 1
        return frame_extra_w, frame_extra_h, controls_height

    def _fit_preview_image_size(self, available_width, available_height):
        selection_rect = self._region_to_rect()
        if selection_rect is None or selection_rect.width <= 0 or selection_rect.height <= 0:
            return None

        frame_extra_w, frame_extra_h, controls_height = self._get_frame_overhead()
        image_min_w = max(1, int(selection_rect.width * self.min_preview_width_ratio))
        image_max_w = min(
            int(selection_rect.width * self.max_preview_width_ratio),
            available_width - frame_extra_w,
        )
        image_max_h = available_height - frame_extra_h - controls_height
        if image_max_w <= 0 or image_max_h <= 0:
            return None

        image_w = image_max_w
        if image_w < image_min_w and available_width - frame_extra_w > 0:
            image_w = available_width - frame_extra_w
        if image_w <= 0:
            return None

        # Start tall enough so the preview shrinks visibly as pages grow
        image_h = max(self.min_preview_image_height, min(int(image_max_h * 0.85), image_max_h))
        window_w = max(MIN_WINDOW[0], image_w + frame_extra_w)
        window_h = max(MIN_WINDOW[1], image_h + frame_extra_h + controls_height)
        return min(window_w, available_width), min(window_h, available_height)

    def _find_safe_preview_rect(self):
        selection_rect = self._region_to_rect()
        if selection_rect is None:
            return None

        display_bounds = self._get_display_bounds()
        self.max_height = max(320, display_bounds.height - (self.preview_margin * 2))

        frame_extra_w, _, _ = self._get_frame_overhead()
        min_window_w = max(MIN_WINDOW[0], int(selection_rect.width * self.min_preview_width_ratio) + frame_extra_w)

        selection_top = selection_rect.y
        selection_right = selection_rect.x + selection_rect.width
        available_right = max(
            0, (display_bounds.x + display_bounds.width) - selection_right - (self.preview_margin * 2)
        )
        available_left = max(0, selection_rect.x - display_bounds.x - (self.preview_margin * 2))

        if available_right >= min_window_w or available_left <= 0:
            side = "right"
        elif available_left >= min_window_w:
            side = "left"
        else:
            side = "right" if available_right >= available_left else "left"

        available_width = available_right if side == "right" else available_left
        available_height = display_bounds.height - (self.preview_margin * 2)
        fitted = self._fit_preview_image_size(available_width, available_height)
        if fitted is None:
            other_side = "left" if side == "right" else "right"
            other_width = available_left if side == "right" else available_right
            fitted = self._fit_preview_image_size(other_width, available_height)
            if fitted is None:
                return None
            side = other_side

        window_w, window_h = fitted
        if side == "right":
            pos_x = selection_right + self.preview_margin
        else:
            pos_x = selection_rect.x - window_w - self.preview_margin

        min_x = display_bounds.x + self.preview_margin
        max_x = (display_bounds.x + display_bounds.width) - self.preview_margin - window_w
        min_y = display_bounds.y + self.preview_margin
        max_y = (display_bounds.y + display_bounds.height) - self.preview_margin - window_h

        pos_x = max(min_x, min(pos_x, max_x))
        pos_y = max(min_y, min(selection_top, max_y))
        return wx.Rect(int(pos_x), int(pos_y), int(window_w), int(window_h))

    def ensure_safe_position(self):
        safe_rect = self._find_safe_preview_rect()
        if safe_rect is None:
            return False
        self.SetSize((safe_rect.width, safe_rect.height))
        self.SetPosition((safe_rect.x, safe_rect.y))
        return True

    def _apply_initial_geometry(self):
        if not self.ensure_safe_position():
            display_bounds = self._get_display_bounds()
            fallback_x = max(
                display_bounds.x + self.preview_margin,
                display_bounds.x + display_bounds.width - self.initial_width - self.preview_margin,
            )
            fallback_y = display_bounds.y + self.preview_margin
            self.SetSize((self.initial_width, self.initial_height))
            self.SetPosition((fallback_x, fallback_y))

    def overlaps_region(self, region=None):
        """Thread-safe overlap check using the cached window rect."""
        region = region or self.selection_region
        if not region:
            return False
        wx_x, wx_y, wx_w, wx_h = self._window_rect
        if wx_w <= 0 or wx_h <= 0:
            return False
        return not (
            wx_x + wx_w <= region["left"]
            or region["left"] + region["width"] <= wx_x
            or wx_y + wx_h <= region["top"]
            or region["top"] + region["height"] <= wx_y
        )

    def _on_paper_resize(self, event):
        event.Skip()
        self._redraw_timer.StartOnce(40)
        self.carriage.Refresh()

    def _on_paper_mousewheel(self, event):
        if not event.ControlDown():
            event.Skip()
            return
        if self._view is None:
            return

        base_scale, scale, origin_x, origin_y = self._view
        pointer = event.GetPosition()
        pointer_x = pointer.x - self._detail_left()
        pointer_y = pointer.y - PAD
        anchor_x = origin_x + pointer_x / scale
        anchor_y = origin_y + pointer_y / scale

        # Allow zooming all the way to 2:1 source pixels even on very tall stitches
        max_zoom = max(3.0, 2.0 / base_scale)
        self.preview_zoom = next_preview_zoom(
            self.preview_zoom, event.GetWheelRotation(), min_zoom=1.0, max_zoom=max_zoom
        )
        if abs(self.preview_zoom - 1.0) < 0.001:
            self._zoom_origin = None
        else:
            new_scale = base_scale * self.preview_zoom
            self._zoom_origin = (anchor_x - pointer_x / new_scale, anchor_y - pointer_y / new_scale)
        self._draw_preview()

    def _on_paper_reset_zoom(self, event):
        self.preview_zoom = 1.0
        self._zoom_origin = None
        self._draw_preview()

    def update_snapshot(self, snapshot, debug_info=None):
        self._snapshot = snapshot
        if self.debug_mode and debug_info:
            self.debug_height.SetLabel(f"Total Height: {snapshot.width} × {snapshot.height}px")
            self.debug_frame_ms.SetLabel(f"Frame Time: {debug_info['frame_ms']:.1f}ms")
            self.debug_static.SetLabel(
                f"Static: top={debug_info['static_top']}px, bottom={debug_info['static_bottom']}px"
            )
            self.debug_score.SetLabel(f"Match Score: {debug_info['score']:.3f}")
        self._draw_preview()

    def _draw_preview(self):
        if self._snapshot is None:
            return

        snapshot = self._snapshot
        w, h = snapshot.size
        paper_w, paper_h = self.paper.GetClientSize()
        paper_w, paper_h = max(1, paper_w), max(1, paper_h)
        slot_h = max(1, paper_h - PAD * 2)
        detail_left = self._detail_left()
        slot_w = max(1, paper_w - detail_left - MARGIN_RIGHT)

        # Minimap: the whole stitch to scale, so its shape shows how long the capture has become
        map_scale = compute_fit_scale(w, h, MINIMAP_W, slot_h)
        map_w = max(2, round(w * map_scale))
        map_h = max(1, round(h * map_scale))
        map_x = self._scale_w + MARGIN_GAP + (MINIMAP_W - map_w) // 2
        minimap = snapshot.render_region((0, 0, w, h), (map_w, map_h), Image.Resampling.BOX)

        # Detail: the stitch at a readable width. It keeps the screen centred until zoomed, then stays where it was put
        base_scale = min(1.0, slot_w / w)
        scale = base_scale * self.preview_zoom
        view_w, view_h = slot_w / scale, slot_h / scale
        if self._zoom_origin is None:
            origin_x = 0.0
            origin_y = snapshot.viewport_top + (snapshot.viewport_height - view_h) / 2
        else:
            origin_x, origin_y = self._zoom_origin
        origin_x = (w - view_w) / 2 if view_w >= w else max(0.0, min(origin_x, w - view_w))
        origin_y = 0.0 if view_h >= h else max(0.0, min(origin_y, h - view_h))
        self._view = (base_scale, scale, origin_x, origin_y)

        # The view origin is in source pixels, so zooming resamples the stitch itself instead of a shrunk copy
        src_box = (
            max(0, math.floor(origin_x)),
            max(0, math.floor(origin_y)),
            min(w, math.ceil(origin_x + view_w)),
            min(h, math.ceil(origin_y + view_h)),
        )
        disp_x = detail_left + round((src_box[0] - origin_x) * scale)
        disp_y = PAD + round((src_box[1] - origin_y) * scale)
        disp_w = max(1, round((src_box[2] - src_box[0]) * scale))
        disp_h = max(1, round((src_box[3] - src_box[1]) * scale))
        # Zoomed past 1:1 shows real pixels so seams can be judged
        resample = Image.Resampling.NEAREST if scale > 1.0 else Image.Resampling.BOX
        detail = snapshot.render_region(src_box, (disp_w, disp_h), resample)

        # Chart paper: fixed vertical rules, horizontal rules that belong to the minimap's px scale
        canvas = Image.new("RGB", (paper_w, paper_h), PAPER)
        draw = ImageDraw.Draw(canvas)
        minor = _scale_step(map_scale) / 5
        for x in range(GRID_COLUMN, paper_w, GRID_COLUMN):
            draw.line([(x, 0), (x, paper_h)], fill=GRID_MAJOR if (x // GRID_COLUMN) % 5 == 0 else GRID_MINOR)
        for index in itertools.count():
            y = round(PAD + index * minor * map_scale)
            if y >= paper_h:
                break
            draw.line([(self._scale_w, y), (paper_w, y)], fill=GRID_MAJOR if index % 5 == 0 else GRID_MINOR)
        draw.line([(self._scale_w, 0), (self._scale_w, paper_h)], fill=GRID_MAJOR)

        for image, x, y in ((minimap, map_x, PAD), (detail, disp_x, disp_y)):
            canvas.paste(image, (x, y))
            draw.rectangle([(x - 1, y - 1), (x + image.width, y + image.height)], outline=GRID_MAJOR, width=1)

        screen = (snapshot.viewport_top, snapshot.viewport_top + snapshot.viewport_height)
        self._marks = {
            "ruler_scale": map_scale,
            "minimap": (map_x, map_w),
            "detail": (disp_x, disp_y, disp_w, disp_h),
            # Paper y of the rows the detail shows and of the rows on screen, on the minimap and on the detail
            "lens": tuple(PAD + row * map_scale for row in (src_box[1], src_box[3])),
            "screen_on_minimap": tuple(PAD + row * map_scale for row in screen),
            "screen_on_detail": tuple(PAD + (row - origin_y) * scale for row in screen),
            "lost": snapshot.lost,
        }

        wx_img = wx.Image(paper_w, paper_h)
        wx_img.SetData(canvas.tobytes())
        self._paper_bitmap = wx_img.ConvertToBitmap()
        self.paper.Refresh()

    def _on_paper_paint(self, event):
        dc = wx.AutoBufferedPaintDC(self.paper)
        dc.SetBackground(wx.Brush(wx.Colour(*PAPER)))
        dc.Clear()
        if self._paper_bitmap is None:
            return
        dc.DrawBitmap(self._paper_bitmap, 0, 0)

        marks = self._marks
        paper_h = self.paper.GetClientSize().height
        gc = wx.GraphicsContext.Create(dc)
        gc.SetFont(self._scale_font, SCALE_INK)

        # Scale of the minimap: numerals right-aligned against the paper rule, major and minor ticks hanging off it
        step = _scale_step(marks["ruler_scale"])
        header_h = gc.GetTextExtent("px")[1] + GAP * 2
        gc.SetPen(wx.Pen(SCALE_INK, 1))
        for index in itertools.count():
            y = PAD + index * step / 5 * marks["ruler_scale"]
            if y >= paper_h:
                break
            major = index % 5 == 0
            tick = 7 if major else 3
            gc.StrokeLine(self._scale_w - tick, y, self._scale_w, y)
            if major and y > header_h:
                label = f"{index // 5 * step:,}"
                text_w, text_h = gc.GetTextExtent(label)
                gc.DrawText(label, self._scale_w - tick - GAP - text_w, y - text_h / 2)
        gc.SetBrush(wx.Brush(wx.Colour(*PAPER)))
        gc.SetPen(wx.TRANSPARENT_PEN)
        gc.DrawRectangle(0, 0, self._scale_w - 1, header_h)
        gc.DrawText("px", self._scale_w - GAP - gc.GetTextExtent("px")[0], GAP)

        map_x, map_w = marks["minimap"]
        disp_x, disp_y, disp_w, disp_h = marks["detail"]

        # Lens: a bracket on the minimap around the stretch the detail is showing
        lens_top, lens_bottom = marks["lens"]
        lens_x = map_x + map_w + 7
        gc.SetPen(wx.Pen(SCALE_INK, 1))
        lens = gc.CreatePath()
        lens.MoveToPoint(lens_x - 4, lens_top)
        lens.AddLineToPoint(lens_x, lens_top)
        lens.AddLineToPoint(lens_x, lens_bottom)
        lens.AddLineToPoint(lens_x - 4, lens_bottom)
        gc.StrokePath(lens)

        # Screen marker: where the capture area is inside the stitch right now; red at its last known place when lost
        ink = wx.Colour(*(EVENT if marks["lost"] else PEN))
        top, bottom = marks["screen_on_minimap"]
        gc.SetPen(wx.Pen(ink, 1))
        gc.SetBrush(wx.Brush(wx.Colour(ink.Red(), ink.Green(), ink.Blue(), 70)))
        gc.DrawRectangle(map_x - 3, top, map_w + 6, max(3, bottom - top))
        top, bottom = marks["screen_on_detail"]
        gc.SetPen(wx.Pen(ink, 2))
        gc.SetBrush(wx.TRANSPARENT_BRUSH)
        gc.DrawRectangle(disp_x - 2, top, disp_w + 4, bottom - top)
