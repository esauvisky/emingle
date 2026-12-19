from live_preview import (
    clamp_preview_zoom,
    compute_fit_scale,
    next_preview_zoom,
)


def test_fit_scale_shrinks_monotonically_as_stitched_image_grows():
    slot_w, slot_h = 320, 700
    s1 = compute_fit_scale(1000, 800, slot_w, slot_h)
    s2 = compute_fit_scale(1000, 2500, slot_w, slot_h)
    s3 = compute_fit_scale(1000, 10000, slot_w, slot_h)
    s4 = compute_fit_scale(1000, 30000, slot_w, slot_h)

    assert s1 > s2 > s3 > s4 > 0
    # Whole height always fits in the preview slot (never snaps back at a 40% floor)
    assert round(30000 * s4) == slot_h
    assert round(1000 * s4) < 30


def test_fit_scale_caps_at_max_scale_for_small_regions():
    assert compute_fit_scale(200, 200, 400, 700, max_scale=1.0) == 1.0


def test_zoom_is_clamped_to_sane_bounds():
    assert clamp_preview_zoom(0.05) == 0.25
    assert clamp_preview_zoom(5.0) == 3.0


def test_ctrl_wheel_steps_zoom_in_and_out():
    assert next_preview_zoom(1.0, wheel_rotation=120) > 1.0
    assert next_preview_zoom(1.0, wheel_rotation=-120) < 1.0
