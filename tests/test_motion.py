"""Film-camera motion for video: gate weave, flicker and frame rate."""

import numpy as np
import pytest
import torch

from filmsim import motion as weave
from filmsim.pipeline import FORMATS_LONG_EDGE_MM


def _track(fps=24.0, n=480, amount=1.0, seed=3):
    return np.array([weave.offset(seed, i, fps, amount) for i in range(n)])


def test_off_means_no_motion():
    assert weave.offset(1, 10, 24.0, 0.0) == (0.0, 0.0, 0.0)
    img = torch.rand(40, 60, 3)
    assert torch.equal(weave.apply(img, 0.0, 1, 10, 24.0, 5.79), img)


def test_deterministic_per_seed_and_frame():
    assert weave.offset(7, 42, 24.0, 1.0) == weave.offset(7, 42, 24.0, 1.0)
    assert weave.offset(7, 42, 24.0, 1.0) != weave.offset(8, 42, 24.0, 1.0)
    assert weave.offset(7, 42, 24.0, 1.0) != weave.offset(7, 43, 24.0, 1.0)


def test_amplitude_matches_super8_and_scales_with_amount():
    tr = _track()
    rms = tr[:, :2].std(0)
    np.testing.assert_allclose(rms, weave.WEAVE_RMS_UM, rtol=0.35)
    np.testing.assert_allclose(_track(amount=2.0)[:, :2].std(0), 2 * rms, rtol=1e-6)


def test_side_to_side_wanders_slowly_and_up_down_jumps():
    """Horizontal motion is mostly the slow wander (neighbouring frames agree); vertical
    is mostly the claw's per-frame registration error (they don't)."""
    tr = _track()

    def lag1(x):
        x = x - x.mean()
        return float((x[1:] * x[:-1]).mean() / (x * x).mean())

    assert lag1(tr[:, 0]) > 0.6
    assert lag1(tr[:, 1]) < 0.4


def _centroid(img):
    m = img[..., 0].double()
    ys, xs = torch.meshgrid(torch.arange(m.shape[0]), torch.arange(m.shape[1]), indexing="ij")
    return float((m * xs).sum() / m.sum()), float((m * ys).sum() / m.sum())


@pytest.mark.parametrize("fmt", ["super8", "35mm"])
def test_apply_moves_the_picture_by_the_film_distance(fmt):
    h, w = 400, 600
    img = torch.zeros(h, w, 3, dtype=torch.float64)
    img[190:210, 290:310] = 1.0  # a spot in the middle
    mm = FORMATS_LONG_EDGE_MM[fmt]
    um_per_px = mm * 1000.0 / w
    for frame in (5, 17, 60):
        dx, dy, _ = weave.offset(3, frame, 24.0, 1.0, mm)
        z = weave.overscan(1.0, w * um_per_px, h * um_per_px)
        cx, cy = _centroid(weave.apply(img, 1.0, 3, frame, 24.0, mm))
        # Sampling input at output·R/z + d moves the content by −d·z (the zoom scales it).
        assert cx - 299.5 == pytest.approx(-dx / um_per_px * z, abs=0.3)
        assert cy - 199.5 == pytest.approx(-dy / um_per_px * z, abs=0.3)


def test_weave_shows_on_super8_not_35mm():
    def max_shift_px(fmt):
        mm = FORMATS_LONG_EDGE_MM[fmt]
        return max(abs(weave.offset(3, i, 24.0, 1.0)[0]) for i in range(200)) / (mm * 1000.0 / 1920)

    assert max_shift_px("super8") > 8.0  # clearly visible on a 1080p frame
    assert max_shift_px("35mm") < 0.2 * max_shift_px("super8")


def test_overscan_hides_the_edge_and_stays_small():
    z = weave.overscan(1.0, 5790.0, 4010.0)
    assert 1.01 < z < 1.06
    assert weave.overscan(1.0, 36000.0, 24000.0) < 1.005


# --- flicker ---------------------------------------------------------------------------


def test_flicker_off_and_amplitude():
    assert weave.flicker_ev(1, 5, 18.0, 0.0) == 0.0
    ev = np.array([weave.flicker_ev(4, i, 18.0, 1.0) for i in range(600)])
    assert ev.std() == pytest.approx(weave.FLICKER_RMS_STOPS, rel=0.3)
    assert abs(ev.mean()) < 0.02
    assert weave.flicker_ev(4, 10, 18.0, 1.0) == weave.flicker_ev(4, 10, 18.0, 1.0)


# --- frame rate ------------------------------------------------------------------------


def test_output_fps_only_lowers_the_rate():
    assert weave.output_fps(59.94, 18.0) == 18.0
    assert weave.output_fps(59.94, 0.0) == 59.94
    assert weave.output_fps(15.0, 18.0) == 15.0  # never invents frames


def test_shutter_window_averages_the_frames_inside_a_180_degree_opening():
    # 60 fps source, 18 fps camera: the shutter is open 1/36 s ≈ 1.67 source frames.
    for k in range(50):
        js = weave.shutter_window(k, 18.0, 60.0)
        assert 1 <= len(js) <= 2
        for j in js:
            assert k / 18.0 - 1e-9 <= j / 60.0 < (k + 0.5) / 18.0
    # Same rate: every frame is its own window.
    assert [weave.shutter_window(k, 30.0, 30.0) for k in range(4)] == [[0], [1], [2], [3]]
    # Source too slow for the opening: the nearest frame.
    assert weave.shutter_window(1, 18.0, 24.0) == [2]  # opening 0.056–0.083 s; frame 2 is at 0.083 s
    assert weave.frame_count(10.0, 18.0) == 180
