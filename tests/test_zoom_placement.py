"""Synthetic tracking overlays must leave the original target visible."""
import numpy as np
import pytest

from yolomg_motion.track_cli import draw_result
from yolomg_motion.tracking import TrackResult


@pytest.mark.parametrize('width,height,x,y,scale', [
    (960, 540, 900, 140, 4),  # Inside the default zoom patch.
    (960, 540, 900, 32, 4),   # Under its title bar.
    (960, 540, 542, 140, 4),  # Only the padded box touches the inset border.
    (640, 360, 315, 178, 2),  # Even a 3x inset would cover the box.
])
def test_zoom_preserves_target_and_annotation(width, height, x, y, scale):
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[y:y+4, x:x+10] = 255
    original = frame.copy()
    result = TrackResult('LOCKED', (x, y, x+10, y+4), 1, 'detector')
    plain = draw_result(frame, result, 18, 30)
    zoomed = draw_result(frame, result, 18, 30, zoom=True)

    region = np.s_[y-22:y+12, x-8:x+48]
    np.testing.assert_array_equal(zoomed[region], plain[region])
    # Both the original marker and its nearest-neighbour enlargement survive.
    assert np.all(zoomed == 255, axis=2).sum() == 40 * (1 + scale**2)
    np.testing.assert_array_equal(frame, original)


def test_unobstructed_zoom_retains_top_right_layout():
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    frame[140:144, 100:110] = 255
    result = TrackResult('LOCKED', (100, 140, 110, 144), 1, 'detector')
    zoomed = draw_result(frame, result, 18, 30, zoom=True)
    # A 96x54 crop at 4x, with the original 20px right and 52px top offsets.
    assert np.all(zoomed[152:168, 408:448] == 255)


def test_zoom_is_omitted_when_target_fills_frame():
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    result = TrackResult('LOCKED', (0, 0, 640, 360), 1, 'detector')
    np.testing.assert_array_equal(draw_result(frame, result, 18, 30, zoom=True),
                                  draw_result(frame, result, 18, 30))
