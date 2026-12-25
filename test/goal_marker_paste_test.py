import numpy as np
import pytest

from aegis_gym.config.types import SceneCameraCfg
from aegis_gym.runners.goal_marker_paste import GoalMarkerPaste

SIZE = 64
TABLE, RED, BLACK = (205, 200, 198), (185, 35, 38), (15, 15, 15)
GOAL = (0.457, -0.04, 0.0)


@pytest.fixture
def paste() -> GoalMarkerPaste:
    # looking straight down from 1.15 m, the image's right is +y and its bottom +x, as the real one
    s = np.sqrt(0.5)
    camera = SceneCameraCfg(pos=[0.33, 0.0, 1.15], quat=[0.0, s, s, 0.0], fov=37.68)
    return GoalMarkerPaste(camera, image_size=SIZE, table_z=0.0, first_table_row=34)


def _frame(paste: GoalMarkerPaste, goal) -> np.ndarray:
    frame = np.full((SIZE, SIZE, 3), TABLE, dtype=np.float32)
    cover = paste.draw_mask(goal)[..., None]
    return (frame * (1 - cover) + np.array(RED) * cover).round().astype(np.uint8)


def test_mask_has_the_marker_area_and_place(paste):
    mask = paste.draw_mask((0.43, 0.0, 0.0))
    metres_per_pixel = 2 * 1.15 * np.tan(np.radians(37.68 / 2)) / SIZE
    area = 0.2 * 0.05 + 0.15 * 0.05
    assert mask.sum() * metres_per_pixel**2 == pytest.approx(area, rel=0.03)
    rows, columns = np.nonzero(mask > 0.5)
    # the crossbar runs along x around the goal, the stem to -y (left)
    row = SIZE / 2 + (0.43 - 0.33) / metres_per_pixel
    assert rows.min() == pytest.approx(row - 0.1 / metres_per_pixel, abs=1.0)
    assert columns.max() + 1 == pytest.approx(
        SIZE / 2 + 0.025 / metres_per_pixel, abs=1.0
    )


def test_removed_marker_leaves_the_table(paste):
    clean, table, _ = paste.remove(_frame(paste, GOAL))
    assert np.abs(clean[34:] - TABLE).max() < 12
    assert table[34:].min() == 1.0 and table[:34].max() == 0.0


def test_moved_marker_matches_a_frame_recorded_there(paste):
    frame, other = _frame(paste, GOAL), (0.49, 0.05, 1.0)
    color = paste.marker_color(frame[None])
    assert np.abs(color - RED).max() < 3
    moved = paste.move(frame, other, color)
    expected = _frame(paste, other)
    assert np.abs(moved[36:].astype(int) - expected[36:]).max() < 25


def test_marker_goes_behind_the_occluders(paste):
    frame = _frame(paste, GOAL)
    frame[40:50, 30:36] = BLACK
    moved = paste.move(frame, (0.47, 0.0, 0.0), np.array(RED, dtype=np.float32))
    assert (moved[41:49, 31:35] == BLACK).all()


def test_marker_not_seen_has_no_color(paste):
    assert paste.marker_color(np.full((2, SIZE, SIZE, 3), TABLE, np.uint8)) is None
