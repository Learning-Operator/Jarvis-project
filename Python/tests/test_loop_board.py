"""The breadboard hole grid (jarvis_loop.board) on synthetic, perspective-warped boards."""
import json
import tempfile
import unittest
from pathlib import Path

try:
    import cv2  # noqa: F401
    import numpy as np

    from jarvis_loop.board import BoardGrid, node, parse_corners, split_hole
    from jarvis_loop.synth import SynthBoard
except ImportError:
    np = None


@unittest.skipIf(np is None, "numpy or opencv not installed")
class BoardGridTests(unittest.TestCase):
    def test_board_types_come_from_jarvis_circuit(self):
        corners = [(0, 0), (300, 0), (300, 120), (0, 120)]
        self.assertEqual(BoardGrid.from_corners(corners, "breadboard_half").columns, 30)
        self.assertEqual(BoardGrid.from_corners(corners, "breadboard_full").columns, 63)
        mini = BoardGrid.from_corners(corners, "breadboard_mini")
        self.assertEqual((mini.columns, mini.rails), (17, False))
        self.assertEqual(len(mini.holes()), 170)
        self.assertFalse(mini.contains("t+3"))
        self.assertEqual(len(BoardGrid.from_corners(corners).holes()), 300 + 4 * 30)  # rail holes in line with columns
        with self.assertRaises(ValueError):
            BoardGrid.from_corners(corners, "perfboard")
        with self.assertRaises(ValueError):
            BoardGrid.from_corners([(0, 0), (1, 0), (2, 0), (3, 0)])

    def test_corners_are_the_four_corner_holes(self):
        scene = SynthBoard(seed=1)
        grid = scene.grid()
        for name, (x, y) in zip(("a1", "a30", "j30", "j1"), scene.corners()):
            hx, hy = grid.hole_px(name)
            self.assertAlmostEqual(hx, x, places=3)
            self.assertAlmostEqual(hy, y, places=3)

    def test_every_hole_maps_back_to_itself_under_random_perspectives(self):
        for seed in range(6):
            grid = SynthBoard(seed=seed, tilt=0.12).grid()
            for name in grid.holes():
                self.assertEqual(grid.pixel_to_hole(*grid.hole_px(name)), name, (seed, name))

    def test_between_holes_and_off_the_board_is_none(self):
        grid = SynthBoard(seed=2).grid()
        a, b = grid.hole_px("e5"), grid.hole_px("e6")
        self.assertIn(grid.pixel_to_hole((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, max_dist=0.4), (None,))
        self.assertIsNone(grid.pixel_to_hole(-50, -50))
        # in the centre gap
        e, f = grid.hole_px("e9"), grid.hole_px("f9")
        self.assertIsNone(grid.pixel_to_hole((e[0] + f[0]) / 2, (e[1] + f[1]) / 2))

    def test_holes_in_box(self):
        grid = SynthBoard(seed=4).grid()
        xs, ys = zip(*(grid.hole_px(h) for h in ("c10", "c12", "e10", "e12")))
        found = set(grid.holes_in_box(min(xs) - 2, min(ys) - 2, max(xs) + 2, max(ys) + 2))
        self.assertTrue({"c10", "c11", "c12", "d11", "e10", "e12"} <= found)
        self.assertNotIn("a1", found)
        self.assertNotIn("f11", found)

    def test_rectified_image_puts_holes_on_the_grid(self):
        scene = SynthBoard(seed=5)
        grid = scene.grid()
        top = grid.rectify(scene.frame([{"kind": "wire", "holes": ["c3", "c9"], "color": (0, 0, 0)}], noise=0))
        self.assertEqual(top.shape[1::-1], grid.rect_size)
        for name in ("c4", "c6", "c8"):  # under the black wire
            x, y = (int(round(v)) for v in grid.rect_xy(name))
            self.assertLess(int(top[y, x].mean()), 80, name)
        x, y = (int(round(v)) for v in grid.rect_xy("h6"))
        self.assertGreater(int(top[y - 5, x].mean()), 150)

    def test_save_load_and_rescale(self):
        grid = SynthBoard(seed=6).grid()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "board.json"
            grid.save(path)
            data = json.loads(path.read_text())
            self.assertEqual((data["board"], len(data["corners"]), data["image_size"]), ("breadboard_half", 4, [640, 480]))
            again = BoardGrid.load(path)
        self.assertEqual(again.hole_px("e12"), grid.hole_px("e12"))
        half = grid.for_image(320, 240)
        x, y = grid.hole_px("g20")
        hx, hy = half.hole_px("g20")
        self.assertAlmostEqual(hx, x / 2, places=3)
        self.assertAlmostEqual(hy, y / 2, places=3)

    def test_names_and_strips(self):
        self.assertEqual(split_hole("t-5"), ("t-", 5))
        self.assertEqual(split_hole("E12"), ("e", 12))
        self.assertEqual(node("a5"), node("e5"))
        self.assertNotEqual(node("e5"), node("f5"))
        self.assertEqual(node("t-1"), node("t-30"))
        with self.assertRaises(ValueError):
            split_hole("z9")
        self.assertEqual(parse_corners("1,2 3,4 5,6 7,8"), [(1, 2), (3, 4), (5, 6), (7, 8)])
        with self.assertRaises(ValueError):
            parse_corners("1,2,3")

    def test_node_naming_matches_jarvis_circuit(self):
        from jarvis_circuit.library import BoardDef, parse_hole

        for name in ("a1", "e30", "f7", "j12", "t+4", "b-9"):
            self.assertEqual(node(name), BoardDef.node(parse_hole(name)))


if __name__ == "__main__":
    unittest.main()
