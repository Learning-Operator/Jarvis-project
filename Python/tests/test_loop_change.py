"""The change detector (jarvis_loop.change) on synthetic breadboard frames: cv2 drawings under a random
perspective with fake parts. No real photos; timings printed here are of synthetic frames."""
import unittest

try:
    import cv2
    import numpy as np

    from jarvis_loop.change import ChangeDetector
    from jarvis_loop.synth import SynthBoard
except ImportError:
    np = None

RESISTOR = {"kind": "resistor", "holes": ["c1", "c5"]}


def legs(blob):
    return sorted(h for h in blob.legs if h)


@unittest.skipIf(np is None, "numpy or opencv not installed")
class ChangeTests(unittest.TestCase):
    def detector(self, seed=0, start=(), **kw):
        scene = SynthBoard(seed=seed, tilt=0.1)
        det = ChangeDetector(scene.grid(), **kw)
        first = det.update(scene.frame(start, seed=100))
        self.assertTrue(first.first)
        self.assertFalse(first.changed)
        return scene, det

    def test_resistor_legs_found_under_random_perspectives(self):
        for seed in range(5):
            scene, det = self.detector(seed)
            change = det.update(scene.frame([RESISTOR], seed=1))
            self.assertTrue(change.changed)
            self.assertEqual(len(change.added), 1, seed)
            blob = change.added[0]
            self.assertTrue(blob.elongated)
            self.assertEqual(legs(blob), ["c1", "c5"], seed)

    def test_misplaced_by_one_column(self):
        scene, det = self.detector(1)
        blob = det.update(scene.frame([{"kind": "resistor", "holes": ["c2", "c6"]}], seed=1)).added[0]
        self.assertEqual(legs(blob), ["c2", "c6"])

    def test_wire_that_crossed_the_gap(self):
        scene, det = self.detector(2)
        blob = det.update(scene.frame([{"kind": "wire", "holes": ["c7", "g7"]}], seed=1)).added[0]
        self.assertEqual(legs(blob), ["c7", "g7"])

    def test_wire_to_a_rail_and_one_to_an_off_board_pin(self):
        scene, det = self.detector(3)
        change = det.update(scene.frame([{"kind": "wire", "holes": ["a6", "t-6"]},
                                         {"kind": "wire", "holes": ["a14"], "off": "up", "color": (0, 200, 255)}], seed=1))
        found = sorted((legs(b), None in b.legs) for b in change.added)
        self.assertEqual(found, [(["a14"], True), (["a6", "t-6"], False)])

    def test_led_dome_is_compact_and_centred_between_its_legs(self):
        scene, det = self.detector(4, start=[RESISTOR])
        change = det.update(scene.frame([RESISTOR, {"kind": "led", "holes": ["d5", "d6"]}], seed=1))
        self.assertEqual(len(change.added), 1)
        blob = change.added[0]
        self.assertFalse(blob.elongated)
        self.assertIn("d5", blob.holes)
        self.assertIn("d6", blob.holes)
        x5, _ = det.grid.rect_xy("d5")
        x6, _ = det.grid.rect_xy("d6")
        self.assertAlmostEqual(blob.centre[0], (x5 + x6) / 2, delta=det.grid.px_per_pitch * 0.3)

    def test_nothing_new_and_lighting_drift_are_not_changes(self):
        scene, det = self.detector(5, start=[RESISTOR])
        self.assertFalse(det.update(scene.frame([RESISTOR], seed=7)).changed)
        drift = det.update(scene.frame([RESISTOR], seed=8, gain=1.08))
        self.assertFalse(drift.changed)
        self.assertEqual(drift.blobs, [])

    def test_a_color_only_change_is_seen(self):
        scene, det = self.detector(6)
        board = np.uint8([[[215, 228, 235]]])
        gray = int(cv2.cvtColor(board, cv2.COLOR_BGR2GRAY)[0, 0])
        pink = (235, 190, 250)                    # about as bright as the board, different color
        self.assertLess(abs(int(cv2.cvtColor(np.uint8([[pink]]), cv2.COLOR_BGR2GRAY)[0, 0]) - gray), 25)
        change = det.update(scene.frame([{"kind": "wire", "holes": ["h3", "h9"], "color": pink}], seed=1))
        self.assertTrue(change.changed)
        self.assertEqual(legs(change.added[0]), ["h3", "h9"])

    def test_moved_part_is_seen_whole_in_its_new_place(self):
        scene, det = self.detector(7)
        det.update(scene.frame([{"kind": "led", "holes": ["d6", "d7"]}], seed=1))
        change = det.update(scene.frame([{"kind": "led", "holes": ["d5", "d6"]}], seed=2))
        self.assertTrue(change.changed)                       # vs the last look: it moved
        self.assertEqual(len(change.added), 1)                # vs the step start: one LED
        x5, _ = det.grid.rect_xy("d5")
        x6, _ = det.grid.rect_xy("d6")
        self.assertAlmostEqual(change.added[0].centre[0], (x5 + x6) / 2, delta=det.grid.px_per_pitch * 0.3)

    def test_removed_part_and_step_done(self):
        scene, det = self.detector(8)
        det.update(scene.frame([RESISTOR], seed=1))
        det.step_done()
        self.assertEqual(det.update(scene.frame([RESISTOR], seed=2)).blobs, [])
        gone = det.update(scene.frame([], seed=3))
        self.assertEqual([b.kind for b in gone.blobs], ["removed"])

    def test_box_crop_scores_and_timings(self):
        scene, det = self.detector(9)
        change = det.update(scene.frame([{"kind": "wire", "holes": ["b10", "b16"]}], seed=1))
        x0, y0, x1, y1 = change.box
        for hole in ("b10", "b13", "b16"):
            x, y = det.grid.hole_px(hole)
            self.assertTrue(x0 - 3 <= x <= x1 + 3 and y0 - 3 <= y <= y1 + 3, hole)
        self.assertEqual(change.crop.ndim, 3)
        self.assertGreater(change.crop.shape[1], change.crop.shape[0])
        self.assertIn("b13", change.hole_scores)
        self.assertNotIn("h20", change.hole_scores)
        for key in ("rectify", "diff", "blobs", "total"):
            self.assertIn(key, change.timings_ms)
        self.assertLess(change.timings_ms["total"], 500)   # a few ms here on synthetic frames
        self.assertIn("b10", change.to_dict()["blobs"][0]["legs"])

    def test_frames_of_another_size_are_rescaled(self):
        scene, det = self.detector(10)
        small = cv2.resize(scene.frame([RESISTOR], seed=1), (480, 360), interpolation=cv2.INTER_AREA)
        det.reset()
        det.update(cv2.resize(scene.frame([], seed=2), (480, 360), interpolation=cv2.INTER_AREA))
        self.assertEqual(legs(det.update(small).added[0]), ["c1", "c5"])


if __name__ == "__main__":
    unittest.main()
