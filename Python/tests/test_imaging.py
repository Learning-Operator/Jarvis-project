import tempfile
import unittest
from pathlib import Path

try:
    import cv2
    import numpy as np

    from jarvis_vision.colors import LEGO_COLORS, ColorClassifier, hex_to_rgb, stud_cell_colors
    from jarvis_vision.detectors.color_grid import AMBIGUOUS_CONFIDENCE, ColorGridDetector
    from jarvis_vision.preprocess import (
        BoardCalibration, FrameGate, load_image, marker_sheet, resize_long_edge, sharpness, white_balance,
    )
except ImportError:
    cv2 = None

from jarvis_vision import BuildSpec, ErrorType, Status, StepSpec, lego_piece, verify

SX, SY, PPS = 16, 12, 20
PHOTO_CORNERS = [(120, 80), (540, 100), (560, 420), (100, 400)]


def bgr(name):
    r, g, b = hex_to_rgb(LEGO_COLORS[name])
    return (b, g, r)


def render_board(parts, sx=SX, sy=SY, pps=PPS):
    """Top-down board: green plate, colored parts (color, x, y, w, h in studs), slightly lighter studs."""
    img = np.zeros((sy * pps, sx * pps, 3), dtype=np.uint8)
    img[:] = bgr("green")
    for color, x, y, w, h in parts:
        img[y * pps:(y + h) * pps, x * pps:(x + w) * pps] = bgr(color)
    for j in range(sy):
        for i in range(sx):
            c = tuple(min(255, int(v) + 12) for v in img[j * pps + pps // 2, i * pps + pps // 2])
            cv2.circle(img, (i * pps + pps // 2, j * pps + pps // 2), int(pps * 0.3), c, -1)
    return img


def photograph(flat, corners=PHOTO_CORNERS, size=(640, 480), background=(90, 90, 90)):
    """Warp a flat image into a camera view whose image corners land on ``corners``."""
    h, w = flat.shape[:2]
    m = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), np.float32(corners))
    photo = np.full((size[1], size[0], 3), background, dtype=np.uint8)
    warped = cv2.warpPerspective(flat, m, size)
    mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), m, size) > 0
    photo[mask] = warped[mask]
    return photo


@unittest.skipIf(cv2 is None, "numpy/opencv not installed")
class LoadAndPreprocessTests(unittest.TestCase):
    def test_load_image_from_array_bytes_path(self):
        img = render_board([])
        self.assertIs(load_image(img), img)
        ok, png = cv2.imencode(".png", img)
        self.assertTrue(ok)
        self.assertEqual(load_image(png.tobytes()).shape, img.shape)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "board.png"
            cv2.imwrite(str(path), img)
            self.assertEqual(load_image(path).shape, img.shape)
        self.assertEqual(load_image(np.zeros((5, 5), np.uint8)).shape, (5, 5, 3))
        with self.assertRaises(ValueError):
            load_image(b"not an image")

    def test_resize_long_edge_only_shrinks(self):
        img = np.zeros((1000, 2000, 3), np.uint8)
        self.assertEqual(resize_long_edge(img, 1000).shape[:2], (500, 1000))
        self.assertEqual(resize_long_edge(img, 4000).shape[:2], (1000, 2000))

    def test_white_balance_neutralises_reference_patch(self):
        img = np.zeros((40, 40, 3), np.uint8)
        img[:] = (150, 120, 100)
        out = white_balance(img, reference=(0, 0, 10, 10))
        b, g, r = out[20, 20].astype(int)
        self.assertLessEqual(max(b, g, r) - min(b, g, r), 1)

    def test_sharpness_drops_with_blur(self):
        img = render_board([("red", 2, 2, 4, 2)])
        self.assertGreater(sharpness(img), 3 * sharpness(cv2.GaussianBlur(img, (21, 21), 8)))


@unittest.skipIf(cv2 is None, "numpy/opencv not installed")
class CalibrationTests(unittest.TestCase):
    def test_corners_map_to_grid_and_rectify_recovers_board(self):
        board = render_board([("red", 2, 3, 4, 2), ("blue", 9, 6, 2, 2)])
        cal = BoardCalibration(PHOTO_CORNERS, SX, SY, PPS)
        np.testing.assert_allclose(cal.to_grid(PHOTO_CORNERS), [[0, 0], [SX, 0], [SX, SY], [0, SY]], atol=1e-3)
        top = cal.rectify(photograph(board))
        self.assertEqual(top.shape[:2], (SY * PPS, SX * PPS))
        names, _ = ColorClassifier().classify_cells(stud_cell_colors(top, SX, SY, PPS))
        expected, _ = ColorClassifier().classify_cells(stud_cell_colors(board, SX, SY, PPS))
        self.assertTrue((names == expected).all())

    def test_round_trip_dict(self):
        cal = BoardCalibration(PHOTO_CORNERS, SX, SY, 25)
        again = BoardCalibration.from_dict(cal.to_dict())
        np.testing.assert_allclose(again.to_grid([(330, 250)]), cal.to_grid([(330, 250)]))

    def test_from_markers(self):
        sheet = cv2.cvtColor(marker_sheet(SX, SY, PPS), cv2.COLOR_GRAY2BGR)
        off = (sheet.shape[1] - SX * PPS) // 2
        board = render_board([("yellow", 5, 4, 2, 2)])
        sheet[off:off + SY * PPS, off:off + SX * PPS] = board
        photo = photograph(sheet, corners=[(40, 30), (600, 50), (620, 450), (20, 440)], size=(640, 480))
        cal = BoardCalibration.from_markers(photo, SX, SY, PPS)
        names, _ = ColorClassifier().classify_cells(stud_cell_colors(cal.rectify(photo), SX, SY, PPS))
        self.assertEqual(names[4, 5], "yellow")
        self.assertEqual(names[5, 6], "yellow")
        self.assertEqual((names == "yellow").sum(), 4)
        with self.assertRaises(ValueError):
            BoardCalibration.from_markers(board, SX, SY, PPS)


@unittest.skipIf(cv2 is None, "numpy/opencv not installed")
class FrameGateTests(unittest.TestCase):
    def test_emits_once_per_settle(self):
        still = photograph(render_board([("red", 2, 3, 4, 2)]))
        moved = photograph(render_board([("red", 6, 6, 4, 2)]))
        gate = FrameGate(still_frames=3)
        emits = [gate.update(f) for f in [moved, still, still, still, still, still]]
        self.assertEqual(emits, [False, False, False, True, False, False])
        self.assertFalse(gate.update(still, hand_present=True))
        self.assertEqual([gate.update(still) for _ in range(4)], [False, False, True, False])

    def test_blurry_frames_are_not_emitted(self):
        blurry = cv2.GaussianBlur(photograph(render_board([])), (31, 31), 15)
        gate = FrameGate(still_frames=2, min_sharpness=50)
        self.assertFalse(any(gate.update(blurry) for _ in range(6)))


@unittest.skipIf(cv2 is None, "numpy/opencv not installed")
class ColorTests(unittest.TestCase):
    def test_palette_colors_classify_to_themselves(self):
        clf = ColorClassifier()
        for name in LEGO_COLORS:
            with self.subTest(color=name):
                m = clf.classify(np.array([bgr(name)] * 4))
                self.assertEqual(m.name, name)
                self.assertGreater(m.confidence, 0.99)

    def test_dimmer_light_still_right_and_halfway_is_unsure(self):
        clf = ColorClassifier()
        self.assertEqual(clf.classify(np.array(bgr("red")) * 0.85).name, "red")
        halfway = (np.array(bgr("red"), float) + np.array(bgr("orange"), float)) / 2
        self.assertLess(clf.classify(halfway).confidence, 0.5)

    def test_palette_from_samples(self):
        clf = ColorClassifier.from_samples({"plate": [(40, 120, 30)] * 3, "red": [(20, 30, 190)],
                                            "blue": [(180, 80, 10)]})
        self.assertEqual(clf.classify(np.array([22, 28, 185])).name, "red")
        self.assertEqual(clf.classify(np.array([45, 115, 35])).name, "plate")

    def test_stud_cells_shape_and_size_check(self):
        self.assertEqual(stud_cell_colors(render_board([]), SX, SY, PPS).shape, (SY, SX, 3))
        with self.assertRaises(ValueError):
            stud_cell_colors(render_board([]), SX + 1, SY, PPS)


@unittest.skipIf(cv2 is None, "numpy/opencv not installed")
class ColorGridDetectorTests(unittest.TestCase):
    BUILD = BuildSpec("flat_demo", "Flat demo", [
        StepSpec(1, "Red 2x4 brick, long side along x.", [lego_piece("brick_2x4", "red", 2, 3, 0, 0)]),
        StepSpec(2, "Blue 2x2 brick.", [lego_piece("brick_2x2", "blue", 8, 5, 0, 0)]),
        StepSpec(3, "Yellow 1x4 brick, long side along y.", [lego_piece("brick_1x4", "yellow", 12, 2, 0, 90)]),
    ])
    RED, BLUE = ("red", 2, 3, 4, 2), ("blue", 8, 5, 2, 2)

    def detect(self, parts, **kw):
        cal = BoardCalibration(PHOTO_CORNERS, SX, SY, PPS)
        return ColorGridDetector(cal).detect(photograph(render_board(parts)), 1.5, **kw)

    def test_correct_build_from_a_photo(self):
        scene = self.detect([self.RED, self.BLUE, ("yellow", 12, 2, 1, 4)])
        self.assertEqual(scene.timestamp, 1.5)
        self.assertEqual(len(scene.entities), 3)
        self.assertEqual(verify(scene, self.BUILD, 3).status, Status.CORRECT)

    def test_in_progress(self):
        r = verify(self.detect([self.RED, self.BLUE]), self.BUILD, 3)
        self.assertEqual(r.status, Status.IN_PROGRESS)
        self.assertEqual([e.kind for e in r.pending], ["brick_1x4"])

    def test_wrong_color_and_wrong_rotation(self):
        r = verify(self.detect([self.RED, self.BLUE, ("orange", 12, 2, 1, 4)]), self.BUILD, 3)
        self.assertEqual([(e.error_type, e.detail) for e in r.errors], [(ErrorType.WRONG_ATTRIBUTE, "color")])
        r = verify(self.detect([self.RED, self.BLUE, ("yellow", 12, 2, 4, 1)]), self.BUILD, 3)
        self.assertEqual([e.error_type for e in r.errors], [ErrorType.WRONG_ORIENTATION])

    def test_non_rectangular_region_is_low_confidence(self):
        scene = self.detect([("red", 2, 3, 4, 2), ("red", 2, 5, 2, 2)])
        self.assertEqual(len(scene.entities), 1)
        self.assertLessEqual(scene.entities[0].confidence, AMBIGUOUS_CONFIDENCE)

    def test_command_line_flow(self):
        import contextlib
        import io
        import json

        from jarvis_vision import check
        from jarvis_vision import preprocess
        from jarvis_vision.detectors import color_grid

        quiet = contextlib.redirect_stdout(io.StringIO())
        with tempfile.TemporaryDirectory() as d, quiet:
            d = Path(d)
            grid = ["--studs-x", str(SX), "--studs-y", str(SY)]
            self.assertEqual(preprocess.main(["sheet", str(d / "sheet.png"), *grid]), 0)
            sheet = cv2.imread(str(d / "sheet.png"))
            off = (sheet.shape[1] - SX * PPS) // 2
            sheet[off:off + SY * PPS, off:off + SX * PPS] = render_board([self.RED, self.BLUE])
            cv2.imwrite(str(d / "photo.png"), photograph(sheet, [(40, 30), (600, 50), (620, 450), (20, 440)]))
            self.assertEqual(preprocess.main(["calibrate", str(d / "photo.png"), str(d / "cal.json"), *grid]), 0)
            self.assertEqual(color_grid.main([str(d / "photo.png"), "--calibration", str(d / "cal.json"),
                                              "--out", str(d / "scene.json")]), 0)
            (d / "build.json").write_text(json.dumps(self.BUILD.to_dict()))
            report = io.StringIO()
            with contextlib.redirect_stdout(report):
                self.assertEqual(check.main([str(d / "build.json"), str(d / "scene.json"), "--step", "2"]), 0)
            self.assertEqual(preprocess.main(["calibrate", str(d / "sheet.png"), str(d / "x.json"),
                                              "--studs-x", "4", "--studs-y", "4"]), 0)
        self.assertIn("CORRECT", report.getvalue())

    def test_hand_flag_and_bad_background(self):
        self.assertTrue(self.detect([], hand_present=True).hand_present)
        with self.assertRaises(ValueError):
            ColorGridDetector(BoardCalibration(PHOTO_CORNERS, SX, SY), background="not_a_color")


if __name__ == "__main__":
    unittest.main()
