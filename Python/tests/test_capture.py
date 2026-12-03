import contextlib
import io
import json
import queue
import tempfile
import unittest
from pathlib import Path

from jarvis_vision import BuildSpec, SceneState, StepSpec, lego_piece, verify
from jarvis_vision.mistakes import MISTAKES, OTHER_COLOR, footprint, plan_shots

try:
    import cv2
    import numpy as np

    from jarvis_vision import capture
    from jarvis_vision.colors import ColorClassifier, default_palette
    from jarvis_vision.eval import evaluate
    from jarvis_vision.preprocess import BoardCalibration, FrameGate, marker_sheet
    try:
        from test_imaging import PHOTO_CORNERS, PPS, SX, SY, photograph, render_board
    except ImportError:
        from tests.test_imaging import PHOTO_CORNERS, PPS, SX, SY, photograph, render_board
except ImportError:
    cv2 = None
    SX, SY = 16, 12

FLAT = BuildSpec("flat_demo", "Flat demo", [
    StepSpec(1, "Red 2x4 brick.", [lego_piece("brick_2x4", "red", 2, 3, 0, 0)]),
    StepSpec(2, "Blue 2x2 brick.", [lego_piece("brick_2x2", "blue", 8, 5, 0, 0)]),
    StepSpec(3, "Yellow 1x4 brick, long side along y.", [lego_piece("brick_1x4", "yellow", 12, 2, 0, 90)]),
])


class PlanTests(unittest.TestCase):
    def test_every_label_matches_what_the_table_would_show(self):
        for shot in plan_shots(FLAT, bounds=(SX, SY)):
            for case in shot.cases:
                with self.subTest(shot=shot.shot_id, step=case.step):
                    r = verify(SceneState(0.0, shot.scene), FLAT, case.step)
                    self.assertEqual(r.status.value, case.status)
                    self.assertEqual(sorted(e.error_type.value for e in r.errors), sorted(case.error_types))

    def test_mistakes_are_skipped_when_they_do_not_apply(self):
        ids = [s.shot_id for s in plan_shots(FLAT, bounds=(SX, SY))]
        self.assertEqual(ids[:3], ["s0_empty", "s1_correct", "s1_wrong_color"])
        self.assertNotIn("s1_remove", ids)
        self.assertNotIn("s2_rotate", ids)
        self.assertNotIn("s3_early", ids)
        for m in ("s2_remove", "s3_remove", "s1_early", "s3_rotate"):
            self.assertIn(m, ids)
        self.assertEqual(sum(i.endswith("_undone") for i in ids), sum(i.split("_", 1)[1] in MISTAKES for i in ids))

    def test_shift_stays_on_the_plate_and_off_other_parts(self):
        build = BuildSpec("edge", "Edge", [
            StepSpec(1, "", [lego_piece("brick_2x2", "red", 12, 0)]),
            StepSpec(2, "", [lego_piece("brick_2x2", "blue", 14, 0)]),
        ])
        shift = next(s for s in plan_shots(build, ["shift"], bounds=(16, 12)) if s.shot_id == "s2_shift")
        moved = next(e for e in shift.scene if e.attributes["color"] == "blue")
        self.assertEqual(moved.location, (14, 1, 0))

    def test_wrong_color_and_footprint(self):
        shot = next(s for s in plan_shots(FLAT, ["wrong_color"]) if s.shot_id == "s1_wrong_color")
        self.assertEqual(shot.scene[0].attributes["color"], OTHER_COLOR)
        self.assertEqual(footprint(lego_piece("brick_2x4", "red", 2, 3, 0, 0)), (2, 3, 4, 2))
        self.assertEqual(footprint(lego_piece("brick_2x4", "red", 2, 3, 0, 90)), (2, 3, 2, 4))

    def test_unknown_mistake(self):
        with self.assertRaises(ValueError):
            plan_shots(FLAT, ["typo"])


def board_parts(scene):
    parts = []
    for e in scene:
        x, y, w, h = footprint(e)
        color = e.attributes["color"]
        parts.append(("orange" if color == OTHER_COLOR else color, x, y, w, h))
    return parts


@unittest.skipIf(cv2 is None, "numpy/opencv not installed")
class SessionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name) / "session"
        self.cal = BoardCalibration(PHOTO_CORNERS, SX, SY, PPS)
        self.log = []

    def tearDown(self):
        self.tmp.cleanup()

    def session(self, build=FLAT, mistakes=MISTAKES, **kw):
        kw.setdefault("calibration", self.cal)
        return capture.CaptureSession(build, str(self.out), mistakes=mistakes, gate=FrameGate(still_frames=3),
                                      say=self.log.append, image_ext=".png", **kw)

    def frames_for(self, shots, frame_of=None):
        frame_of = frame_of or (lambda shot: photograph(render_board(board_parts(shot.scene))))
        for shot in shots:
            still = frame_of(shot)
            hand = still.copy()
            cv2.rectangle(hand, (200, 150), (420, 330), (60, 70, 80), -1)
            yield hand
            for _ in range(4):
                yield still

    def test_full_session_produces_a_scorable_dataset(self):
        s = self.session()
        captured = s.run(self.frames_for(s.shots))
        self.assertEqual(captured, [shot.shot_id for shot in s.shots])
        lines = [l for l in (self.out / "cases.jsonl").read_text().splitlines() if not l.startswith("#")]
        self.assertEqual(len(lines), sum(len(shot.cases) for shot in s.shots))
        self.assertTrue(all((self.out / json.loads(l)["image"]).is_file() for l in lines))
        metrics = evaluate(self.out / "cases.jsonl")
        self.assertEqual(metrics["failures"], [])
        self.assertEqual(metrics["catch_rate"], 1.0)
        samples = json.loads((self.out / "color_samples.json").read_text())
        self.assertTrue({"red", "blue", "yellow", "green"} <= set(samples))
        self.assertNotIn(OTHER_COLOR, samples)

    def test_calibrates_from_markers_first(self):
        build = BuildSpec("one", "One", [StepSpec(1, "", [lego_piece("brick_2x4", "red", 2, 3, 0, 0)])])
        sheet = cv2.cvtColor(marker_sheet(SX, SY, PPS), cv2.COLOR_GRAY2BGR)
        off = (sheet.shape[1] - SX * PPS) // 2
        corners = [(40, 30), (600, 50), (620, 450), (20, 440)]

        def on_sheet(shot):
            img = sheet.copy()
            img[off:off + SY * PPS, off:off + SX * PPS] = render_board(board_parts(shot.scene))
            return photograph(img, corners)

        s = self.session(build, mistakes=(), calibration=None, studs=(SX, SY))
        frames = [photograph(render_board([]))] + list(self.frames_for(s.shots, on_sheet))
        self.assertEqual(s.run(frames), ["s0_empty", "s1_correct"])
        self.assertTrue((self.out / "calibration.json").is_file())
        self.assertEqual(evaluate(self.out / "cases.jsonl")["failures"], [])

    def test_skip_and_quit(self):
        s = self.session(mistakes=())
        commands = queue.Queue()
        commands.put("s\n")
        frames = [photograph(render_board([]))] + list(self.frames_for(s.shots[1:2]))
        self.assertEqual(s.run(frames, commands), ["s1_correct"])
        self.assertIn("  skipped", self.log)

        quitter = capture.CaptureSession(FLAT, str(Path(self.tmp.name) / "q"), self.cal, say=self.log.append)
        commands.put("q\n")
        self.assertEqual(quitter.run(self.frames_for(quitter.shots), commands), [])

    def test_existing_session_is_not_overwritten(self):
        s = self.session(mistakes=())
        s.run(self.frames_for(s.shots))
        with self.assertRaises(FileExistsError):
            self.session()

    def test_redetect_restores_scenes_and_can_use_tuned_colors(self):
        s = self.session(mistakes=("wrong_color",))
        s.run(self.frames_for(s.shots))
        path = self.out / "cases.jsonl"
        original = path.read_text()
        path.write_text(original.replace('"color": "red"', '"color": "pink"'))
        self.assertGreater(capture.redetect(str(self.out)), 0)
        self.assertEqual(path.read_text(), original)
        capture.redetect(str(self.out), tuned_colors=True)
        self.assertEqual(evaluate(path)["failures"], [])
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(capture.main(["redetect", str(self.out)]), 0)

    def test_tuned_classifier_keeps_unsampled_colors(self):
        clf = ColorClassifier.from_samples({"red": [(30, 40, 180)]}, base=default_palette())
        self.assertIn("blue", clf.names)
        self.assertEqual(clf.classify(np.array([30, 40, 180])).name, "red")

    def test_disarmed_gate_waits_for_motion(self):
        still = photograph(render_board([]))
        gate = FrameGate(still_frames=2)
        self.assertEqual([gate.update(still) for _ in range(3)], [False, False, True])
        gate.update(photograph(render_board([("red", 2, 3, 4, 2)])))
        gate.disarm()
        self.assertFalse(any(gate.update(still) for _ in range(5)))


if __name__ == "__main__":
    unittest.main()
