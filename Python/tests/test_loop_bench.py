"""jarvis_loop.bench with fake judges on synthetic photos (cv2 drawings; the numbers are not real)."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

try:
    import cv2

    from jarvis_loop import bench
    from jarvis_loop.synth import SynthBoard
except ImportError:
    cv2 = None

CIRCUIT = str(Path(__file__).resolve().parent.parent / "examples" / "circuits" / "blink_led.json")


class FakeJudge:
    def __init__(self, answers, tokens=(1000, 50)):
        self.answers, self.tokens, self.crops = answers, tokens, []
        self.last_usage = {}

    def judge(self, frame, plan, step, crop=False):
        self.crops.append(crop)
        self.last_usage = {"input_tokens": self.tokens[0], "output_tokens": self.tokens[1]}
        return {"state": self.answers.pop(0), "confidence": 0.9, "seen": "x"}


class FakeClock:
    def __init__(self, steps):
        self.t, self.steps = 0.0, list(steps)

    def __call__(self):
        self.t += self.steps.pop(0) if self.steps else 0.0
        return self.t


@unittest.skipIf(cv2 is None, "numpy or opencv not installed")
class BenchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        scene = SynthBoard(seed=31)
        shots = {"00_empty.png": [], "01_r1_ok.png": [{"kind": "resistor", "holes": ["c1", "c5"]}],
                 "02_r1_off.png": [{"kind": "resistor", "holes": ["c1", "c6"]}]}
        for name, parts in shots.items():
            cv2.imwrite(str(root / name), scene.frame(parts, seed=len(name)))
        self.labels = {"circuit": CIRCUIT, "board": scene.grid().to_dict(), "photos": [
            {"file": "01_r1_ok.png", "before": "00_empty.png", "step": 1, "expected": "done",
             "holes": {"R1": {"1": "c1", "2": "c5"}}},
            {"file": "02_r1_off.png", "before": "00_empty.png", "step": 1, "expected": "mistake",
             "holes": {"R1": {"1": "c1", "2": "c6"}}, "should_be": "c5"},
        ]}
        (root / "labels.json").write_text(json.dumps(self.labels))
        self.root = root

    def test_report_per_judge(self):
        labels = bench.load_labels(str(self.root))
        judges = {"fast-model": FakeJudge(["done", "done"]), "slow-model": FakeJudge(["done", "mistake"], (2000, 100)),
                  "board": bench.BoardJudge(labels.plan, labels.board)}
        clock = FakeClock([0, 0.1, 0, 0.3] + [0, 2.0, 0, 4.0] + [0, 0.005, 0, 0.007])
        report = bench.run_bench(labels, judges, prices={"slow-model": (1.0, 4.0)}, clock=clock)
        fast, slow, board = (report["judges"][k]["summary"] for k in ("fast-model", "slow-model", "board"))
        self.assertEqual((fast["accuracy"], slow["accuracy"]), (0.5, 1.0))
        self.assertEqual((slow["p50_ms"], slow["p95_ms"]), (3000.0, 3900.0))
        self.assertEqual((slow["tokens_in"], slow["tokens_out"]), (4000, 200))
        self.assertAlmostEqual(slow["cost"], 4000 / 1e6 * 1.0 + 200 / 1e6 * 4.0)
        self.assertNotIn("cost", fast)                     # no price given, no cost shown
        self.assertEqual((board["accuracy"], board["holes_accuracy"], board["fix_accuracy"]), (1.0, 1.0, 1.0))
        text = bench.table(report)
        self.assertIn("slow-model", text)
        self.assertIn("p95 ms", text)

    def test_crop_mode_sends_the_labelled_crop(self):
        labels = bench.load_labels(str(self.root))
        judge = FakeJudge(["done", "mistake"])
        bench.run_bench(labels, {"m": judge}, crop=True)
        self.assertEqual(judge.crops, [True, True])

    def test_a_failing_judge_is_counted_not_fatal(self):
        class Broken:
            def judge(self, *a, **k):
                raise RuntimeError("no server")

        report = bench.run_bench(bench.load_labels(str(self.root)), {"x": Broken()})
        self.assertEqual(report["judges"]["x"]["summary"]["errors"], 2)
        self.assertIn("no server", report["judges"]["x"]["rows"][0]["error"])

    def test_command_line(self):
        out_json = self.root / "report.json"
        with mock.patch.object(bench, "make_judges", lambda names, labels, crop: {"m": FakeJudge(["done", "mistake"])}):
            buf = io.StringIO()
            with redirect_stdout(buf):
                code = bench.main([str(self.root), "--judges", "m", "--price", "m=0.5,1.5", "--json", str(out_json)])
        self.assertEqual(code, 0)
        self.assertIn("accuracy", buf.getvalue())
        self.assertEqual(json.loads(out_json.read_text())["judges"]["m"]["summary"]["accuracy"], 1.0)

    def test_bad_labels_and_prices(self):
        (self.root / "labels.json").write_text(json.dumps({**self.labels, "photos": [{"file": "nope.png", "step": 1,
                                                                                       "expected": "done"}]}))
        with self.assertRaises(ValueError):
            bench.load_labels(str(self.root))
        with self.assertRaises(ValueError):
            bench.parse_prices(["openai=cheap"])
        self.assertEqual(bench.parse_prices(["a=1,2"]), {"a": (1.0, 2.0)})
        self.assertEqual(bench.percentile([], 0.5), None)


if __name__ == "__main__":
    unittest.main()
