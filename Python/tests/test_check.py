import contextlib
import io
import unittest
from pathlib import Path

from jarvis_vision.check import main

ROOT = Path(__file__).resolve().parent.parent
BUILD = str(ROOT / "examples/builds/tiny_tower.json")


def run(pieces_file, *extra):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = main([BUILD, str(ROOT / "examples/pieces" / pieces_file), *extra])
    return code, out.getvalue()


class CheckCliTests(unittest.TestCase):
    def test_correct(self):
        code, text = run("step2_correct.json", "--step", "2")
        self.assertEqual(code, 0)
        self.assertIn("CORRECT", text)

    def test_wrong_color_is_explained(self):
        code, text = run("step2_wrong_color.json", "--step", "2")
        self.assertEqual(code, 0)
        self.assertIn("INCORRECT", text)
        self.assertIn("expected blue, found green", text)

    def test_partial_step_is_in_progress(self):
        code, text = run("step2_correct.json", "--step", "3")
        self.assertIn("IN PROGRESS", text)
        self.assertIn("brick_2x2 (color=yellow)", text)

    def test_hand_is_uncertain(self):
        _, text = run("step2_correct.json", "--step", "2", "--hand")
        self.assertIn("UNCERTAIN", text)

    def test_non_lego_domain(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = main([str(ROOT / "examples/builds/led_circuit.json"),
                         str(ROOT / "examples/items/led_step2_wrong_value.json"), "--step", "2"])
        self.assertEqual(code, 0)
        self.assertIn("INCORRECT", out.getvalue())
        self.assertIn("Wrong value: expected 220ohm, found 1kohm", out.getvalue())

    def test_bad_step_returns_error_code(self):
        code, _ = run("step2_correct.json", "--step", "9")
        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
