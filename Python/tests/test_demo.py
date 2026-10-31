import json
import unittest
from pathlib import Path

from jarvis_vision import BuildSpec
from jarvis_vision.demo import DEFAULT, run

BUILD = BuildSpec.from_dict(json.loads(DEFAULT.read_text()))


def drive(cmds):
    it, out = iter(cmds), []
    def ask(_):
        try:
            return next(it)
        except StopIteration:
            raise EOFError
    return run(BUILD, ask, out.append), "\n".join(out)


class DemoTests(unittest.TestCase):
    def test_correct_play_finishes(self):
        done, text = drive(["p"] * 4)
        self.assertTrue(done)
        self.assertIn("Build complete", text)

    def test_mistake_blocks_then_fix_advances(self):
        done, text = drive(["p", "w", "f", "p", "p"])
        self.assertTrue(done)
        self.assertIn("expected red, found green", text)

    def test_after_a_mistake_only_fix_works(self):
        done, text = drive(["p", "w", "p", "w", "f", "p", "p"])
        self.assertTrue(done)
        self.assertEqual(text.count("Fix it first"), 2)

    def test_cannot_fix_nothing(self):
        _, text = drive(["f"])
        self.assertIn("Nothing to fix", text)

    def test_hand_is_uncertain(self):
        _, text = drive(["p", "h", "h"])
        self.assertIn("UNCERTAIN", text)


if __name__ == "__main__":
    unittest.main()
