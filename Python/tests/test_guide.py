import json
import tempfile
import unittest
from pathlib import Path

from jarvis_vision import BuildSpec
from jarvis_vision.guide import run, shopping_list, step_card

ROOT = Path(__file__).resolve().parent.parent
BUILD = BuildSpec.from_dict(json.loads((ROOT / "examples/builds/tiny_tower.json").read_text()))


def drive(items_path, commands, start=1):
    cmds, out = iter(commands), []
    def ask(_):
        try:
            return next(cmds)
        except StopIteration:
            raise EOFError
    done = run(BUILD, str(items_path), start, ask, out.append)
    return done, "\n".join(out)


class GuideTests(unittest.TestCase):
    def test_card_says_what_to_grab_and_place(self):
        card = step_card(BUILD, 2)
        self.assertIn("Step 2 of 3", card)
        self.assertIn("1 x brick_2x4 (color=blue)", card)
        self.assertIn("Then place:", card)

    def test_shopping_list_counts(self):
        self.assertEqual(len(shopping_list(BUILD.expected_through(3))), 3)

    def test_walks_through_whole_build(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "items.json"
            for n in (1, 2, 3):
                p.write_text(json.dumps([e.to_dict() for e in BUILD.expected_through(n)]))
                # check once per step with the matching items
            # one file per check: drive step by step by rewriting inside ask
            state = {"n": 0}
            out = []
            def ask(_):
                state["n"] += 1
                if state["n"] > 3:
                    raise EOFError
                p.write_text(json.dumps([e.to_dict() for e in BUILD.expected_through(state["n"])]))
                return ""
            done = run(BUILD, str(p), 1, ask, out.append)
            text = "\n".join(out)
            self.assertTrue(done)
            self.assertIn("Build complete", text)

    def test_wrong_item_does_not_advance(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "items.json"
            items = [e.to_dict() for e in BUILD.expected_through(1)]
            items[0]["attributes"] = {"color": "green"}
            p.write_text(json.dumps(items))
            done, text = drive(p, ["", ""])
            self.assertFalse(done)
            self.assertEqual(text.count("INCORRECT"), 2)
            self.assertNotIn("Step done", text)

    def test_hand_and_quit_and_bad_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "items.json"
            p.write_text(json.dumps([e.to_dict() for e in BUILD.expected_through(1)]))
            done, text = drive(p, ["h", "", "q"])
            self.assertFalse(done)
            self.assertIn("UNCERTAIN", text)
            self.assertIn("Stopped", text)
            _, text = drive(Path(d) / "missing.json", [""])
            self.assertIn("Could not read", text)


if __name__ == "__main__":
    unittest.main()
