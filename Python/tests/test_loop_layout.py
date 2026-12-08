"""The layout judge: the model finds the parts, code decides whether they are in place (jarvis_loop.layout)."""
import json
import os
import unittest
from unittest import mock

from jarvis_instructions.models import TaskInstructions
from jarvis_loop.layout import Box, LayoutJudge, evaluate, parse_boxes, parse_checks
from jarvis_loop.scenedemo import PLAN

TOUCH = {"kind": "touching", "a": "red block", "b": "blue block", "side": "right"}
BLUE = {"name": "blue block", "visible": True, "x0": 0.15, "y0": 0.15, "x1": 0.30, "y1": 0.25}


def red(x0, x1, y0=0.15, y1=0.25, visible=True):
    return {"name": "red block", "visible": visible, "x0": x0, "y0": y0, "x1": x1, "y1": y1}


class FakeClient:
    model = "fake-vl"

    def __init__(self, objects, checks=None):
        self.objects = objects
        self.checks = checks if checks is not None else {
            "Put the blue block in the top-left corner of the green mat.":
                [{"kind": "corner", "a": "blue block", "corner": "top-left", "b": None}],
            "Put the red block directly to the right of the blue block, touching it.": [TOUCH]}
        self.prompts = []
        self.completes = 0
        self.last_usage = {"input_tokens": 1100, "output_tokens": 80}

    def ask_about_image(self, image, mime, prompt):
        self.prompts.append(prompt)
        return json.dumps({"objects": self.objects})

    def complete(self, prompt, temperature=0.8):
        self.completes += 1
        step = next(k for k in self.checks if k in prompt)
        return json.dumps({"checks": self.checks[step]})


FRAME = b"\x89PNG fake"     # encode_frame passes bytes through


class GeometryTests(unittest.TestCase):
    def boxes(self, *objs):
        return parse_boxes(json.dumps({"objects": list(objs)}))

    def test_touching_gap_side_and_alignment(self):
        self.assertEqual(evaluate(TOUCH, self.boxes(BLUE, red(0.30, 0.45)))[0], "ok")
        self.assertEqual(evaluate(TOUCH, self.boxes(BLUE, red(0.32, 0.47)))[0], "ok")     # within tolerance
        result, problem, fix = evaluate(TOUCH, self.boxes(BLUE, red(0.40, 0.55)))
        self.assertEqual(result, "wrong")
        self.assertEqual(fix, "Slide the red block left until it touches the blue block.")
        self.assertIn("gap", problem)
        result, _, fix = evaluate(TOUCH, self.boxes(BLUE, red(0.0, 0.14)))
        self.assertEqual((result, fix), ("wrong", "Move the red block so it is right of the blue block."))
        result, _, fix = evaluate(TOUCH, self.boxes(BLUE, red(0.30, 0.45, 0.40, 0.50)))
        self.assertEqual(result, "wrong")
        self.assertIn("up or down", fix)
        above = {**TOUCH, "side": "above"}
        self.assertIn("down until it touches", evaluate(above, self.boxes(BLUE, red(0.15, 0.30, 0.0, 0.05)))[2])

    def test_corner_inside_and_missing(self):
        corner = {"kind": "corner", "a": "blue block", "corner": "top-left", "b": None}
        self.assertEqual(evaluate(corner, self.boxes(BLUE))[0], "ok")
        moved = {**BLUE, "x0": 0.7, "x1": 0.85}
        self.assertEqual(evaluate(corner, self.boxes(moved))[2], "Move the blue block into the top left corner.")
        inside = {"kind": "inside", "a": "red block", "b": "blue block"}
        self.assertEqual(evaluate(inside, self.boxes(BLUE, red(0.9, 0.95)))[0], "wrong")
        self.assertEqual(evaluate(TOUCH, self.boxes(BLUE, red(0, 0, visible=False)))[0], "missing")

    def test_parsing(self):
        b = parse_boxes(json.dumps({"objects": [{"name": "Red  Block", "x0": 600, "y0": 100, "x1": 400, "y1": 200}]}))
        self.assertEqual(b["redblock"], Box(0.4, 0.1, 0.6, 0.2))        # 0..1000 grid, swapped edges
        with self.assertRaises(ValueError):
            parse_boxes("not json")
        checks = parse_checks(json.dumps({"checks": [TOUCH, {"kind": "touching", "a": "red block", "b": "ghost", "side": "right"},
                                                     {"kind": "teleport", "a": "red block"},
                                                     {"kind": "side", "a": "RED block", "b": "blue block", "side": "up"}]}),
                              ["red block", "blue block"])
        self.assertEqual(checks, [{**TOUCH, "b": "blue block"}])


class JudgeTests(unittest.TestCase):
    def setUp(self):
        self.plan = TaskInstructions.from_dict(PLAN)

    def test_the_gap_is_a_mistake_with_a_fix_and_the_prompt_says_nothing_about_where(self):
        client = FakeClient([BLUE, red(0.40, 0.55)])
        judge = LayoutJudge(client)
        v = judge.judge(FRAME, self.plan, 2)
        self.assertEqual(v["state"], "mistake")
        self.assertEqual(v["fix"], "Slide the red block left until it touches the blue block.")
        prompt = client.prompts[0]
        self.assertIn("red block", prompt)
        self.assertNotIn("touch", prompt)                   # nothing about where parts should be
        self.assertNotIn("right of", prompt)

    def test_states(self):
        self.assertEqual(LayoutJudge(FakeClient([BLUE, red(0.30, 0.45)])).judge(FRAME, self.plan, 2)["state"], "done")
        self.assertEqual(LayoutJudge(FakeClient([BLUE, red(0, 0, visible=False)])).judge(FRAME, self.plan, 2)["state"],
                         "in_progress")                     # this step's part is not down yet
        gone = LayoutJudge(FakeClient([{**BLUE, "visible": False}, red(0.30, 0.45)])).judge(FRAME, self.plan, 2)
        self.assertEqual((gone["state"], gone["fix"]), ("mistake", "Put the blue block back."))

    def test_checks_are_worked_out_once_per_step_or_taken_from_the_plan(self):
        client = FakeClient([BLUE, red(0.30, 0.45)])
        judge = LayoutJudge(client)
        judge.prepare(self.plan)
        judge.judge(FRAME, self.plan, 2)
        judge.judge(FRAME, self.plan, 2)
        self.assertEqual(client.completes, 2)              # one per step, ahead of the looks
        given = TaskInstructions.from_dict({**PLAN, "meta": {"layout_checks": {"2": [TOUCH]}}})
        client = FakeClient([BLUE, red(0.40, 0.55)])
        self.assertEqual(LayoutJudge(client).judge(FRAME, given, 2)["state"], "mistake")
        self.assertEqual(client.completes, 0)

    def test_steps_without_layout_use_the_fallback(self):
        class Fallback:
            def judge(self, frame, plan, step):
                return {"state": "done", "confidence": 0.9, "seen": "fallback"}
        client = FakeClient([BLUE], checks={"top-left": [], "touching it": []})
        self.assertEqual(LayoutJudge(client, fallback=Fallback()).judge(FRAME, self.plan, 1)["seen"], "fallback")
        self.assertEqual(LayoutJudge(client).judge(FRAME, self.plan, 1)["state"], "unclear")

    def test_provider_option(self):
        from jarvis_loop.providers import make_step_judge
        with mock.patch.dict(os.environ, {"JARVIS_JUDGE_LAYOUT": "1", "JARVIS_JUDGE_PROVIDER": "ollama"}):
            judge = make_step_judge()
        self.assertIsInstance(judge, LayoutJudge)
        self.assertEqual(type(judge.fallback).__name__, "OllamaStepJudge")


if __name__ == "__main__":
    unittest.main()
