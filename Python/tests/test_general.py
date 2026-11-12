import io
import json
import unittest

from jarvis_vision.adapters import ANYTHING, get_adapter, known_domains
from jarvis_vision.designer import design_prompt, propose_designs, to_build
from jarvis_vision.general import check_project, need_of
from jarvis_vision.models import BuildSpec
from jarvis_vision.perception import InventoryItem
from jarvis_vision.stepcheck import check_step, parse_step_check, step_prompt

INV = [InventoryItem("phillips_screwdriver", {}, 1, .9), InventoryItem("wood_screw", {"size": "small"}, 6, .8),
       InventoryItem("scrap_wood", {}, 2, .7)]


def part(kind, count=1, **attributes):
    return {"kind": kind, "count": count, **attributes}


GOOD = {"name": "Phone stand", "description": "Holds a phone upright.", "steps": [
    {"instruction": "Stack the two boards.", "parts": [part("scrap_wood", 2)]},
    {"instruction": "Drive four screws.", "tip": "Keep fingers clear.", "parts": [part("wood_screw", 4, size="small"), part("phillips_screwdriver")]},
    {"instruction": "Set it upright.", "parts": []}]}


def build_of(d):
    return to_build(d, "g1", ANYTHING)


def codes(d, inv=INV):
    return sorted(i.code for i in check_project(build_of(d), inv).issues)


class General(unittest.TestCase):
    def test_registry(self):
        self.assertIn("anything", known_domains())
        self.assertIs(get_adapter("anything"), ANYTHING)

    def test_good_project_uses_only_inventory(self):
        rep = check_project(build_of(GOOD), INV)
        self.assertTrue(rep.ok)
        self.assertEqual(rep.issues, [])
        self.assertEqual(rep.parts, 7)
        self.assertEqual(rep.unchecked, rep.parts)       # nothing here is physically verified

    def test_tip_is_folded_into_the_instruction(self):
        self.assertIn("Tip: Keep fingers clear.", build_of(GOOD).steps[1].instruction)

    def test_part_not_in_photo(self):
        d = {"name": "x", "steps": [{"instruction": "i", "parts": [part("hammer")]}]}
        self.assertEqual(codes(d), ["not_in_photo"])

    def test_counts_and_unlisted_extras(self):
        d = {"name": "x", "steps": [{"instruction": "i", "parts": [part("wood_screw", 9, size="small")]}]}
        self.assertEqual(codes(d), ["not_enough_parts"])
        extra = {"name": "x", "steps": [{"instruction": "i", "parts": [part("tape", from_photo=False)]}]}
        self.assertEqual(codes(extra), ["unlisted_extra"])
        wrong_size = {"steps": [{"parts": [part("wood_screw", size="large")]}]}
        self.assertEqual(codes(wrong_size), ["not_enough_parts"])

    def test_need_sums_counts(self):
        self.assertEqual([(i.kind, i.count) for i in need_of(build_of(GOOD))],
                         [("phillips_screwdriver", 1), ("scrap_wood", 2), ("wood_screw", 4)])

    def test_roundtrip_through_json(self):
        b = BuildSpec.from_dict(build_of(GOOD).to_dict())
        self.assertEqual(b.domain, "anything")

    def test_steps_without_parts_are_kept(self):
        d = {"name": "x", "steps": [{"instruction": "Read the label.", "parts": []}]}
        self.assertEqual(len(build_of(d).steps), 1)

    def test_prompt(self):
        text = design_prompt(INV, 3, ANYTHING)
        self.assertIn("1 x phillips_screwdriver", text)
        self.assertIn("size small", text)

    def test_designer_end_to_end(self):
        class M:
            def complete(self, prompt, temperature=0.8):
                return json.dumps({"designs": [GOOD, {"name": "Bad", "steps": [{"instruction": "i", "parts": [part("hammer")]}]}]})
        res = propose_designs(INV, M(), n=3, adapter=ANYTHING, repair_rounds=0)
        self.assertEqual([o["name"] for o in res.options], ["Phone stand"])
        self.assertEqual(res.options[0]["build"]["domain"], "anything")


class StepCheck(unittest.TestCase):
    def test_prompt_names_the_step_and_asks_for_honesty(self):
        p = step_prompt(build_of(GOOD), 2)
        self.assertIn("Stack the two boards.", p)
        self.assertIn("Current step 2 of 3", p)
        self.assertIn("do not guess", p)

    def test_parse(self):
        r = parse_step_check('```json\n{"step_done": false, "confidence": 0.7, "what_i_see": "Boards apart", '
                             '"problem": "Not stacked", "fix": "Stack them"}\n```')
        self.assertIs(r["step_done"], False)
        self.assertEqual(r["fix"], "Stack them")
        self.assertIn("not a measurement", r["method"])
        self.assertIsNone(parse_step_check('{"step_done": "yes", "confidence": 9}')["step_done"])
        self.assertEqual(parse_step_check('{"confidence": 9}')["confidence"], 1.0)
        with self.assertRaises(ValueError):
            parse_step_check("nope")

    def test_check_step_uses_the_recognizer(self):
        class R:
            def ask_about_image(self, image, mime, prompt):
                self.got = (image, mime, prompt)
                return '{"step_done": true, "confidence": 0.9, "what_i_see": "ok"}'
        r = R()
        out = check_step(r, b"IMG", "image/jpeg", build_of(GOOD), 1)
        self.assertIs(out["step_done"], True)
        self.assertEqual(r.got[1], "image/jpeg")
        with self.assertRaises(ValueError):
            check_step(r, b"IMG", "image/jpeg", build_of(GOOD), 9)


class Api(unittest.TestCase):
    def setUp(self):
        try:
            from flask import Flask
        except ImportError:
            self.skipTest("flask not installed")
        from jarvis_vision.api import vision_bp
        app = Flask(__name__)
        app.register_blueprint(vision_bp)
        self.app, self.client = app, app.test_client()

    def post(self, name="work.jpg", **form):
        return self.client.post("/api/vision/step-check", data={"file": (io.BytesIO(b"IMG"), name), **form},
                                content_type="multipart/form-data")

    def test_step_check_endpoint(self):
        class R:
            api_key = "k"
            def ask_about_image(self, image, mime, prompt):
                return '{"step_done": false, "confidence": 0.6, "what_i_see": "x", "problem": "p", "fix": "f"}'
        self.app.config["VISION_RECOGNIZER"] = R()
        r = self.post(build=json.dumps(build_of(GOOD).to_dict()), step="1")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.get_json()["fix"], "f")
        self.assertEqual(self.post(build=json.dumps(build_of(GOOD).to_dict()), step="9").status_code, 400)
        self.assertEqual(self.post(step="1").status_code, 400)
        self.assertEqual(self.post(name="w.txt", build="{}", step="1").status_code, 400)
        self.assertEqual(self.client.post("/api/vision/step-check").status_code, 400)

    def test_options_for_anything(self):
        items = [{"kind": "wood_screw", "attributes": {}, "count": 6}, {"kind": "scrap_wood", "attributes": {}, "count": 2}]
        class M:
            def __init__(self):
                self.prompts = []

            def complete(self, prompt, temperature=0.8):
                self.prompts.append(prompt)
                return json.dumps({"designs": [GOOD]})

        model = M()
        self.app.config["VISION_RECOGNIZER"] = model
        payload = {"items": items, "domain": "anything", "generate": True, "constraints": "No cutting"}
        body = self.client.post("/api/vision/options", json=payload).get_json()
        self.assertEqual(body["library"], [])
        self.assertEqual(body["generated"], [])
        self.assertEqual(len(model.prompts), 2)
        self.assertTrue(all("No cutting" in prompt for prompt in model.prompts))
        self.assertIn("phillips screwdriver", model.prompts[1])
        invalid = self.client.post("/api/vision/options", json={**payload, "constraints": ["No cutting"]})
        self.assertEqual(invalid.status_code, 400)


if __name__ == "__main__":
    unittest.main()
