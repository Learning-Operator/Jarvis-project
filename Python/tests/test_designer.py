import json
import unittest

from jarvis_vision.designer import design_prompt, parse_designs, propose_designs, repair_prompt, usable
from jarvis_vision.gemini import GeminiRecognizer
from jarvis_vision.perception import InventoryItem

INV = [InventoryItem("brick_2x4", {"color": "red"}, 2, 0.9),
       InventoryItem("brick_2x2", {"color": "yellow"}, 2, 0.9),
       InventoryItem("technic_beam", {"color": "blue"}, 1, 0.9)]


def p(kind, color, x, y, layer, rot=0):
    return {"kind": kind, "color": color, "x": x, "y": y, "layer": layer, "rotation": rot}


GOOD = {"name": "Wall", "description": "A low wall.", "steps": [
    {"instruction": "Lay the red bricks.", "adds": [p("brick_2x4", "red", 0, 0, 0), p("brick_2x4", "red", 4, 0, 0)]},
    {"instruction": "Cap it.", "adds": [p("brick_2x2", "yellow", 2, 0, 3)]}]}
FLOATING = {"name": "Float", "steps": [{"instruction": "x", "adds": [p("brick_2x4", "red", 0, 0, 0), p("brick_2x2", "yellow", 0, 0, 6)]}]}
FIXED = {"name": "Float fixed", "description": "Fixed.", "steps": [{"instruction": "x", "adds": [p("brick_2x4", "red", 0, 0, 0), p("brick_2x2", "yellow", 0, 0, 3)]}]}
TOO_MANY = {"name": "Greedy", "steps": [{"instruction": "x", "adds": [p("brick_2x2", "yellow", 0, 0, 0), p("brick_2x2", "yellow", 2, 0, 0), p("brick_2x2", "yellow", 4, 0, 0)]}]}


class FakeModel:
    def __init__(self, *replies):
        self.replies, self.prompts = list(replies), []

    def complete(self, prompt, temperature=0.8):
        self.prompts.append(prompt)
        reply = self.replies.pop(0)
        return reply if isinstance(reply, str) else json.dumps({"designs": reply})


class DesignerTests(unittest.TestCase):
    def test_prompt_lists_only_parts_with_geometry(self):
        self.assertEqual([i.kind for i in usable(INV)], ["brick_2x4", "brick_2x2"])
        text = design_prompt(INV, 3)
        self.assertIn("2 x brick_2x4, color red", text)
        self.assertNotIn("technic_beam", text)

    def test_valid_design_is_returned(self):
        res = propose_designs(INV, FakeModel([GOOD]), n=3)
        self.assertEqual([o["name"] for o in res.options], ["Wall"])
        self.assertEqual(res.options[0]["parts"], 3)
        self.assertEqual(len(res.options[0]["build"]["steps"]), 2)

    def test_bad_design_is_repaired_with_the_exact_problem(self):
        model = FakeModel([FLOATING, TOO_MANY], [FIXED])
        res = propose_designs(INV, model, n=4)
        self.assertEqual([o["name"] for o in res.options], ["Float fixed"])
        self.assertIn("not attached", model.prompts[1])
        self.assertEqual(res.rejected, 1)           # the greedy one never got fixed

    def test_gemini_receives_system_rules_on_draft_and_repair(self):
        requests = []
        replies = iter([[TOO_MANY], [GOOD]])

        def transport(_url, _headers, body):
            requests.append(body)
            reply = json.dumps({"designs": next(replies)})
            return {"candidates": [{"content": {"parts": [{"text": reply}]}}]}

        model = GeminiRecognizer(api_key="test", transport=transport)
        result = propose_designs(INV, model, constraints="Keep it under five minutes")
        self.assertEqual([option["name"] for option in result.options], ["Wall"])
        self.assertEqual(len(requests), 2)
        for body in requests:
            system = body["systemInstruction"]["parts"][0]["text"]
            self.assertIn("closed inventory", system)
            self.assertNotIn("Keep it under five minutes", system)
            self.assertIn("Keep it under five minutes", body["contents"][0]["parts"][0]["text"])

    def test_unreadable_draft_retries_with_one_design_and_the_same_constraints(self):
        model = FakeModel('{"designs": [{"name": "Wall" "steps": []}]}', [GOOD])
        result = propose_designs(INV, model, constraints="Use red bricks")
        self.assertEqual([option["name"] for option in result.options], ["Wall"])
        self.assertIn("Propose up to 1", model.prompts[1])
        self.assertIn("Use red bricks", model.prompts[1])

    def test_repeated_unreadable_replies_give_a_friendly_note(self):
        model = FakeModel("invalid", "still invalid")
        result = propose_designs(INV, model)
        self.assertEqual(result.options, [])
        self.assertIn("unreadable build twice", result.notes[0])
        self.assertEqual(len(model.prompts), 2)

    def test_unreadable_repair_keeps_valid_designs(self):
        result = propose_designs(INV, FakeModel([GOOD, FLOATING], '{"designs": ['))
        self.assertEqual([option["name"] for option in result.options], ["Wall"])

    def test_nothing_valid_gives_a_note(self):
        res = propose_designs(INV, FakeModel([FLOATING], [FLOATING]), n=2)
        self.assertEqual(res.options, [])
        self.assertTrue(res.notes)

    def test_malformed_items_do_not_crash(self):
        res = propose_designs(INV, FakeModel([{"name": "Bad", "steps": [{"adds": [{"kind": "brick_2x2"}]}]}, GOOD], []), n=2)
        self.assertEqual([o["name"] for o in res.options], ["Wall"])

    def test_no_usable_parts(self):
        res = propose_designs([InventoryItem("technic_beam", {}, 1, 1.0)], FakeModel(), n=2)
        self.assertEqual(res.options, [])
        self.assertTrue(res.notes)

    def test_parse_designs_accepts_fenced_json_and_rejects_garbage(self):
        self.assertEqual(len(parse_designs("```json\n" + json.dumps({"designs": [GOOD]}) + "\n```")), 1)
        with self.assertRaises(ValueError):
            parse_designs("no")


if __name__ == "__main__":
    unittest.main()
