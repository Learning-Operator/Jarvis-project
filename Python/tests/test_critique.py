import copy
import json
import os
import unittest
from pathlib import Path
from unittest import mock

from jarvis_instructions import PlanningContext, ScriptedBackend, TaskInstructions, generate_instructions
from jarvis_instructions import api as instructions_api
from jarvis_instructions.backends import BackendError
from jarvis_instructions.critique import (CRITIQUE_SYSTEM, critique_enabled, lint_plan, model_critique,
                                          review_and_repair)
from jarvis_instructions.generator import EXAMPLE, build_messages

ROOT = Path(__file__).resolve().parent.parent
GOLD = json.loads((ROOT / "examples" / "instructions" / "lego_airplane.json").read_text())
BIN = PlanningContext.from_dict(json.loads((ROOT / "examples" / "contexts" / "lego_bin.json").read_text()))
CLARIFY = json.dumps({"title": "", "goal": "", "needs_clarification": True, "clarifying_questions": ["What?"],
                      "assumptions": [], "materials": [], "safety_notes": [], "steps": []})
NO_ISSUES = json.dumps({"issues": []})


def plan_of(d):
    return TaskInstructions.from_dict(d)


def mutated(fn):
    d = copy.deepcopy(GOLD)
    fn(d)
    return d


def codes(issues):
    return sorted(i.code for i in issues)


class LintTests(unittest.TestCase):
    def test_the_gold_plans_and_the_prompt_example_are_clean(self):
        self.assertEqual(lint_plan(plan_of(GOLD), BIN), [])
        self.assertEqual(lint_plan(plan_of(EXAMPLE)), [])
        paper = json.loads((ROOT / "examples" / "instructions" / "paper_airplane_clear.json").read_text())
        self.assertEqual(lint_plan(plan_of(paper)), [])

    def test_empty_fields_are_reported_with_the_step(self):
        d = mutated(lambda d: (d["steps"][1].update(pick_up=""), d["steps"][2].update(placement="")))
        issues = lint_plan(plan_of(d), BIN)
        self.assertEqual([(i.step, i.code) for i in issues], [(2, "missing_pick_up"), (3, "missing_placement")])

    def test_old_plans_without_the_new_fields_are_flagged_on_every_step(self):
        old = json.loads((ROOT / "examples" / "instructions" / "bike_tube.json").read_text())
        issues = lint_plan(plan_of(old))
        self.assertEqual(sum(i.code == "missing_pick_up" for i in issues), len(old["steps"]))

    def test_vague_wording_in_any_of_the_four_text_fields(self):
        for field in ("instruction", "pick_up", "placement", "expected_result"):
            with self.subTest(field=field):
                d = mutated(lambda d: d["steps"][3].update({field: d["steps"][3][field] + " Attach it properly."}))
                issues = lint_plan(plan_of(d), BIN)
                self.assertEqual([(i.step, i.code) for i in issues], [(4, "vague_wording")])
                self.assertIn('"attach it"', issues[0].problem)
                self.assertIn('"properly"', issues[0].problem)

    def test_a_part_that_is_not_listed_or_not_used(self):
        def edit(d):
            d["steps"][4]["materials_used"] = ["purple brick_2x2"]
            d["materials"].append({"name": "gold plate_2x2", "kind": "material", "quantity": "1"})
        issues = lint_plan(plan_of(mutated(edit)), BIN)
        self.assertEqual(codes(issues), ["part_not_available", "unknown_material", "unused_material", "unused_material"])
        self.assertTrue(any("gold plate_2x2" in i.problem for i in issues if i.code == "part_not_available"))
        self.assertTrue(any("blue brick_2x2" in i.problem for i in issues if i.code == "unused_material"))

    def test_more_of_a_part_than_the_user_has(self):
        d = mutated(lambda d: d["materials"][1].update(quantity="9"))      # white brick_2x4: the bin has 4
        issues = lint_plan(plan_of(d), BIN)
        self.assertEqual(codes(issues), ["too_many"])
        self.assertIn("has 4", issues[0].problem)

    def test_the_same_part_listed_twice_counts_together(self):
        d = mutated(lambda d: (d["materials"][1].update(quantity="3"),
                               d["materials"].append({"name": "white brick_2x4", "kind": "material", "quantity": "2"})))
        self.assertEqual(codes(lint_plan(plan_of(d), BIN)), ["too_many"])

    def test_parts_are_matched_by_words_not_by_exact_spelling(self):
        names = {"red plate_2x6": "Red 2x6 plate", "white brick_2x4": "white 4x2 brick",
                 "dark_bluish_gray brick_1x2": "dark bluish gray 1x2 brick"}
        d = copy.deepcopy(GOLD)
        for m in d["materials"]:
            m["name"] = names.get(m["name"], m["name"])
        for s in d["steps"]:
            s["materials_used"] = [names.get(u, u) for u in s["materials_used"]]
        self.assertEqual(lint_plan(plan_of(d), BIN), [])

    def test_without_a_parts_list_only_the_plan_itself_is_checked(self):
        d = mutated(lambda d: d["materials"].append({"name": "gold plate_2x2", "kind": "material", "quantity": "1"}))
        self.assertEqual(codes(lint_plan(plan_of(d))), ["unused_material"])
        self.assertEqual(codes(lint_plan(plan_of(d), PlanningContext())), ["unused_material"])

    def test_tools_are_not_checked_against_the_parts_list(self):
        def edit(d):
            d["materials"].append({"name": "tweezers", "kind": "tool", "quantity": ""})
            d["steps"][0]["materials_used"].append("tweezers")
        self.assertEqual(lint_plan(plan_of(mutated(edit)), BIN), [])

    def test_a_clarification_has_nothing_to_check(self):
        self.assertEqual(lint_plan(plan_of(json.loads(CLARIFY)), BIN), [])


class ModelCritiqueTests(unittest.TestCase):
    def test_reads_the_models_findings_and_ignores_bad_items(self):
        reply = json.dumps({"issues": [
            {"step": 3, "problem": "step 3 needs the plate from step 2", "fix": "add it"},
            {"step": 99, "problem": "whole plan problem", "fix": ""},
            {"step": 2, "problem": "  ", "fix": "x"},
            "not an object",
        ]})
        found = model_critique(plan_of(GOLD), ScriptedBackend([reply]), BIN)
        self.assertEqual([(i.step, i.code) for i in found], [(3, "model"), (None, "model")])

    def test_the_prompt_carries_the_plan_the_parts_and_what_code_already_found(self):
        d = mutated(lambda d: d["steps"][0].update(pick_up=""))
        plan = plan_of(d)
        b = ScriptedBackend([NO_ISSUES])
        model_critique(plan, b, BIN, lint_plan(plan, BIN))
        system, user = b.calls[0]
        self.assertEqual(system["content"], CRITIQUE_SYSTEM)
        for want in ("<plan>", "Lay the wing plate", "PARTS THE USER HAS", "<already_found>", "does not say which part"):
            self.assertIn(want, user["content"])

    def test_garbage_raises_so_the_caller_can_skip_the_review(self):
        from jarvis_instructions import InstructionFormatError
        with self.assertRaises(InstructionFormatError):
            model_critique(plan_of(GOLD), ScriptedBackend(["not json"]), BIN)


class ReviewAndRepairTests(unittest.TestCase):
    def setUp(self):
        self.bad = mutated(lambda d: d["steps"][2].update(pick_up=""))
        self.msg = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]

    def run_review(self, replies, plan=None):
        b = ScriptedBackend(replies)
        plan = plan or plan_of(self.bad)
        plan.meta = {"user_prompt": "plane"}
        return review_and_repair(plan, b, self.msg, BIN), b

    def test_a_clean_plan_costs_one_review_call_and_is_returned_as_it_was(self):
        plan = plan_of(GOLD)
        out, b = self.run_review([NO_ISSUES], plan)
        self.assertEqual(len(b.calls), 1)
        self.assertIs(out, plan)
        self.assertEqual(out.meta["critique"], {"lint": [], "model": [], "repaired": False, "remaining": []})

    def test_a_good_repair_replaces_the_draft_and_keeps_its_provenance(self):
        review = json.dumps({"issues": [{"step": 4, "problem": "the blue brick could be a blue 2x4", "fix": "say 2x2"}]})
        out, b = self.run_review([review, json.dumps(GOLD)])
        self.assertEqual(len(b.calls), 2 )
        self.assertTrue(out.meta["critique"]["repaired"])
        self.assertEqual(out.meta["critique"]["remaining"], [])
        self.assertEqual([i["code"] for i in out.meta["critique"]["lint"]], ["missing_pick_up"])
        self.assertEqual([i["code"] for i in out.meta["critique"]["model"]], ["model"])
        self.assertEqual(out.steps[2].pick_up, GOLD["steps"][2]["pick_up"])
        self.assertEqual(out.meta["user_prompt"], "plane")
        repair = b.calls[1]
        self.assertEqual(repair[:2], self.msg)
        self.assertEqual(json.loads(repair[2]["content"])["steps"][2].get("pick_up"), None)
        for want in ("1. Step 3: the step does not say which part to pick up", "2. Step 4: the blue brick", "change nothing else"):
            self.assertIn(want, repair[3]["content"])

    def test_a_repair_that_makes_things_worse_is_thrown_away(self):
        worse = mutated(lambda d: (d["steps"][2].update(pick_up=""), d["steps"][5].update(placement="")))
        out, _ = self.run_review([NO_ISSUES, json.dumps(worse)])
        self.assertFalse(out.meta["critique"]["repaired"])
        self.assertEqual(out.steps[5].placement, GOLD["steps"][5]["placement"])
        self.assertEqual(len(out.meta["critique"]["remaining"]), 1)

    def test_an_unchanged_repair_is_not_reported_as_a_repair(self):
        out, _ = self.run_review([NO_ISSUES, json.dumps(self.bad)])
        self.assertFalse(out.meta["critique"]["repaired"])

    def test_a_repair_that_becomes_a_clarification_is_thrown_away(self):
        out, _ = self.run_review([NO_ISSUES, CLARIFY])
        self.assertFalse(out.meta["critique"]["repaired"])
        self.assertFalse(out.needs_clarification)

    def test_an_unusable_repair_keeps_the_draft_and_says_why(self):
        out, _ = self.run_review([NO_ISSUES, "sorry I cannot"])
        self.assertFalse(out.meta["critique"]["repaired"])
        self.assertIn("repair could not be used", out.meta["critique"]["skipped"])
        self.assertEqual(len(out.steps), len(GOLD["steps"]))

    def test_an_unusable_review_is_skipped_and_the_code_findings_are_still_repaired(self):
        out, b = self.run_review(["not json at all", json.dumps(GOLD)])
        self.assertIn("review could not be used", out.meta["critique"]["skipped"])
        self.assertTrue(out.meta["critique"]["repaired"])

    def test_the_model_being_down_during_the_review_never_loses_the_plan(self):
        class Down:
            name = "down"

            def complete(self, messages, schema):
                raise BackendError("server went away")

        plan = plan_of(self.bad)
        out = review_and_repair(plan, Down(), self.msg, BIN)
        self.assertIs(out, plan)
        self.assertIn("server went away", out.meta["critique"]["skipped"])

    def test_a_clarification_is_returned_untouched(self):
        plan = plan_of(json.loads(CLARIFY))
        b = ScriptedBackend([NO_ISSUES])
        self.assertIs(review_and_repair(plan, b, self.msg, BIN), plan)
        self.assertEqual(b.calls, [])
        self.assertNotIn("critique", plan.meta)


class GenerateWithCritiqueTests(unittest.TestCase):
    def test_off_by_default_so_existing_callers_make_one_call(self):
        b = ScriptedBackend([json.dumps(GOLD)])
        plan = generate_instructions("plane", b, context=BIN)
        self.assertEqual(len(b.calls), 1)
        self.assertNotIn("critique", plan.meta)

    def test_draft_then_review_then_repair(self):
        bad = mutated(lambda d: d["steps"][2].update(pick_up=""))
        b = ScriptedBackend([json.dumps(bad), NO_ISSUES, json.dumps(GOLD)])
        plan = generate_instructions("small plane", b, context=BIN, critique=True)
        self.assertEqual(len(b.calls), 3)
        self.assertTrue(plan.meta["critique"]["repaired"])
        self.assertEqual(plan.meta["attempts"], 1)
        self.assertEqual(plan.meta["model"], "scripted")
        draft_user = b.calls[0][1]["content"]
        repair = b.calls[2]
        self.assertEqual(repair[1]["content"], draft_user)             # the repair starts from the same request and context
        self.assertIn("PARTS THE USER HAS", repair[1]["content"])

    def test_a_clarification_is_never_critiqued(self):
        b = ScriptedBackend([CLARIFY])
        plan = generate_instructions("help me build something", b, critique=True)
        self.assertTrue(plan.needs_clarification)
        self.assertEqual(len(b.calls), 1)

    def test_a_failed_generation_still_raises(self):
        from jarvis_instructions import GenerationError
        with self.assertRaises(GenerationError):
            generate_instructions("x", ScriptedBackend(["nope"]), max_retries=0, critique=True)


class SwitchTests(unittest.TestCase):
    def test_explicit_choice_wins_otherwise_the_environment_decides(self):
        with mock.patch.dict(os.environ, {"JARVIS_PLAN_CRITIQUE": "0"}):
            self.assertFalse(critique_enabled(None))
            self.assertTrue(critique_enabled(True))
        with mock.patch.dict(os.environ, {"JARVIS_PLAN_CRITIQUE": "1"}):
            self.assertTrue(critique_enabled(None))
            self.assertFalse(critique_enabled(False))
        env = {k: v for k, v in os.environ.items() if k != "JARVIS_PLAN_CRITIQUE"}
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertTrue(critique_enabled(None))
        for off in ("false", "No", "OFF", ""):
            with mock.patch.dict(os.environ, {"JARVIS_PLAN_CRITIQUE": off}):
                self.assertFalse(critique_enabled(None), off)


class ApiCritiqueTests(unittest.TestCase):
    def setUp(self):
        from flask import Flask
        app = Flask(__name__)
        app.register_blueprint(instructions_api.instructions_bp)
        self.client = app.test_client()
        self._orig = instructions_api.backend_factory
        self.bad = json.dumps(mutated(lambda d: d["steps"][2].update(pick_up="")))

    def tearDown(self):
        instructions_api.backend_factory = self._orig

    def post(self, replies, **body):
        backend = ScriptedBackend(replies)
        instructions_api.backend_factory = lambda: backend
        r = self.client.post("/api/instructions/generate", json={"prompt": "small plane", **body})
        return r, backend

    def test_critique_true_reviews_and_repairs(self):
        r, b = self.post([self.bad, NO_ISSUES, json.dumps(GOLD)], critique=True, context=json.loads(
            (ROOT / "examples" / "contexts" / "lego_bin.json").read_text()))
        self.assertEqual(r.status_code, 200)
        self.assertEqual(len(b.calls), 3)
        self.assertTrue(r.get_json()["meta"]["critique"]["repaired"])

    def test_critique_false_is_one_call(self):
        r, b = self.post([self.bad], critique=False)
        self.assertEqual((r.status_code, len(b.calls)), (200, 1))
        self.assertNotIn("critique", r.get_json()["meta"])

    def test_the_server_default_applies_when_the_request_does_not_say(self):
        with mock.patch.dict(os.environ, {"JARVIS_PLAN_CRITIQUE": "0"}):
            _, b = self.post([self.bad])
            self.assertEqual(len(b.calls), 1)
        with mock.patch.dict(os.environ, {"JARVIS_PLAN_CRITIQUE": "1"}):
            _, b = self.post([self.bad, NO_ISSUES, json.dumps(GOLD)])
            self.assertEqual(len(b.calls), 3)

    def test_a_non_boolean_critique_is_a_400(self):
        r, b = self.post([self.bad], critique="yes")
        self.assertEqual(r.status_code, 400)
        self.assertIn("critique", r.get_json()["error"])
        self.assertEqual(b.calls, [])


if __name__ == "__main__":
    unittest.main()
