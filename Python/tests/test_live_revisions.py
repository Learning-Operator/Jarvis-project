import json
import unittest
from unittest.mock import patch
from jarvis_loop import api
from jarvis_loop.plan import load_plan
from jarvis_loop.revisions import apply_revision
from jarvis_audio.speech import step_action, REVISION_RULES
from pathlib import Path


class LiveRevisionTests(unittest.TestCase):
    def setUp(self):
        plan=load_plan(str(Path(__file__).resolve().parents[1]/"examples/instructions/paper_airplane.json"))
        with patch.object(api,"background_judging",False):
            self.s=api.Session(plan,None,None,None)
        self.s.pipeline.step=2
        self.s.plan.meta["user_confirmed_facts"]=["The round tile marks the front."]
        self.old=self.s.plan.to_dict()
        self.update={"basis":"user_correction","reason":"The original orientation was reversed.",
            "evidence":"The user identified the front using the round tile.",
            "updates":[{"index":2,"instruction":"Align the front module ahead of the cockpit.",
                        "expected_result":"The round-tile module is ahead of the cockpit."}]}

    def test_revision_is_atomic_and_keeps_completed_work_and_facts(self):
        old_settle=self.s.pipeline._settle_id
        self.s.pipeline.pending_completion=object()
        result=apply_revision(self.s,self.update,2)
        self.assertEqual(self.s.pipeline.step,2)
        self.assertEqual(self.s.plan.steps[0].to_dict(),self.old["steps"][0])
        self.assertEqual(self.s.plan.meta["user_confirmed_facts"],self.old["meta"]["user_confirmed_facts"])
        self.assertEqual(self.s.plan.steps[1].instruction,self.update["updates"][0]["instruction"])
        self.assertEqual(self.s.engine.step.instruction,self.s.plan.steps[1].instruction)
        self.assertEqual(self.s.pipeline.plan,self.s.plan)
        self.assertIsNone(self.s.pipeline.pending_completion)
        self.assertGreater(self.s.pipeline._settle_id,old_settle)
        self.assertEqual(result["revision"],1)
        self.assertEqual(self.s.state()["plan"]["steps"][1]["instruction"],self.update["updates"][0]["instruction"])

    def test_invalid_downstream_edit_does_not_partially_change_plan(self):
        self.update["updates"].append({"index":1,"instruction":"rewrite completed work","expected_result":"bad"})
        with self.assertRaises(ValueError):apply_revision(self.s,self.update,2)
        self.assertEqual(self.s.plan.to_dict(),self.old)

    def test_stale_correction_cannot_edit_new_step(self):
        with self.assertRaises(ValueError):apply_revision(self.s,self.update,1)
        self.assertEqual(self.s.plan.to_dict(),self.old)

    def test_old_geometry_and_verifier_evidence_are_retired(self):
        self.s.plan.steps[1].reference=json.dumps({"uses":[{"source_id":"item2"}],"connection":{"target_zone":"rear"}})
        self.s.geometry_steps={1:{"status":"ready"},2:{"status":"ready"},3:{"status":"building"}}
        apply_revision(self.s,self.update,2)
        reference=json.loads(self.s.plan.steps[1].reference)
        self.assertEqual(reference["uses"],[{"source_id":"item2"}])
        self.assertNotIn("connection",reference)
        self.assertEqual(list(self.s.geometry_steps),[1])
        self.assertIsNone(self.s.pipeline.last_judgement)
        self.assertFalse(self.s.pipeline.finished)

    def test_navigation_protocol_carries_optional_revision(self):
        parsed=step_action({"step_action":"stay","plan_revision":self.update})
        self.assertEqual(parsed["plan_revision"],self.update)
        self.assertIn("plan_revision",REVISION_RULES)

    def test_missing_evidence_is_rejected(self):
        self.update["evidence"]=""
        with self.assertRaises(ValueError):apply_revision(self.s,self.update,2)
