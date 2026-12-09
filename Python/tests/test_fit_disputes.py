import unittest
from unittest.mock import patch
from pathlib import Path
from jarvis_loop import api
from jarvis_loop.plan import load_plan, judge_prompt
from jarvis_loop.disputes import note_dispute, guard_disputed_reply
from jarvis_audio.speech import navigation_request
from jarvis_vision.models import Status

class FitDisputeTests(unittest.TestCase):
    def setUp(self):
        plan=load_plan(str(Path(__file__).resolve().parents[1]/"examples/instructions/paper_airplane.json"))
        with patch.object(api,"background_judging",False):self.s=api.Session(plan,None,None,None)
        self.s.pipeline.defer_advance=True
        self.s.engine.start(0)

    def test_natural_explicit_manual_next(self):
        for words in ("All right, give me the next step.","Please show me the next step", "Okay, tell me the next step"):
            self.assertEqual(navigation_request(words),"next")
        self.assertIsNone(navigation_request("Should I do the next step?"))
        self.assertIsNone(navigation_request("I am not ready for the next step"))
        nav=api._request_step_action(self.s,{"step_action":"next"},"All right, give me the next step.",1)
        self.assertTrue(nav["applied"])
        self.assertEqual(self.s.pipeline.step,2)

    def test_dispute_stops_repeated_unproven_corrections_without_marking_complete(self):
        self.assertTrue(note_dispute(self.s,"No, they are fully connected."))
        pipe=self.s.pipeline
        result=pipe._to_result({"state":"mistake","confidence":.99,"problem":"There is still a gap","fix":"Detach it"},1)
        pipe._publish(result)
        self.assertEqual(pipe.last_judgement.status,Status.UNCERTAIN)
        self.assertIsNone(pipe.last_judgement.fix)
        self.assertEqual(pipe.step,1)
        self.assertFalse(pipe.finished)

    def test_disputed_speech_is_not_repeated_for_every_sentence(self):
        note_dispute(self.s,"Take another look, they are attached")
        self.assertIn("mating seam",guard_disputed_reply(self.s,"There is still a gap."))
        self.assertEqual(guard_disputed_reply(self.s,"Press the rails together."),"")
        self.s.pipeline.step=2
        self.assertEqual(guard_disputed_reply(self.s,"Press the rails together."),"Press the rails together.")

    def test_ordinary_background_no_does_not_dispute_the_build(self):
        self.assertFalse(note_dispute(self.s,"No, I don't like that song"))

    def test_confirmed_front_role_reaches_camera_checker(self):
        self.s.plan.meta["user_confirmed_facts"]=["The round tile module is the front."]
        prompt=judge_prompt(self.s.plan,1)
        self.assertIn("The round tile module is the front.",prompt)
        self.assertIn("Correctly completed later steps are allowed",prompt)
