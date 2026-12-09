import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from jarvis_audio.speech import navigation_request,step_question,step_question_reply,announces_other_step
from jarvis_loop.plan import load_plan
from jarvis_vision.part_facts import guard_reply,reviewed_step_speech
from jarvis_vision import project_facts

class ReviewFlowTests(unittest.TestCase):
    def setUp(self):
        self.plan=load_plan(str(Path(__file__).resolve().parents[1]/"examples/instructions/paper_airplane.json"))
        self.step=self.plan.steps[2]
        self.step.reference=json.dumps({"review_required":True,"review_issues":["The proposed front location contradicts the reference."],"fit_check":"Press harder until the join snaps."})

    def test_numbered_step_question_is_not_navigation(self):
        words="All right, what's the third step?"
        self.assertEqual(step_question(words),3)
        self.assertIsNone(navigation_request(words))
        explanation=step_question_reply(self.plan,words)
        self.assertIn("Step 3",explanation)
        self.assertIn("mating faces",explanation)
        self.assertNotIn("not a confirmed connection",explanation)
        self.assertNotIn("checking this step",explanation)

    def test_transcribed_next_up_is_manual_navigation(self):
        self.assertEqual(navigation_request("uh next up"),"next")
        self.assertIsNone(navigation_request("Is next up the hood?"))

    def test_front_back_claim_cannot_bypass_review_guard(self):
        for claim in ("That bumper piece goes on the front nose, not the back.", "Attach it now."):
            guarded=guard_reply(claim,self.step)
            self.assertIn("mating faces",guarded)
            self.assertNotIn("uncertain",guarded)
            self.assertIn("contradicts the reference",self.step.reference)
            self.assertNotIn("Press harder",guarded)

    def test_next_action_without_step_number_is_caught(self):
        self.assertTrue(announces_other_step("That looks flat. Next, take the nose section.",1))
        self.assertTrue(announces_other_step("So next up is attaching the bumper.",1))
        self.assertFalse(announces_other_step("Keep the cockpit facing up.",1))

    def test_facts_survive_new_source_views_but_not_another_target(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(project_facts,"FACTS_DIR",Path(tmp)):
            first=[(b"original parts","image/jpeg"),(b"target A","image/jpeg")]
            project_facts.save_project_facts(first,["The round-tile module is front."])
            self.assertEqual(project_facts.load_project_facts([(b"new angle","image/jpeg"),first[1]]),["The round-tile module is front."])
            self.assertEqual(project_facts.load_project_facts([first[0],(b"target B","image/jpeg")]),[])

    def test_typed_step_question_keeps_answer_even_during_current_fit_dispute(self):
        from flask import Flask
        from types import SimpleNamespace
        from jarvis_loop import api
        with patch.object(api,"background_judging",False):
            session=api.Session(self.plan,None,None,None)
        session.engine.start(0)
        session.pipeline.disputed_step=1
        app=Flask(__name__);app.register_blueprint(api.loop_bp)
        with patch.dict(api._sessions,{session.id:session},clear=True), \
             patch("jarvis_vision.gemini.GeminiRecognizer",return_value=SimpleNamespace(api_key="test")), \
             patch("jarvis_vision.llm_guidance.make_client",return_value=SimpleNamespace()), \
             patch("jarvis_audio.speech.answer_with_view") as generated:
            result=app.test_client().post(f"/api/loop/sessions/{session.id}/say",json={"text":"All right, what's the third step?"})
        self.assertEqual(result.status_code,200,result.json)
        self.assertEqual(session.pipeline.step,1)
        generated.assert_not_called()
        advice=[event["text"] for event in result.json["events"] if event.get("kind")=="advice"]
        self.assertTrue(any("Step 3." in text for text in advice),advice)
