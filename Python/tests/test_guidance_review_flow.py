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

    def test_hidden_engagement_check_is_not_spoken_as_an_assembly_step(self):
        self.step.reference=json.dumps({"review_required":True,
            "fit_check":"Check that all four studs engage the bottom cavity."})
        spoken=reviewed_step_speech(self.step)
        self.assertNotIn("Check that",spoken)
        self.assertNotIn("faces",spoken)

    def test_review_flag_does_not_erase_the_planned_action(self):
        self.step.instruction="Attach the grey rock section to the white base."
        self.step.reference=json.dumps({"review_required":True,
            "uses":[{"source_id":"rock","kind":"module","attributes":{"description":"grey rock section"}},
                    {"source_id":"base","kind":"plate","attributes":{"description":"white base"}}],
            "connection":{"moving_source_id":"rock","anchor_source_id":"base"}})
        words=reviewed_step_speech(self.step)
        self.assertIn("grey rock section",words)
        self.assertIn("white base",words)
        self.assertNotIn("Show the two mating faces",words)

    def test_explicit_next_advances_a_reviewed_step_as_user_request(self):
        from jarvis_loop import api
        with patch.object(api,"background_judging",False):
            session=api.Session(self.plan,None,None,None)
        session.pipeline.defer_advance=True
        session.engine.start(0)
        session.pipeline.step=3
        nav=api._request_step_action(session,{"step_action":"next","from_step":3},"next step",3)
        self.assertTrue(nav["applied"])
        self.assertEqual(session.pipeline.step,4)
        self.assertEqual(nav["confirmation_source"],"user_request")
        self.assertTrue(json.loads(self.plan.steps[2].reference)["review_required"])

    def test_placement_explanation_survives_all_conversation_guards(self):
        from flask import Flask
        from types import SimpleNamespace
        from jarvis_loop import api
        current=self.plan.steps[0]
        current.reference=json.dumps({"review_required":True,
            "uses":[{"source_id":"rock","kind":"brick_2x4","attributes":{"color":"gray"}},
                    {"source_id":"base","kind":"plate_4x4","attributes":{"color":"white"}}],
            "connection":{"moving_source_id":"rock","anchor_source_id":"base"}})
        with patch.object(api,"background_judging",False):session=api.Session(self.plan,None,None,None)
        session.pipeline.disputed_step=1
        session.engine.start(0)
        app=Flask(__name__);app.register_blueprint(api.loop_bp)
        intended="A two by four piece has eight studs in total. Match its overlap to the reference edges."
        with patch.dict(api._sessions,{session.id:session},clear=True), \
             patch("jarvis_vision.gemini.GeminiRecognizer",return_value=SimpleNamespace(api_key="test")), \
             patch("jarvis_vision.llm_guidance.make_client",return_value=SimpleNamespace()), \
             patch("jarvis_audio.speech.answer_with_view",return_value={"reply":intended,"step_action":"stay"}):
            result=app.test_client().post(f"/api/loop/sessions/{session.id}/say",json={"text":"Four studs or all eight?"})
        advice=[event["text"] for event in result.json["events"] if event.get("kind")=="advice"]
        self.assertIn(intended,advice)
        self.assertEqual(session.pipeline.step,1)
        self.assertTrue(result.json["state"]["review_required"])

    def test_metadata_names_do_not_replace_the_actual_instruction(self):
        self.step.instruction="Place the gray 2x4 brick on the white 4x4 baseplate."
        self.step.reference=json.dumps({"review_required":True,
            "uses":[{"source_id":"rock","kind":"brick","attributes":{"visual_landmarks":"['gray 2x4 brick']"}},
                    {"source_id":"base","kind":"plate","attributes":{"visual_landmarks":"['white 4x4 baseplate']"}}],
            "connection":{"moving_source_id":"rock","anchor_source_id":"base"}})
        spoken=reviewed_step_speech(self.step)
        self.assertIn("gray 2x4 brick",spoken)
        self.assertNotIn("[",spoken)

    def test_numbered_step_question_is_not_navigation(self):
        words="All right, what's the third step?"
        self.assertEqual(step_question(words),3)
        self.assertIsNone(navigation_request(words))
        explanation=step_question_reply(self.plan,words)
        self.assertIn("Step 3",explanation)
        self.assertNotIn("faces",explanation)
        self.assertNotIn("not a confirmed connection",explanation)
        self.assertNotIn("checking this step",explanation)

    def test_transcribed_next_up_is_manual_navigation(self):
        self.assertEqual(navigation_request("uh next up"),"next")
        self.assertIsNone(navigation_request("Is next up the hood?"))

    def test_review_flag_does_not_replace_count_or_placement_explanations(self):
        from jarvis_vision.part_facts import step_needs_review
        for words in ("A two by four piece has eight studs in total. The overlap depends on the target.",
                      "Attach the blue piece beside the white section."):
            self.assertEqual(guard_reply(words,self.step,question="Four studs or all eight?"),words)
        self.assertTrue(step_needs_review(self.step))  # Explaining does not authorize completion.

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
