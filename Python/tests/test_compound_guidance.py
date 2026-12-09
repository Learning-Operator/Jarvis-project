import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from flask import Flask
from jarvis_audio.speech import navigation_request,voice_control
from jarvis_loop import api
from jarvis_loop.plan import load_plan
from jarvis_loop.disputes import note_dispute,guard_disputed_reply
from jarvis_loop.part_identity import part_question_reply,note_role_correction,guard_role_reply

class CompoundGuidanceTests(unittest.TestCase):
    def setUp(self):
        self.plan=load_plan(str(Path(__file__).resolve().parents[1]/"examples/instructions/paper_airplane.json"))
        row={"source_id":"arch","kind":"lego_assembly","attributes":{"color":"black","visual_landmarks":["curved open arch","two short legs","open middle"]}}
        body={"source_id":"body","kind":"lego_assembly","attributes":{"description":"cockpit body"}}
        self.plan.steps[0].instruction="Lower the black arch onto the cockpit rim."
        self.plan.steps[0].reference=json.dumps({"action_type":"assembly","uses":[row,body],"connection":{"moving_source_id":"arch","anchor_source_id":"body"}})
        with mock.patch.object(api,"background_judging",False):self.s=api.Session(self.plan,None,None,None)
        self.s.pipeline.defer_advance=True;self.s.engine.start(0)
        self.patch=mock.patch.dict(api._sessions,{self.s.id:self.s},clear=True);self.patch.start();self.addCleanup(self.patch.stop)
        app=Flask(__name__);app.register_blueprint(api.loop_bp);self.client=app.test_client()

    def test_real_compound_next_phrases_bypass_model(self):
        for words in ("Okay, next step. Next step, you're not listening. Next step.","Okay, I did that. Next step.","I literally did that next step.","Okay next step next step you're not listening next step"):
            self.assertEqual(navigation_request(words),"next")
            self.assertEqual(voice_control(words),"next")
        with mock.patch.object(api,"_converse") as converse:
            result=self.client.post(f"/api/loop/sessions/{self.s.id}/say",json={"text":"Okay, I did that. Next step."})
        self.assertTrue(result.json["navigation"]["applied"])
        self.assertEqual(result.json["state"]["step"],2)
        converse.assert_not_called()
        self.assertTrue(any(event.get("kind")=="user" for event in result.json["events"]))

    def test_natural_next_instruction_questions_are_navigation(self):
        for words in ("What's the next step?", "What's the next step for me to do?", "Okay, so what do I do next?", "All right, what's next?", "What should we do next?"):
            self.assertEqual(navigation_request(words),"next",words)
            self.assertEqual(voice_control(words),"next",words)
        for words in ("What does the next step look like?", "What is next step if I fail?", "Don't tell me the next step yet"):
            self.assertIsNone(navigation_request(words),words)

    def test_negation_and_preview_questions_do_not_advance(self):
        for words in ("Don't go to the next step.","Next step, wait, not yet.","What does the next step look like?","I didn't say next step","He said next step","Next step after I finish"):
            self.assertIsNone(navigation_request(words),words)

    def test_describe_part_answers_bound_part_without_repeating_placement(self):
        for words in ("What does it look like?","Dude okay describe how it looks."):
            reply=part_question_reply(self.plan,1,words)
            self.assertIn("curved open arch",reply)
            self.assertNotIn("Lower",reply)
            self.assertNotIn("holding",reply)
        with mock.patch.object(api,"_converse") as converse:
            result=self.client.post(f"/api/loop/sessions/{self.s.id}/say",json={"text":"What does it look like?"})
        converse.assert_not_called()
        self.assertEqual(result.json["state"]["step"],1)
        self.assertTrue(any("curved open arch" in event.get("text","") for event in result.json["events"]))

    def test_completed_report_does_not_cancel_pending_verification(self):
        sentinel=object();self.s.pipeline.pending_completion=sentinel
        self.assertTrue(note_dispute(self.s,"I placed it in"))
        self.assertIs(self.s.pipeline.pending_completion,sentinel)
        self.assertEqual(guard_disputed_reply(self.s,"Lower the arch onto the rim."),"Lower the arch onto the rim.")

    def test_placement_question_is_answered_without_seam_loop(self):
        self.s.pipeline.disputed_step = self.s.pipeline.step
        words = "Place the brown base on the white plate beside the blue plate."
        self.assertEqual(guard_disputed_reply(self.s, words,
            question="Which plate do I stick it on, the blue plate or the white plate?"), words)
        self.assertIn("mating seam", guard_disputed_reply(self.s,
            "You attached it backwards. Detach it.", question="Which plate do I use?"))

    def test_explicit_role_correction_overrides_old_name_and_is_retained(self):
        self.assertTrue(note_role_correction(self.s,"No, it goes on the back."))
        self.assertEqual(self.s.plan.meta["live_part_roles"]["arch"],"rear")
        self.assertIn("rear",guard_role_reply(self.s,"It forms the front grille."))
        self.assertNotIn("front grille",guard_role_reply(self.s,"It forms the front grille."))
        self.assertFalse(note_role_correction(self.s,"I think it goes on the front."))
        self.assertTrue(self.s.plan.meta["user_confirmed_facts"])

    def wav(self):
        import io,wave
        data=io.BytesIO()
        with wave.open(data,"wb") as wav:
            wav.setnchannels(1);wav.setsampwidth(2);wav.setframerate(16000)
            wav.writeframes(b"\x00\x10"*8000)
        return data.getvalue()

    def test_repeated_voice_next_uses_control_path_without_a_model_reply(self):
        import io
        from jarvis_audio import speech
        with mock.patch.dict("os.environ",{"GEMINI_API_KEY":"test"}), \
             mock.patch.object(speech,"literal_transcript",return_value="Okay, I did that. Next step."), \
             mock.patch("jarvis_vision.gemini.GeminiRecognizer._post") as remote:
            response=self.client.post(f"/api/loop/sessions/{self.s.id}/audio?stream=1",data={"audio":(io.BytesIO(self.wav()),"speech.wav"),"turn":"1"})
            packets=[json.loads(line) for line in response.data.decode().splitlines()]
        self.assertEqual(packets[-1]["answer"]["state"]["step"],2)
        remote.assert_not_called()

    def test_rejected_correction_stops_the_whole_remaining_reply(self):
        import io
        from jarvis_audio import speech
        def source(*args,**kwargs):
            yield {"type":"relevance","decision":"relevant"}
            yield {"type":"transcript","text":"I placed it in"}
            yield {"type":"step_action","step_action":"stay"}
            yield {"type":"speech","text":"The curved frame isn't mounted over the cockpit yet."}
            yield {"type":"speech","text":"Drop that black arch straight onto the studs."}
        with mock.patch.dict("os.environ",{"GEMINI_API_KEY":"test"}), \
             mock.patch.object(speech,"literal_transcript",return_value="I placed it in"), \
             mock.patch.object(speech,"stream_audio_reply",side_effect=source):
            response=self.client.post(f"/api/loop/sessions/{self.s.id}/audio?stream=1",data={"audio":(io.BytesIO(self.wav()),"speech.wav"),"turn":"1"})
            packets=[json.loads(line) for line in response.data.decode().splitlines()]
        said=[packet["text"] for packet in packets if packet["type"]=="speech"]
        self.assertEqual(len(said),1,said)
        self.assertNotIn("Drop that",said[0])
        self.assertNotIn("isn't mounted",said[0])

    def test_repeated_command_followed_by_wait_does_not_advance(self):
        self.assertIsNone(navigation_request("Next step next step wait not yet"))
