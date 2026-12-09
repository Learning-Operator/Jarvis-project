import io
import json
import unittest
from pathlib import Path
from unittest import mock
from flask import Flask
from jarvis_loop import api
from jarvis_loop.plan import load_plan
from jarvis_audio import speech
from jarvis_audio.api import is_start_phrase

class InitialListeningTests(unittest.TestCase):
    def setUp(self):
        self.plan=load_plan(str(Path(__file__).resolve().parents[1]/"examples/instructions/paper_airplane.json"))
        self.plan.steps[0].pick_up="The single rectangular sheet of paper."
        self.plan.steps[0].placement="Bring its two long edges together; keep the crease parallel to the long side."
        with mock.patch.object(api,"background_judging",False):self.session=api.Session(self.plan,None,None,None)
        self.app=Flask(__name__);self.app.register_blueprint(api.loop_bp)

    def test_preparation_question_is_not_discarded_before_start(self):
        words="Which piece do I need first?"
        def reply(*args,**kwargs):
            self.assertEqual(kwargs["verified_transcript"],words)
            yield {"type":"relevance","decision":"relevant"}
            yield {"type":"transcript","text":words}
            yield {"type":"step_action","step_action":"stay"}
            yield {"type":"speech","text":"You need the rectangular sheet of paper."}
        with mock.patch.dict(api._sessions,{self.session.id:self.session},clear=True), mock.patch.dict("os.environ",{"GEMINI_API_KEY":"test"}), \
             mock.patch("jarvis_audio.api.standby_transcript",return_value=words), \
             mock.patch.object(speech,"literal_transcript") as transcribe, \
             mock.patch.object(speech,"stream_audio_reply",side_effect=reply):
            response=self.app.test_client().post(f"/api/loop/sessions/{self.session.id}/audio?stream=1",data={"audio":(io.BytesIO(b"RIFF"+b"0"*44),"speech.wav"),"turn":"1"})
            packets=[json.loads(line) for line in response.data.decode().splitlines()]
        transcribe.assert_not_called()
        self.assertTrue(any(p["type"]=="speech" and "rectangular sheet" in p["text"] for p in packets))
        self.assertTrue(any(event.get("text")==words for p in packets if p["type"]=="progress" for event in p["events"]))
        self.assertFalse(self.session.engine._started)
        self.assertEqual(self.session.pipeline.step,1)

    def test_piece_and_placement_details_reach_the_response_context(self):
        _,context,_,_=api._conversation_snapshot(self.session)
        self.assertIn(self.plan.steps[0].pick_up,context)
        self.assertIn(self.plan.steps[0].placement,context)
        self.assertIn("GUIDANCE HAS NOT STARTED",context)
        nav=api._request_step_action(self.session,{"step_action":"next"},"next step",1)
        self.assertEqual(nav["reason"],"waiting_for_start")
        self.assertEqual(self.session.pipeline.step,1)

    def test_reference_still_supports_placement_explanations_before_camera_frames(self):
        reference={"data":b"target", "mime":"image/jpeg", "label":"USER TARGET APPEARANCE"}
        with mock.patch("jarvis_vision.visual_context.load_visual_context",return_value=[reference]):
            _,context,_,images=api._conversation_snapshot(self.session,compact=True)
        self.assertEqual(images,[reference])
        self.assertIn("not evidence of what the user has completed",context)

    def test_natural_starts_are_accepted_without_accepting_quoted_speech(self):
        for text in ("All right Jarvis let's start", "Okay Jarvis can we start now", "Jarvis start the guide", "Um Jarvis let's get started"):
            self.assertTrue(is_start_phrase(text),text)
        self.assertFalse(is_start_phrase("He said Jarvis start the guide"))
