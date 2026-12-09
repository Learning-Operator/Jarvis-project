import io
import json
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from flask import Flask
from jarvis_audio import speech
from jarvis_loop import api
from jarvis_loop.plan import load_plan
from jarvis_loop.turn_intent import semantic_progress

class NaturalProgressTests(unittest.TestCase):
    def setUp(self):
        self.plan=load_plan(str(Path(__file__).resolve().parents[1]/"examples/instructions/paper_airplane.json"))
        with mock.patch.object(api,"background_judging",False):self.s=api.Session(self.plan,None,None,None)
        self.s.pipeline.defer_advance=True;self.s.engine.start(0)
        p=mock.patch.dict(api._sessions,{self.s.id:self.s},clear=True);p.start();self.addCleanup(p.stop)
        app=Flask(__name__);app.register_blueprint(api.loop_bp);self.client=app.test_client()

    def intent(self,words,intent="completion_report"):
        return {"step_action":"next","from_step":self.s.pipeline.step,"basis":"user_confirmation" if intent=="completion_report" else "user_request",
            "intent":intent,"intent_confidence":.96,"user_evidence":words}

    def wav(self):
        buffer=io.BytesIO()
        with wave.open(buffer,"wb") as wav:
            wav.setnchannels(1);wav.setsampwidth(2);wav.setframerate(16000);wav.writeframes(b"\x00\x10"*8000)
        return buffer.getvalue()

    def test_completion_report_does_not_require_navigation_words(self):
        words="I've fitted both sides and they're secure."
        self.assertIsNone(speech.navigation_request(words))
        nav=api._request_step_action(self.s,self.intent(words),words,1)
        self.assertTrue(nav["applied"])
        self.assertEqual(self.s.pipeline.step,2)
        self.assertEqual(self.s.last_progress["source"],"user_confirmation")
        self.assertNotEqual(self.s.last_progress["source"],"camera")

    def test_intent_needs_the_users_real_words(self):
        packet=self.intent("I have completed the assembly")
        self.assertIsNone(semantic_progress(packet,"Can you explain what I should do?"))
        self.assertIsNone(semantic_progress({**self.intent("finished"),"user_evidence":"finished"},"I haven't finished"))
        self.assertIsNone(semantic_progress(self.intent("I haven't finished"),"I haven't finished"))
        self.assertIsNone(semantic_progress({**packet,"intent_confidence":.3},"I have completed the assembly"))

    def test_a_check_request_does_not_advance(self):
        words="How does this look?"
        nav=api._request_step_action(self.s,{**self.intent(words),"intent":"check_request","basis":"none"},words,1)
        self.assertFalse(nav.get("applied",False));self.assertEqual(self.s.pipeline.step,1)

    def test_completion_does_not_override_pause_or_stale_step(self):
        words="That part is fitted now."
        self.s.paused=True
        nav=api._request_step_action(self.s,self.intent(words),words,1)
        self.assertEqual(nav["reason"],"guidance_paused")
        self.s.paused=False
        nav=api._request_step_action(self.s,{**self.intent(words),"from_step":0},words,1)
        self.assertEqual(nav["reason"],"stale_step")

    def test_typed_natural_report_gets_actual_next_instruction(self):
        words="All right, I got that."
        generated={**self.intent(words),"reply":"Ready when you are; repeat the old action."}
        with mock.patch.object(api,"background_judging",True), \
             mock.patch("jarvis_vision.gemini.GeminiRecognizer",return_value=SimpleNamespace(api_key="test")), \
             mock.patch("jarvis_vision.llm_guidance.make_client",return_value=SimpleNamespace()), \
             mock.patch.object(speech,"answer_with_view",return_value=generated):
            response=self.client.post(f"/api/loop/sessions/{self.s.id}/say",json={"text":words})
        self.assertEqual(response.json["state"]["step"],2)
        answers=[event["text"] for event in response.json["events"] if event.get("source")=="conversation"]
        self.assertEqual(answers,[])  # The step event is the single transcript announcement.
        self.assertEqual(len([event for event in response.json["events"] if event.get("kind")=="step" and event.get("step")==2]),1)

    def test_spoken_report_updates_ui_before_destination_speech(self):
        words="That's finished; both sides are in."
        intent=self.intent(words)
        def source(*args,**kwargs):
            yield {"type":"relevance","decision":"relevant"}
            yield {"type":"transcript","text":words}
            yield {"type":"step_action",**intent}
            yield {"type":"speech","text":"Repeat the old step again."}
        with mock.patch.dict("os.environ",{"GEMINI_API_KEY":"test"}), \
             mock.patch.object(speech,"literal_transcript",return_value=words), \
             mock.patch.object(speech,"stream_audio_reply",side_effect=source):
            response=self.client.post(f"/api/loop/sessions/{self.s.id}/audio?stream=1",data={"audio":(io.BytesIO(self.wav()),"speech.wav"),"turn":"1"})
            packets=[json.loads(line) for line in response.data.decode().splitlines()]
        progress=next(i for i,p in enumerate(packets) if p["type"]=="progress" and p["state"]["step"]==2)
        spoken=next(i for i,p in enumerate(packets) if p["type"]=="speech")
        self.assertLess(progress,spoken)
        self.assertEqual(packets[progress]["state"]["step"],2)
        self.assertEqual([p["text"] for p in packets if p["type"]=="speech"],[self.plan.steps[1].instruction])
        self.assertEqual(packets[-1]["answer"]["state"]["last_progress"]["source"],"user_confirmation")

    def test_spoken_explicit_next_is_not_blocked_by_review(self):
        self.plan.steps[0].reference=json.dumps({"review_required":True})
        with mock.patch.dict("os.environ",{"GEMINI_API_KEY":"test"}), mock.patch.object(speech,"literal_transcript",return_value="Give me the next step"):
            response=self.client.post(f"/api/loop/sessions/{self.s.id}/audio?stream=1",data={"audio":(io.BytesIO(self.wav()),"speech.wav"),"turn":"1"})
            packets=[json.loads(line) for line in response.data.decode().splitlines()]
        self.assertEqual(packets[-1]["answer"]["state"]["step"],2)
        self.assertEqual([p["text"] for p in packets if p["type"]=="speech"],[self.plan.steps[1].instruction])
        self.assertEqual(packets[-1]["answer"]["state"]["last_progress"]["source"],"user_request")

    def test_finished_guide_can_answer_completion_question_without_replaying_last_action(self):
        self.s.pipeline.step=len(self.plan.steps);self.s.pipeline.finished=True
        words="We're done now, right?"
        def source(*args,**kwargs):
            yield {"type":"relevance","decision":"relevant"}
            yield {"type":"transcript","text":words}
            yield {"type":"step_action",**self.intent(words)}
            yield {"type":"speech","text":"The finished shape matches the reference in this view."}
        with mock.patch.dict("os.environ",{"GEMINI_API_KEY":"test"}), mock.patch.object(speech,"literal_transcript",return_value=words), mock.patch.object(speech,"stream_audio_reply",side_effect=source):
            response=self.client.post(f"/api/loop/sessions/{self.s.id}/audio?stream=1",data={"audio":(io.BytesIO(self.wav()),"speech.wav"),"turn":"1"})
            packets=[json.loads(line) for line in response.data.decode().splitlines()]
        said=[p["text"] for p in packets if p["type"]=="speech"]
        self.assertEqual(said,["The finished shape matches the reference in this view."])
        self.assertTrue(self.s.pipeline.finished)

    def test_whats_next_advances_without_waiting_for_response_model(self):
        with mock.patch.object(api,"_converse") as model:
            result=self.client.post(f"/api/loop/sessions/{self.s.id}/say",json={"text":"What's the next step?"})
        model.assert_not_called()
        self.assertEqual(result.json["state"]["step"],2)
        self.assertTrue(result.json["navigation"]["applied"])

    def test_streamed_next_has_only_one_destination_transcript_entry(self):
        with mock.patch.dict("os.environ",{"GEMINI_API_KEY":"test"}), mock.patch.object(speech,"literal_transcript",return_value="What's the next step?"):
            response=self.client.post(f"/api/loop/sessions/{self.s.id}/audio?stream=1",data={"audio":(io.BytesIO(self.wav()),"speech.wav"),"turn":"1"})
            packets=[json.loads(line) for line in response.data.decode().splitlines()]
        answer=packets[-1]["answer"]
        announcements=[event for event in answer["events"] if event.get("kind") in ("step","advice") and event.get("step")==2]
        self.assertEqual(len(announcements),1)
        self.assertEqual(announcements[0]["kind"],"step")
