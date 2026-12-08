"""The live loop over HTTP (/api/loop), as the web page uses it."""
import io
import json
import unittest
from pathlib import Path
from unittest import mock

try:
    import cv2
    import numpy as np
    from flask import Flask

    from jarvis_loop import api
except ImportError:
    cv2 = None

PLANS = Path(__file__).resolve().parent.parent / "examples" / "instructions"


def plan_json(name="paper_airplane"):
    return json.loads((PLANS / f"{name}.json").read_text(encoding="utf-8"))


def jpeg(shade=0):
    """A textured table as a JPEG; a different shade is a visibly different scene."""
    rng = np.random.default_rng(1)
    img = np.clip(rng.integers(0, 255, (120, 160, 3)).astype(int) + shade, 0, 255).astype(np.uint8)
    return cv2.imencode(".jpg", img)[1].tobytes()


def verdict(state, **kw):
    return {"state": state, "confidence": 0.9, "seen": kw.pop("seen", "a sheet of paper"), **kw}


class Judge:
    name = "vision-test"

    def __init__(self):
        self.replies, self.frames = [], []

    def judge(self, frame, plan, step):
        self.frames.append(frame)
        return self.replies.pop(0) if self.replies else verdict("in_progress")


class Advisor:
    name = "model-test"

    def advise(self, request):
        return f"Model says: {request.narration or request.trigger}"


@unittest.skipIf(cv2 is None, "flask, numpy or opencv not installed")
class LoopApiTests(unittest.TestCase):
    def setUp(self):
        self.judge = Judge()
        self.now = [100.0]
        patches = [
            mock.patch.object(api, "judge_factory", lambda: self.judge),
            mock.patch.object(api, "advisor_factory", lambda: Advisor()),
            mock.patch.object(api, "clock", lambda: self.now[0]),
            mock.patch.object(api, "background_judging", False),   # judged inside the request
            mock.patch.dict(api._sessions, {}, clear=True),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        app = Flask(__name__)
        app.register_blueprint(api.loop_bp)
        self.client = app.test_client()

    def start(self, **body):
        body.setdefault("watch", False)    # these tests change the whole frame's shade; see test_loop_scene
        r = self.client.post("/api/loop/sessions", json={"plan": plan_json(), **body})
        self.assertEqual(r.status_code, 201, r.get_json())
        return r.get_json()

    def frame(self, sid, shade=0, seconds=5.0, **form):
        self.now[0] += seconds
        return self.client.post(f"/api/loop/sessions/{sid}/frame", content_type="multipart/form-data",
                                data={"frame": (io.BytesIO(jpeg(shade)), "frame.jpg"), **form})

    def settle(self, sid, shade):
        """Show a new scene and hold it still until the gate lets the judge look; returns all events."""
        events = []
        for _ in range(4):     # the frame that changes the scene, then the gate's three still frames
            body = self.frame(sid, shade).get_json()
            events += body["events"]
        return events, body["state"]

    def test_status_says_whether_a_session_can_start(self):
        self.assertEqual(self.client.get("/api/loop/status").get_json()["ready"], True)
        with mock.patch.object(api, "judge_factory", side_effect=RuntimeError("GEMINI_API_KEY is not set")):
            body = self.client.get("/api/loop/status").get_json()
        self.assertEqual(body["ready"], False)
        self.assertIn("GEMINI_API_KEY", body["message"])

    def test_starting_a_session_says_the_intro_and_step_one(self):
        body = self.start()
        kinds = [e["kind"] for e in body["events"]]
        self.assertEqual(kinds[-1], "step")
        self.assertEqual(set(kinds[:-1]), {"note"})
        self.assertEqual([e["seq"] for e in body["events"]], list(range(1, len(kinds) + 1)))
        self.assertIn("Step 1 of 5", body["events"][-1]["text"])
        state = body["state"]
        self.assertEqual((state["step"], state["total"], state["finished"]), (1, 5, False))
        self.assertEqual((state["judge"], state["advisor"], state["title"]),
                         ("vision-test", "model-test", "Fold a classic paper airplane"))

    def test_bad_plans_and_a_missing_key(self):
        post = lambda body: self.client.post("/api/loop/sessions", json=body).status_code
        self.assertEqual(post({}), 400)
        self.assertEqual(post({"plan": {"title": "x"}}), 400)
        vague = {"needs_clarification": True, "clarifying_questions": ["Which bike?"]}
        r = self.client.post("/api/loop/sessions", json={"plan": vague})
        self.assertEqual(r.status_code, 400)
        self.assertIn("Which bike?", r.get_json()["error"])
        with mock.patch.object(api, "judge_factory", side_effect=RuntimeError("GEMINI_API_KEY is not set")):
            r = self.client.post("/api/loop/sessions", json={"plan": plan_json()})
        self.assertEqual(r.status_code, 503)
        self.assertIn("GEMINI_API_KEY", r.get_json()["error"])

    def test_without_a_main_model_the_rules_word_the_advice(self):
        with mock.patch.object(api, "advisor_factory", side_effect=RuntimeError("no key")):
            sid = self.start()["id"]
        r = self.client.post(f"/api/loop/sessions/{sid}/say", json={"text": "what now?"}).get_json()
        self.assertEqual(r["events"][1]["source"], "rules")
        self.assertIsNone(r["state"]["advisor"])
        self.assertIsNone(self.start(advisor=False)["state"]["advisor"])

    def test_frames_from_the_camera_drive_the_task(self):
        sid = self.start()["id"]
        self.judge.replies = [verdict("done"),
                              verdict("mistake", problem="The corners do not meet", fix="Refold them to the crease."),
                              verdict("done")]
        events, state = self.settle(sid, 0)
        self.assertEqual([e["kind"] for e in events], ["status", "step"])
        self.assertIn("Step 2 of 5", events[1]["text"])
        self.assertEqual((state["step"], state["looks"], state["seen_status"]), (2, 1, "correct"))
        self.assertEqual(self.judge.frames[0].shape, (120, 160, 3))       # decoded to a real image

        events, state = self.settle(sid, 70)
        self.assertEqual([e["kind"] for e in events], ["status", "advice"])
        # a mistake that comes with its fix is spoken as is, without asking the advisor to reword it
        self.assertEqual((events[1]["text"], events[1]["source"]),
                         ("The corners do not meet. Refold them to the crease.", "vision-test"))
        self.assertEqual(state["seen_status"], "incorrect")

        events, state = self.settle(sid, -70)
        self.assertIn("Step 3 of 5", events[1]["text"])
        self.assertEqual(state["looks"], 3)                                # one look per settle, not per frame

    def test_check_now_looks_without_waiting_for_the_table_to_settle(self):
        sid = self.start()["id"]
        self.judge.replies = [verdict("in_progress", seen="A flat sheet, not folded yet.")]
        body = self.frame(sid, 0).get_json()
        self.assertEqual(body["state"]["looks"], 0)                        # first frame: nothing to compare with
        body = self.frame(sid, 90, check="1").get_json()
        self.assertEqual(body["state"]["looks"], 1)
        self.assertEqual(body["state"]["seen"], "A flat sheet, not folded yet.")
        self.assertEqual(body["state"]["seen_status"], "in_progress")

    def test_idle_hint_arrives_with_a_frame(self):
        sid = self.start()["id"]
        body = self.frame(sid, 0, seconds=31.0).get_json()
        self.assertEqual([(e["kind"], e["trigger"]) for e in body["events"]], [("advice", "idle")])

    def test_say_and_confirm(self):
        sid = self.start()["id"]
        r = self.client.post(f"/api/loop/sessions/{sid}/say", json={"text": "  is this right?  "}).get_json()
        self.assertEqual([(e["kind"], e["text"]) for e in r["events"]],
                         [("user", "is this right?"), ("advice", "Model says: is this right?")])
        self.assertEqual(self.client.post(f"/api/loop/sessions/{sid}/say", json={"text": " "}).status_code, 400)
        self.assertEqual(self.client.post(f"/api/loop/sessions/{sid}/say", data="x").status_code, 400)

        r = self.client.post(f"/api/loop/sessions/{sid}/confirm").get_json()
        self.assertIn("Step 2 of 5", r["events"][-1]["text"])
        for _ in range(4):
            r = self.client.post(f"/api/loop/sessions/{sid}/confirm").get_json()
        self.assertEqual(r["events"][-1]["kind"], "finished")
        self.assertTrue(r["state"]["finished"])
        self.assertEqual(self.client.post(f"/api/loop/sessions/{sid}/confirm").get_json()["events"], [])

    def test_a_recording_is_transcribed_and_answered(self):
        sid = self.start()["id"]
        heard = []

        def fake_transcribe(recording):
            heard.append(recording.read())
            return " Where does this go? "

        with mock.patch.object(api, "transcribe", fake_transcribe):
            r = self.client.post(f"/api/loop/sessions/{sid}/audio", content_type="multipart/form-data",
                                 data={"audio": (io.BytesIO(b"RIFFdata"), "speech.webm")})
        body = r.get_json()
        self.assertEqual(heard, [b"RIFFdata"])
        self.assertEqual(body["text"], "Where does this go?")
        self.assertEqual([e["kind"] for e in body["events"]], ["user", "advice"])

        with mock.patch.object(api, "transcribe", lambda recording: ""):          # nothing was said
            r = self.client.post(f"/api/loop/sessions/{sid}/audio", content_type="multipart/form-data",
                                 data={"audio": (io.BytesIO(b"x"), "speech.webm")})
        self.assertEqual((r.get_json()["text"], r.get_json()["events"]), ("", []))

        with mock.patch.object(api, "transcribe", side_effect=RuntimeError("faster-whisper is required")):
            r = self.client.post(f"/api/loop/sessions/{sid}/audio", content_type="multipart/form-data",
                                 data={"audio": (io.BytesIO(b"x"), "speech.webm")})
        self.assertEqual(r.status_code, 503)
        self.assertEqual(self.client.post(f"/api/loop/sessions/{sid}/audio").status_code, 400)

    def test_a_failing_vision_model_is_a_warning_not_a_server_error(self):
        sid = self.start()["id"]
        self.judge.judge = mock.Mock(side_effect=RuntimeError("Gemini returned HTTP 429"))
        self.frame(sid, 0)
        r = self.frame(sid, 90, check="1")
        self.assertEqual(r.status_code, 200)
        event = r.get_json()["events"][0]
        self.assertEqual(event["kind"], "warning")
        self.assertIn("429", event["detail"])

    def test_bad_frames_and_unknown_sessions(self):
        sid = self.start()["id"]
        url = f"/api/loop/sessions/{sid}/frame"
        self.assertEqual(self.client.post(url).status_code, 400)
        r = self.client.post(url, content_type="multipart/form-data",
                             data={"frame": (io.BytesIO(b"not an image"), "frame.jpg")})
        self.assertEqual(r.status_code, 400)
        self.assertEqual(self.client.post(url, data=jpeg(), content_type="image/jpeg").status_code, 200)  # raw body
        for path in ("frame", "say", "confirm", "audio"):
            kw = {"json": {"text": "hi"}} if path == "say" else \
                 {"content_type": "multipart/form-data", "data": {"frame": (io.BytesIO(jpeg()), "f.jpg"),
                                                                   "audio": (io.BytesIO(b"x"), "a.webm")}}
            self.assertEqual(self.client.post(f"/api/loop/sessions/nope/{path}", **kw).status_code, 404, path)

    def test_reading_and_ending_a_session(self):
        sid = self.start()["id"]
        self.client.post(f"/api/loop/sessions/{sid}/say", json={"text": "hello"})
        everything = self.client.get(f"/api/loop/sessions/{sid}").get_json()
        newer = self.client.get(f"/api/loop/sessions/{sid}?after={len(everything['events']) - 2}").get_json()
        self.assertEqual([e["kind"] for e in newer["events"]], ["user", "advice"])
        self.assertEqual(self.client.get(f"/api/loop/sessions/{sid}?after=x").status_code, 400)
        self.assertEqual(self.client.delete(f"/api/loop/sessions/{sid}").status_code, 204)
        self.assertEqual(self.client.get(f"/api/loop/sessions/{sid}").status_code, 404)
        self.assertEqual(self.client.delete(f"/api/loop/sessions/{sid}").status_code, 404)

    def test_old_sessions_make_room_for_new_ones(self):
        first = self.start()["id"]
        self.now[0] += 10
        ids = [self.start()["id"] for _ in range(api.MAX_SESSIONS)]
        self.assertEqual(self.client.get(f"/api/loop/sessions/{first}").status_code, 404)   # longest idle: dropped
        self.assertEqual(self.client.get(f"/api/loop/sessions/{ids[-1]}").status_code, 200)
        self.now[0] += api.SESSION_TTL + 1
        self.start()
        self.assertEqual(len(api._sessions), 1)                                                 # the rest expired

    def test_the_server_registers_the_loop(self):
        import os
        with mock.patch.dict(os.environ, {"BRICKSET_API_KEY": "unused"}):
            try:
                import server
            except ImportError as exc:
                self.skipTest(f"server dependencies missing: {exc}")
        routes = {str(rule) for rule in server.app.url_map.iter_rules()}
        self.assertIn("/api/loop/sessions", routes)
        self.assertIn("/api/instructions/generate", routes)
        self.assertIn("/api/vision/verify", routes)


if __name__ == "__main__":
    unittest.main()
