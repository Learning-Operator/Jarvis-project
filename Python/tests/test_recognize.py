import io
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from jarvis_vision import BuildSpec
from jarvis_vision.gemini import GeminiError, GeminiRecognizer, GeminiTimeout, build_prompt, build_request, extract_text
from jarvis_vision.inventory import compare, need_from_build
from jarvis_vision.perception import InventoryItem, Recognition, normalize_name, parse_recognition, to_inventory
from jarvis_vision.recognize import main as cli_main, recognize_files, vocabulary_of
from jarvis_vision.video import sample_frames

ROOT = Path(__file__).resolve().parent.parent
_ENV_KEYS = ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GEMINI_MODEL", "GEMINI_FALLBACK_MODEL", "JARVIS_RECOGNIZER")
_saved_env = {}


def setUpModule():
    # Tests must not depend on the developer's own settings (for example a shell
    # that has sourced .env): remove them for the run, restore afterwards.
    for k in _ENV_KEYS:
        if k in os.environ:
            _saved_env[k] = os.environ.pop(k)


def tearDownModule():
    os.environ.update(_saved_env)


def _isolate_env(case):
    """Give one test its own copy of the environment without the Gemini settings.
    Anything the test (or code it calls, like the CLI loading .env) sets is undone."""
    patcher = mock.patch.dict(os.environ)
    patcher.start()
    case.addCleanup(patcher.stop)
    for k in _ENV_KEYS:
        os.environ.pop(k, None)


BUILD = BuildSpec.from_dict(json.loads((ROOT / "examples/builds/stacked_bricks.json").read_text()))

REPLY = json.dumps({"hand_present": False, "items": [
    {"kind": "Brick 2x4", "attributes": {"Color": "Red"}, "confidence": 0.9, "box": [100, 200, 300, 500]},
    {"kind": "brick_2x4", "color": "red", "confidence": 0.8},
    {"kind": "brick_2x2", "attributes": {"color": "yellow"}, "confidence": 0.95},
    {"kind": "mystery", "confidence": 0.2},
    {"nokind": True},
]})


def fake_transport(text):
    seen = {}
    def t(url, headers, body):
        seen.update(url=url, headers=headers, body=body)
        return {"candidates": [{"content": {"parts": [{"text": text}]}}]}
    t.seen = seen
    return t


class ParseTests(unittest.TestCase):
    def test_parses_and_normalizes(self):
        rec = parse_recognition("```json\n" + REPLY + "\n```")
        kinds = [(o.kind, o.attributes.get("color")) for o in rec.observations]
        self.assertEqual(kinds[0], ("brick_2x4", "red"))
        self.assertEqual(kinds[1], ("brick_2x4", "red"))   # top-level colour also accepted
        self.assertEqual(len(rec.observations), 4)          # item without a kind skipped
        self.assertTrue(any("no kind" in n for n in rec.notes))
        self.assertEqual(rec.observations[0].box, (0.1, 0.2, 0.3, 0.5))
        self.assertIsNone(rec.observations[1].box)

    def test_bad_boxes_confidence_and_non_json(self):
        rec = parse_recognition(json.dumps([{"kind": "a", "box": [5, 5, 1, 1], "confidence": 7}]))
        self.assertIsNone(rec.observations[0].box)
        self.assertEqual(rec.observations[0].confidence, 1.0)
        with self.assertRaises(ValueError):
            parse_recognition("sorry I cannot")

    def test_size_is_moved_into_the_kind(self):
        rec = parse_recognition(json.dumps([
            {"kind": "plate", "attributes": {"color": "blue", "size": "8x1"}, "confidence": 0.9},
            {"kind": "brick_4x2", "color": "red", "confidence": 0.9},
            {"kind": "brick", "attributes": {"color": "blue"}, "confidence": 0.9},
            {"kind": "plate", "attributes": {"color": "green", "shape": "quarter_circle"}, "confidence": 0.9},
        ]))
        got = [(o.kind, o.attributes) for o in rec.observations]
        self.assertEqual(got[0], ("plate_1x8", {"color": "blue"}))
        self.assertEqual(got[1], ("brick_2x4", {"color": "red"}))
        self.assertEqual(got[2], ("brick", {"color": "blue"}))
        self.assertEqual(got[3][0], "plate")

    def test_normalize_name(self):
        self.assertEqual(normalize_name(" Light-Gray "), "light_gray")


class InventoryTests(unittest.TestCase):
    def test_low_confidence_ignored_and_counts(self):
        items, notes = to_inventory([parse_recognition(REPLY)])
        got = {(i.kind, i.attributes.get("color")): i.count for i in items}
        self.assertEqual(got, {("brick_2x4", "red"): 2, ("brick_2x2", "yellow"): 1})
        self.assertTrue(any("mystery" in n for n in notes))

    def test_video_frames_use_median_count(self):
        one = parse_recognition(json.dumps([{"kind": "screw", "confidence": 0.9}] * 3))
        occluded = parse_recognition(json.dumps([{"kind": "screw", "confidence": 0.9}] * 2))
        ghost = parse_recognition(json.dumps([{"kind": "screw", "confidence": 0.9}] * 3
                                             + [{"kind": "washer", "confidence": 0.9}]))
        items, _ = to_inventory([one, occluded, ghost])
        got = {i.kind: i.count for i in items}
        self.assertEqual(got, {"screw": 3})   # one-frame washer never shows up

    def test_compare_need_vs_have(self):
        need = need_from_build(BUILD)
        have = [InventoryItem("plate_4x8", {"color": "light_gray"}, 1, 1),
                InventoryItem("brick_2x4", {"color": "red"}, 2, 1),
                InventoryItem("brick_2x4", {"color": "green"}, 2, 1),
                InventoryItem("brick_2x2", {"color": "yellow"}, 1, 1)]
        rep = compare(need, have)
        self.assertFalse(rep.complete)
        missing = {(l.kind, l.attributes["color"]): l.need - l.have for l in rep.missing}
        self.assertEqual(missing, {("brick_2x4", "blue"): 2, ("brick_2x2", "yellow"): 1})
        self.assertEqual([(l.kind, l.attributes["color"]) for l in rep.extra], [("brick_2x4", "green")])
        self.assertTrue(any("blue" in s and "green" in s for s in rep.substitutes))

    def test_compare_complete(self):
        need = need_from_build(BUILD)
        self.assertTrue(compare(need, need).complete)
        self.assertTrue(compare(need_from_build(BUILD, 1), need).complete)


class GeminiTests(unittest.TestCase):
    def setUp(self):
        _isolate_env(self)

    def test_daily_quota_is_not_retried_and_reads_plainly(self):
        calls = []
        quota = ('{"error": {"code": 429, "message": "You exceeded your current quota. '
                 'Quota exceeded for metric: generate_content_free_tier_requests, limit: 20, '
                 'generate_content_free_tier_requests per day limit"}}')
        def t(url, headers, body):
            calls.append(url)
            raise GeminiError(quota, 429)
        rec = GeminiRecognizer(api_key="k", transport=t, model="a", fallback_model="b", retries=3, sleep=lambda s: None)
        with self.assertRaises(GeminiError) as ctx:
            rec.complete("hi")
        self.assertEqual(len(calls), 2)                    # one try on each model, no retries
        self.assertTrue(ctx.exception.quota_exhausted)
        self.assertIn("daily limit", ctx.exception.friendly())
        self.assertNotIn("{", ctx.exception.friendly())

    def test_friendly_messages(self):
        self.assertIn("overloaded", GeminiError('{"code": 503, "message": "high demand"}', 503).friendly())
        self.assertIn("rate limiting", GeminiError("slow down", 429).friendly())
        self.assertFalse(GeminiError("slow down", 429).quota_exhausted)
        self.assertEqual(GeminiError("odd", 400).friendly(), "odd")

    def test_request_shape_and_result(self):
        t = fake_transport(REPLY)
        rec = GeminiRecognizer(api_key="k", transport=t).recognize(b"IMG", "image/png", ["brick_2x4"])
        self.assertEqual(len(rec.observations), 4)
        self.assertIn("gemini-3.8-flash:generateContent", t.seen["url"])
        self.assertEqual(t.seen["headers"]["x-goog-api-key"], "k")
        parts = t.seen["body"]["contents"][0]["parts"]
        self.assertIn("brick_2x4", parts[0]["text"])
        self.assertEqual(parts[1]["inline_data"]["mime_type"], "image/png")
        self.assertEqual(t.seen["body"]["generationConfig"]["responseMimeType"], "application/json")

    def test_errors(self):
        old = {k: os.environ.pop(k, None) for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY")}
        try:
            with self.assertRaises(GeminiError):
                GeminiRecognizer().recognize(b"x")
        finally:
            for k, v in old.items():
                if v:
                    os.environ[k] = v
        with self.assertRaises(GeminiError):
            GeminiRecognizer(api_key="k", transport=fake_transport("not json")).recognize(b"x")
        with self.assertRaises(GeminiError):
            extract_text({"candidates": [], "promptFeedback": {"blockReason": "SAFETY"}})

    def test_retries_temporary_overload_then_succeeds(self):
        calls, pauses = [], []
        def flaky(url, headers, body):
            calls.append(url)
            if len(calls) < 3:
                raise GeminiError("overloaded", 503)
            return {"candidates": [{"content": {"parts": [{"text": REPLY}]}}]}
        rec = GeminiRecognizer(api_key="k", transport=flaky, sleep=pauses.append).recognize(b"x")
        self.assertEqual(len(rec.observations), 4)
        self.assertEqual(len(calls), 3)
        self.assertEqual(pauses, [2.0, 4.0])

    def test_gives_up_after_retries_and_does_not_retry_real_errors(self):
        calls = []
        def down(url, headers, body):
            calls.append(1)
            raise GeminiError("overloaded", 503)
        with self.assertRaises(GeminiError):
            GeminiRecognizer(api_key="k", transport=down, sleep=lambda s: None, retries=2).recognize(b"x")
        self.assertEqual(len(calls), 3)
        calls.clear()
        def bad_key(url, headers, body):
            calls.append(1)
            raise GeminiError("bad key", 403)
        with self.assertRaises(GeminiError):
            GeminiRecognizer(api_key="k", transport=bad_key, sleep=lambda s: None).recognize(b"x")
        self.assertEqual(len(calls), 1)

    def test_fallback_model_used_when_first_stays_down(self):
        urls = []
        def t(url, headers, body):
            urls.append(url)
            if "primary" in url:
                raise GeminiError("overloaded", 503)
            return {"candidates": [{"content": {"parts": [{"text": REPLY}]}}]}
        rec = GeminiRecognizer(api_key="k", model="primary", fallback_model="backup", transport=t,
                               sleep=lambda s: None, retries=1).recognize(b"x")
        self.assertEqual(len(rec.observations), 4)
        self.assertIn("backup", urls[-1])

    def test_both_models_failing_shows_both_errors(self):
        def t(url, headers, body):
            raise GeminiError("overloaded" if "primary" in url else "retired", 503 if "primary" in url else 404)
        with self.assertRaises(GeminiError) as cm:
            GeminiRecognizer(api_key="k", model="primary", fallback_model="backup", transport=t,
                             sleep=lambda s: None, retries=1).recognize(b"x")
        self.assertIn("overloaded", str(cm.exception))
        self.assertIn("backup model backup also failed: retired", str(cm.exception))

    def test_interactive_scan_switches_to_backup_without_waiting(self):
        attempts, pauses = [], []

        def transport(url, headers, body):
            attempts.append((url, body["generationConfig"]))
            if "gemini-3.6-flash" in url:
                raise GeminiTimeout("timed out")
            return {"candidates": [{"content": {"parts": [{"text": REPLY}]}}]}

        model = GeminiRecognizer(api_key="k", model="gemini-3.6-flash", fallback_model="gemini-3.5-flash",
                                 transport=transport, sleep=pauses.append, scan_timeout=20)
        self.assertEqual(len(model.recognize(b"IMG").observations), 4)
        self.assertEqual(len(attempts), 2)
        self.assertTrue(model.stats["fallback_used"])
        self.assertEqual(pauses, [])
        for _, config in attempts:
            self.assertEqual(config["thinkingConfig"], {"thinkingLevel": "LOW"})

    def test_prompt_without_vocabulary(self):
        self.assertNotIn("exact kind names", build_prompt())


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg not installed")
class VideoTests(unittest.TestCase):
    def test_samples_requested_frames_and_recognizes_each(self):
        with tempfile.TemporaryDirectory() as d:
            v = str(Path(d) / "t.mp4")
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=duration=2:size=160x120:rate=10",
                            "-pix_fmt", "yuv420p", v], check=True)
            frames = sample_frames(v, 3)
            self.assertEqual(len(frames), 3)
            self.assertTrue(all(f[:2] == b"\xff\xd8" for f in frames))
            recs, sources = recognize_files([v], GeminiRecognizer(api_key="k", transport=fake_transport(REPLY)), frames=3)
            self.assertEqual(len(recs), 3)
            self.assertEqual(len(sources), 3)


class ApiTests(unittest.TestCase):
    def setUp(self):
        _isolate_env(self)
        try:
            from flask import Flask
        except ImportError:
            self.skipTest("flask not installed")
        from jarvis_vision.api import vision_bp
        app = Flask(__name__)
        app.register_blueprint(vision_bp)
        self.app = app
        self.client = app.test_client()

    def post(self, name="pile.jpg", data=b"IMG", **form):
        return self.client.post("/api/vision/recognize", data={"file": (io.BytesIO(data), name), **form},
                                content_type="multipart/form-data")

    def test_recognizes_and_compares(self):
        self.app.config["VISION_RECOGNIZER"] = GeminiRecognizer(api_key="k", transport=fake_transport(REPLY))
        r = self.post(build_id="stacked_bricks")
        self.assertEqual(r.status_code, 200)
        body = r.get_json()
        self.assertEqual({(i["kind"], i["count"]) for i in body["items"]}, {("brick_2x4", 2), ("brick_2x2", 1)})
        self.assertFalse(body["comparison"]["complete"])

    def test_returns_the_process_and_boxes(self):
        self.app.config["VISION_RECOGNIZER"] = GeminiRecognizer(api_key="k", transport=fake_transport(REPLY))
        body = self.post(build_id="stacked_bricks").get_json()
        ids = [t["id"] for t in body["trace"]]
        self.assertEqual(ids, ["pile-received", "pile-model", "parse", "merge", "compare"])
        self.assertIn("gemini-3.8-flash: 1 request", body["trace"][1]["detail"])
        self.assertEqual(body["need_source"], "build")
        boxed = [x for x in body["sightings"] if x["box"]]
        self.assertEqual(boxed[0]["kind"], "brick_2x4")
        self.assertEqual(boxed[0]["box"], [0.1, 0.2, 0.3, 0.5])

    def test_target_photo_becomes_the_need_list(self):
        target_reply = json.dumps({"items": [
            {"kind": "brick_2x4", "attributes": {"color": "red"}, "confidence": 0.9},
            {"kind": "brick_2x4", "attributes": {"color": "red"}, "confidence": 0.9},
            {"kind": "plate_4x8", "attributes": {"color": "gray"}, "confidence": 0.9}]})
        replies = iter([target_reply, REPLY])
        def t(url, headers, body):
            return {"candidates": [{"content": {"parts": [{"text": next(replies)}]}}]}
        self.app.config["VISION_RECOGNIZER"] = GeminiRecognizer(api_key="k", transport=t)
        r = self.client.post("/api/vision/recognize", content_type="multipart/form-data", data={
            "file": (io.BytesIO(b"pile"), "pile.jpg"), "target": (io.BytesIO(b"done"), "done.png"),
            "build_id": "stacked_bricks"})
        body = r.get_json()
        self.assertEqual(r.status_code, 200)
        self.assertEqual(body["need_source"], "target")          # target wins over build_id
        self.assertEqual(sum(i["count"] for i in body["target_items"]), 3)
        missing = {(l["kind"], l["attributes"].get("color")): l["need"] - l["have"]
                   for l in body["comparison"]["missing"]}
        self.assertEqual(missing, {("plate_4x8", "gray"): 1})
        self.assertIn("target-model", [t["id"] for t in body["trace"]])

    def test_instruction_reference_is_not_a_missing_booklet_or_a_parts_vocabulary(self):
        calls = []
        def transport(url, headers, body):
            calls.append(body)
            return {"candidates": [{"content": {"parts": [{"text": REPLY}]}}]}
        self.app.config["VISION_RECOGNIZER"] = GeminiRecognizer(api_key="k", transport=transport)
        response = self.client.post("/api/vision/recognize", content_type="multipart/form-data", data={
            "file": (io.BytesIO(b"pile"), "pile.jpg"), "target": (io.BytesIO(b"manual"), "page.png"),
            "target_role": "reference", "domain": "lego"})
        body = response.get_json()
        self.assertEqual(response.status_code, 200)
        self.assertTrue(body["reference_present"])
        self.assertIsNone(body["comparison"])
        self.assertIsNone(body["target_items"])
        self.assertEqual(len(calls), 1)
        self.assertIn("reference-context", [step["id"] for step in body["trace"]])

    def test_builds_list(self):
        names = {b["id"]: b["parts"] for b in self.client.get("/api/vision/builds").get_json()}
        self.assertEqual(names["stacked_bricks"], 7)

    def test_one_saved_build_in_full(self):
        r = self.client.get("/api/vision/builds/stacked_bricks")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(len(r.get_json()["steps"]), 4)
        self.assertEqual(self.client.get("/api/vision/builds/nope").status_code, 404)
        self.assertEqual(self.client.get("/api/vision/builds/a.b").status_code, 400)

    def test_options_library_fit_and_generated(self):
        items = [{"kind": "brick_2x4", "attributes": {"color": "red"}, "count": 2},
                 {"kind": "brick_2x2", "attributes": {"color": "yellow"}, "count": 2}]
        r = self.client.post("/api/vision/options", json={"items": items})
        lib = {o["id"]: o for o in r.get_json()["library"]}
        self.assertFalse(lib["stacked_bricks"]["complete"])
        self.assertEqual(lib["stacked_bricks"]["missing"], 3)          # 2 blue 2x4 + the gray plate
        self.assertEqual(r.get_json()["generated"], [])

        design = {"designs": [{"name": "Wall", "description": "d", "steps": [{"instruction": "i", "adds": [
            {"kind": "brick_2x4", "color": "red", "x": 0, "y": 0, "layer": 0, "rotation": 0}]}]}]}
        class Model:
            api_key = "k"
            def complete(self, prompt, temperature=0.8):
                return json.dumps(design)
        self.app.config["VISION_RECOGNIZER"] = Model()
        r = self.client.post("/api/vision/options", json={"items": items, "generate": True})
        self.assertEqual([o["name"] for o in r.get_json()["generated"]], ["Wall"])
        self.assertEqual(self.client.post("/api/vision/options", json={"nope": 1}).status_code, 400)

    def test_domain_picks_library_prompt_and_generator(self):
        items = [{"kind": "resistor", "attributes": {"value": "220ohm"}, "count": 1},
                 {"kind": "led", "attributes": {"color": "red"}, "count": 1},
                 {"kind": "battery", "attributes": {}, "count": 1}]
        body = self.client.post("/api/vision/options", json={"items": items, "domain": "breadboard"}).get_json()
        self.assertEqual([o["id"] for o in body["library"]], ["led_breadboard"])
        self.assertTrue(body["library"][0]["complete"])             # polarity/leg positions don't count as parts
        self.assertEqual(body["domain"], "breadboard")
        self.assertIn("lego", body["domains"])
        lego = self.client.post("/api/vision/options", json={"items": items}).get_json()
        self.assertNotIn("led_breadboard", [o["id"] for o in lego["library"]])

        seen = []
        class Model:
            api_key = "k"
            def complete(self, prompt, temperature=0.8):
                seen.append(prompt)
                return json.dumps({"designs": [{"name": "Glow", "description": "d", "steps": [
                    {"instruction": "a", "adds": [{"kind": "resistor", "value": "220ohm", "col": 5, "row": 2}]},
                    {"instruction": "b", "adds": [{"kind": "led", "color": "red", "col": 8, "row": 3, "anode": "left"}]},
                    {"instruction": "c", "adds": [{"kind": "battery", "col": 5, "row": 0, "to_col": 9, "to_row": 0}]}]}]})
        self.app.config["VISION_RECOGNIZER"] = Model()
        got = self.client.post("/api/vision/options", json={"items": items, "domain": "breadboard", "generate": True}).get_json()
        self.assertEqual([o["name"] for o in got["generated"]], ["Glow"])
        self.assertEqual(got["generated"][0]["build"]["domain"], "breadboard")
        self.assertIn("breadboard", seen[0])

    def test_recognize_sends_the_domain_hint(self):
        prompts = []
        def transport(url, headers, body):
            prompts.append(body["contents"][0]["parts"][0]["text"])
            return {"candidates": [{"content": {"parts": [{"text": json.dumps({"hand_present": False, "items": []})}]}}]}
        self.app.config["VISION_RECOGNIZER"] = GeminiRecognizer(api_key="k", transport=transport)
        body = self.post(domain="breadboard").get_json()
        self.assertEqual(body["domain"], "breadboard")
        self.assertIn("resistor, led, wire, battery", prompts[0])
        self.assertNotIn("stud dimensions", prompts[0])
        self.post()
        self.assertIn("stud dimensions", prompts[1])                # default stays LEGO

    def test_errors(self):
        self.app.config["VISION_RECOGNIZER"] = GeminiRecognizer(api_key="k", transport=fake_transport(REPLY))
        self.assertEqual(self.client.post("/api/vision/recognize").status_code, 400)
        self.assertEqual(self.post(name="notes.txt").status_code, 400)
        self.assertEqual(self.post(build_id="nope").status_code, 404)
        self.assertEqual(self.post(build_id="../x").status_code, 400)
        self.app.config["VISION_RECOGNIZER"] = GeminiRecognizer(api_key="k", transport=fake_transport("garbage"))
        self.assertEqual(self.post().status_code, 502)

    def test_no_key_is_503(self):
        old = {k: os.environ.pop(k, None) for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY")}
        try:
            self.app.config.pop("VISION_RECOGNIZER", None)
            self.assertEqual(self.post().status_code, 503)
        finally:
            for k, v in old.items():
                if v:
                    os.environ[k] = v


class CliTests(unittest.TestCase):
    def setUp(self):
        _isolate_env(self)

    def test_unsupported_and_missing_key(self):
        import contextlib
        err = io.StringIO()
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "notes.txt"
            f.write_text("x")
            with contextlib.redirect_stderr(err):
                self.assertEqual(cli_main([str(f)]), 2)
        self.assertIn("Could not recognize", err.getvalue())

    def test_vocabulary(self):
        self.assertEqual(vocabulary_of(BUILD), ["brick_2x2", "brick_2x4", "plate_4x8"])


if __name__ == "__main__":
    unittest.main()
