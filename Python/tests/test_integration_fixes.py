"""Regression checks for browser calibration, planning context, and delayed vision replies."""
import json
from pathlib import Path
import unittest
from unittest import mock

from flask import Flask
from jarvis_instructions.backends import ScriptedBackend
from jarvis_instructions.context import PlanningContext
from jarvis_instructions.generator import generate_instructions
from jarvis_instructions import api as instructions_api
from jarvis_loop import api as loop_api
from jarvis_loop.background import Job
from jarvis_loop.plan import PlanPipeline, ScriptedJudge, load_plan
from jarvis_circuit import load_circuit, to_task_instructions

ROOT = Path(__file__).resolve().parent.parent


class IntegrationFixes(unittest.TestCase):
    def test_delayed_confirmation_cannot_override_newer_board_state(self):
        pipeline = PlanPipeline(load_plan(str(ROOT / 'examples/instructions/paper_airplane.json')), ScriptedJudge())
        pipeline._settle_id = pipeline._last_fast_settle = 2
        job = Job('confirm', 1, 1, 0, 0, lambda: {}, fast_status='incorrect')
        self.assertIsNone(pipeline.accept(job, {'state': 'done', 'confidence': .99}, 2))
        self.assertEqual(pipeline.step, 1)

    def test_context_reaches_model_and_bad_context_is_rejected(self):
        plan = json.loads((ROOT / 'examples/instructions/paper_airplane.json').read_text())
        backend = ScriptedBackend([json.dumps(plan)])
        generate_instructions('Fold a paper plane', backend, context=PlanningContext(constraints=['Use A4 paper']))
        self.assertIn('Use A4 paper', backend.calls[0][1]['content'])
        with self.assertRaises(ValueError):
            PlanningContext.from_dict({'completed_steps': 'one'})

    def test_http_context_reaches_generator(self):
        app = Flask(__name__)
        app.register_blueprint(instructions_api.instructions_bp)
        example = (ROOT / 'examples/instructions/paper_airplane.json').read_text()
        backend = ScriptedBackend([example])
        with mock.patch.object(instructions_api, 'backend_factory', return_value=backend):
            response = app.test_client().post('/api/instructions/generate', json={
                'prompt': 'Fold a paper plane', 'context': {'constraints': ['Use A4 paper']}})
        self.assertEqual(response.status_code, 200)
        self.assertIn('Use A4 paper', backend.calls[0][1]['content'])

    def test_browser_can_enable_and_remove_board_calibration(self):
        plan = to_task_instructions(load_circuit(ROOT / 'examples/circuits/blink_led.json'))
        app = Flask(__name__)
        app.register_blueprint(loop_api.loop_bp)
        with mock.patch.object(loop_api, 'judge_factory', return_value=ScriptedJudge()), \
             mock.patch.object(loop_api, 'advisor_factory', return_value=None), \
             mock.patch.dict(loop_api._sessions, {}, clear=True):
            client = app.test_client()
            created = client.post('/api/loop/sessions', json={'plan': plan.to_dict()})
            self.assertEqual(created.status_code, 201)
            sid = created.get_json()['id']
            response = client.post(f'/api/loop/sessions/{sid}/board', json={'board': {
                'corners': [[100, 100], [1100, 100], [1100, 450], [100, 450]],
                'image_size': [1280, 720], 'board': 'breadboard_half'}})
            self.assertEqual(response.status_code, 200)
            self.assertTrue(response.get_json()['state']['fast'])
            response = client.post(f'/api/loop/sessions/{sid}/board', json={'board': None})
            self.assertFalse(response.get_json()['state']['fast'])


class SmartCaptureTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        from jarvis_loop.collection import FrameCollector
        from jarvis_vision.preprocess import FrameGate
        self.frame = np.random.default_rng(7).integers(20, 220, (180, 320, 3), dtype=np.uint8)
        self.collector = FrameCollector(FrameGate(still_frames=2, min_sharpness=0), interval=5)

    def test_selects_still_frames_and_skips_unchanged_views(self):
        self.assertIsNone(self.collector.select(self.frame, 0, 1))
        self.collector.select(self.frame, .25, 1)
        self.assertIsNotNone(self.collector.select(self.frame, .5, 1))
        self.assertIsNone(self.collector.select(self.frame, 6, 1))
        self.assertEqual(self.collector.reason, 'no_relevant_change')
        self.assertIsNotNone(self.collector.select(self.frame, 7, 2))

    def test_pending_model_keeps_collecting_without_consuming_the_next_view(self):
        for timestamp in (0, .25, .5):
            self.collector.select(self.frame, timestamp, 1, allow_select=False)
        self.assertEqual(self.collector.selected, 0)
        self.assertIsNotNone(self.collector.select(self.frame, 1, 1))
        self.assertEqual(self.collector.selected, 1)

    def test_two_views_reach_the_vision_model(self):
        from jarvis_vision.gemini import GeminiRecognizer
        from jarvis_loop.plan import GeminiStepJudge
        seen = []
        def transport(url, headers, body):
            seen.append(body)
            return {'candidates': [{'content': {'parts': [{'text': json.dumps({
                'state': 'in_progress', 'confidence': .9, 'seen': 'a new part'})}]}}]}
        client = GeminiRecognizer(api_key='test', transport=transport)
        judge = GeminiStepJudge(client=client)
        plan = load_plan(str(ROOT / 'examples/instructions/paper_airplane.json'))
        judge.judge_sequence(self.frame, self.frame, plan, 1)
        parts = seen[0]['contents'][0]['parts']
        self.assertEqual(sum('inline_data' in part for part in parts), 2)

    def test_small_resistor_placement_is_kept_for_review(self):
        from jarvis_loop.collection import FrameCollector
        from jarvis_loop.synth import SynthBoard
        from jarvis_vision.preprocess import FrameGate
        scene = SynthBoard(seed=7)
        collector = FrameCollector(FrameGate(still_frames=2), interval=1)
        before = scene.frame([])
        for t in (0, .25, .5):
            collector.select(before, t, 1)
        after = scene.frame([{"kind": "resistor", "holes": ["c1", "c5"]}])
        selected = None
        for t in (2, 2.25, 2.5, 2.75):
            selected = collector.select(after, t, 1) if selected is None else selected
        self.assertIsNotNone(selected)
        self.assertEqual(collector.selected, 2)


class ConversationTests(unittest.TestCase):
    def test_audio_and_current_camera_image_share_one_model_request(self):
        import base64
        from jarvis_audio.speech import ask_audio
        from jarvis_vision.gemini import GeminiRecognizer
        seen = []
        def transport(url, headers, body):
            seen.append(body)
            return {'candidates': [{'content': {'parts': [{'text': json.dumps({
                'heard': 'Is this fold right?',
                'reply': 'I can see your folded paper. Open it again so we can check the centre crease.'})}]}}]}
        client = GeminiRecognizer(api_key='test', transport=transport)
        heard, reply = ask_audio(client, b'RIFFfake', image=(b'latest-photo', 'image/jpeg'), conversational=True)
        self.assertEqual(heard, 'Is this fold right?')
        self.assertIn('Open it again', reply)
        inline = [p['inline_data'] for p in seen[0]['contents'][0]['parts'] if 'inline_data' in p]
        self.assertEqual([p['mime_type'] for p in inline], ['audio/wav', 'image/jpeg'])
        self.assertEqual(base64.b64decode(inline[1]['data']), b'latest-photo')

    def test_live_speech_uses_fresh_frame_and_keeps_conversation_history(self):
        import numpy as np
        from jarvis_vision.gemini import GeminiRecognizer
        plan = load_plan(str(ROOT / 'examples/instructions/paper_airplane.json'))
        seen = []
        def transport(url, headers, body):
            seen.append(body)
            return {'candidates': [{'content': {'parts': [{'text': json.dumps({'reply':'I see the paper. Unfold it to check the crease.','step_action':'stay','basis':'none','from_step':1})}]}}]}
        model = GeminiRecognizer(api_key='test', transport=transport)
        app = Flask(__name__)
        app.register_blueprint(loop_api.loop_bp)
        session = loop_api.Session(plan, ScriptedJudge(), None, None)
        session.latest_frame = np.full((80, 120, 3), 200, dtype=np.uint8)
        session.latest_frame_at = loop_api.clock()
        session.engine.start(0)
        with mock.patch.dict(loop_api._sessions, {session.id: session}, clear=True), \
             mock.patch.dict('os.environ', {'GEMINI_API_KEY': 'test'}), \
             mock.patch('jarvis_vision.llm_guidance.make_client', return_value=model), \
             mock.patch.object(loop_api, 'background_judging', True):
            response = app.test_client().post(f'/api/loop/sessions/{session.id}/say', json={'text': 'Is the crease visible?'})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()['text'], 'Is the crease visible?')
        parts = seen[0]['contents'][0]['parts']
        self.assertTrue(any('inline_data' in p for p in parts))
        self.assertIn('unfold', parts[0]['text'].lower())
        self.assertEqual(session.engine.history[-1][1], 'I see the paper. Unfold it to check the crease.')

    def test_unclear_view_has_specific_hint_and_no_repeating_idle_speech(self):
        from jarvis_loop.plan import parse_judgement
        from jarvis_loop.engine import LoopEngine
        from jarvis_vision.models import Status
        from types import SimpleNamespace
        hint = 'Tilt the camera down toward the paper on your desk.'
        self.assertEqual(parse_judgement(json.dumps({'state': 'unclear', 'confidence': .9,
            'seen': 'A person at a desk', 'view_hint': hint}))['view_hint'], hint)
        plan = load_plan(str(ROOT / 'examples/instructions/paper_airplane.json'))
        engine = LoopEngine(PlanPipeline(plan, ScriptedJudge()), None, idle_after=1)
        engine.start(0)
        engine.last_result = SimpleNamespace(status=Status.UNCERTAIN)
        self.assertEqual(engine.tick(60), [])


class HandheldCaptureTests(unittest.TestCase):
    def test_continuous_hand_motion_does_not_starve_visual_checks(self):
        import numpy as np
        from jarvis_loop.collection import FrameCollector
        from jarvis_vision.preprocess import FrameGate
        collector = FrameCollector(FrameGate(still_frames=2), interval=3)
        rng = np.random.default_rng(44)
        selected = []
        for t in range(10):
            frame = rng.integers(10, 240, (180, 320, 3), dtype=np.uint8)
            if collector.select(frame, t, 1) is not None:
                selected.append(t)
        self.assertEqual(selected, [8])
        self.assertEqual(collector.selected, 1)


class AutomaticProgressTests(unittest.TestCase):
    def test_camera_motion_while_model_thinks_does_not_discard_completed_step(self):
        import numpy as np
        from types import SimpleNamespace
        from jarvis_loop.collection import FrameCollector
        from jarvis_vision.preprocess import FrameGate
        from jarvis_loop.engine import LoopEngine
        jobs = []
        plan = load_plan(str(ROOT / 'examples/instructions/paper_airplane.json'))
        collector = FrameCollector(FrameGate(still_frames=2, min_sharpness=0), interval=3)
        pipeline = PlanPipeline(plan, ScriptedJudge(), collector=collector,
                                runner=SimpleNamespace(submit=jobs.append))
        engine = LoopEngine(pipeline, None)
        engine.start(0)
        rng = np.random.default_rng(52)
        frame = rng.integers(0, 240, (180, 320, 3), dtype=np.uint8)
        for t in (0, .25, .5):
            engine.on_frame(frame, t)
        self.assertEqual(len(jobs), 1)
        # Hands/camera continue moving during the cloud model's round trip.
        for t in (.75, 1, 1.25):
            engine.on_frame(rng.integers(0, 240, frame.shape, dtype=np.uint8), t)
        events = engine.on_judgement(jobs[0], {'state': 'done', 'confidence': .95,
            'seen': 'The paper is open and its centre crease is visible.'}, None, 2)
        self.assertEqual(pipeline.step, 2)
        self.assertTrue(any(e.kind == 'step' and e.step == 2 for e in events))
        # The next step still needs its own checked result; the old one cannot skip it.
        engine.on_judgement(jobs[0], {'state': 'done', 'confidence': .95}, None, 3)
        self.assertEqual(pipeline.step, 2)


class CaptureSchedulingTests(unittest.TestCase):
    def test_new_view_is_not_consumed_before_model_interval_is_ready(self):
        import numpy as np
        from jarvis_loop.collection import FrameCollector
        from jarvis_vision.preprocess import FrameGate
        class Judge:
            name = 'test'
            def judge(self, frame, plan, step):
                return {'state': 'in_progress', 'confidence': .9, 'seen': 'paper'}
        collector = FrameCollector(FrameGate(still_frames=2, min_sharpness=0), interval=1)
        plan = load_plan(str(ROOT / 'examples/instructions/paper_airplane.json'))
        pipeline = PlanPipeline(plan, Judge(), collector=collector, min_interval=4)
        rng = np.random.default_rng(66)
        before = rng.integers(10, 230, (180, 320, 3), dtype=np.uint8)
        for t in (0, .25, .5):
            pipeline.process(before, t)
        self.assertEqual(pipeline.checks, 1)
        after = before.copy()
        after[30:60, 30:60] = 255
        for t in (1, 1.25, 1.5, 2):
            pipeline.process(after, t)
        self.assertEqual(collector.selected, 1)
        pipeline.process(after, 4.5)
        self.assertEqual(pipeline.checks, 2)
        self.assertEqual(collector.selected, 2)
