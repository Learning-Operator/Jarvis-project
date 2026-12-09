"""Regression coverage for the browser's merged navigation, audio and animation contracts."""
import io,json,math,struct,wave,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from flask import Flask
from jarvis_loop import api
from jarvis_loop.plan import ScriptedJudge,load_plan
from jarvis_vision.gemini import GeminiRecognizer
from jarvis_audio import speech
ROOT=Path(__file__).resolve().parents[1]

class LiveRegressionTests(unittest.TestCase):
    def setUp(self):
        self.plan=load_plan(str(ROOT/'examples/instructions/paper_airplane.json'))
        self.sessions=mock.patch.dict(api._sessions,{},clear=True);self.sessions.start();self.addCleanup(self.sessions.stop)
        app=Flask(__name__);app.register_blueprint(api.loop_bp);self.client=app.test_client()
        with mock.patch.object(api,'background_judging',True):
            self.session=api.Session(self.plan,ScriptedJudge(),None,None)
        api._sessions[self.session.id]=self.session
        self.session.engine.start(0)
    def post(self,path,data):return self.client.post(f'/api/loop/sessions/{self.session.id}/{path}',json=data).get_json()
    def test_manual_next_commits_while_paused_without_audio_ack_and_is_idempotent(self):
        self.session.paused=True
        result=self.post('confirm',{'from_step':1})
        self.assertEqual(result['state']['step'],2)
        self.assertFalse(result['state']['paused'])
        self.assertTrue(result['navigation']['applied'])
        repeated=self.post('confirm',{'from_step':1})
        self.assertEqual(repeated['state']['step'],2)
        self.assertEqual(repeated['navigation']['reason'],'stale_step')
    def test_back_navigation_resets_step_checks(self):
        self.post('confirm',{'from_step':1})
        result=self.post('navigate',{'step_action':'back','from_step':2})
        self.assertEqual(result['state']['step'],1)
        self.assertFalse(result['state']['completion']['pending'])
    def test_unverified_model_next_does_not_advance(self):
        nav=api._request_step_action(self.session,{'step_action':'next','from_step':1,'basis':'verified'},'Is this good?',1)
        self.assertFalse(nav.get('applied',False))
        self.assertEqual(self.session.pipeline.step,1)
    def test_quiet_is_retained_across_navigation(self):
        self.session.quiet_mode=True
        result=self.post('confirm',{'from_step':1})
        self.assertTrue(result['state']['quiet_mode'])
        self.assertEqual(result['state']['step'],2)
    def test_workspace_pause_does_not_replace_an_explicit_pause(self):
        self.post('pace',{'action':'pause','reason':'user'})
        result=self.post('pace',{'action':'pause','reason':'workspace'})
        self.assertEqual(result['state']['pause_reason'],'user')
    def test_every_step_animation_is_retained_and_uses_prior_geometry(self):
        self.session.geometry_steps={s.index:{'status':'queued'} for s in self.plan.steps}
        def generate(plan,backend,index,previous_reference=None):
            if index>1:self.assertEqual(previous_reference['reference_step'],index-1)
            return SimpleNamespace(meta={'reference_build':{'reference_step':index,'domain':'objects3d','animation':{'motions':[]},'geometry_states':[{'step':index,'parts':[]}]}})
        with mock.patch('jarvis_instructions.spatial.reference_for_step',side_effect=generate) as generated, mock.patch.dict(api._geometry_cache,{},clear=True):
            api._build_all_references(self.session,SimpleNamespace(name='test'))
            self.assertEqual(generated.call_count,len(self.plan.steps))
        self.session.pipeline.step=3
        result=self.client.get(f'/api/loop/sessions/{self.session.id}/reference-model').get_json()
        self.assertEqual(result['reference_build']['reference_step'],3)
        self.assertEqual(result['ready_steps'],list(range(1,len(self.plan.steps)+1)))
    def test_no_animation_before_guidance_starts(self):
        self.session.engine._started=False
        with mock.patch('jarvis_instructions.geometry_backend.make_geometry_backend') as factory:
            result=self.post('reference-model',{})
            self.assertEqual(result['status'],'waiting_for_guidance');factory.assert_not_called()

    def test_conversation_uses_detailed_fresh_camera_and_expires_stale_views(self):
        import numpy as np
        self.session.latest_frame = np.zeros((900, 1600, 3), dtype=np.uint8)
        self.session.latest_frame_at = api.clock()
        with mock.patch('jarvis_loop.plan.encode_frame', return_value=(b'photo', 'image/jpeg')) as encode:
            _, context, _, image = api._conversation_snapshot(self.session)
        self.assertEqual(image, (b'photo', 'image/jpeg'))
        self.assertEqual(encode.call_args.kwargs['max_side'], 1600)
        self.assertIn('not the user', context)
        self.session.latest_frame_at = api.clock() - 4
        self.assertIsNone(api._conversation_snapshot(self.session)[3])

    def test_disputed_visual_claim_does_not_recycle_assistant_guesses(self):
        prompt = speech.build_reply_prompt('No, take a close look', None, history=[
            {'role': 'model', 'text': 'The beige end points toward your chest.'},
            {'role': 'user', 'text': 'I am holding the chassis.'}])
        self.assertNotIn('The beige end points toward your chest.', prompt)
        self.assertIn('I am holding the chassis.', prompt)
        self.assertIn('Re-identify', prompt)

    def test_spoken_question_carries_its_own_camera_image(self):
        import cv2, numpy as np
        captured = {}
        def stream(client, data, context, history, image, **kwargs):
            captured['image'] = image
            yield {'type': 'relevance', 'decision': 'background'}
        photo = cv2.imencode('.jpg', np.full((600, 900, 3), 180, dtype=np.uint8))[1].tobytes()
        with mock.patch.dict('os.environ', {'GEMINI_API_KEY': 'test'}), \
             mock.patch.object(speech, 'literal_transcript', return_value='Take a close look'), \
             mock.patch.object(speech, 'stream_audio_reply', side_effect=stream):
            response = self.client.post(f'/api/loop/sessions/{self.session.id}/audio?stream=1', data={
                'audio': (io.BytesIO(LiteralAudioTests().wav(.1)), 'speech.wav'),
                'frame': (io.BytesIO(photo), 'current.jpg'), 'turn': '1'})
            self.assertEqual(response.status_code, 200)
            response.get_data()
        self.assertIsNotNone(captured['image'])
        self.assertEqual(self.session.latest_frame.shape[:2], (600, 900))

    def test_spoken_step_announcement_cannot_outrun_server_progress(self):
        self.assertTrue(speech.announces_other_step("We can move to step three now, attaching the green plates.", 1))
        self.assertFalse(speech.announces_other_step("We can move to step three now.", 3))
        self.assertFalse(speech.announces_other_step("The studs are visible now.", 1))

    def test_explicit_start_emits_first_step_once(self):
        with mock.patch.object(api, 'background_judging', True):
            session = api.Session(self.plan, ScriptedJudge(), None, None)
        api._sessions[session.id] = session
        path = f'/api/loop/sessions/{session.id}/start'
        first = self.client.post(path).get_json()
        self.assertTrue(first['state']['guidance_started'])
        self.assertEqual(first['state']['step'], 1)
        self.assertTrue(any(event['kind'] == 'step' for event in first['events']))
        self.assertEqual(self.client.post(path).get_json()['events'], [])

    def test_typed_wake_starts_without_a_conversation_model(self):
        with mock.patch.object(api, 'background_judging', True):
            session = api.Session(self.plan, ScriptedJudge(), None, None)
        api._sessions[session.id] = session
        with mock.patch.object(api, '_converse') as converse:
            response = self.client.post(f'/api/loop/sessions/{session.id}/say', json={'text': "Jarvis, let's start."})
        self.assertTrue(response.get_json()['state']['guidance_started'])
        converse.assert_not_called()

    def test_start_phrase_accepts_natural_variants_but_not_quoted_room_speech(self):
        from jarvis_audio.api import is_start_phrase
        for text in ("OK Jarvis, let's start.", "Jarvis start", "Hey Jarvis, let's get started"):
            self.assertTrue(is_start_phrase(text), text)
        self.assertFalse(is_start_phrase('He said Jarvis start and walked away'))

    def test_verified_advance_is_atomic_without_separate_prepare(self):
        self.session.engine.confirm_step(self.session.now())
        first = self.post('advance', {'step': 1})
        self.assertEqual(first['state']['step'], 2)
        self.assertEqual(self.post('advance', {'step': 1})['state']['step'], 2)

    def test_speech_does_not_erase_recent_partial_confirmation(self):
        self.session.pipeline.completion_count=1
        self.session.pipeline._completion_at=self.session.now()
        result=self.post('interrupt',{'turn':1})
        self.assertTrue(result['ok'])
        self.assertEqual(self.session.pipeline.completion_count,1)
        self.assertIsNone(self.session.pipeline.pending_completion)

    def test_disputed_connection_is_not_automatically_completed_but_manual_confirmation_works(self):
        from jarvis_loop.plan import StepJudgement
        from jarvis_vision.models import Status
        self.session.plan.steps[0].reference=json.dumps({'review_required':True,'review_issues':['Unresolved join']})
        result=StepJudgement(build_id=self.session.pipeline.build.build_id,step=1,status=Status.CORRECT,confidence=.99,
            timestamp=10,method='model',step_action='next',verification_checks=[{'visible':True,'satisfied':True,'evidence':'matches'}])
        self.assertIsNone(self.session.pipeline._publish(result))
        self.assertEqual(self.session.pipeline.step,1)
        self.assertIsNone(self.session.pipeline.pending_completion)
        self.assertEqual(self.session.pipeline.last_judgement.reason,'plan_step_needs_review')
        self.assertEqual(self.post('confirm',{'from_step':1})['state']['step'],2)

class LiteralAudioTests(unittest.TestCase):
    def wav(self,amplitude=0):
        out=io.BytesIO()
        with wave.open(out,'wb') as f:
            f.setnchannels(1);f.setsampwidth(2);f.setframerate(16000)
            f.writeframes(b''.join(struct.pack('<h',int(amplitude*32767*math.sin(i*.2))) for i in range(16000)))
        return out.getvalue()
    def test_silence_never_reaches_transcription_model(self):
        client=mock.Mock()
        self.assertEqual(speech.literal_transcript(client,self.wav()),'');client._post.assert_not_called()
    def test_recognized_words_survive_a_response_provider_failure(self):
        from jarvis_loop import api
        from jarvis_vision.gemini import GeminiError
        from flask import Flask
        from pathlib import Path
        plan=load_plan(str(Path(__file__).resolve().parents[1]/"examples/instructions/paper_airplane.json"))
        with mock.patch.object(api,"background_judging",False):session=api.Session(plan,None,None,None)
        session.engine.start(0)
        app=Flask(__name__);app.register_blueprint(api.loop_bp)
        words="Can you check the paper?"
        def failed_reply(*args,**kwargs):
            yield {"type":"relevance","decision":"relevant"}
            yield {"type":"transcript","text":words}
            raise GeminiError("credits depleted",402)
        with mock.patch.dict(api._sessions,{session.id:session},clear=True), mock.patch.dict("os.environ",{"GEMINI_API_KEY":"test"}), \
             mock.patch.object(speech,"literal_transcript",return_value=words),mock.patch.object(speech,"stream_audio_reply",side_effect=failed_reply):
            response=app.test_client().post(f"/api/loop/sessions/{session.id}/audio?stream=1",data={"audio":(io.BytesIO(self.wav(.1)),"speech.wav"),"turn":"1"})
            packets=[json.loads(line) for line in response.data.decode().splitlines()]
        progress=[p for p in packets if p["type"]=="progress"]
        self.assertTrue(any(event.get("kind")=="user" and event.get("text")==words for packet in progress for event in packet["events"]))
        self.assertEqual(sum(role=="user" and text==words for role,text in session.engine.history),1)
        self.assertTrue(any(p["type"]=="error" and "credits" in p["error"] for p in packets))

    def test_verified_transcript_cannot_be_replaced_by_reply_model(self):
        text='ACTION: {"step_action":"stay"}\nThe crease is visible.'
        response=('data: '+json.dumps({'candidates':[{'content':{'parts':[{'text':text}]}}]})+'\n\n').encode()
        with mock.patch('urllib.request.urlopen',return_value=io.BytesIO(response)) as request:
            packets=list(speech.stream_audio_reply(GeminiRecognizer(api_key='test'),self.wav(.1),image=(b'photo','image/jpeg'),verified_transcript='Is this aligned?'))
        self.assertEqual([p['text'] for p in packets if p['type']=='transcript'],['Is this aligned?'])
        body=json.loads(request.call_args.args[0].data)
        inline=[p['inline_data']['mime_type'] for p in body['contents'][0]['parts'] if 'inline_data' in p]
        self.assertEqual(inline,['image/jpeg'])
    def test_microphone_input_is_accepted_without_model_relevance_screening(self):
        text = 'ACTION: {"step_action":"stay"}\nOkay.'
        response = ('data: '+json.dumps({'candidates':[{'content':{'parts':[{'text':text}]}}]})+'\n\n').encode()
        with mock.patch('urllib.request.urlopen', return_value=io.BytesIO(response)) as request:
            source = speech.stream_audio_reply(GeminiRecognizer(api_key='test'),self.wav(.1),verified_transcript='yeah')
            self.assertEqual(next(source), {'type':'relevance','decision':'relevant'})
            self.assertEqual(next(source), {'type':'transcript','text':'yeah'})
            request.assert_not_called()  # Accepted before the response model is called.
            self.assertTrue(any(packet['type']=='speech' for packet in source))
        prompt=json.loads(request.call_args.args[0].data)['contents'][0]['parts'][0]['text']
        self.assertNotIn('Classify BACKGROUND',prompt)
        self.assertNotIn('FIRST line: TURN:',prompt)

    def test_shush_works_without_model_screening(self):
        with mock.patch('urllib.request.urlopen') as request:
            packets=list(speech.stream_audio_reply(GeminiRecognizer(api_key='test'),self.wav(.1),verified_transcript='shush'))
        self.assertTrue(any(packet.get('action')=='quiet' for packet in packets))
        request.assert_not_called()
