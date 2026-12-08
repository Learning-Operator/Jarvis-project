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
    def test_verified_transcript_cannot_be_replaced_by_reply_model(self):
        text='TURN: RELEVANT\nHEARD: invented words\nACTION: {"step_action":"stay","from_step":1,"basis":"none"}\nThe crease is visible.'
        response=('data: '+json.dumps({'candidates':[{'content':{'parts':[{'text':text}]}}]})+'\n\n').encode()
        with mock.patch('urllib.request.urlopen',return_value=io.BytesIO(response)) as request:
            packets=list(speech.stream_audio_reply(GeminiRecognizer(api_key='test'),self.wav(.1),image=(b'photo','image/jpeg'),verified_transcript='Is this aligned?'))
        self.assertEqual([p['text'] for p in packets if p['type']=='transcript'],['Is this aligned?'])
        body=json.loads(request.call_args.args[0].data)
        inline=[p['inline_data']['mime_type'] for p in body['contents'][0]['parts'] if 'inline_data' in p]
        self.assertEqual(inline,['image/jpeg'])
    def test_acknowledgements_do_not_generate_answers_or_fake_turns(self):
        with mock.patch('urllib.request.urlopen') as request:
            packets=list(speech.stream_audio_reply(GeminiRecognizer(api_key='test'),self.wav(.1),verified_transcript='yeah'))
        self.assertEqual(packets,[{'type':'relevance','decision':'background'}]);request.assert_not_called()
