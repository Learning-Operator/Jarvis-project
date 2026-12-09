import base64
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import cv2
import numpy as np
from jarvis_vision import visual_context
from jarvis_vision.models import BuildSpec,StepSpec
from jarvis_vision.part_facts import identity_conflicts,guard_reply
from jarvis_vision.photo_guide import build_guide
from jarvis_vision.gemini import GeminiRecognizer
from jarvis_audio.speech import _append_view_images
from jarvis_loop.plan import GeminiStepJudge,load_plan

class VisualGroundingTests(unittest.TestCase):
    def setUp(self):
        temporary=tempfile.TemporaryDirectory();self.addCleanup(temporary.cleanup)
        patch=mock.patch.object(visual_context,'ASSET_DIR',Path(temporary.name));patch.start();self.addCleanup(patch.stop)
        self.images=[(cv2.imencode('.jpg',np.full((30,40,3),v,dtype=np.uint8))[1].tobytes(),'image/jpeg') for v in (90,160)]
        self.assets=visual_context.save_visual_context(self.images)
        self.row={'source_id':'item_1','kind':'plate_1x4','attributes':{'color':'white'},'count':2}
    def test_actual_photos_survive_build_roundtrip_without_base64_in_plan(self):
        build=BuildSpec('test','Test',[StepSpec(1,'Attach',[])],meta={'visual_context':self.assets})
        restored=BuildSpec.from_dict(build.to_dict())
        loaded=visual_context.load_visual_context(restored.meta)
        self.assertEqual([v['data'] for v in loaded],[v[0] for v in self.images])
        self.assertNotIn(base64.b64encode(self.images[0][0]).decode(),json.dumps(build.to_dict()))
        self.assertEqual((visual_context.ASSET_DIR/(self.assets[0]['id']+'.jpg')).stat().st_mode & 0o777,0o600)
    def test_reference_asset_path_traversal_is_ignored(self):
        self.assertEqual(visual_context.load_visual_context({'visual_context':[{'id':'../../private'}]}),[])
    def test_live_model_receives_actual_source_target_and_current_as_distinct_views(self):
        requests=[]
        def transport(url,headers,body):
            requests.append(body)
            return {'candidates':[{'content':{'parts':[{'text':json.dumps({'state':'in_progress','confidence':.9,'seen':'The joint remains open.'})}]}}]}
        plan=load_plan(str(Path(__file__).resolve().parents[1]/'examples/instructions/paper_airplane.json'))
        plan.meta['visual_context']=self.assets
        judge=GeminiStepJudge(client=GeminiRecognizer(api_key='test',transport=transport))
        judge.judge_with_visual_context(np.zeros((60,90,3),dtype=np.uint8),plan,1)
        parts=requests[0]['contents'][0]['parts']
        self.assertEqual(sum('inline_data' in part for part in parts),3)
        labels=[part.get('text','') for part in parts]
        self.assertTrue(any('ORIGINAL WORKSPACE' in label for label in labels))
        self.assertTrue(any('USER TARGET APPEARANCE' in label for label in labels))
        self.assertTrue(any('ACTUAL CURRENT CAMERA' in label for label in labels))
    def test_conversation_preserves_real_reference_labels(self):
        body={'contents':[{'parts':[]}]}
        _append_view_images(body,visual_context.load_visual_context({'visual_context':self.assets}))
        labels=[part.get('text','') for part in body['contents'][0]['parts']]
        self.assertTrue(any('USER TARGET APPEARANCE' in value for value in labels))
        self.assertFalse(any('IDEALIZED' in value for value in labels))
    def test_plate_cannot_become_smooth_tile_in_live_advice(self):
        conflict=identity_conflicts('Replace the white one by four plates with white one by four smooth tiles.',[self.row])
        self.assertTrue(conflict)
        step=StepSpec(1,'Attach white plates.',[],reference=json.dumps({'uses':[self.row]}))
        reply=guard_reply('Grab white 1x4 smooth tiles instead.',step)
        self.assertNotIn('Grab white',reply)
        self.assertIn('white 1x4 plate',reply)
        self.assertNotIn('uncertain',reply)
        self.assertFalse(identity_conflicts('Seat the white 1x4 plates.',[self.row]))
    def test_generic_same_color_family_is_not_bound_to_a_different_sized_piece(self):
        rows=[{"kind":"brick_2x2","attributes":{"color":"gray"},"source_id":"small"},
              {"kind":"plate_2x4","attributes":{"color":"gray"},"source_id":"large"}]
        self.assertFalse(identity_conflicts("The gray plate sits here.",rows))
        self.assertTrue(identity_conflicts("Use a gray 2x2 plate.",[rows[0]]))

    def test_draft_with_invented_piece_family_is_rejected(self):
        inventory=[self.row,{'source_id':'item_2','kind':'lego_assembly','attributes':{},'count':1}]
        draft={'steps':[{'instruction':'Attach white 1x4 smooth tiles.','expected_result':'The white tiles are seated.',
            'action_type':'assembly','connection_basis':'inferred','introduces':[{'source_id':'item_1','count':2},{'source_id':'item_2','count':1}],
            'uses':['item_1','item_2']}]}
        with self.assertRaisesRegex(ValueError,'contradicts the inventory'):build_guide(draft,inventory)

if __name__=='__main__':unittest.main()
