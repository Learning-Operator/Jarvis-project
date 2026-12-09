import copy
import json
import unittest
import numpy as np
from types import SimpleNamespace
from jarvis_loop.placement_evidence import observer_prompt,audit_placement,observed_joint
from jarvis_loop.collection import FrameCollector

class PlacementEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.rows=[{"source_id":"a","kind":"lego_assembly","attributes":{"description":"front bumper with round tile","user_connection":{"vertical_relation":"above"}}},
                   {"source_id":"b","kind":"lego_assembly","attributes":{"description":"cockpit with red controls"}}]
        self.connection=("a","b",self.rows)
        self.observation={"objects":[{"source_id":s,"visible":True,"box":[.1,.1,.8,.8],"landmarks":["round tile","wheel arch"],"confidence":.96} for s in ("a","b")],
            "joint":{"a":"a","b":"b","box":[.3,.3,.4,.4],"mating_faces_visible":True,"contact":"engaged",
            "a_surface":"gray rail underside","b_surface":"white plate studs","depth_relation":"a_above_b","evidence":"seated rail overlap at the seam"}}

    def test_observer_is_not_given_expected_placement_or_guessed_role(self):
        prompt=observer_prompt(self.rows)
        identity_data=json.loads(prompt.split("Known appearance identities: ")[1])
        self.assertNotIn("user_connection",identity_data[0]["attributes"])
        self.assertNotIn("bumper",identity_data[0]["attributes"]["description"])
        self.assertNotIn("front",identity_data[0]["attributes"]["description"])
        self.assertEqual(self.rows[0]["attributes"]["description"],"front bumper with round tile")

    def test_visible_contact_vetoes_claimed_gap_without_promoting_completion(self):
        verdict={"state":"mistake","problem":"There is still a gap","fix":"Push the rails together","step_action":"stay"}
        result=audit_placement(verdict,self.observation,self.connection)
        self.assertEqual(result["state"],"unclear")
        self.assertIsNone(result["fix"])
        self.assertEqual(result["step_action"],"stay")

    def test_hidden_engagement_cannot_complete_a_step(self):
        self.observation["joint"]["mating_faces_visible"]=False
        result=audit_placement({"state":"done","step_action":"next"},self.observation,self.connection)
        self.assertEqual(result["state"],"unclear")
        self.assertEqual(result["step_action"],"stay")

    def test_2d_overlap_cannot_certify_contact(self):
        self.observation["joint"]["contact"]="unknown"
        result=audit_placement({"state":"done"},self.observation,self.connection)
        self.assertEqual(result["state"],"unclear")

    def test_separation_does_not_authorize_unrelated_rotation_or_wrong_end_claim(self):
        self.observation["joint"]["contact"]="separated"
        result=audit_placement({"state":"mistake","fix":"Flip the front section over"},self.observation,self.connection)
        self.assertEqual(result["state"],"unclear")

    def test_supported_completion_still_requires_the_normal_verifier(self):
        result=audit_placement({"state":"done","step_action":"next"},self.observation,self.connection)
        self.assertEqual(result["state"],"done")
        self.assertIn("placement_observation",result)
        self.observation["objects"][0]["box"]=[0,0,float("nan"),1]
        self.assertIsNone(observed_joint(self.observation,"a","b"))

    def test_latest_pose_is_compared_even_when_collection_paused_during_speech(self):
        collector=FrameCollector(None)
        first=np.zeros((180,240,3),dtype=np.uint8)
        first[30:100,30:100]=[20,180,240]
        collector.last_image=first.copy()
        self.assertTrue(collector.selected_is_current(first.copy()))
        changed=first.copy();changed[30:100,30:100]=0;changed[60:130,110:180]=[20,180,240]
        self.assertFalse(collector.selected_is_current(changed))

    def test_speech_cannot_claim_a_gap_without_current_contact_evidence(self):
        from jarvis_loop.placement_evidence import guard_placement_reply
        step=SimpleNamespace(reference=json.dumps({"uses":self.rows,"connection":{"moving_source_id":"a","anchor_source_id":"b"}}))
        session=SimpleNamespace(plan=SimpleNamespace(steps=[step],meta={"visual_context":[{"id":"photo"}]}),
            pipeline=SimpleNamespace(step=1,last_judgement=None,collector=None),latest_frame=None,conversation_turn=1)
        reply=guard_placement_reply(session,"They are not fully connected. Detach it.")
        self.assertIn("Keep the parts where they are",reply)
        self.assertEqual(guard_placement_reply(session,"There is still a gap."),"")
        self.assertEqual(guard_placement_reply(session,"The round tile identifies the front module."),"The round tile identifies the front module.")

    def test_negative_destination_is_not_mistaken_for_a_failed_existing_joint(self):
        from jarvis_loop.placement_evidence import guard_placement_reply
        step=SimpleNamespace(reference=json.dumps({"uses":self.rows,"connection":{"moving_source_id":"a","anchor_source_id":"b"}}))
        session=SimpleNamespace(plan=SimpleNamespace(steps=[step],meta={"visual_context":[{"id":"photo"}]}),
            pipeline=SimpleNamespace(step=1,last_judgement=None,collector=None),latest_frame=None,conversation_turn=1)
        text="Attach it beside the blue piece, not on top of that piece."
        self.assertEqual(guard_placement_reply(session,text),text)

    def test_reversed_pair_order_preserves_contact_and_inverts_depth(self):
        joint=self.observation["joint"]
        joint.update(a="b",b="a",a_surface="white plate studs",b_surface="gray rail underside",depth_relation="a_below_b")
        normalized=observed_joint(self.observation,"a","b")
        self.assertEqual(normalized["depth_relation"],"a_above_b")
        self.assertEqual(normalized["a_surface"],"gray rail underside")
        self.assertEqual(normalized["contact"],"engaged")
