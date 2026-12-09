import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from jarvis_loop import api
from jarvis_loop.plan import load_plan,PlanPipeline
from jarvis_loop.step_scope import setup_step,guard_step_scope
from jarvis_vision.photo_guide import build_guide

class StepScopeTests(unittest.TestCase):
    def setUp(self):
        self.plan=load_plan(str(Path(__file__).resolve().parents[1]/"examples/instructions/paper_airplane.json"))
        self.plan.steps[0].instruction="Place the cockpit flat, with controls up."
        self.plan.steps[0].reference=json.dumps({"action_type":"setup","uses":[]})
        with mock.patch.object(api,"background_judging",False):self.session=api.Session(self.plan,None,None,None)

    def test_live_context_does_not_supply_future_recipe_or_old_assistant_geometry(self):
        self.plan.meta["visual_context"]=[{"id":"a"*64}]
        self.session.engine.history.extend([("jarvis","Now join the next module."),("user","Is this right?")])
        _,context,history,_=api._conversation_snapshot(self.session)
        self.assertNotIn(self.plan.steps[1].instruction,context)
        self.assertIn("LIVE ACTION SCOPE",context)
        self.assertEqual([item["role"] for item in history],["user"])

    def test_setup_cannot_give_joining_instructions_or_judge_a_later_gap(self):
        for words in ("Now put the gray rails on top of the white ones.","The front rails aren't snapped down yet. Press them together.","There's still a clear gap."):
            self.assertEqual(guard_step_scope(self.plan,1,words),self.plan.steps[0].instruction)
        self.assertEqual(guard_step_scope(self.plan,1,"The round tile marks the front section."),"The round tile marks the front section.")

    def test_setup_allows_identifying_a_held_preassembled_piece(self):
        words = "You're holding a black chassis with wheels attached underneath."
        self.assertEqual(guard_step_scope(self.plan, 1, words), words)
        words = "That is the white plate, with studs on top of its flat base."
        self.assertEqual(guard_step_scope(self.plan, 1, words), words)
        words = "That is the white plate. Now attach it on top of the chassis."
        self.assertEqual(guard_step_scope(self.plan, 1, words), self.plan.steps[0].instruction)

    def test_visible_setup_can_finish_without_connection_only_confidence_rules(self):
        pipe=PlanPipeline(self.plan,None,defer_advance=True,completion_confirmations=2)
        verdict={"state":"done","confidence":.9,"step_action":"next","seen":"Cockpit is flat with controls up",
            "checks":[{"feature":"cockpit flat","visible":True,"satisfied":True,"evidence":"Base rests on the table"}]}
        pipe._publish(pipe._to_result(verdict,2))
        self.assertIsNotNone(pipe.pending_completion)
        self.assertEqual(pipe.step,1) # existing transition still controls committing the next step
        self.assertTrue(pipe.begin_transition(2))
        pipe.advance_pending(2)
        self.assertEqual(pipe.step,2)

    def test_hidden_setup_condition_does_not_complete(self):
        pipe=PlanPipeline(self.plan,None,defer_advance=True)
        verdict={"state":"done","confidence":.99,"checks":[{"feature":"cockpit","visible":False,"satisfied":True,"evidence":"hidden"}]}
        pipe._publish(pipe._to_result(verdict,2))
        self.assertIsNone(pipe.pending_completion)

    def test_speaking_alone_does_not_discard_a_valid_result(self):
        self.session.user_turn_until=api.clock()+45
        self.session.engine.on_judgement=mock.Mock()
        job=SimpleNamespace(kind="judge",step=1,settle_id=0)
        self.session._deliver(job,{"state":"done"},None)
        self.session.engine.on_judgement.assert_called_once()

    def test_changed_workspace_still_discards_a_result_during_speech(self):
        self.session.user_turn_until=api.clock()+45
        self.session.pipeline.collector=SimpleNamespace(selected_is_current=lambda frame:False,stale_results=0,invalidate=mock.Mock())
        self.session.engine.on_judgement=mock.Mock()
        self.session._deliver(SimpleNamespace(kind="judge",step=1,settle_id=0),{"state":"done"},None)
        self.session.engine.on_judgement.assert_not_called()
        self.assertEqual(self.session.pipeline.collector.stale_results,1)

    def test_confirmed_contact_cannot_be_bypassed_by_reversing_moving_and_anchor(self):
        inventory=[{"source_id":"front","kind":"lego_assembly","count":1,"attributes":{"user_connection":{"vertical_relation":"above","anchor_surface_contains":"white"}}},
            {"source_id":"body","kind":"lego_assembly","count":1,"attributes":{}}]
        connection={"moving_source_id":"body","anchor_source_id":"front","moving_surface":"white rails","anchor_surface":"gray rail sockets",
            "vertical_relation":"above","target_placement":"body next to front","evidence":"visible rails"}
        draft={"name":"Join modules","steps":[{"instruction":"Join the modules.","expected_result":"Gray rails over white rails.","action_type":"assembly",
            "connection_basis":"inferred","connection":connection,"introduces":[{"source_id":"front","count":1},{"source_id":"body","count":1}],"uses":["front","body"]}]}
        with self.assertRaisesRegex(ValueError,"over/under"):build_guide(draft,inventory)
        connection["vertical_relation"]="below"
        build,_=build_guide(draft,inventory)
        self.assertEqual(len(build.steps),1)
