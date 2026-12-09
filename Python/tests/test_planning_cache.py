import copy
import time
import unittest
from unittest import mock
from jarvis_vision import photo_guide as pg
from jarvis_vision.designer import DesignResult
from jarvis_vision.gemini import GeminiRecognizer
from jarvis_vision.perception import InventoryItem

class PlanningCacheTests(unittest.TestCase):
    def setUp(self):
        pg._plan_cache.clear()
        self.addCleanup(pg._plan_cache.clear)
        self.client=GeminiRecognizer(api_key="test")
        self.items=[InventoryItem("plate", {"color":"white"}, 1, .9)]
        self.images=[(b"parts", "image/jpeg"),(b"target", "image/jpeg")]
        self.result=DesignResult(options=[{"scope":"original_guide","build":{"meta":{}}}])

    def test_identical_checked_plan_is_reused_and_not_mutated_by_the_caller(self):
        with mock.patch.object(pg,"_generate_photo_guide",return_value=self.result) as generate:
            first=pg.generate_photo_guide(self.items,self.client,self.images,"build")
            first.options[0]["build"]["meta"]["changed"]=True
            second=pg.generate_photo_guide(self.items,self.client,self.images,"build")
            self.assertEqual(generate.call_count,1)
            self.assertNotIn("changed",second.options[0]["build"]["meta"])

    def test_changed_goal_photos_and_user_facts_invalidate_cache(self):
        with mock.patch.object(pg,"_generate_photo_guide",return_value=self.result) as generate, mock.patch("jarvis_vision.project_facts.load_project_facts",return_value=[]) as facts:
            pg.generate_photo_guide(self.items,self.client,self.images,"build")
            pg.generate_photo_guide(self.items,self.client,self.images,"different goal")
            pg.generate_photo_guide(self.items,self.client,[(b"other parts","image/jpeg"),self.images[1]],"build")
            facts.return_value=["This part belongs on top."]
            pg.generate_photo_guide(self.items,self.client,self.images,"build")
            self.assertEqual(generate.call_count,4)

    def test_disputed_guide_is_never_cached(self):
        self.result.options[0]["scope"]="reviewable_draft"
        with mock.patch.object(pg,"_generate_photo_guide",return_value=self.result) as generate:
            for _ in range(2):pg.generate_photo_guide(self.items,self.client,self.images)
            self.assertEqual(generate.call_count,2)
