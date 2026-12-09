import unittest
from jarvis_audio import speech

class ElaborationTests(unittest.TestCase):
    def test_requests_for_detail_work_without_question_punctuation(self):
        for text in ("Could you elaborate for me?", "Elaborate", "Break that down", "I'm confused", "I don't understand", "Be more specific"):
            self.assertTrue(speech._DETAIL.search(text), text)
            self.assertTrue(speech.asks_question(text), text)
            self.assertIsNone(speech.navigation_request(text), text)

    def test_elaboration_prompt_requires_new_explanation_on_same_step(self):
        prompt=speech.build_reply_prompt("Elaborate", "Current step: Attach the tree to the white base.", detail=True)
        self.assertIn("Do not repeat the original instruction", prompt)
        self.assertIn("3 to 6 short", prompt)
        self.assertIn("orientation", prompt)
        self.assertIn("does not confirm completion", prompt)
