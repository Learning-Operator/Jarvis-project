import unittest
from jarvis_vision.photo_guide import object_json


class PhotoGuideJsonTests(unittest.TestCase):
    def test_plain_and_fenced_objects(self):
        for text in ('{"steps":[]}', '```json\n{"steps":[]}\n```'):
            self.assertEqual(object_json(text),{"steps":[]})

    def test_extra_commentary_after_complete_guide(self):
        self.assertEqual(object_json('{"steps":[{"instruction":"Join A to B"}]}\nThis is the proposed guide.'),
                         {"steps":[{"instruction":"Join A to B"}]})

    def test_fences_with_leading_and_trailing_prose(self):
        self.assertEqual(object_json('Here is the guide:\n```json\n{"steps":[]}\n```\nReview the fit.'),{"steps":[]})

    def test_braces_inside_instruction_strings(self):
        self.assertEqual(object_json('{"text":"a } bracket and a { brace"}\nDone.'),
                         {"text":"a } bracket and a { brace"})

    def test_conflicting_documents_are_not_silently_selected(self):
        with self.assertRaises(ValueError):object_json('{"steps":[1]}\n{"steps":[2]}')

    def test_duplicate_identical_document_is_usable(self):
        self.assertEqual(object_json('{"steps":[]}\n{"steps":[]}'),{"steps":[]})

    def test_truncated_or_invalid_outer_object_is_not_salvaged(self):
        for text in ('{"steps":[{"instruction":"Join"}]', '{"steps":broken,"nested":{"valid":true}}', '[]'):
            with self.assertRaises(ValueError):object_json(text)
