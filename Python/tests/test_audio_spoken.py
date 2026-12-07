import unittest
from jarvis_audio import spoken as s


class Templates(unittest.TestCase):
    def test_wire_example(self):
        self.assertEqual(s.move("wire", "left", 1, "hole"), "Move that wire one hole to the left.")

    def test_plural_and_direction(self):
        self.assertEqual(s.move("brick", "up", 3, "studs"), "Move that brick three studs up.")
        self.assertEqual(s.move("wire", "right", 2, "hole"), "Move that wire two holes to the right.")

    def test_bad_direction(self):
        with self.assertRaises(ValueError):
            s.move("wire", "sideways")

    def test_others(self):
        self.assertEqual(s.remove("resistor"), "Take that resistor off.")
        self.assertEqual(s.rotate("brick", 90), "Turn that brick a quarter turn clockwise.")
        self.assertEqual(s.swap("color", "red one"), "That's the wrong color. Use the red one.")
        self.assertEqual(s.add("wire", "next to it"), "Add a wire next to it.")


class Speakable(unittest.TestCase):
    def test_markdown_and_numbers(self):
        self.assertEqual(s.speakable("**Use** the 2x4 `brick`"), "Use the two by four brick")
        self.assertIn("50 percent", s.speakable("50% done"))

    def test_links_keep_text(self):
        self.assertEqual(s.speakable("see [the guide](http://x.y)"), "see the guide")


class Shorten(unittest.TestCase):
    def test_first_sentence_only(self):
        self.assertEqual(s.shorten("Put it on the left. Then press down firmly."), "Put it on the left.")

    def test_filler_dropped(self):
        self.assertEqual(s.shorten("Please just move the wire left"), "Move the wire left.")

    def test_caps_length(self):
        out = s.shorten(" ".join(["word"] * 40))
        self.assertLessEqual(len(out.split()), s.MAX_WORDS)
        self.assertTrue(out.endswith("."))

    def test_empty(self):
        self.assertEqual(s.shorten("   "), "")


class FromFix(unittest.TestCase):
    def test_parses_move(self):
        self.assertEqual(s.from_fix("Move the wire one hole to the left"),
                         "Move that wire one hole to the left.")
        self.assertEqual(s.from_fix("move the red wire 2 holes right"),
                         "Move that red wire two holes to the right.")

    def test_falls_back_to_shorten(self):
        self.assertEqual(s.from_fix("Check the orientation of the LED. The long leg is positive."),
                         "Check the orientation of the LED.")

    def test_none(self):
        self.assertEqual(s.from_fix(None), "")


if __name__ == "__main__":
    unittest.main()
