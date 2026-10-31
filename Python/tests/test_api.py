import unittest

try:
    from flask import Flask
    from jarvis_vision.api import vision_bp
except ImportError:  # flask not installed
    Flask = None

RED = {"piece_type": "brick_2x4", "color": "red", "x": 0, "y": 0, "layer": 0, "rotation": 0, "confidence": 0.95}


@unittest.skipIf(Flask is None, "flask not installed")
class ApiTests(unittest.TestCase):
    def setUp(self):
        app = Flask(__name__)
        app.register_blueprint(vision_bp)
        self.client = app.test_client()

    def post(self, body):
        return self.client.post("/api/vision/verify", json=body)

    def test_correct_step(self):
        r = self.post({"build_id": "tiny_tower", "step": 1, "scene": {"timestamp": 0, "pieces": [RED]}})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.get_json()["status"], "correct")

    def test_incorrect_step_returns_typed_error(self):
        wrong = dict(RED, color="green")
        r = self.post({"build_id": "tiny_tower", "step": 1, "scene": {"timestamp": 0, "pieces": [wrong]}})
        body = r.get_json()
        self.assertEqual(body["status"], "incorrect")
        self.assertEqual(body["errors"][0]["error_type"], "wrong_attribute")

    def test_bad_requests(self):
        scene = {"timestamp": 0, "pieces": []}
        cases = [
            ({"build_id": "../etc/passwd", "step": 1, "scene": scene}, 400),
            ({"build_id": "does_not_exist", "step": 1, "scene": scene}, 404),
            ({"build_id": "tiny_tower", "step": 99, "scene": scene}, 400),
            ({"build_id": "tiny_tower", "step": 1}, 400),
            ({"step": 1, "scene": scene}, 400),
            ({"build_id": "tiny_tower", "step": "x", "scene": scene}, 400),
            ({"build_id": "tiny_tower", "step": 1, "scene": {"pieces": [{"color": "red"}]}}, 400),
        ]
        for body, code in cases:
            with self.subTest(body=body):
                self.assertEqual(self.post(body).status_code, code)
        self.assertEqual(self.client.post("/api/vision/verify", data="nope").status_code, 400)


if __name__ == "__main__":
    unittest.main()
