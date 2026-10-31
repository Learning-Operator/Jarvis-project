import json
import unittest
from pathlib import Path

from jarvis_vision import (
    BuildSpec, Entity, ErrorType, MonitorPipeline, SceneState, Status, lego_piece, verify,
)
from jarvis_vision.detectors import ReplayDetector
from jarvis_vision.domains import get_domain, rotation_equivalent
from jarvis_vision.eval import evaluate
from jarvis_vision.temporal import StatusDebouncer

ROOT = Path(__file__).resolve().parent.parent


def load_build(name):
    return BuildSpec.from_dict(json.loads((ROOT / "examples/builds" / f"{name}.json").read_text()))


BUILD = load_build("tiny_tower")
LED = load_build("led_circuit")

R = lego_piece("brick_2x4", "red", 0, 0, 0, 0, 0.95)
B = lego_piece("brick_2x4", "blue", 0, 0, 3, 90, 0.95)
Y = lego_piece("brick_2x2", "yellow", 0, 0, 6, 0, 0.95)


def scene(*entities, hand=False, domain="lego"):
    return SceneState(timestamp=0.0, entities=list(entities), hand_present=hand, domain=domain)


class RotationTests(unittest.TestCase):
    def test_symmetry(self):
        self.assertTrue(rotation_equivalent("brick_2x4", 0, 180))
        self.assertFalse(rotation_equivalent("brick_2x4", 0, 90))
        self.assertTrue(rotation_equivalent("brick_2x2", 0, 90))
        self.assertFalse(rotation_equivalent("weird", 0, 180))
        self.assertTrue(rotation_equivalent("brick_2x4", None, 90))  # unconstrained


class VerifyTests(unittest.TestCase):
    def test_correct_and_in_progress(self):
        self.assertEqual(verify(scene(R), BUILD, 1).status, Status.CORRECT)
        r = verify(scene(R), BUILD, 2)
        self.assertEqual(r.status, Status.IN_PROGRESS)
        self.assertEqual(len(r.pending), 1)

    def test_error_types(self):
        cases = {
            ErrorType.WRONG_ORIENTATION: scene(R, lego_piece("brick_2x4", "blue", 0, 0, 3, 0, 0.95)),
            ErrorType.WRONG_ATTRIBUTE: scene(R, lego_piece("brick_2x4", "green", 0, 0, 3, 90, 0.95)),
            ErrorType.WRONG_LOCATION: scene(R, lego_piece("brick_2x4", "blue", 2, 0, 3, 90, 0.95)),
            ErrorType.MISSING_ITEM: scene(B),
            ErrorType.EXTRA_ITEM: scene(R, B, lego_piece("brick_1x2", "green", 4, 4, 0, 0, 0.95)),
            ErrorType.WRONG_KIND: scene(R, lego_piece("brick_2x2", "blue", 0, 0, 3, 0, 0.95)),
        }
        for etype, sc in cases.items():
            with self.subTest(etype=etype):
                r = verify(sc, BUILD, 2)
                self.assertEqual(r.status, Status.INCORRECT)
                self.assertEqual([e.error_type for e in r.errors], [etype])

    def test_wrong_attribute_names_the_attribute(self):
        r = verify(scene(R, lego_piece("brick_2x4", "green", 0, 0, 3, 90, 0.95)), BUILD, 2)
        self.assertEqual(r.errors[0].detail, "color")

    def test_early_item_is_tagged(self):
        r = verify(scene(R, B, Y), BUILD, 2)
        self.assertEqual(r.errors[0].error_type, ErrorType.EXTRA_ITEM)
        self.assertEqual(r.errors[0].detail, "belongs_to_step_3")

    def test_hand_and_low_confidence_are_uncertain(self):
        self.assertEqual(verify(scene(R, hand=True), BUILD, 2).status, Status.UNCERTAIN)
        weak_wrong = lego_piece("brick_2x4", "green", 0, 0, 3, 90, 0.55)
        self.assertEqual(verify(scene(R, weak_wrong), BUILD, 2).status, Status.UNCERTAIN)

    def test_noise_below_min_confidence_ignored(self):
        noise = lego_piece("brick_1x2", "red", 6, 6, 0, 0, 0.2)
        self.assertEqual(verify(scene(R, B, noise), BUILD, 2).status, Status.CORRECT)

    def test_serialization_roundtrip(self):
        r = verify(scene(R, lego_piece("brick_2x4", "green", 0, 0, 3, 90, 0.95)), BUILD, 2)
        d = json.loads(json.dumps(r.to_dict()))
        self.assertEqual(d["status"], "incorrect")
        self.assertEqual(d["domain"], "lego")
        self.assertEqual(d["errors"][0]["error_type"], "wrong_attribute")
        s = SceneState.from_dict(json.loads(json.dumps(scene(R, B).to_dict())))
        self.assertEqual(len(s.entities), 2)
        self.assertEqual(s.entities[0], R)


class GeneralityTests(unittest.TestCase):
    """The core must work for tasks that are not LEGO."""

    def led_scene(self, *entities, hand=False):
        return scene(*entities, hand=hand, domain="generic")

    RES = Entity("resistor", (5, 3), {"value": "220ohm"}, 0)
    LED_OK = Entity("led", (5, 10), {"color": "red", "anode": "left"})

    def test_non_lego_correct_and_in_progress(self):
        self.assertEqual(verify(self.led_scene(self.RES, self.LED_OK), LED, 2).status, Status.CORRECT)
        r = verify(self.led_scene(self.RES), LED, 2)
        self.assertEqual(r.status, Status.IN_PROGRESS)
        self.assertEqual(r.pending[0].kind, "led")

    def test_non_lego_wrong_attribute(self):
        wrong = Entity("resistor", (5, 3), {"value": "1kohm"}, 0)
        r = verify(self.led_scene(wrong, self.LED_OK), LED, 2)
        self.assertEqual(r.status, Status.INCORRECT)
        self.assertEqual(r.errors[0].error_type, ErrorType.WRONG_ATTRIBUTE)
        self.assertEqual(r.errors[0].detail, "value")
        self.assertEqual(r.domain, "generic")

    def test_non_lego_wrong_location_and_missing(self):
        moved = Entity("resistor", (5, 4), {"value": "220ohm"}, 0)
        r = verify(self.led_scene(moved, self.LED_OK), LED, 2)
        self.assertEqual([e.error_type for e in r.errors], [ErrorType.WRONG_LOCATION])
        r = verify(self.led_scene(self.LED_OK), LED, 2)
        self.assertEqual([e.error_type for e in r.errors], [ErrorType.MISSING_ITEM])

    def test_unconstrained_orientation_is_ignored(self):
        tilted = Entity("led", (5, 10), {"color": "red", "anode": "left"}, 123)
        r = verify(self.led_scene(self.RES, tilted), LED, 2)
        self.assertEqual(r.status, Status.CORRECT)

    def test_domain_mismatch_is_rejected(self):
        with self.assertRaises(ValueError):
            verify(scene(R, domain="lego"), LED, 1)

    def test_unknown_domain_is_rejected(self):
        with self.assertRaises(ValueError):
            get_domain("cooking")


class LegacyFormatTests(unittest.TestCase):
    def test_schema_0_1_pieces_are_read_as_lego(self):
        legacy = {"piece_type": "brick_2x4", "color": "blue", "x": 0, "y": 0,
                  "layer": 3, "rotation": 90, "confidence": 0.95}
        self.assertEqual(Entity.from_dict(legacy), B)
        s = SceneState.from_dict({"timestamp": 1, "pieces": [legacy]})
        self.assertEqual(s.domain, "lego")
        self.assertEqual(s.entities, [B])


class DebounceTests(unittest.TestCase):
    def test_needs_consecutive_frames_and_ignores_uncertain(self):
        d = StatusDebouncer(3)
        good = verify(scene(R), BUILD, 1)
        hand = verify(scene(R, hand=True), BUILD, 1)
        self.assertIsNone(d.update(good))
        self.assertIsNone(d.update(hand))   # neutral
        self.assertIsNone(d.update(good))
        self.assertIsNotNone(d.update(good))  # third real sighting publishes
        self.assertIsNone(d.update(good))     # no repeat events

    def test_one_bad_frame_does_not_flip(self):
        d = StatusDebouncer(3)
        good = verify(scene(R), BUILD, 1)
        bad = verify(scene(lego_piece("brick_2x4", "green", 0, 0, 0, 0, 0.95)), BUILD, 1)
        for _ in range(3):
            d.update(good)
        self.assertIsNone(d.update(bad))
        self.assertEqual(d.current.status, Status.CORRECT)


class PipelineTests(unittest.TestCase):
    def test_full_build_with_a_mistake_and_a_fix(self):
        wrong = lego_piece("brick_2x4", "green", 0, 0, 3, 90, 0.95)
        frames = (
            [scene(R)] * 3             # step 1 done
            + [scene(R, wrong)] * 3    # mistake on step 2
            + [scene(R, B)] * 3        # fixed -> step 2 done
            + [scene(R, B, Y)] * 3     # step 3 done
        )
        pipe = MonitorPipeline(ReplayDetector(frames), BUILD)
        events = []
        for i in range(len(frames)):
            e = pipe.process(None, float(i))
            if e:
                events.append((e.step, e.status))
        self.assertEqual(events, [
            (1, Status.CORRECT),
            (2, Status.INCORRECT),
            (2, Status.CORRECT),
            (3, Status.CORRECT),
        ])
        self.assertTrue(pipe.finished)


class EvalTests(unittest.TestCase):
    def test_example_cases(self):
        m = evaluate(ROOT / "examples/eval/cases.jsonl")
        self.assertEqual(m["failures"], [])
        self.assertEqual(m["false_alarm_rate"], 0.0)
        self.assertEqual(m["catch_rate"], 1.0)
        self.assertEqual(m["error_type_match"], 1.0)


class SchemaTests(unittest.TestCase):
    def test_outputs_validate_against_schemas(self):
        try:
            import jsonschema
            from referencing import Registry, Resource
        except ImportError:
            self.skipTest("jsonschema (>=4.18) not installed")
        names = ["scene_state", "build_spec", "verification_result"]
        schemas = {n: json.loads((ROOT / "schemas" / f"{n}.schema.json").read_text()) for n in names}
        registry = Registry().with_resources(
            [(s["$id"], Resource.from_contents(s)) for s in schemas.values()]
        )

        def check(name, instance):
            jsonschema.Draft202012Validator(schemas[name], registry=registry).validate(instance)

        check("build_spec", BUILD.to_dict())
        check("build_spec", LED.to_dict())
        check("scene_state", scene(R, B).to_dict())
        bad = verify(scene(R, lego_piece("brick_2x4", "green", 0, 0, 3, 90, 0.95)), BUILD, 2)
        check("verification_result", bad.to_dict())
        check("verification_result", verify(scene(R), BUILD, 2).to_dict())
        check("verification_result", verify(scene(R, hand=True), BUILD, 2).to_dict())
        wrong = Entity("resistor", (5, 3), {"value": "1kohm"}, 0)
        check("verification_result", verify(scene(wrong, domain="generic"), LED, 1).to_dict())


if __name__ == "__main__":
    unittest.main()
