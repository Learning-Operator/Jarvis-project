import json
import unittest
from pathlib import Path

from jarvis_vision import BuildSpec, Entity, StepSpec
from jarvis_vision.designcheck import check_design
from jarvis_vision.geometry import box_of
from jarvis_vision.inventory import need_from_build
from jarvis_vision.perception import InventoryItem

ROOT = Path(__file__).resolve().parent.parent


def part(kind, color, x, y, layer, rot=0):
    return Entity(kind=kind, location=(x, y, layer), attributes={"color": color}, orientation=rot)


def build(*steps):
    return BuildSpec("t", "t", [StepSpec(i + 1, "s", list(adds)) for i, adds in enumerate(steps)])


def codes(rep, severity=None):
    return sorted(i.code for i in rep.issues if severity in (None, i.severity))


class GeometryTests(unittest.TestCase):
    def test_footprint_and_orientation(self):
        b = box_of(part("brick_2x4", "red", 1, 2, 3))
        self.assertEqual((b.dx, b.dy, b.dz, b.z1), (4, 2, 3, 6))
        b90 = box_of(part("brick_2x4", "red", 0, 0, 0, 90))
        self.assertEqual((b90.dx, b90.dy), (2, 4))
        self.assertIsNone(box_of(part("wedge_plate", "red", 0, 0, 0)))


class DesignCheckTests(unittest.TestCase):
    def test_saved_builds_pass(self):
        for name in ("tiny_tower", "stacked_bricks"):
            b = BuildSpec.from_dict(json.loads((ROOT / f"examples/builds/{name}.json").read_text()))
            rep = check_design(b, need_from_build(b))
            self.assertTrue(rep.ok, (name, rep.to_dict()))
            self.assertEqual(rep.issues, [], name)

    def test_floating_part(self):
        rep = check_design(build([part("brick_2x2", "red", 0, 0, 0), part("brick_2x2", "blue", 0, 0, 6)]))
        self.assertEqual(codes(rep, "error"), ["floating"])

    def test_overlap(self):
        rep = check_design(build([part("brick_2x4", "red", 0, 0, 0), part("brick_2x2", "blue", 1, 0, 0)]))
        self.assertIn("overlap", codes(rep, "error"))

    def test_touching_side_by_side_is_fine(self):
        rep = check_design(build([part("brick_2x2", "red", 0, 0, 0), part("brick_2x2", "blue", 2, 0, 0)]))
        self.assertTrue(rep.ok)

    def test_nothing_on_a_tile(self):
        rep = check_design(build([part("tile_2x2", "red", 0, 0, 0), part("brick_2x2", "blue", 0, 0, 1)]))
        self.assertIn("on_tile", codes(rep, "error"))

    def test_more_parts_than_available(self):
        b = build([part("brick_2x2", "red", 0, 0, 0), part("brick_2x2", "red", 2, 0, 0)])
        have = [InventoryItem("brick_2x2", {"color": "red"}, 1, 1.0)]
        rep = check_design(b, have)
        self.assertEqual(codes(rep, "error"), ["not_enough_parts"])
        self.assertTrue(check_design(b, [InventoryItem("brick_2x2", {"color": "red"}, 2, 1.0)]).ok)

    def test_build_order_warning_when_part_is_placed_in_air(self):
        # The top brick is attached in the end, but in step 1 it has nothing under it yet.
        rep = check_design(build([part("brick_2x2", "blue", 0, 0, 3)], [part("brick_2x2", "red", 0, 0, 0)]))
        self.assertTrue(rep.ok)
        self.assertEqual(codes(rep, "warning"), ["unsupported_at_step"])

    def test_unknown_parts_are_skipped_not_failed(self):
        rep = check_design(build([part("brick_2x2", "red", 0, 0, 0), part("wedge_plate", "red", 9, 9, 9)]))
        self.assertTrue(rep.ok)
        self.assertEqual(rep.unchecked, 1)


if __name__ == "__main__":
    unittest.main()
