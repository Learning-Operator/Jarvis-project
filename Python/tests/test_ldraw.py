import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from jarvis_vision import BuildSpec, SceneState, Status, verify
from jarvis_vision.ldraw import LDrawError, convert_file, convert_ldraw, main

ROOT = Path(__file__).resolve().parent.parent
IDENT = "1 0 0 0 1 0 0 0 1"


def part(color, x, y, z, name, matrix=IDENT):
    return f"1 {color} {x} {y} {z} {matrix} {name}"


class TinyTowerTests(unittest.TestCase):
    def test_matches_the_hand_written_spec(self):
        converted = convert_file(ROOT / "examples/ldraw/tiny_tower.ldr", build_id="tiny_tower")
        handmade = BuildSpec.from_dict(json.loads((ROOT / "examples/builds/tiny_tower.json").read_text()))
        self.assertEqual(len(converted.steps), len(handmade.steps))
        for n in range(1, 4):
            self.assertEqual(converted.expected_through(n), handmade.expected_through(n), f"step {n}")
        self.assertEqual(converted.domain, "lego")
        self.assertEqual(converted.name, "Tiny three-brick tower")

    def test_converted_build_verifies_its_own_scenes(self):
        build = convert_file(ROOT / "examples/ldraw/tiny_tower.ldr")
        for n in (1, 2, 3):
            scene = SceneState(timestamp=0, entities=build.expected_through(n))
            self.assertEqual(verify(scene, build, n).status, Status.CORRECT)

    def test_output_validates_against_schema(self):
        try:
            import jsonschema
            from referencing import Registry, Resource
        except ImportError:
            self.skipTest("jsonschema (>=4.18) not installed")
        names = ["scene_state", "build_spec"]
        schemas = {n: json.loads((ROOT / "schemas" / f"{n}.schema.json").read_text()) for n in names}
        registry = Registry().with_resources([(s["$id"], Resource.from_contents(s)) for s in schemas.values()])
        build = convert_file(ROOT / "examples/ldraw/tiny_tower.ldr")
        jsonschema.Draft202012Validator(schemas["build_spec"], registry=registry).validate(build.to_dict())


class StructureTests(unittest.TestCase):
    def test_no_step_lines_means_one_step(self):
        b = convert_ldraw("\n".join(["0 t", part(4, 40, -24, 20, "3001.dat"), part(1, 40, -48, 20, "3001.dat")]))
        self.assertEqual(len(b.steps), 1)
        self.assertEqual(len(b.steps[0].adds), 2)

    def test_trailing_parts_without_final_step_and_empty_steps(self):
        b = convert_ldraw("\n".join([
            "0 t", part(4, 40, -24, 20, "3001.dat"), "0 STEP", "0 STEP", "0 STEP",
            part(1, 40, -48, 20, "3001.dat"),
        ]))
        self.assertEqual([len(s.adds) for s in b.steps], [1, 1])

    def test_coordinates_are_measured_from_the_models_lowest_corner(self):
        # anchor studs at x = -4 and x = 0 -> normalised to 0 and 4
        b = convert_ldraw("\n".join([
            "0 t", part(4, -60, -24, 0, "3003.dat"), part(1, -20, -24, 0, "3003.dat"),
        ]))
        xs = sorted(e.location[0] for e in b.steps[0].adds)
        self.assertEqual(xs, [0, 2])  # two 2x2 bricks side by side
        self.assertTrue(all(e.location[1] == 0 for e in b.steps[0].adds))

    def test_plates_and_bricks_use_plate_units(self):
        b = convert_ldraw("\n".join([
            "0 t", part(4, 20, -8, 20, "3022.dat"),       # 2x2 plate on the ground
            part(1, 20, -32, 20, "3003.dat"),              # 2x2 brick on top of it
        ]))
        by_kind = {e.kind: e.location[2] for e in b.steps[0].adds}
        self.assertEqual(by_kind, {"plate_2x2": 0, "brick_2x2": 1})

    def test_orientation_180_and_270(self):
        flipped = "-1 0 0 0 1 0 0 0 -1"
        b = convert_ldraw("\n".join(["0 t", part(4, 40, -24, 20, "3001.dat", flipped)]))
        self.assertEqual(b.steps[0].adds[0].orientation, 180)
        quarter = "0 0 1 0 1 0 -1 0 0"
        b = convert_ldraw("\n".join(["0 t", part(4, 20, -24, 40, "3001.dat", quarter)]))
        self.assertEqual(b.steps[0].adds[0].orientation, 270)

    def test_colors_and_unknown_color_codes(self):
        b = convert_ldraw("\n".join(["0 t", part(14, 20, -24, 20, "3003.dat"), part(9999, 60, -24, 20, "3003.dat")]))
        self.assertEqual([e.attributes["color"] for e in b.steps[0].adds], ["yellow", "ldraw_9999"])

    def test_decorated_part_numbers_map_to_the_base_part(self):
        b = convert_ldraw("\n".join(["0 t", part(4, 20, -24, 20, "3003p01.dat"), part(4, 60, -8, 20, "3068b.dat")]))
        self.assertEqual({e.kind for e in b.steps[0].adds}, {"brick_2x2", "tile_2x2"})


class SubmodelTests(unittest.TestCase):
    MPD = "\n".join([
        "0 FILE main.ldr",
        "0 Two stacks",
        "1 4 0 0 0 1 0 0 0 1 0 0 0 1 stack.ldr",       # red stack at the origin
        "0 STEP",
        "1 1 80 0 0 1 0 0 0 1 0 0 0 1 stack.ldr",      # blue stack 4 studs over
        "0 STEP",
        "0 FILE stack.ldr",
        "0 A stack of two 2x2 bricks",
        "1 16 20 -24 20 1 0 0 0 1 0 0 0 1 3003.dat",   # color 16 = inherit
        "1 16 20 -48 20 1 0 0 0 1 0 0 0 1 3003.dat",
    ])

    def test_submodels_expand_in_the_parents_step_with_inherited_color(self):
        b = convert_ldraw(self.MPD)
        self.assertEqual(len(b.steps), 2)
        step1, step2 = b.steps
        self.assertEqual(sorted(e.location for e in step1.adds), [(0, 0, 0), (0, 0, 3)])
        self.assertTrue(all(e.attributes["color"] == "red" for e in step1.adds))
        self.assertEqual(sorted(e.location for e in step2.adds), [(4, 0, 0), (4, 0, 3)])
        self.assertTrue(all(e.attributes["color"] == "blue" for e in step2.adds))
        self.assertEqual(b.name, "Two stacks")

    def test_rotated_submodel_rotates_its_parts(self):
        mpd = "\n".join([
            "0 FILE main.ldr", "0 t",
            "1 4 0 0 0 0 0 -1 0 1 0 1 0 0 bar.ldr",     # the whole sub-model turned 90
            "0 FILE bar.ldr", "0 bar",
            "1 16 40 -24 20 1 0 0 0 1 0 0 0 1 3001.dat",
        ])
        e = convert_ldraw(mpd).steps[0].adds[0]
        self.assertEqual(e.orientation, 90)

    def test_cycle_is_detected(self):
        mpd = "\n".join(["0 FILE a.ldr", "1 4 0 0 0 1 0 0 0 1 0 0 0 1 b.ldr",
                         "0 FILE b.ldr", "1 4 0 0 0 1 0 0 0 1 0 0 0 1 a.ldr"])
        with self.assertRaises(LDrawError):
            convert_ldraw(mpd)


class RefusalTests(unittest.TestCase):
    def assertRefuses(self, text, fragment):
        with self.assertRaises(LDrawError) as cm:
            convert_ldraw(text)
        self.assertIn(fragment, str(cm.exception))

    def test_unknown_part(self):
        self.assertRefuses("0 t\n" + part(4, 0, 0, 0, "9999.dat"), "not supported")

    def test_tilted_part(self):
        self.assertRefuses("0 t\n" + part(4, 0, 0, 0, "3001.dat", "1 0 0 0 0 -1 0 1 0"), "tilted")

    def test_upside_down_part(self):
        self.assertRefuses("0 t\n" + part(4, 0, 0, 0, "3001.dat", "1 0 0 0 -1 0 0 0 -1"), "tilted or upside down")

    def test_rotation_not_a_multiple_of_90(self):
        self.assertRefuses("0 t\n" + part(4, 0, 0, 0, "3001.dat", "0.7071 0 0.7071 0 1 0 -0.7071 0 0.7071"), "multiple of 90")

    def test_mirrored_part(self):
        self.assertRefuses("0 t\n" + part(4, 0, 0, 0, "3001.dat", "-1 0 0 0 1 0 0 0 1"), "mirrored")

    def test_malformed_and_empty(self):
        self.assertRefuses("0 t\n1 4 0 0 0", "needs 15 fields")
        self.assertRefuses("", "empty")
        self.assertRefuses("0 just a comment", "no parts")

    def test_ignore_parts_allows_baseplates(self):
        text = "\n".join(["0 t", part(2, 320, 0, 320, "3811.dat"), part(4, 340, -24, 340, "3003.dat")])
        self.assertRefuses(text, "--ignore 3811")
        b = convert_ldraw(text, ignore_parts=["3811"])
        self.assertEqual(len(b.steps[0].adds), 1)

    def test_model_on_a_half_stud_shifted_grid_is_not_off_grid(self):
        warnings = []
        b = convert_ldraw("\n".join([
            "0 t", part(4, 30, -24, 20, "3003.dat"), part(1, 70, -24, 20, "3003.dat"),
        ]), warnings=warnings)
        self.assertEqual(warnings, [])
        self.assertEqual(sorted(e.location[0] for e in b.steps[0].adds), [0, 2])

    def test_off_grid_position_warns_instead_of_failing(self):
        warnings = []
        convert_ldraw("\n".join(["0 t", part(4, 20, -24, 20, "3003.dat"), part(4, 100, -24, 20, "3003.dat"), part(4, 150, -24, 20, "3003.dat")]), warnings=warnings)
        self.assertTrue(any("not on the stud/plate grid" in w for w in warnings))


class CliTests(unittest.TestCase):
    def test_writes_json(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "build.json"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                code = main([str(ROOT / "examples/ldraw/tiny_tower.ldr"), "--out", str(out)])
            self.assertEqual(code, 0)
            self.assertIn("3 step(s), 3 part(s)", buf.getvalue())
            data = json.loads(out.read_text())
            self.assertEqual(data["domain"], "lego")
            self.assertEqual(len(data["steps"]), 3)

    def test_bad_file_returns_error_code(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            code = main(["/nonexistent/file.ldr"])
        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
