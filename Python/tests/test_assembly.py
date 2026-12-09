"""The assembly graph: model, joint solver, per-step states, comparison, LEGO import, generation, loop."""
import copy
import io
import json
import math
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from jarvis_assembly import (
    Assembly, AssemblyFormatError, AssemblyGenerationError, Pose, check_assembly, compare, generate_assembly,
    load_assembly, step_states, to_task_instructions,
)
from jarvis_assembly.__main__ import main as cli_main
from jarvis_assembly.generate import FIT_EXAMPLE, PARTS_EXAMPLE, GeminiBackend
from jarvis_assembly.lego import from_buildspec
from jarvis_assembly.pose import q_angle_deg, q_axis_angle, q_from_axes, q_from_euler, q_rotate
from jarvis_assembly.state import facing
from jarvis_instructions import ScriptedBackend, TaskInstructions
from jarvis_loop.model import GeminiAdvisor
from jarvis_loop.advice import AdviceRequest
from jarvis_loop.plan import build_from_plan, judge_prompt
from jarvis_vision.models import BuildSpec

ROOT = Path(__file__).resolve().parent.parent
SHELF = ROOT / "examples" / "assemblies" / "small_shelf.json"
BUILDS = ROOT / "examples" / "builds"


def shelf_data():
    return json.loads(SHELF.read_text(encoding="utf-8"))


def near(a, b, tol=1e-6):
    return all(abs(x - y) <= tol for x, y in zip(a, b))


def two_part(conn_a, conn_b, size_a=(100, 100, 20), size_b=(10, 20, 30), **joint):
    return Assembly.from_dict({
        "name": "two parts",
        "parts": [{"id": "A", "shape": "box", "size_mm": list(size_a), "connectors": [conn_a]},
                  {"id": "B", "shape": "box", "size_mm": list(size_b), "connectors": [conn_b]}],
        "instances": [{"id": "a", "part": "A"}, {"id": "b", "part": "B"}],
        "joints": [{"id": "j", "a": {"part": "a", "connector": conn_a["name"]},
                    "b": {"part": "b", "connector": conn_b["name"]}, **joint}],
        "steps": [{"instruction": "place a", "adds": ["a"]}, {"instruction": "attach b", "adds": ["b"], "joints": ["j"]}],
    })


class PoseTests(unittest.TestCase):
    def test_compose_and_inverse(self):
        a = Pose((10, -5, 3), q_from_euler(10, 20, 30))
        b = Pose((1, 2, 3), q_axis_angle((0, 1, 1), 70))
        ident = a * a.inverse()
        self.assertTrue(near(ident.p, (0, 0, 0)))
        self.assertLess(q_angle_deg(ident.q, (1, 0, 0, 0)), 1e-6)
        p = (4, 5, 6)
        self.assertTrue(near((a * b).apply(p), a.apply(b.apply(p))))

    def test_frame_from_axes(self):
        q = q_from_axes((1, 0, 0), (0, 0, 1))
        self.assertTrue(near(q_rotate(q, (0, 0, 1)), (1, 0, 0)))
        self.assertTrue(near(q_rotate(q, (1, 0, 0)), (0, 0, 1)))

    def test_pose_dict_round_trip(self):
        p = Pose((1.5, 2, -3), q_from_euler(0, 0, 90))
        back = Pose.from_dict(p.to_dict())
        self.assertTrue(near(back.p, p.p))
        self.assertLess(q_angle_deg(back.q, p.q), 1e-3)
        self.assertLess(q_angle_deg(Pose.from_dict({"euler_deg": [0, 0, 90]}).q, p.q), 1e-6)


class ModelTests(unittest.TestCase):
    def test_round_trip(self):
        a = load_assembly(SHELF)
        again = Assembly.from_dict(json.loads(json.dumps(a.to_dict())))
        self.assertEqual(again.to_dict(), a.to_dict())

    def test_pattern_names(self):
        data = {"name": "p", "parts": [{"id": "P", "shape": "box", "size_mm": [16, 24, 9.6], "connectors": [
            {"name": "stud", "type": "stud", "face": "top", "pattern": {"count": [2, 3], "pitch_mm": [8, 8]}}]}],
            "instances": [{"id": "p", "part": "P"}], "steps": [{"instruction": "x", "adds": ["p"]}]}
        conns = Assembly.from_dict(data).parts["P"].connectors
        self.assertEqual(sorted(conns), sorted(f"stud_{i}_{j}" for i in range(2) for j in range(3)))
        self.assertTrue(near(conns["stud_0_0"].frame.p, (-4, -8, 4.8)))
        self.assertTrue(near(conns["stud_1_2"].frame.p, (4, 8, 4.8)))

    def test_bad_references_are_explained(self):
        cases = []
        d = shelf_data(); d["joints"][0]["b"]["connector"] = "nope"; cases.append((d, "has no connector 'nope'"))
        d = shelf_data(); d["parts"][1]["connectors"][0]["type"] = "stud"; cases.append((d, "cannot mate"))
        d = shelf_data(); d["steps"][1]["joints"] = ["j_left", "j_top_left"]; d["steps"][4]["joints"] = ["j_top_right"]
        cases.append((d, "before any step adds it"))
        d = shelf_data(); d["instances"].append({"id": "spare", "part": "side_panel"})
        cases.append((d, "never added: spare"))
        d = shelf_data(); d["parts"][0]["connectors"][0]["type"] = "laser"; cases.append((d, "unknown connector type"))
        d = shelf_data(); d["ground"] = {"part": "top"}; cases.append((d, "must be added in step 1"))
        d = shelf_data(); d["units"] = "inch"; cases.append((d, "millimetres"))
        for data, msg in cases:
            with self.subTest(msg=msg):
                with self.assertRaises(AssemblyFormatError) as cm:
                    Assembly.from_dict(data)
                self.assertIn(msg, str(cm.exception))

    def test_bill_of_materials(self):
        bom = {r.get("name") or r.get("hardware"): r["count"] for r in load_assembly(SHELF).bill_of_materials()}
        self.assertEqual(bom["Wide panel"], 2)
        self.assertEqual(bom["Side panel"], 2)
        self.assertEqual(bom["8 mm wood dowel"], 8)
        self.assertEqual(bom["cam lock"], 8)
        self.assertEqual(bom["small nail"], 4)


class SolveTests(unittest.TestCase):
    def test_shelf_positions_come_from_joints(self):
        report = check_assembly(load_assembly(SHELF))
        self.assertTrue(report.ok, report.summary())
        poses = report.solution.poses
        self.assertTrue(near(poses["bottom"].p, (0, 0, 9)))
        self.assertTrue(near(poses["left_side"].p, (-191, 0, 168)))
        self.assertTrue(near(poses["back"].p, (0, 97, 168)))
        self.assertTrue(near(poses["top"].p, (0, 0, 327)))   # reached through two sides: the loop closes

    def test_side_mount_turns_the_part(self):
        a = two_part({"name": "r", "type": "face", "face": "right"}, {"name": "b", "type": "face", "face": "bottom"})
        pose = check_assembly(a).solution.poses["b"]
        self.assertTrue(near(pose.p, (65, 0, 10)))            # 50 (half of A) + 15 (half of B's height)
        self.assertEqual(facing(pose)["top"], "right")

    def test_angle_turns_about_the_joint_axis(self):
        a = two_part({"name": "t", "type": "face", "face": "top"}, {"name": "b", "type": "face", "face": "bottom"},
                     angle_deg=90)
        pose = check_assembly(a).solution.poses["b"]
        self.assertTrue(near(pose.p, (0, 0, 35)))
        self.assertEqual(facing(pose)["x_side"], "back")

    def test_tilt_leans_the_part(self):
        a = two_part({"name": "t", "type": "slot", "face": "top", "offset_mm": [0, 20, 0]},
                     {"name": "b", "type": "tab", "face": "bottom"}, size_a=(100, 120, 6), size_b=(100, 6, 150),
                     tilt_deg=20)
        pose = check_assembly(a).solution.poses["b"]
        s, c = math.sin(math.radians(20)), math.cos(math.radians(20))
        self.assertTrue(near(pose.p, (0, 20 + 75 * s, 6 + 75 * c)))
        self.assertEqual(facing(pose)["top"], "up, tilted 20 degrees toward back")
        self.assertEqual(Assembly.from_dict(a.to_dict()).joints["j"].tilt_deg, 20)

    def test_overhang_is_a_warning(self):
        d = shelf_data()
        d["parts"][0]["connectors"][3]["offset_mm"] = [-191, 150, 0]     # top shifted far back on both sides
        d["parts"][0]["connectors"][4]["offset_mm"] = [191, 150, 0]
        report = check_assembly(Assembly.from_dict(d))
        overhang = [i for i in report.issues if i.code == "overhang"]
        self.assertTrue(report.ok)                        # still buildable, but suspicious
        self.assertEqual([(i.parts, i.step, i.severity) for i in overhang], [(("top",), 5, "warning")])
        self.assertFalse(any(i.code == "overhang" for i in check_assembly(load_assembly(SHELF)).issues))

    def test_loop_that_cannot_close(self):
        d = shelf_data()
        d["parts"][0]["connectors"][4]["offset_mm"] = [150, 0, 0]   # top's right dowels in the wrong place
        report = check_assembly(Assembly.from_dict(d))
        self.assertFalse(report.ok)
        issue = next(i for i in report.issues if i.code == "loop_mismatch")
        self.assertEqual(issue.step, 5)
        self.assertIn("41.0 mm", issue.message)

    def test_collision(self):
        d = shelf_data()
        d["joints"][1]["a"]["connector"] = "top_left"               # both sides on the same spot
        report = check_assembly(Assembly.from_dict(d))
        codes = {(i.code, i.step) for i in report.issues}
        self.assertIn(("collision", 3), codes)

    def test_floating_until_its_joint_is_made(self):
        d = shelf_data()
        d["steps"][1]["joints"] = []
        d["steps"][2]["joints"] = ["j_right", "j_left"]
        report = check_assembly(Assembly.from_dict(d))
        floating = [i for i in report.issues if i.code == "floating"]
        self.assertEqual([(i.step, i.parts) for i in floating], [(2, ("left_side",))])

    def test_below_the_table(self):
        a = two_part({"name": "u", "type": "face", "face": "bottom"}, {"name": "b", "type": "face", "face": "top"})
        self.assertIn("below_table", {i.code for i in check_assembly(a).issues})

    def test_connector_used_twice(self):
        data = {"name": "s", "parts": [
            {"id": "P", "shape": "box", "size_mm": [8, 8, 9.6], "connectors": [
                {"name": "s", "type": "stud", "face": "top"}, {"name": "a", "type": "antistud", "face": "bottom"}]}],
            "instances": [{"id": "p1", "part": "P"}, {"id": "p2", "part": "P"}, {"id": "p3", "part": "P"}],
            "joints": [{"id": "j1", "a": {"part": "p1", "connector": "s"}, "b": {"part": "p2", "connector": "a"}},
                       {"id": "j2", "a": {"part": "p1", "connector": "s"}, "b": {"part": "p3", "connector": "a"}}],
            "steps": [{"instruction": "x", "adds": ["p1", "p2", "p3"], "joints": ["j1", "j2"]}]}
        codes = {i.code for i in check_assembly(Assembly.from_dict(data)).issues}
        self.assertIn("connector_reused", codes)


class StateTests(unittest.TestCase):
    def setUp(self):
        self.assembly = load_assembly(SHELF)
        self.states = step_states(self.assembly)

    def test_one_state_per_step_growing(self):
        self.assertEqual([len(s.parts) for s in self.states], [1, 2, 3, 4, 5])
        self.assertEqual(self.states[1].new_parts, ["left_side"])
        self.assertEqual(self.states[4].new_joints, ["j_top_left", "j_top_right"])

    def test_next_targets_say_where_the_next_part_goes(self):
        nxt = self.states[0].to_dict()["next"]
        self.assertEqual(nxt["parts"], ["Left side panel"])
        self.assertEqual(nxt["targets"][0]["connector"], "top_left")
        self.assertEqual(nxt["targets"][0]["normal"], "up")
        self.assertEqual(nxt["targets"][0]["position_mm"], [-191.0, 0.0, 18.0])
        self.assertEqual(self.states[-1].to_dict()["next"], {"parts": [], "targets": []})

    def test_prompt_text(self):
        text = self.states[1].to_prompt_text()
        self.assertIn("after step 2 of 5", text)
        self.assertIn("NEW Left side panel [left_side] centre (-191, 0, 168), top faces up", text)
        self.assertIn("goes above and to the left of Bottom panel [bottom]", text)
        self.assertIn("2 x 8 mm wood dowel", text)
        self.assertIn("Next step adds: Right side panel", text)

    def test_json_is_serialisable(self):
        d = self.states[4].to_dict()
        json.dumps(d)
        self.assertEqual(d["bounds_mm"]["size"], [400.0, 200.0, 336.0])


class SymmetryAndCompareTests(unittest.TestCase):
    def setUp(self):
        self.assembly = load_assembly(SHELF)
        self.poses = check_assembly(self.assembly).solution.poses

    def moved(self, pose):
        """The whole build picked up and turned on the table: relative poses do not change."""
        shift = Pose((500, -300, 0), q_axis_angle((0, 0, 1), 37))
        return shift * pose

    def test_symmetry(self):
        brick = from_buildspec(BuildSpec.from_dict(json.loads((BUILDS / "tiny_tower.json").read_text()))).parts["brick_2x4"]
        q = (1, 0, 0, 0)
        self.assertLess(brick.symmetry.angle_error(q, q_axis_angle((0, 0, 1), 180)), 1e-6)
        self.assertAlmostEqual(brick.symmetry.angle_error(q, q_axis_angle((0, 0, 1), 90)), 90, places=4)
        cyl = Assembly.from_dict({"name": "c", "parts": [{"id": "C", "shape": "cylinder", "size_mm": [20, 20, 100]}],
                                  "instances": [{"id": "c", "part": "C"}], "steps": [{"instruction": "x", "adds": ["c"]}]})
        sym = cyl.parts["C"].symmetry
        self.assertLess(sym.angle_error(q, q_axis_angle((0, 0, 1), 33)), 1e-6)
        self.assertAlmostEqual(sym.angle_error(q, q_axis_angle((1, 0, 0), 30)), 30, places=4)

    def test_correct_even_when_moved(self):
        observed = {k: self.moved(v) for k, v in self.poses.items()}
        result = compare(self.assembly, 5, observed)
        self.assertEqual(result.status, "correct", result.summary())
        self.assertEqual(result.checked_joints, 5)

    def test_pending_parts(self):
        observed = {k: self.moved(self.poses[k]) for k in ("bottom", "left_side")}
        result = compare(self.assembly, 3, observed)
        self.assertEqual(result.status, "in_progress")
        self.assertEqual(result.pending, ["Right side panel"])

    def test_wrong_position_and_orientation(self):
        observed = {k: self.moved(self.poses[k]) for k in ("bottom", "left_side")}
        off = dict(observed)
        off["left_side"] = Pose((observed["left_side"].p[0], observed["left_side"].p[1], observed["left_side"].p[2] + 20),
                                observed["left_side"].q)
        f = compare(self.assembly, 2, off).findings[0]
        self.assertEqual((f.kind, f.part), ("wrong_position", "left_side"))
        self.assertIn("20 mm off", f.message)
        turned = dict(observed)
        turned["left_side"] = observed["left_side"] * Pose((0, 0, 0), q_axis_angle((0, 0, 1), 90))
        self.assertEqual(compare(self.assembly, 2, turned).findings[0].kind, "wrong_orientation")
        flipped = dict(observed)        # a plain panel turned end for end looks the same
        flipped["left_side"] = observed["left_side"] * Pose((0, 0, 0), q_axis_angle((0, 0, 1), 180))
        self.assertEqual(compare(self.assembly, 2, flipped).status, "correct")

    def test_missing_and_ahead(self):
        observed = {k: self.poses[k] for k in ("bottom", "right_side", "top")}
        kinds = {(f.kind, f.part) for f in compare(self.assembly, 3, observed).findings}
        self.assertIn(("extra_part", "top"), kinds)
        observed = {k: self.poses[k] for k in ("bottom", "right_side")}
        kinds = {(f.kind, f.part) for f in compare(self.assembly, 4, observed).findings}
        self.assertIn(("missing_part", "left_side"), kinds)


class LegoTests(unittest.TestCase):
    def load(self, name):
        return BuildSpec.from_dict(json.loads((BUILDS / f"{name}.json").read_text(encoding="utf-8")))

    def test_saved_builds_convert_and_check(self):
        for name in ("tiny_tower", "stacked_bricks", "flat_demo"):
            with self.subTest(name=name):
                a = from_buildspec(self.load(name))
                self.assertTrue(check_assembly(a).ok, check_assembly(a).summary())
                self.assertEqual(a.ground, "baseplate")

    def test_stacked_positions_and_loops(self):
        a = from_buildspec(self.load("stacked_bricks"))
        poses = check_assembly(a).solution.poses
        self.assertTrue(near(poses["plate_4x8_1"].p, (0, 0, 4.8)))
        self.assertTrue(near(poses["brick_2x4_3"].p, (0, 0, 20.8)))
        self.assertEqual(facing(poses["brick_2x4_3"])["x_side"], "back")    # turned 90 degrees
        self.assertEqual(len(a.joints), 10)        # more joints than parts: the extra ones close loops

    def test_unsupported_brick_is_floating(self):
        data = json.loads((BUILDS / "tiny_tower.json").read_text(encoding="utf-8"))
        data["steps"][-1]["adds"][0]["location"][2] += 6
        report = check_assembly(from_buildspec(BuildSpec.from_dict(data)))
        self.assertIn("floating", {i.code for i in report.issues})

    def test_only_lego(self):
        with self.assertRaises(ValueError):
            from_buildspec(self.load("led_circuit"))


class GenerateTests(unittest.TestCase):
    def test_two_stages(self):
        backend = ScriptedBackend([json.dumps(PARTS_EXAMPLE), json.dumps(FIT_EXAMPLE)])
        result = generate_assembly("make me a bookend", backend)
        self.assertTrue(result.fits)
        self.assertTrue(result.report.ok)
        self.assertEqual(result.attempts, {"parts": 1, "fit": 1})
        self.assertEqual(len(result.states), 2)
        self.assertEqual(result.assembly.meta["user_prompt"], "make me a bookend")
        self.assertIn("<parts>", backend.calls[1][1]["content"])

    def test_not_an_assembly(self):
        result = generate_assembly("make a cup of tea", ScriptedBackend(['{"fits": false, "reason": "cooking"}']))
        self.assertFalse(result.fits)
        self.assertEqual(result.reason, "cooking")
        self.assertIsNone(result.assembly)

    def test_geometry_errors_go_back_to_the_model(self):
        bad = copy.deepcopy(FIT_EXAMPLE)
        bad["joints"][0]["b"]["connector"] = "bottom"
        bad["joints"][0]["a"]["connector"] = "top_back"
        bad["joints"][0]["gap_mm"] = -100         # pushed down through the base
        backend = ScriptedBackend([json.dumps(PARTS_EXAMPLE), json.dumps(bad), json.dumps(FIT_EXAMPLE)])
        result = generate_assembly("bookend", backend)
        self.assertTrue(result.report.ok)
        self.assertEqual(result.attempts["fit"], 2)
        self.assertIn("That reply has problems", backend.calls[2][-1]["content"])

    def test_warnings_get_a_retry_but_the_cleaner_answer_wins(self):
        parts = copy.deepcopy(PARTS_EXAMPLE)
        parts["parts"].append({"id": "cap", "shape": "box", "size_mm": [150, 120, 10],
                               "connectors": [{"name": "bottom", "type": "face", "face": "bottom", "offset_mm": [0, 50, 0]}]})
        parts["parts"][1]["connectors"].append({"name": "top", "type": "face", "face": "top"})
        parts["instances"].append({"id": "cap_1", "part": "cap"})
        fit = copy.deepcopy(FIT_EXAMPLE)
        fit["joints"].append({"id": "j2", "a": {"part": "upright_1", "connector": "top"},
                              "b": {"part": "cap_1", "connector": "bottom"}})
        fit["steps"].append({"index": 3, "title": "Cap", "instruction": "Put the cap on.", "adds": ["cap_1"], "joints": ["j2"]})
        backend = ScriptedBackend([json.dumps(parts), json.dumps(fit)])   # the cap hangs off the upright, every time
        result = generate_assembly("bookend with a cap", backend, max_retries=1)
        self.assertEqual(result.attempts["fit"], 2)
        self.assertIn("hangs off", backend.calls[2][-1]["content"])
        self.assertTrue(result.report.ok)
        self.assertEqual([i.code for i in result.report.issues], ["overhang"])

    def test_format_errors_go_back_to_the_model(self):
        broken = copy.deepcopy(PARTS_EXAMPLE)
        broken["parts"][0]["shape"] = "blob"
        backend = ScriptedBackend([json.dumps(broken), json.dumps(PARTS_EXAMPLE), json.dumps(FIT_EXAMPLE)])
        result = generate_assembly("bookend", backend)
        self.assertEqual(result.attempts["parts"], 2)
        self.assertIn("shape", backend.calls[1][-1]["content"])

    def test_fit_stage_may_fix_a_part(self):
        parts = copy.deepcopy(PARTS_EXAMPLE)
        parts["parts"][1]["connectors"] = []
        fit = copy.deepcopy(FIT_EXAMPLE)
        fit["parts"] = [PARTS_EXAMPLE["parts"][1]]
        result = generate_assembly("bookend", ScriptedBackend([json.dumps(parts), json.dumps(fit)]))
        self.assertTrue(result.report.ok)

    def test_gives_up(self):
        with self.assertRaises(AssemblyGenerationError):
            generate_assembly("bookend", ScriptedBackend(["not json"]), max_retries=1)

    def test_gemini_backend_adapter(self):
        class Client:
            model = "fake-gemini"

            def __init__(self):
                self.calls = []

            def complete(self, prompt, temperature, system_instruction=None):
                self.calls.append((prompt, system_instruction))
                return "{}"

        client = Client()
        backend = GeminiBackend(client=client)
        backend.complete([{"role": "system", "content": "S"}, {"role": "user", "content": "U"}], {})
        self.assertEqual(client.calls[0], ("U", "S"))
        backend.complete([{"role": "system", "content": "S"}, {"role": "user", "content": "U"},
                          {"role": "assistant", "content": "A"}, {"role": "user", "content": "fix"}], {})
        self.assertIn("ASSISTANT:\nA", client.calls[1][0])
        self.assertEqual(backend.name, "fake-gemini")


LEGO_PARTS = {
    "fits": True, "reason": "LEGO", "id": "mini_wall", "name": "Mini wall", "category": "lego",
    "parts": [{"id": "brick_2x4", "shape": "box", "size_mm": [32, 16, 9.6], "color": "red"},
              {"id": "baseplate_16x16", "shape": "box", "size_mm": [128, 128, 3.2]}],
    "instances": [{"id": "b1", "part": "brick_2x4", "label": "First brick"},
                  {"id": "b2", "part": "brick_2x4", "label": "Second brick"},
                  {"id": "b3", "part": "brick_2x4", "label": "Top brick", "attributes": {"color": "blue"}},
                  {"id": "base", "part": "baseplate_16x16"}],
}


def lego_fit(top_x=2):
    return {"steps": [
        {"title": "Bottom row", "instruction": "Put two bricks side by side.", "expected_result": "Two red bricks in a row.",
         "adds": [{"part": "b1", "x": 0, "y": 0, "layer": 0, "rotation": 0},
                  {"part": "b2", "x": 4, "y": 0, "layer": 0, "rotation": 0}]},
        {"title": "Bridge", "instruction": "Bridge the gap with the blue brick.", "expected_result": "A blue brick across both.",
         "common_mistakes": ["Putting it on one brick only."],
         "adds": [{"part": "b3", "x": top_x, "y": 0, "layer": 3 if top_x == 2 else 0, "rotation": 0}]}]}


class LegoGenerateTests(unittest.TestCase):
    def test_grid_positions_become_joints(self):
        backend = ScriptedBackend([json.dumps(LEGO_PARTS), json.dumps(lego_fit())])
        result = generate_assembly("a tiny LEGO wall", backend)
        a = result.assembly
        self.assertTrue(result.report.ok, result.report.summary())
        self.assertEqual(sorted(a.instances), ["b1", "b2", "b3", "baseplate"])   # the model's baseplate replaced
        self.assertEqual(a.label("b3"), "Top brick")
        self.assertEqual(a.instances["b3"].attributes["color"], "blue")
        self.assertEqual(a.steps[1].title, "Bridge")
        self.assertEqual(a.steps[1].common_mistakes, ["Putting it on one brick only."])
        bridge = [j for j in a.joints.values() if j.b.part == "b3"]
        self.assertEqual(len(bridge), 2)                     # resting on both bricks: one joint each
        self.assertIn("LEGO", backend.calls[1][0]["content"])

    def test_overlaps_go_back_in_grid_terms(self):
        backend = ScriptedBackend([json.dumps(LEGO_PARTS), json.dumps(lego_fit(top_x=2)).replace('"layer": 3', '"layer": 0'),
                                   json.dumps(lego_fit())])
        result = generate_assembly("a tiny LEGO wall", backend)
        self.assertEqual(result.attempts["fit"], 2)
        feedback = backend.calls[2][-1]["content"]
        self.assertIn("occupy the same space", feedback)
        self.assertIn("On the stud grid", feedback)
        self.assertTrue(result.report.ok)

    def test_lego_parts_must_be_named_by_kind(self):
        bad = copy.deepcopy(LEGO_PARTS)
        bad["parts"][0]["id"] = "red_brick"
        bad["instances"] = [dict(i, part="red_brick") if i["part"] == "brick_2x4" else i for i in bad["instances"]]
        backend = ScriptedBackend([json.dumps(bad), json.dumps(LEGO_PARTS), json.dumps(lego_fit())])
        result = generate_assembly("a tiny LEGO wall", backend)
        self.assertEqual(result.attempts["parts"], 2)
        self.assertIn("named by kind", backend.calls[1][-1]["content"])

    def test_every_brick_must_be_placed(self):
        fit = lego_fit()
        fit["steps"][1]["adds"] = []
        backend = ScriptedBackend([json.dumps(LEGO_PARTS), json.dumps(fit), json.dumps(lego_fit())])
        result = generate_assembly("a tiny LEGO wall", backend)
        self.assertEqual(result.attempts["fit"], 2)
        self.assertIn("needs a list of bricks", backend.calls[2][-1]["content"])


class LoopTests(unittest.TestCase):
    def setUp(self):
        self.assembly = load_assembly(SHELF)
        self.plan = to_task_instructions(self.assembly)

    def test_plan_carries_the_reference(self):
        self.assertEqual(len(self.plan.steps), 5)
        self.assertIn("Reference model after step 2 of 5", self.plan.steps[1].reference)
        self.assertEqual(self.plan.meta["assembly_id"], "small_shelf")
        names = {m.name for m in self.plan.materials}
        self.assertIn("cam lock", names)
        self.assertIn("screwdriver", names)
        again = TaskInstructions.from_dict(json.loads(json.dumps(self.plan.to_dict())))
        self.assertEqual(again.steps[1].reference, self.plan.steps[1].reference)

    def test_plain_plans_are_unchanged(self):
        plan = TaskInstructions.from_dict(json.loads((ROOT / "examples" / "instructions" / "paper_airplane.json").read_text()))
        self.assertNotIn("reference", plan.to_dict()["steps"][0])
        self.assertNotIn("Exact reference", judge_prompt(plan, 1))

    def test_judge_and_advisor_see_it(self):
        self.assertIn("Proposed reference for this step", judge_prompt(self.plan, 2))
        self.assertIn("NEW Left side panel", judge_prompt(self.plan, 2))
        build = build_from_plan(self.plan)
        self.assertIn("Left side panel", build.steps[1].reference)

        class Client:
            model = "fake"

            def complete(self, prompt, temperature=0.4):
                return "ok"

        advisor = GeminiAdvisor(client=Client())
        prompt = advisor.prompt(AdviceRequest(build, build.steps[1], "speech", narration="is this right?"))
        self.assertIn("Reference model of the build after this step", prompt)


class ApiTests(unittest.TestCase):
    def setUp(self):
        from flask import Flask
        from jarvis_assembly import api
        self.api = api
        app = Flask(__name__)
        app.register_blueprint(api.assembly_bp)
        self.client = app.test_client()
        self.saved_factory = api.backend_factory

    def tearDown(self):
        self.api.backend_factory = self.saved_factory

    def test_check_and_compare(self):
        r = self.client.post("/api/assembly/check", json={"assembly": shelf_data()})
        self.assertEqual(r.status_code, 200)
        body = r.get_json()
        self.assertTrue(body["report"]["ok"])
        self.assertEqual(len(body["states"]), 5)
        self.assertIn("reference", body["plan"]["steps"][0])
        observed = {"bottom": {"position": [0, 0, 9]}, "left_side": {"position": [-191, 0, 200]}}
        r = self.client.post("/api/assembly/compare", json={"assembly": shelf_data(), "step": 2, "observed": observed})
        self.assertEqual(r.get_json()["status"], "incorrect")

    def test_errors(self):
        self.assertEqual(self.client.post("/api/assembly/check", json={}).status_code, 400)
        bad = shelf_data(); bad["parts"] = []
        self.assertEqual(self.client.post("/api/assembly/check", json={"assembly": bad}).status_code, 400)
        self.assertEqual(self.client.post("/api/assembly/compare", json={"assembly": shelf_data(), "step": 9,
                                                                         "observed": {}}).status_code, 400)
        self.assertEqual(self.client.get("/api/assembly/examples/nope").status_code, 404)

    def test_examples(self):
        ids = {e["id"] for e in self.client.get("/api/assembly/examples").get_json()}
        self.assertTrue({"small_shelf", "lego_tiny_tower", "lego_stacked_bricks"} <= ids)
        self.assertNotIn("lego_led_circuit", ids)
        body = self.client.get("/api/assembly/examples/lego_stacked_bricks").get_json()
        self.assertTrue(body["report"]["ok"])

    def test_generate(self):
        self.api.backend_factory = lambda: ScriptedBackend([json.dumps(PARTS_EXAMPLE), json.dumps(FIT_EXAMPLE)])
        body = self.client.post("/api/assembly/generate", json={"prompt": "a bookend"}).get_json()
        self.assertTrue(body["fits"])
        self.assertEqual(body["plan"]["title"], "Simple bookend")
        self.api.backend_factory = lambda: ScriptedBackend(['{"fits": false, "reason": "cooking"}'])
        body = self.client.post("/api/assembly/generate", json={"prompt": "tea"}).get_json()
        self.assertEqual(body, {"fits": False, "reason": "cooking", "attempts": {"parts": 1}})

        def broken():
            raise RuntimeError("no key")
        self.api.backend_factory = broken
        self.assertEqual(self.client.post("/api/assembly/generate", json={"prompt": "x"}).status_code, 503)


class CliTests(unittest.TestCase):
    def test_check_and_plan(self):
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(cli_main(["check", str(SHELF), "--step", "2"]), 0)
        self.assertIn("== Step 2: Attach the left side ==", out.getvalue())
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(cli_main(["plan", str(SHELF)]), 0)
        self.assertEqual(json.loads(out.getvalue())["title"], "Small open shelf")

    def test_from_build(self):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            self.assertEqual(cli_main(["from-build", str(BUILDS / "tiny_tower.json")]), 0)
        self.assertEqual(json.loads(out.getvalue())["category"], "lego")


if __name__ == "__main__":
    unittest.main()
