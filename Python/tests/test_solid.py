import json
import unittest

from jarvis_vision.adapters import OBJECTS3D, get_adapter
from jarvis_vision.designer import design_prompt, propose_designs, to_build
from jarvis_vision.perception import InventoryItem
from jarvis_vision.solid import (check_solids, estimate_sizes, extents, finish, parse_dims, parse_estimates,
                                 solid_of, need_of)


def item(kind, shape, dims, count=1):
    return InventoryItem(kind, {"shape": shape, "dims_cm": dims}, count, 0.9)


INV = [item("book", "box", "20x14x3"), item("cup", "cylinder", "10x8x8"), item("pencil", "cylinder", "19x0.8x0.8", 2),
       item("ball", "sphere", "6x6x6")]


def at(kind, x, y, z, axis="x"):
    return {"kind": kind, "x": x, "y": y, "z": z, "axis": axis}


def design(*steps):
    return {"name": "T", "description": "d", "steps": [{"instruction": "s", "adds": list(s)} for s in steps]}


def check(d, inv=INV):
    b = to_build(d, "t", OBJECTS3D)
    finish(b, inv)
    return check_solids(b, inv)


def codes(d, inv=INV):
    rep = check(d, inv)
    return sorted(i.code for i in rep.issues)


class Geometry(unittest.TestCase):
    def test_dims_and_extents(self):
        self.assertEqual(parse_dims("20 x 14 x 3 cm"), (20, 14, 3))
        self.assertIsNone(parse_dims("20x14"))
        self.assertIsNone(parse_dims("0x1x1"))
        self.assertEqual(extents("box", (20, 14, 3), "y"), (14, 20, 3))
        self.assertEqual(extents("cylinder", (10, 8, 8), "z"), (8, 8, 10))
        self.assertEqual(extents("sphere", (6, 6, 6), "x"), (6, 6, 6))

    def test_cup_on_book_is_fine(self):
        self.assertEqual(codes(design([at("book", 0, 0, 0)], [at("cup", 6, 3, 3, "z")])), [])

    def test_cup_over_the_edge_topples(self):
        self.assertEqual(codes(design([at("book", 0, 0, 0)], [at("cup", 17, 3, 3, "z")])), ["unstable"])

    def test_overlap(self):
        self.assertIn("overlap", codes(design([at("book", 0, 0, 0)], [at("cup", 6, 3, 1, "z")])))

    def test_floating(self):
        self.assertEqual(codes(design([at("book", 0, 0, 0)], [at("cup", 6, 3, 12, "z")])), ["floating"])

    def test_only_beside_is_unsupported(self):
        self.assertEqual(codes(design([at("book", 0, 0, 0)], [at("cup", 20, 3, 2, "z")])), ["unsupported"])

    def test_below_table(self):
        self.assertIn("below_table", codes(design([at("book", 0, 0, -2)])))

    def test_not_enough_parts(self):
        self.assertIn("not_enough_parts", codes(design([at("book", 0, 0, 0)], [at("book", 0, 14, 0)])))

    def test_round_and_tall_warnings(self):
        self.assertEqual(codes(design([at("ball", 0, 0, 0)])), ["may_roll"])
        self.assertEqual(codes(design([at("pencil", 0, 0, 0, "x")])), ["may_roll"])
        self.assertEqual(codes(design([at("pencil", 0, 0, 0, "z")])), ["may_tip"])

    def test_build_order_warning(self):
        d = design([at("cup", 6, 3, 3, "z")], [at("book", 0, 0, 0)])
        rep = check(d)
        self.assertTrue(rep.ok)
        self.assertEqual([i.code for i in rep.issues], ["unsupported_at_step"])

    def test_bridge_across_two_cups(self):
        inv = [item("cup", "cylinder", "10x8x8", 2), item("pencil", "cylinder", "19x0.8x0.8")]
        d = design([at("cup", 0, 0, 0, "z"), at("cup", 12, 0, 0, "z")], [at("pencil", 0.5, 3.6, 10, "x")])
        self.assertEqual(codes(d, inv), ["may_roll"])          # holds up, but a lying pencil may roll
        off = design([at("cup", 0, 0, 0, "z")], [at("pencil", 0.5, 3.6, 10, "x")])
        self.assertIn("unstable", codes(off, inv))             # one cup under one end only

    def test_need_counts_kinds(self):
        b = to_build(design([at("book", 0, 0, 0)], [at("cup", 6, 3, 3, "z"), at("cup", 6, 3, 13, "z")]), "t", OBJECTS3D)
        self.assertEqual([(i.kind, i.count) for i in need_of(b)], [("book", 1), ("cup", 2)])

    def test_part_without_size_is_unchecked_not_crashing(self):
        b = to_build(design([at("book", 0, 0, 0)]), "t", OBJECTS3D)
        rep = check_solids(b)             # finish() not run: no sizes yet
        self.assertEqual(rep.unchecked, 1)
        self.assertIsNone(solid_of(b.steps[0].adds[0]))


class Fake:
    def __init__(self, *replies):
        self.replies, self.prompts = list(replies), []

    def complete(self, prompt, temperature=0.8):
        self.prompts.append(prompt)
        return self.replies.pop(0) if isinstance(self.replies[0], str) else json.dumps({"designs": self.replies.pop(0)})


class Plumbing(unittest.TestCase):
    def test_estimates(self):
        txt = json.dumps({"parts": [{"kind": "Coffee Mug", "shape": "cylinder", "length_cm": 9.5, "width_cm": 8, "height_cm": 8},
                                    {"kind": "junk", "shape": "blob", "length_cm": 1, "width_cm": 1, "height_cm": 1},
                                    {"kind": "huge", "shape": "box", "length_cm": 900, "width_cm": 1, "height_cm": 1}]})
        self.assertEqual(parse_estimates(txt), {"coffee_mug": ("cylinder", "9.5x8x8")})
        out, notes = estimate_sizes([InventoryItem("coffee_mug", {}, 1, .9), InventoryItem("huge", {}, 1, .9), INV[0]], Fake(txt))
        self.assertEqual(out[0].attributes["dims_cm"], "9.5x8x8")
        self.assertEqual(out[2], INV[0])                       # already sized: untouched
        self.assertEqual(len(notes), 1)
        with self.assertRaises(ValueError):
            parse_estimates("nope")

    def test_prompt_lists_sizes_for_each_axis(self):
        t = design_prompt(INV, 2, OBJECTS3D)
        self.assertIn("1 x cup (cylinder)", t)
        self.assertIn("axis z -> 8 x 8 x 10", t)

    def test_designer_end_to_end_and_rejects_bad(self):
        good = design([at("book", 0, 0, 0)], [at("cup", 6, 3, 3, "z")])
        bad = design([at("book", 0, 0, 0)], [at("cup", 17, 3, 3, "z")])
        unknown = design([at("sofa", 0, 0, 0)])
        res = propose_designs(INV, Fake([good, bad, unknown]), n=3, adapter=OBJECTS3D, repair_rounds=0)
        self.assertEqual(len(res.options), 1)
        e = res.options[0]["build"]["steps"][1]["adds"][0]
        self.assertEqual((e["attributes"]["shape"], e["attributes"]["dims_cm"]), ("cylinder", "10x8x8"))
        self.assertEqual(res.options[0]["build"]["domain"], "objects3d")

    def test_nothing_usable_without_sizes(self):
        res = propose_designs([InventoryItem("book", {}, 1, .9)], Fake(), adapter=OBJECTS3D)
        self.assertEqual(res.options, [])

    def test_registry(self):
        self.assertIs(get_adapter("objects3d"), OBJECTS3D)


class Api(unittest.TestCase):
    def setUp(self):
        try:
            from flask import Flask
        except ImportError:
            self.skipTest("flask not installed")
        from jarvis_vision.api import vision_bp
        app = Flask(__name__)
        app.register_blueprint(vision_bp)
        self.app, self.client = app, app.test_client()

    def test_dims_endpoint(self):
        txt = json.dumps({"parts": [{"kind": "book", "shape": "box", "length_cm": 20, "width_cm": 14, "height_cm": 3}]})
        class M:
            api_key = "k"
            def complete(self, prompt, temperature=0.8):
                return txt
        self.app.config["VISION_RECOGNIZER"] = M()
        r = self.client.post("/api/vision/dims", json={"items": [{"kind": "Book", "attributes": {}, "count": 1}]})
        self.assertEqual(r.get_json()["items"][0]["attributes"], {"shape": "box", "dims_cm": "20x14x3"})
        self.assertEqual(self.client.post("/api/vision/dims", json={}).status_code, 400)

    def test_options_for_objects3d(self):
        good = design([at("book", 0, 0, 0)], [at("cup", 6, 3, 3, "z")])
        class M:
            api_key = "k"
            def complete(self, prompt, temperature=0.8):
                return json.dumps({"designs": [good]})
        self.app.config["VISION_RECOGNIZER"] = M()
        items = [i.to_dict() for i in INV]
        body = self.client.post("/api/vision/options", json={"items": items, "domain": "objects3d", "generate": True}).get_json()
        self.assertEqual([o["name"] for o in body["generated"]], ["T"])
        self.assertEqual(body["library"], [])


if __name__ == "__main__":
    unittest.main()
