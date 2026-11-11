import json
import unittest
from pathlib import Path

from jarvis_vision.adapters import BOARD, LEGO, get_adapter, known_domains
from jarvis_vision.breadboard import check_board, net_of, pins
from jarvis_vision.designer import design_prompt, propose_designs
from jarvis_vision.models import BuildSpec, Entity
from jarvis_vision.perception import InventoryItem

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "builds" / "led_breadboard.json"


def part(kind, col, row, **attrs):
    return {"kind": kind, "col": col, "row": row, **attrs}


def design(*steps, name="Blink"):
    return {"name": name, "description": "d", "steps": [{"instruction": "s", "adds": list(s)} for s in steps]}


R = part("resistor", 5, 2, value="220ohm")
L = part("led", 8, 3, color="red", anode="left")
B = part("battery", 5, 0, to_col=9, to_row=0)
GOOD = design([R], [L], [B])
INV = [InventoryItem("resistor", {"value": "220ohm"}, 1, .9), InventoryItem("led", {"color": "red"}, 1, .9),
       InventoryItem("battery", {}, 1, .9), InventoryItem("wire", {"color": "black"}, 2, .9)]


def build_of(d):
    from jarvis_vision.designer import to_build
    return to_build(d, "t", BOARD)


def codes(d, inv=None):
    return sorted(i.code for i in check_board(build_of(d), inv).issues)


class BoardChecker(unittest.TestCase):
    def test_example_file_passes(self):
        rep = check_board(BuildSpec.from_dict(json.loads(EXAMPLE.read_text())))
        self.assertTrue(rep.ok, rep.to_dict())

    def test_good_circuit(self):
        self.assertEqual(codes(GOOD, INV), [])

    def test_halves_are_separate(self):
        self.assertEqual(net_of((5, 4)), net_of((5, 0)))
        self.assertNotEqual(net_of((5, 4)), net_of((5, 5)))

    def test_led_without_resistor(self):
        d = design([part("wire", 5, 1, to_col=8, to_row=1)], [L], [B])
        self.assertEqual(codes(d), ["led_no_resistor"])

    def test_led_backwards(self):
        flipped = part("led", 8, 3, color="red", anode="right")
        self.assertEqual(codes(design([R], [flipped], [B])), ["open_circuit"])

    def test_open_circuit_when_battery_not_connected(self):
        far = part("battery", 20, 0, to_col=21, to_row=0)
        self.assertEqual(codes(design([R], [L], [far])), ["open_circuit"])

    def test_short_circuit(self):
        d = design([part("wire", 5, 1, to_col=9, to_row=1)], [R], [L], [B])
        self.assertEqual(codes(d), ["short_circuit"])

    def test_no_battery(self):
        self.assertEqual(codes(design([R], [L])), ["no_power"])

    def test_off_board_and_shared_hole(self):
        self.assertIn("off_board", codes(design([part("resistor", 29, 2, value="1k")], [L], [B])))
        clash = part("led", 8, 2, color="red")
        self.assertIn("hole_taken", codes(design([R], [clash], [B])))

    def test_not_enough_parts(self):
        d = design([R, part("resistor", 12, 2, value="220ohm")], [L], [B])
        self.assertIn("not_enough_parts", codes(d, INV))

    def test_unknown_parts_are_unchecked_not_errors(self):
        rep = check_board(build_of(design([R], [L], [B], [part("buzzer", 20, 2)])))
        self.assertEqual(rep.unchecked, 1)
        self.assertTrue(rep.ok)

    def test_pins(self):
        e = Entity(kind="led", location=(8, 3), attributes={"anode": "right"}, orientation=None)
        self.assertEqual(pins(e), [(9, 3), (8, 3)])


class Fake:
    def __init__(self, *replies):
        self.replies, self.prompts = list(replies), []

    def complete(self, prompt, temperature=0.8):
        self.prompts.append(prompt)
        return json.dumps({"designs": self.replies.pop(0)})


class Generalised(unittest.TestCase):
    def test_registry(self):
        self.assertEqual(known_domains(), ["anything", "breadboard", "lego", "objects3d"])
        self.assertIs(get_adapter(None), LEGO)
        self.assertIs(get_adapter("nonsense"), LEGO)
        self.assertIs(get_adapter("breadboard"), BOARD)

    def test_prompt_uses_the_domain_rules(self):
        text = design_prompt(INV, 2, BOARD)
        self.assertIn("breadboard circuits", text)
        self.assertIn("1 x resistor, value 220ohm", text)
        self.assertNotIn("LEGO", text)

    def test_designer_repairs_and_filters_with_board_checker(self):
        bad = design([R], [L], name="No power")
        model = Fake([bad, GOOD], [])
        res = propose_designs(INV, model, n=2, adapter=BOARD, repair_rounds=0)
        self.assertEqual([o["name"] for o in res.options], ["Blink"])
        self.assertEqual(res.options[0]["build"]["domain"], "breadboard")

    def test_designer_with_nothing_usable(self):
        res = propose_designs([InventoryItem("brick_2x4", {"color": "red"}, 2, .9)], Fake(), adapter=BOARD)
        self.assertEqual(res.options, [])
        self.assertTrue(res.notes)


if __name__ == "__main__":
    unittest.main()
