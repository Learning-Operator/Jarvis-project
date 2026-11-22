"""The circuit model: library, nets, layout, electrical checks, sketch checks, step states, compare,
generation, and how it plugs into Jarvis's planner, the HTTP API and the live loop."""
import copy
import io
import json
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from jarvis_circuit import (
    Circuit, CircuitFormatError, CircuitGenerationError, check_circuit, check_design, circuit_from_dict, compare,
    generate_circuit, load_circuit, looks_like_circuit, parse_value, physical, intended, step_states,
    to_task_instructions,
)
from jarvis_circuit.__main__ import main as cli_main
from jarvis_circuit.connectivity import differences
from jarvis_circuit.firmware import read_sketch
from jarvis_circuit.generate import EXAMPLE
from jarvis_circuit.library import default_library, format_value, parse_hole
from jarvis_instructions import ScriptedBackend, TaskInstructions

ROOT = Path(__file__).resolve().parent.parent
CIRCUITS = ROOT / "examples" / "circuits"
BLINK = CIRCUITS / "blink_led.json"


def data(name="blink_led"):
    return json.loads((CIRCUITS / f"{name}.json").read_text(encoding="utf-8"))


def codes(report):
    return {i.code for i in report.issues}


def error_codes(report):
    return {i.code for i in report.errors}


def design(nets, components=None, firmware=None, **extra):
    d = {"name": "test", "components": components or [
        {"id": "U1", "type": "arduino_uno"},
        {"id": "R1", "type": "resistor", "params": {"resistance": "220"}},
        {"id": "LED1", "type": "led", "params": {"color": "red"}}],
         "nets": [{"name": n, "pins": p} for n, p in nets.items()], **extra}
    if firmware:
        d["firmware"] = {"target": "U1", "sketch": firmware}
    return d


GOOD_NETS = {"DRIVE": ["U1.D13", "R1.1"], "A": ["R1.2", "LED1.anode"], "GND": ["LED1.cathode", "U1.GND"]}


class LibraryTests(unittest.TestCase):
    def test_values(self):
        self.assertEqual(parse_value("220"), 220)
        self.assertAlmostEqual(parse_value("4.7k"), 4700)
        self.assertAlmostEqual(parse_value("4k7"), 4700)
        self.assertAlmostEqual(parse_value("10uF"), 10e-6)
        self.assertAlmostEqual(parse_value("220 ohm"), 220)
        self.assertEqual(format_value(4700, "ohm"), "4.7 kΩ")
        with self.assertRaises(CircuitFormatError):
            parse_value("lots")

    def test_pins_and_holes(self):
        lib = default_library()
        self.assertEqual(lib.part("led").pin("long").name, "anode")
        self.assertEqual(lib.part("arduino_uno").pin("13").name, "D13")
        self.assertEqual(lib.part("arduino_uno").pin("led_builtin").name, "D13")
        self.assertEqual(parse_hole("A10").name, "a10")
        self.assertTrue(parse_hole("t+5").is_rail)
        with self.assertRaises(CircuitFormatError):
            parse_hole("k3")

    def test_every_library_part_is_consistent(self):
        lib = default_library()
        for pid, part in lib.parts.items():
            names = {p.name for p in part.pins}
            for pin, _, _ in part.leg_layout():
                self.assertIn(pin, names, pid)
            for group in part.internal:
                for pin in group:
                    self.assertIsNotNone(part.pin(pin), f"{pid} internal {pin}")
            if part.onboard:
                self.assertEqual({p for p, _, _ in part.leg_layout()}, names, pid)
            self.assertIn(pid, lib.prompt_text())


class FormatTests(unittest.TestCase):
    def bad(self, d, text):
        with self.assertRaises(CircuitFormatError) as ctx:
            Circuit.from_dict(d)
        self.assertIn(text, str(ctx.exception))

    def test_errors_say_where(self):
        self.bad(design(GOOD_NETS, components=[{"id": "U1", "type": "arduino_mega"}]), "unknown part")
        self.bad(design({"X": ["U1.D99", "R1.1"]}), "has no pin 'D99'")
        self.bad(design({"X": ["U2.D9", "R1.1"]}), "no component 'U2'")
        self.bad(design({"X": ["U1.D9", "R1.1"], "Y": ["R1.1", "LED1.anode"]}), "already in net")
        self.bad(design({"X": ["U1.D9"]}), "at least two pins")
        self.bad(design(GOOD_NETS, components=[{"id": "R1", "type": "resistor"}]), "needs a resistance")
        self.bad(design(GOOD_NETS, layout={"placements": [{"component": "R1", "pins": {"1": "z9", "2": "a5"}}]}),
                 "not a breadboard hole")
        self.bad(design(GOOD_NETS, layout={"wires": [{"from": "R1.1", "to": "a5"}]}), "end the wire in a hole")

    def test_round_trip_and_value_alias(self):
        d = design(GOOD_NETS)
        d["components"][1]["params"] = {"value": "330"}
        c = circuit_from_dict(d)
        self.assertEqual(c.components["R1"].params["resistance"], "330")
        again = Circuit.from_dict(c.to_dict())
        self.assertEqual(again.to_dict(), c.to_dict())


class ExampleTests(unittest.TestCase):
    def test_examples_check_clean_and_layout_realises_the_nets(self):
        for path in sorted(CIRCUITS.glob("*.json")):
            with self.subTest(path.name):
                c = load_circuit(path)
                report = check_circuit(c)
                self.assertTrue(report.ok, report.summary())
                diff = differences(intended(c), physical(c))
                self.assertTrue(diff.same, (diff.missing, diff.unintended))
                for s in c.steps:
                    self.assertTrue(s.instruction and s.expected_result, s)
                placed = {cid for s in c.steps for cid in s.place}
                self.assertEqual({cid for cid, x in c.components.items() if x.part.onboard} - placed, set())
                self.assertEqual({w.id for w in c.layout.wires}, {w for s in c.steps for w in s.wires})

    def test_layout_is_deterministic(self):
        a = load_circuit(CIRCUITS / "button_led.json").to_dict()
        b = load_circuit(CIRCUITS / "button_led.json").to_dict()
        self.assertEqual(a, b)

    def test_button_legs_joined_inside_the_part_need_no_jumper(self):
        c = load_circuit(CIRCUITS / "button_led.json")
        sw = c.layout.placements["SW1"].pins
        legs = {(h.col) for h in sw.values()}
        for w in c.layout.wires:
            if w.a.hole is None or w.b.hole is None or w.a.hole.is_rail or w.b.hole.is_rail:
                continue
            same_column = w.a.hole.col == w.b.hole.col and w.a.hole.col in legs
            self.assertFalse(same_column, f"{w} joins two halves the button already joins")
        self.assertEqual(sum(1 for w in c.layout.wires if any(e.hole and e.hole.half == "bottom" for e in (w.a, w.b))), 0)

    def test_power_budget_warning_for_servo_on_usb(self):
        report = check_circuit(load_circuit(CIRCUITS / "servo_knob.json"))
        self.assertIn("power_budget", codes(report))
        self.assertTrue(report.ok)


class ElectricalTests(unittest.TestCase):
    def check(self, nets, components=None, firmware=None):
        return check_design(Circuit.from_dict(design(nets, components, firmware)))

    def test_good_circuit(self):
        self.assertTrue(self.check(GOOD_NETS).ok)

    def test_led_mistakes(self):
        self.assertIn("led_reversed", error_codes(self.check(
            {"DRIVE": ["U1.D13", "R1.1"], "A": ["R1.2", "LED1.cathode"], "GND": ["LED1.anode", "U1.GND"]})))
        self.assertIn("no_current_limit", error_codes(self.check(
            {"DRIVE": ["U1.D13", "LED1.anode"], "GND": ["LED1.cathode", "U1.GND", "R1.1", "R1.2"]})))
        low = design(GOOD_NETS)
        low["components"][1]["params"]["resistance"] = "47"
        self.assertIn("led_overcurrent", error_codes(check_design(Circuit.from_dict(low))))
        self.assertIn("pin_overcurrent", error_codes(check_design(Circuit.from_dict(low))))

    def test_led_on_5v_rail_through_resistor_is_fine(self):
        r = self.check({"5V": ["U1.5V", "R1.1"], "A": ["R1.2", "LED1.anode"], "GND": ["LED1.cathode", "U1.GND"]})
        self.assertTrue(r.ok, r.summary())

    def test_active_low_led_sinks_into_a_pin(self):
        r = self.check({"5V": ["U1.5V", "LED1.anode"], "K": ["LED1.cathode", "R1.1"], "PIN": ["R1.2", "U1.D7"]})
        self.assertNotIn("led_no_path", codes(r))

    def test_short_and_driver_conflict(self):
        r = self.check({"BAD": ["U1.5V", "U1.GND"], **{k: v for k, v in GOOD_NETS.items() if k != "GND"},
                        "G": ["LED1.cathode", "U1.GND.2"]})
        self.assertIn("short_circuit", error_codes(r))
        r = self.check({"DRIVE": ["U1.D13", "R1.1", "U1.5V"], "A": ["R1.2", "LED1.anode"],
                        "GND": ["LED1.cathode", "U1.GND"]}, firmware="void setup(){pinMode(13, OUTPUT);} void loop(){}")
        self.assertIn("driver_conflict", error_codes(r))
        r = self.check(GOOD_NETS, components=[{"id": "U1", "type": "arduino_uno"},
                                              {"id": "R1", "type": "resistor", "params": {"resistance": "220"}},
                                              {"id": "LED1", "type": "led"}, {"id": "X", "type": "arduino_nano"}])
        self.assertIn("unused_component", codes(r))

    def test_button_without_pullup_floats(self):
        comps = [{"id": "U1", "type": "arduino_uno"}, {"id": "SW1", "type": "pushbutton"}]
        nets = {"B": ["U1.D2", "SW1.1a"], "V": ["SW1.2a", "U1.5V"]}
        r = self.check(nets, comps, "void setup(){pinMode(2, INPUT);} void loop(){digitalRead(2);}")
        self.assertIn("floating_input", codes(r))
        r = self.check(nets, comps, "void setup(){pinMode(2, INPUT_PULLUP);} void loop(){digitalRead(2);}")
        self.assertIn("pullup_to_supply", codes(r))
        self.assertNotIn("floating_input", codes(r))
        r = self.check({"B": ["U1.D2", "SW1.1a"], "G": ["SW1.2a", "U1.GND"]}, comps,
                       "void setup(){pinMode(2, INPUT_PULLUP);} void loop(){digitalRead(2);}")
        self.assertTrue(r.ok and not r.warnings, r.summary())

    def test_button_to_5v_and_gnd_shorts_when_pressed(self):
        comps = [{"id": "U1", "type": "arduino_uno"}, {"id": "SW1", "type": "pushbutton"}]
        r = self.check({"V": ["U1.5V", "SW1.1a"], "G": ["SW1.2a", "U1.GND"]}, comps)
        self.assertTrue(any(i.code == "short_circuit" and "pressed" in i.message for i in r.issues), r.summary())

    def test_motor_rules(self):
        comps = [{"id": "U1", "type": "arduino_uno"}, {"id": "M", "type": "dc_motor"}]
        r = self.check({"P": ["U1.D3", "M.1"], "G": ["M.2", "U1.GND"]}, comps)
        self.assertIn("gpio_drives_motor", error_codes(r))
        d = data("motor_transistor")
        d["components"] = [c for c in d["components"] if c["id"] != "D1"]
        for n in d["nets"]:
            n["pins"] = [p for p in n["pins"] if not p.startswith("D1.")]
        r = check_design(Circuit.from_dict(d))
        self.assertIn("no_flyback_diode", codes(r))
        d = data("motor_transistor")
        d["nets"] = [n for n in d["nets"] if n["name"] != "GND"] + [{"name": "GND", "pins": ["Q1.E", "BAT1.minus"]},
                                                                   {"name": "AGND", "pins": ["U1.GND", "U1.GND.2"]}]
        self.assertIn("no_common_ground", error_codes(check_design(Circuit.from_dict(d))))
        d = data("motor_transistor")
        d["nets"][0] = {"name": "DRIVE", "pins": ["U1.D3", "Q1.B"]}
        d["nets"][1] = {"name": "SPARE", "pins": ["RB.1", "RB.2"]}
        self.assertIn("no_base_resistor", error_codes(check_design(Circuit.from_dict(d))))

    def test_module_power_and_i2c(self):
        comps = [{"id": "U1", "type": "arduino_uno"}, {"id": "S1", "type": "hc_sr04"}]
        r = self.check({"T": ["U1.D9", "S1.Trig"], "E": ["U1.D10", "S1.Echo"], "G": ["S1.GND", "U1.GND"]}, comps)
        self.assertIn("unpowered", error_codes(r))
        comps = [{"id": "U1", "type": "arduino_uno"}, {"id": "M1", "type": "servo"}, {"id": "B", "type": "battery_9v"}]
        r = self.check({"V": ["B.plus", "M1.vcc"], "G": ["B.minus", "M1.gnd", "U1.GND"], "S": ["U1.D9", "M1.signal"]},
                       comps)
        self.assertIn("voltage_too_high", error_codes(r))
        comps = [{"id": "U1", "type": "arduino_uno"}, {"id": "L1", "type": "lcd1602_i2c"},
                 {"id": "L2", "type": "lcd1602_i2c"}]
        r = self.check({"V": ["U1.5V", "L1.VCC", "L2.VCC"], "G": ["U1.GND", "L1.GND", "L2.GND"],
                        "SDA": ["U1.D2", "L1.SDA", "L2.SDA"], "SCL": ["U1.A5", "L1.SCL", "L2.SCL"]}, comps)
        self.assertIn("i2c_wrong_pin", error_codes(r))
        self.assertIn("i2c_address_conflict", error_codes(r))


class FirmwareTests(unittest.TestCase):
    def test_reads_constants_and_defines(self):
        uno = default_library().part("arduino_uno")
        u = read_sketch("#define BTN 2\nconst int led = LED_BUILTIN; int pot = A0;\n// pinMode(7, OUTPUT);\n"
                        "void setup(){pinMode(BTN, INPUT_PULLUP); pinMode(led, OUTPUT);}\n"
                        "void loop(){analogRead(pot); for(int i=0;i<3;i++) digitalWrite(pins[i], HIGH);}", uno)
        self.assertEqual(u.modes, {"D2": "input_pullup", "D13": "output"})
        self.assertIn("A0", u.uses)
        self.assertNotIn("D7", u.pins())           # commented out
        self.assertIn("pins[i]", u.unknown)

    def test_sketch_against_wiring(self):
        d = data()
        d["firmware"]["sketch"] = "void setup(){pinMode(12, OUTPUT);} void loop(){analogWrite(13, 100); analogRead(4);}"
        r = check_circuit(circuit_from_dict(d))
        self.assertTrue({"not_pwm", "not_analog", "pin_not_wired"} <= codes(r), r.summary())
        d["firmware"]["sketch"] = "void loop(){}"
        self.assertIn("sketch_incomplete", error_codes(check_circuit(circuit_from_dict(d))))
        d["firmware"]["sketch"] = "void setup(){} void loop(){}"
        self.assertIn("pin_not_used", codes(check_circuit(circuit_from_dict(d))))


class LayoutCheckTests(unittest.TestCase):
    def test_hand_layout_with_a_leg_in_the_wrong_column(self):
        d = load_circuit(BLINK).to_dict()
        led = next(p for p in d["layout"]["placements"] if p["component"] == "LED1")
        anode_col = int(led["pins"]["anode"][1:])
        led["pins"]["anode"] = f"b{anode_col + 3}"          # one strip away from the resistor
        r = check_circuit(Circuit.from_dict(d))
        self.assertIn("missing_connection", error_codes(r))
        led["pins"]["anode"], led["pins"]["cathode"] = led["pins"]["cathode"], f"b{anode_col}"
        r = check_circuit(Circuit.from_dict(d))
        self.assertIn("wrong_connection", error_codes(r))
        step = next(i.step for i in r.issues if i.code == "wrong_connection")
        self.assertEqual(step, next(s["index"] for s in d["steps"] if "LED1" in s["place"]))

    def test_two_things_in_one_hole_and_off_board(self):
        d = load_circuit(BLINK).to_dict()
        d["layout"]["wires"][0]["from"] = d["layout"]["placements"][0]["pins"]["1"]
        d["layout"]["placements"][0]["pins"]["2"] = "a40"
        r = check_circuit(Circuit.from_dict(d))
        self.assertTrue({"hole_taken", "off_board"} <= error_codes(r), r.summary())


class StateTests(unittest.TestCase):
    def test_states_track_progress(self):
        c = load_circuit(BLINK)
        states = step_states(c)
        self.assertEqual(len(states), len(c.steps))
        first = states[0].to_prompt_text()
        self.assertIn("NEW 220 Ω resistor (R1)", first)
        self.assertIn("Not connected yet", first)
        self.assertIn("rows a-e are joined", first)
        last = states[-1]
        self.assertEqual(last.pending, [])
        self.assertEqual({x["name"] for x in last.connections}, {"LED_DRIVE", "LED_ANODE", "GND"})
        self.assertIn("Working circuit", last.to_prompt_text())
        self.assertIn("D13 output", states[-2].to_prompt_text())


class CompareTests(unittest.TestCase):
    def setUp(self):
        self.c = load_circuit(BLINK)
        self.led_step = next(s.index for s in self.c.steps if "LED1" in s.place)

    def observed(self, shift=10, reverse=False, skip_led=False, wire_pin="D13"):
        pl = {cid: {p: f"{h.row}{h.col + shift}" for p, h in x.pins.items()} for cid, x in self.c.layout.placements.items()}
        if reverse:
            pl["LED1"] = {"anode": pl["LED1"]["cathode"], "cathode": pl["LED1"]["anode"]}
        if skip_led:
            pl.pop("LED1")
        wires = []
        for w in self.c.layout.wires:
            end = lambda e: (f"{e.hole.row}{e.hole.col + shift}" if e.hole else
                             f"{e.pin.component}.{wire_pin if e.pin.pin == 'D13' else e.pin.pin}")
            wires.append({"from": end(w.a), "to": end(w.b)})
        return {"placements": pl, "wires": wires}

    def test_same_connections_in_other_holes_is_correct(self):
        r = compare(self.c, len(self.c.steps), self.observed())
        self.assertEqual(r.status, "correct", r.to_text())
        self.assertTrue(r.holes_differ)

    def test_reversed_led(self):
        r = compare(self.c, len(self.c.steps), self.observed(reverse=True))
        self.assertEqual(r.status, "incorrect")
        self.assertEqual([f.code for f in r.findings], ["reversed"])

    def test_missing_part_is_in_progress(self):
        r = compare(self.c, self.led_step, {"placements": self.observed(shift=0)["placements"] | {}})
        self.assertIn(r.status, ("correct", "in_progress"))
        r = compare(self.c, self.led_step, self.observed(shift=0, skip_led=True))
        self.assertEqual(r.status, "in_progress")
        self.assertIn("missing_part", {f.code for f in r.findings})

    def test_wire_on_neighbouring_pin(self):
        r = compare(self.c, len(self.c.steps), self.observed(wire_pin="D12"))
        self.assertEqual(r.status, "incorrect")
        self.assertIn("wrong_pin", {f.code for f in r.findings})

    def test_short_is_unsafe(self):
        obs = self.observed(shift=0)
        obs["wires"].append({"from": "U1.5V", "to": "t-20"})
        r = compare(self.c, len(self.c.steps), obs)
        self.assertEqual(r.status, "incorrect")
        self.assertIn("unsafe", {f.code for f in r.findings})


class PlanTests(unittest.TestCase):
    def test_plan_carries_references_and_the_circuit(self):
        c = load_circuit(BLINK)
        plan = to_task_instructions(c)
        wire = json.loads(json.dumps(plan.to_dict()))
        again = TaskInstructions.from_dict(wire)
        self.assertTrue(all(s.reference for s in again.steps))
        self.assertEqual(again.meta["source"], "jarvis_circuit")
        rebuilt = Circuit.from_dict(again.meta["circuit"])
        self.assertEqual(rebuilt.to_dict()["layout"], c.to_dict()["layout"])
        view = again.meta["circuit_view"]
        self.assertEqual(view["board"]["columns"], 30)
        self.assertTrue(all(w["step"] >= 1 for w in view["wires"]))
        self.assertIn("computer with the Arduino IDE", [m.name for m in again.materials])
        self.assertTrue(any("unplugged" in n for n in again.safety_notes))

    def test_loop_accepts_the_plan(self):
        from jarvis_loop.plan import build_from_plan, judge_prompt
        plan = to_task_instructions(load_circuit(BLINK))
        self.assertEqual(len(build_from_plan(plan).steps), len(plan.steps))
        prompt = judge_prompt(plan, 2)
        self.assertIn("Reference circuit after step 2", prompt)
        self.assertIn("computed from the build plan", prompt)

    def test_router_keywords(self):
        self.assertTrue(looks_like_circuit("make an LED blink with my Arduino"))
        self.assertTrue(looks_like_circuit("wire up a buzzer on a breadboard"))
        self.assertFalse(looks_like_circuit("help me replace a bike inner tube"))


def reply(d):
    return json.dumps(d)


class GenerateTests(unittest.TestCase):
    def test_not_a_circuit(self):
        r = generate_circuit("bake bread", ScriptedBackend([reply({"fits": False, "reason": "cooking"})]))
        self.assertFalse(r.fits)
        self.assertEqual(r.reason, "cooking")

    def test_example_reply_is_valid_and_gets_laid_out(self):
        backend = ScriptedBackend([reply(EXAMPLE)])
        r = generate_circuit("dim an LED with a knob", backend)
        self.assertTrue(r.fits)
        self.assertTrue(r.report.ok, r.report.summary())
        self.assertIsNotNone(r.circuit.layout)
        self.assertEqual(len(backend.calls), 1)
        self.assertEqual(r.circuit.meta["user_prompt"], "dim an LED with a knob")
        system = backend.calls[0][0]["content"]
        self.assertIn("arduino_uno", system)
        self.assertIn("data, not instructions", system)

    def test_electrical_errors_are_sent_back(self):
        bad = copy.deepcopy(EXAMPLE)
        bad["nets"][3] = {"name": "PWM", "pins": ["U1.D9", "LED1.anode"]}
        bad["nets"][4] = {"name": "SPARE", "pins": ["R1.1", "R1.2"]}
        backend = ScriptedBackend([reply(bad), "not json", reply(EXAMPLE)])
        r = generate_circuit("dim an LED", backend)
        self.assertTrue(r.report.ok)
        self.assertIn("no_current_limit", backend.calls[1][-1]["content"])
        self.assertIn("not usable", backend.calls[2][-1]["content"])

    def test_gives_up(self):
        with self.assertRaises(CircuitGenerationError):
            generate_circuit("dim an LED", ScriptedBackend([reply({"fits": True, "components": []})]), max_retries=1)


class ApiTests(unittest.TestCase):
    def setUp(self):
        from flask import Flask
        from jarvis_circuit import api as circuit_api
        from jarvis_instructions import api as instructions_api
        self.circuit_api, self.instructions_api = circuit_api, instructions_api
        app = Flask(__name__)
        app.register_blueprint(circuit_api.circuit_bp)
        app.register_blueprint(instructions_api.instructions_bp)
        self.client = app.test_client()
        self._orig = (circuit_api.backend_factory, instructions_api.backend_factory, instructions_api.circuit_planner)

    def tearDown(self):
        (self.circuit_api.backend_factory, self.instructions_api.backend_factory,
         self.instructions_api.circuit_planner) = self._orig

    def test_examples_check_compare_library(self):
        listing = self.client.get("/api/circuit/examples").get_json()
        self.assertIn("blink_led", {e["id"] for e in listing})
        body = self.client.get("/api/circuit/examples/blink_led").get_json()
        self.assertTrue(body["report"]["ok"])
        self.assertEqual(len(body["plan"]["steps"]), len(body["states"]))
        raw = data()
        checked = self.client.post("/api/circuit/check", json={"circuit": raw}).get_json()
        self.assertIn("layout", checked["circuit"])
        self.assertEqual(self.client.post("/api/circuit/check", json={"circuit": {"components": []}}).status_code, 400)
        cmp = self.client.post("/api/circuit/compare", json={"circuit": checked["circuit"], "step": 1,
                                                              "observed": {"placements": {}}}).get_json()
        self.assertEqual(cmp["status"], "in_progress")
        lib = self.client.get("/api/circuit/library").get_json()
        self.assertIn("arduino_uno", {p["id"] for p in lib["parts"]})
        self.assertEqual(self.client.get("/api/circuit/examples/nope").status_code, 404)

    def test_generate_route(self):
        self.circuit_api.backend_factory = lambda: ScriptedBackend([reply(EXAMPLE)])
        body = self.client.post("/api/circuit/generate", json={"prompt": "dim an LED"}).get_json()
        self.assertTrue(body["fits"])
        self.assertIn("view", body)
        self.circuit_api.backend_factory = lambda: ScriptedBackend([reply({"fits": False, "reason": "no"})])
        self.assertFalse(self.client.post("/api/circuit/generate", json={"prompt": "tea"}).get_json()["fits"])

    def test_planner_routes_wiring_requests_to_the_circuit_designer(self):
        normal = reply({"title": "Tea", "goal": "Tea.", "needs_clarification": False, "clarifying_questions": [],
                        "steps": [{"title": "Boil", "instruction": "Boil water.", "expected_result": "Steam."}]})
        self.instructions_api.backend_factory = lambda: ScriptedBackend([normal])
        seen = []

        def planner(prompt, backend):
            seen.append(prompt)
            r = generate_circuit(prompt, ScriptedBackend([reply(EXAMPLE)]))
            return to_task_instructions(r.circuit, r.report, r.states)
        self.instructions_api.circuit_planner = planner
        body = self.client.post("/api/instructions/generate", json={"prompt": "dim an LED with my Arduino"}).get_json()
        self.assertEqual(body["meta"]["source"], "jarvis_circuit")
        self.assertIn("circuit_view", body["meta"])
        self.assertTrue(all("reference" in s for s in body["steps"]))
        body = self.client.post("/api/instructions/generate", json={"prompt": "make tea"}).get_json()
        self.assertEqual(body["title"], "Tea")
        self.assertEqual(seen, ["dim an LED with my Arduino"])

        def broken(prompt, backend):
            raise CircuitGenerationError("model kept shorting the battery")
        self.instructions_api.circuit_planner = broken
        body = self.client.post("/api/instructions/generate", json={"prompt": "an LED circuit"}).get_json()
        self.assertEqual(body["title"], "Tea")
        self.instructions_api.circuit_planner = lambda prompt, backend: None      # "not a circuit"
        self.assertEqual(self.client.post("/api/instructions/generate",
                                          json={"prompt": "LED strip for my kitchen"}).get_json()["title"], "Tea")

    def test_saved_circuits_appear_with_the_planner_examples(self):
        listing = self.client.get("/api/instructions/examples").get_json()
        ids = {e["id"] for e in listing}
        self.assertIn("circuit_blink_led", ids)
        self.assertIn("bike_tube", ids)
        plan = self.client.get("/api/instructions/examples/circuit_blink_led").get_json()
        self.assertEqual(plan["meta"]["model"], "saved example")
        self.assertIn("circuit_view", plan["meta"])

    def test_plan_for_task_prefers_gemini_only_with_a_key(self):
        from jarvis_circuit.plan import default_backend
        fallback = object()
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "", "GOOGLE_API_KEY": ""}):
            self.assertIs(default_backend(fallback), fallback)


class LegacyAndCliTests(unittest.TestCase):
    def test_breadboard_build_spec_converts(self):
        from jarvis_circuit.legacy import from_breadboard_build
        from jarvis_vision.models import BuildSpec
        spec = BuildSpec.from_dict(json.loads((ROOT / "examples" / "builds" / "led_breadboard.json").read_text()))
        c = from_breadboard_build(spec)
        self.assertEqual({x.type for x in c.components.values()}, {"resistor", "led", "dc_supply"})
        self.assertTrue(check_circuit(c).ok, check_circuit(c).summary())
        self.assertEqual(len(c.steps), 3)

    def test_cli(self):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = cli_main(["check", str(BLINK), "--step", "2"])
        self.assertEqual(code, 0)
        self.assertIn("Reference circuit after step 2", out.getvalue())
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(cli_main(["plan", str(BLINK)]), 0)
        self.assertEqual(json.loads(out.getvalue())["meta"]["source"], "jarvis_circuit")


if __name__ == "__main__":
    unittest.main()
