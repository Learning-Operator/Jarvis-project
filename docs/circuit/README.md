# Circuit model (`Python/jarvis_circuit/`)

The internal model for **wiring and Arduino projects**, separate from the 3D assembly graph
([docs/assembly](../assembly/README.md)). An assembly is defined by where rigid parts sit; a circuit
is defined by **what is electrically joined**. Two breadboards that join the same pins are the same
circuit, even when every part is in a different hole.

```
Library      parts as data (library/components.json): pins, aliases, leg spacing, polarity,
             pins joined inside the part, electrical limits. Models pick parts, never invent pins.
Component    one physical part (R1, LED1, U1) -> a library part + its values ("220", "red")
Net          the intended connections: a set of pins, e.g. ["U1.D13", "R1.1"]   (a hyperedge)
Layout       how it is built: each on-board leg's hole ("c5"), every jumper wire ("U1.D13" -> "a5")
Step         parts and wires added in this step; or a power / upload / test step
Firmware     the Arduino sketch, checked against the wiring
```

**Nets are computed, not assumed.** Code derives the nets a layout really makes
(breadboard strips, rails, wires, and pins joined inside a part such as an Arduino's GND pins or a
push button's leg pairs) and compares them with the intended nets.

## Breadboard conventions

Holes are named as printed: row letter and column number, `a1` ... `j30`. Rails are `t+5`, `t-5`
(top plus/minus at column 5) and `b+5`, `b-5`. In one column rows a-e are joined, rows f-j are
joined, and the centre gap separates the halves; rails run the whole length. Boards:
`breadboard_half` (30 columns), `breadboard_full` (63), `breadboard_mini` (17, no rails), or `none`.

Parts mount three ways: `inline` (legs in one row: resistors, LEDs, sensor modules), `straddle`
(across the gap: push buttons, Arduino Nano) or `offboard` (Arduino Uno, servo, motor, battery:
wires go to their pins).

## Writing a circuit

Only the parts and nets are required; `layout` and `steps` are filled in by `layout.complete` when
missing. See [`examples/circuits/`](../../Python/examples/circuits).

```json
{"id": "blink_led", "name": "Blink an LED", "board": "breadboard_half",
 "components": [{"id": "U1", "type": "arduino_uno"},
                {"id": "R1", "type": "resistor", "params": {"resistance": "220"}},
                {"id": "LED1", "type": "led", "params": {"color": "red"}}],
 "nets": [{"name": "LED_DRIVE", "pins": ["U1.D13", "R1.1"]},
          {"name": "LED_ANODE", "pins": ["R1.2", "LED1.anode"]},
          {"name": "GND", "pins": ["LED1.cathode", "U1.GND"]}],
 "firmware": {"target": "U1", "sketch": "void setup() { pinMode(13, OUTPUT); } ..."},
 "behaviour": "The red LED turns on and off once a second."}
```

Pin names accept aliases (`LED1.long`, `U1.13`, `U1.LED_BUILTIN`). Values accept `220`, `4.7k`,
`4k7`, `10uF`.

## Automatic layout and steps

As with LEGO grid positions, a model is good at nets and bad at hole numbers, so code places parts:
the first supply net (5V) goes on the top `+` rail and ground on the top `-` rail; each on-board part
gets the leftmost position where every leg lands in a strip that is free or already belongs to that
leg's net; strips of one net are joined with jumpers, rail nets get one jumper per strip, and
off-board pins get a jumper to their net. Wire colours follow convention (red supply, black ground).
Steps place one part at a time with the jumpers that become complete, then the Arduino's power
wires, its signal wires, other off-board parts, batteries last, then upload and test.

## Checks

`check_circuit(circuit)` reports each problem once, at the first step where it appears.

| Kind | Codes |
|---|---|
| Layout | `off_board`, `hole_taken`, `wrong_connection` (a leg in the wrong column), `missing_connection`, `unplaced` |
| Electrical | `short_circuit` (incl. "when the button is pressed"), `supply_conflict`, `driver_conflict`, `no_current_limit`, `led_overcurrent`, `pin_overcurrent`, `led_reversed`, `led_no_path`, `no_base_resistor`, `gpio_drives_motor`, `no_flyback_diode`, `unpowered`, `no_ground`, `voltage_too_high`/`low`, `power_budget`, `i2c_wrong_pin`, `i2c_address_conflict`, `floating_input`, `pullup_to_supply`, `no_common_ground`, `capacitor_reversed`, `component_shorted`, `switch_always_closed`, `dangling_pin` |
| Sketch | `sketch_incomplete`, `no_such_pin`, `not_pwm`, `not_analog`, `analog_only`, `no_pinmode`, `pin_not_wired`, `pin_not_used`, `serial_pin`, `i2c_not_started` |

The electrical checks are graph checks with simple DC arithmetic: they follow every path from a
supply or output pin to ground, summing resistance and LED forward voltage, so "LED without
resistor", "47 ohm gives 64 mA" and "LED backwards" come out exactly. They are not a simulator
(no capacitor timing, no transistor gain, no analog behaviour). The sketch reader follows simple
constants and `#define`s; pins computed at run time are reported as unchecked.

## State per step and the live loop

`step_states(circuit)` gives one `CircuitState` per step; `to_prompt_text()` is what the main model
reads (parts with their holes, new wires, the connections that must exist now, what is still to be
connected, the next step). `to_task_instructions(circuit)` makes the plan the loop follows: every
step carries that text in `reference`, and `meta.circuit` / `meta.circuit_view` hold the circuit
and what the page draws.

**Jarvis's own planner uses it automatically.** `POST /api/instructions/generate` and
`python -m jarvis_loop.live --task ...` send requests that mention electronics (Arduino, LED,
breadboard, servo, ...) to `plan_for_task` first. The model decides whether it is a wiring project
(`fits`), picks library parts, names the nets and writes the sketch; errors are sent back to fix
(2 retries); code lays out the board and writes the steps. Anything it declines or cannot design
falls back to the normal planner. Uses Gemini when `GEMINI_API_KEY` is set, else the instruction
model. Saved circuits appear in the planner's examples as `circuit_<name>`, and the web page draws
the breadboard with a step slider (planner) and the current step's board (live guidance).

## Checking a real board

`compare(circuit, step, observed)` takes what was seen (`{"placements": {"R1": {"1": "a12", ...}},
"wires": [{"from": "U1.D13", "to": "c12"}]}`), from a vision model or from the person, and compares
**connections**, not holes. It answers `correct`, `in_progress` or `incorrect` with `missing_part`,
`extra_part`, `reversed`, `wrong_connection`, `wrong_pin`, `missing_connection` and `unsafe`
(a short, an LED without its resistor, ...). Joining something a later step joins anyway is not a
mistake. Nothing produces `observed` from the camera yet.

```bash
cd Python
python -m jarvis_circuit check examples/circuits/blink_led.json             # problems + every step
python -m jarvis_circuit layout examples/circuits/button_led.json           # holes, wires, steps filled in
python -m jarvis_circuit plan examples/circuits/blink_led.json > plan.json
python -m jarvis_loop.live --plan plan.json --gemini                        # follow it on camera
python -m jarvis_circuit generate "make a night light with a photoresistor" --out night.json   # needs a model
python -m jarvis_circuit from-build examples/builds/led_breadboard.json     # older breadboard specs
```

## HTTP

`/api/circuit/...` (documented at the top of `jarvis_circuit/api.py`): `status`, `library`,
`generate`, `check`, `compare`, `examples`, `examples/<id>`. `generate` and `check` return the
circuit, bill of materials, report, states, view and a `plan` that `POST /api/loop/sessions`
accepts as is.

## Adding a part

Add an entry to `jarvis_circuit/library/components.json`: `mount`, `pins` (with `role`, and
`aliases`, `caps`, `voltage`, `supply_v` where they apply), leg spacing (`span` or `offsets`, or
`straddle`), `internal` pin groups, and `electrical` (`resistors`, `junctions` for LEDs and diodes,
`loads`, `switches`, `channels` for transistors, `current_ma`). The library test checks that every
entry is consistent.

## Limits

- Rails are continuous (some full-size boards split them in the middle).
- No soldered builds, perfboard or PCBs; no 3.3 V boards (ESP32) in the library yet.
- Multi-pin modules' pin order differs between sellers (the DHT11 entry says so); the plan uses the library's order.
- The live loop's judge reads the reference from photos; holes are hard to read from a camera, so
  a reliable `observed` input for `compare` is future work.
