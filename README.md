# Jarvis-project
An AI assistant that observes a user's workspace, provides step-by-step guidance for hands-on tasks, and monitors progress to correct mistakes in real time. Starting with LEGO assembly, JARVIS aims to support a wide range of physical tasks through computer vision and multi-agent AI.


## Run the whole assistant

Type a task, get a plan, and have Jarvis follow it through your camera, point out mistakes and
answer questions, from the terminal:

```
cd Python
python -m jarvis_loop.demo --plan examples/instructions/paper_airplane.json     # no camera, key or model
python -m jarvis_loop.live --task "help me replace a bike inner tube" --gemini --mic
```

Details: [docs/loop/README.md](docs/loop/README.md). The parts: instruction generation
([docs/instructions](docs/instructions/README.md)), vision (below), the live loop
([docs/loop](docs/loop/README.md)), the 3D assembly graph for LEGO, furniture and CAD builds
([docs/assembly](docs/assembly/README.md)), and the circuit model for wiring and Arduino projects
([docs/circuit](docs/circuit/README.md)).

## Try the vision demo

Take a photo of your LEGO parts, and Jarvis lists what you have, compares it with what a build needs, offers builds you can make, and walks you through one step by step.

### 1. Get the code
```
git clone https://github.com/Learning-Operator/Jarvis-project.git   # skip if already cloned
cd Jarvis-project
git fetch && git checkout vision/image-recognition
```

### 2. Add your own Gemini key
Make a free key at https://aistudio.google.com/apikey. Use your own: the free tier allows about 20 requests per day per model, so a shared key runs out fast.

Create a file named `.env` in the repo root (or in `Python/`). Never commit it.
```
GEMINI_API_KEY=your_key_here
GEMINI_MODEL=gemini-3.6-flash
GEMINI_FALLBACK_MODEL=gemini-3.5-flash
BRICKSET_API_KEY=unused
```
`BRICKSET_API_KEY=unused` is a placeholder; the existing instruction loader stops the server if it is missing.

### 3. Run the tests (no key needed)
```
cd Python
pip install flask jsonschema python-dotenv
python3 -m unittest discover -s tests
```

### 4. Run the app
Terminal 1:
```
cd Python
python3 server.py
```
Terminal 2:
```
cd frontend
npm install
npm run dev
```
Open http://localhost:5173.

### 5. What to try
- Drop in a photo of loose parts. You get an outlined photo, the steps Jarvis took, and the parts list.
- Click **Show saved builds** for options with 3D previews, then **Build this** to be walked through it. No key needed.
- Click **Design something for me** after a photo to have the model invent builds from your parts. Each design is checked for missing parts, overlaps and floating bricks. Not yet tested much on real Gemini.

### No key, no browser
```
cd Python
python3 -m jarvis_vision.demo
python3 -m jarvis_vision.ldraw examples/ldraw/stacked_bricks.ldr --out /tmp/stacked.json
```

### Troubleshooting
- `Gemini returned HTTP 503`: the model is overloaded; wait and retry.
- `HTTP 429`: your daily free-tier limit is used up; wait for the reset (about midnight Pacific), turn on billing, or set `GEMINI_MODEL` to another model.
- `BRICKSET_API_KEY isn't set`: add the placeholder line above.

### Known limits
The buildability checker looks at geometry only (no tipping or balance). Jarvis reads which parts you have and how many, not where they sit.
