# Touch-Free-Virtual-Drawing
Draw in the air. A webcam tracks the marker's color blob in HSV space, records its centroid every frame, smooths the trajectory, and paints it on a virtual canvas. Colours, brush size, tools (pen, line, rectangle, circle, eraser), undo, clear and save are controlled by hovering the marker over toolbar buttons (no mouse needed).

## Setup
```bash
python -m venv venv && source venv/bin/activate     # Windows: venv\Scripts\activate
pip install -r requirements.txt
python air_canvas.py                # default: green marker, Kalman smoothing
```
Useful options: `--color {green,blue,yellow,pink,orange}`, `--smoothing {off,ema,kalman}`, `--alpha 0.5` (EMA), `--camera 1`, `--min-area 150`.

## User guide
1. **Choose a marker**: a saturated, matte, solid-colour object (cap of a pen, sticky note on a stick, glove tip). Avoid colours that appear in your background or skin (orange/red are risky).
2. **Calibrate** (≈10 s): hold the marker in view and **left-click on it** in the window. The HSV range is set automatically.
   Fine-tune with `t` (HSV trackbars + mask view); press `j` to save to `hsv_config.json` (loaded automatically next run).
   Or press `1`–`5` for presets (green, blue, yellow, pink, orange).
3. **Draw**: move the marker below the toolbar. The cursor dot follows the smoothed position. Take the marker out of view (or move it into the toolbar) to lift the "pen".
   **Shapes** (Line / Rect / Circle): move the marker to the start point and drag; a live preview follows you. **Hide the marker** (close your hand around it) or move it into the toolbar to place the shape. Circle = centre at the start point, radius to the marker.
   **Undo** reverts the last stroke, shape, erase or clear (up to 20 steps).
4. **Press a button**: hold the marker on it ~0.7 s (a yellow bar fills). Holding on `+`/`-` repeats.

| Key | Action | Key | Action |
|---|---|---|---|
| `click` | sample marker colour | `k` | cycle smoothing off → EMA → Kalman |
| `1`–`5` | colour presets | `[` `]` | brush size − / + |
| `t` | HSV tuning window | `m` | show binary mask |
| `j` | save HSV config | `c` / `s` | clear / save PNG |
| `r` | start/stop recording (demo video) | `h` / `q` | help / quit |
| `p` `l` `b` `o` `e` | pen, line, box (rect), circle, eraser | `z` | undo |

Outputs (PNGs, recordings) go to `outputs/`.

## How it works
| Stage | Method | Why |
|---|---|---|
| Pre-processing | Gaussian blur 7×7, BGR→HSV | HSV separates colour (H) from lighting (V), so it is more robust than RGB thresholds |
| Segmentation | `cv2.inRange` + morphological open/close | removes speckle noise, fills holes |
| Localisation | largest contour (min area) → centroid from image moments | ignores small distractors; sub-pixel centroid |
| Smoothing | EMA `s=αp+(1-α)s` or constant-velocity **Kalman** (state x,y,vx,vy) | removes hand tremor/detector noise; Kalman has less lag for the same smoothness |
| Stroke logic | pen-up after >5 lost frames or a >150 px jump | prevents stray lines on tracking glitches |
| UI | two-row toolbar, dwell-time hover buttons | touch-free control |
| Shapes & undo | shape drawn from anchor point to live marker position, committed on pen-up; undo = canvas snapshots taken at stroke start (only stored if the canvas changed) | covers every tool, simple and robust |
| Responsiveness | threaded camera reader, always processes the newest frame | avoids buffered-frame lag |

## Evaluation (for the report)
```bash
python air_canvas.py   # press r to record a clip, or film one with your phone
python evaluate.py --video clips/green_slow.mp4 --color green
```
It prints and saves (`results/smoothing_eval.csv`, `results/trajectory_comparison.png`): detection rate, detector latency/FPS,
jitter, lag and jitter reduction for raw / EMA (α = 0.7, 0.5, 0.3) / Kalman.

**Suggested experiments** (each gives a table or figure and a "why" discussion):
- Lighting: daylight, warm lamp, dim room. Background: plain wall vs cluttered with similar hue.
- Marker colour and speed: slow, normal, fast strokes (motion blur, loss of detection).
- Smoothing comparison: jitter reduction vs lag trade-off (EMA α sweep vs Kalman).
- Failure cases for the demo: marker leaves frame, same-colour object in background, occlusion by hand.
- User test: 3–5 people draw a circle, a square and their name; record completion time and a 1–5 ease-of-use score.

## Dataset note
This method is classical (no training), so no large dataset is required. Build a **small self-recorded test set** (10–20 clips, ~10–20 s each,
varied lighting, backgrounds, speeds) and describe it in the report (resolution, camera, conditions, number of frames). If you want ground truth,
label the marker centre in a sample of frames (e.g., every 10th) and compute pixel error against the detector. You may also use clips from
[Kaggle](https://www.kaggle.com/) (search "object tracking", "hand gesture", or "colour object detection") for extra failure-case analysis;
check each dataset's licence and cite it in the report.

## Project structure
```
air_canvas.py     application (tracker, smoothers, toolbar, UI)
evaluate.py       tracking/smoothing metrics, CSV + plot
requirements.txt
outputs/          saved drawings and demo recordings
results/          evaluation output
```

## Troubleshooting
- *Marker not detected*: press `m`, check the mask; re-sample by clicking the marker; increase lighting; use `t` to widen S/V minimums.
- *Jittery line*: press `k` until Kalman/EMA; lower `--alpha`. *Laggy line*: raise `--alpha` or use Kalman.
- *Camera won't open*: try `--camera 1`; on macOS grant camera permission to the terminal.
