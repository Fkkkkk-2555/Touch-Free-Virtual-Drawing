# Touch-Free-Virtual-Drawing
Draw in the air. A webcam tracks the marker's color blob in HSV space, records its centroid every frame, smooths the trajectory, and paints it on a virtual canvas. Colours, brush size, tools (pen, line, rectangle, circle, eraser), undo, clear and save are controlled by hovering the marker over toolbar buttons (no mouse needed).

# Virtual Touch-Free Air Canvas

A touch-free drawing application. The user draws on a virtual canvas by moving a **green marker** in front of a webcam. The marker is found with **HSV colour thresholding**, its **centroid** is computed with image moments, the path is **smoothed with a 3-point running mean**, and brush colour/size are changed by **holding the marker over on-screen buttons** (no mouse or keyboard needed).

Course project: Computer Vision, 2026. Team: [FILL: team name]. Report: [FILL: file name or link].

## Contents
1. [Features](#features)
2. [Setup](#setup)
3. [Quick start](#quick-start)
4. [Command-line options](#command-line-options)
5. [Controls](#controls)
6. [How it works](#how-it-works)
7. [Datasets and how to run on them](#datasets-and-how-to-run-on-them)
8. [Reproducing the results in the report](#reproducing-the-results-in-the-report)
9. [Team roles](#team-roles)
10. [Limitations and troubleshooting](#limitations-and-troubleshooting)

## Features
- Live webcam capture, mirrored so movement feels natural.
- HSV segmentation of the marker with **live trackbars** to adjust thresholds for different lighting.
- Gaussian blur and morphological opening/closing to clean the mask.
- Largest-contour centroid (`cv2.moments`) with a minimum-area filter (`--min-area`, default 150 px).
- **Smoothing:** 3-point running mean of the centroid; tracking history is cleared when the marker is lost.
- **Jump filter:** a movement larger than `MAX_JUMP` (100 px) between frames is treated as a tracking error and no line is drawn.
- **Touch-free toolbar:** six brush colours, three brush sizes (4, 10, 20 px) and CLEAR, selected by holding the marker on a button for 0.4 s (progress bar shown). Drawing is paused while the marker is in the toolbar.
- Same controls also available by mouse click, keyboard, and a **Brush Controls** slider window, all kept in sync.
- Input sources: webcam, a **video file** (`--video`), or a **folder of images** (`--image-dir`).
- Optional extra brush colours loaded from a colour CSV (`--color-csv`).
- Debug windows for the HSV mask and a raw-versus-smoothed centroid comparison.

## Setup
Requires Python 3.8 or newer and a webcam (webcam is not needed for `--video` / `--image-dir`).

```bash
git clone [FILL: repository URL]
cd [FILL: repository folder]
python -m venv venv
venv\Scripts\activate            # Windows   (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt  # opencv-python, numpy
```

## Quick start
```bash
python air_canvas.py             # [FILL: replace with your script's file name if different]
```
1. Hold the green marker in view. In the **HSV Controls** window, adjust the min/max sliders until the **Role 1 - HSV Color Mask** window shows the marker as a white blob and the background as black.
2. Move the marker below the toolbar to draw. Hold it on a toolbar button to change colour or size.
3. Press `q` or `Esc` to quit.

Default green range: H 35-85, S 70-255, V 50-255.

For a cleaner demo (no debug windows or sliders): `python air_canvas.py --no-debug --no-brush-sliders`

## Command-line options
| Option | Default | Description |
|---|---|---|
| `--camera N` | `0` | Webcam index. Try `1` or `2` if the wrong camera opens. |
| `--video PATH` | none | Run on a video file instead of the webcam (not mirrored). The program ends when the video ends. |
| `--image-dir PATH` | none | Run on every `.png/.jpg/.jpeg/.bmp` found recursively in a folder (sorted by path, ~150 ms per image). Annotation files are ignored. |
| `--color-csv PATH` | none | Load up to 4 extra brush colours from a CSV (see format below). The **first CSV colour also sets the initial HSV range** (hue ±15, saturation ±60, value ±60), so the tracker no longer starts on green. |
| `--min-area A` | `150` | Minimum blob area in pixels; smaller blobs are ignored. Must be > 0. Increase it if small noise is detected, decrease it for a small or distant marker. |
| `--no-tuning` | off | Hide the HSV Controls trackbars and use the initial range. |
| `--no-debug` | off | Hide the Role 1 mask and Role 2 comparison windows. |
| `--no-brush-sliders` | off | Hide the Brush Controls slider window (on-screen buttons still work). |

All frames are resized to 640x480.

## Controls
**Toolbar (hold the marker for 0.4 s, or click with the mouse):**
Blue, Red, Green, Yellow, Purple, White | brush size S (4 px), M (10 px), L (20 px) | CLEAR.
The selected colour and size have a white border. The toolbar zone is the top ~114 px of the frame; drawing is paused there. After a button is pressed, move off it and back on to press it again.

**Keyboard** (focus on a video window):
| Key | Action |
|---|---|
| `1`-`9` | Select brush colour by position in the palette |
| `n` | Next brush colour |
| `+` / `=` | Brush size +2 |
| `-` / `_` | Brush size -2 |
| `c` | Clear canvas and centroid paths |
| `d` | Save centroid + mask snapshot to `figure_4_2_centroid.png` (marker must be visible) |
| `s` | Save `role2_live_comparison.png` if the debug view is on and the marker has been tracked for at least 2 frames; otherwise save `role3_drawing_demo.png` |
| `q` / `Esc` | Quit |

**Windows:** Role 3 - Live Air Canvas (main view with toolbar), Role 3 - Drawing Canvas (strokes only), Role 1 - HSV Color Mask, Role 2 - Centroid Comparison (raw in red, smoothed in blue), HSV Controls, Brush Controls.

## How it works
```
Frame -> (mirror if webcam) -> resize 640x480 -> Gaussian blur 7x7 -> BGR to HSV
      -> cv2.inRange (HSV thresholds) -> morphological open, then close (5x5)
      -> largest contour (area >= min-area) -> centroid x = m10/m00, y = m01/m00
      -> 3-point running mean -> toolbar check -> jump filter -> draw line on canvas -> overlay
```
| Stage | Detail |
|---|---|
| Colour space | HSV separates hue from brightness, so it is more robust to lighting than RGB. |
| Mask clean-up | Gaussian blur, opening (removes speckle), closing (fills holes). |
| Centroid | `cv2.findContours` (external), largest contour, `cv2.moments`. Returns `(None, None)` if no blob >= `--min-area`. |
| Smoothing | `CentroidTracker` keeps the last 3 centroids (`deque(maxlen=3)`); the smoothed point is their rounded mean. With fewer than 3 points it averages those available. The history is emptied when the marker is lost, so tracking restarts cleanly. |
| Drawing | `DrawingCanvas` draws anti-aliased lines between consecutive smoothed points. A jump above `MAX_JUMP = 100` px skips the segment. A lost marker ends the stroke. |
| UI | `Toolbar`: the button chosen is the one whose centre is nearest to the marker's x-coordinate (gaps do not reset the timer); the zone extends 20 px below the buttons (`TOOLBAR_MARGIN`). |

Key constants (top of the code): `DEFAULT_LOW/HIGH`, `DWELL_SECONDS = 0.4`, `MAX_JUMP = 100`, `TOOLBAR_MARGIN = 20`, `BRUSH_SIZES`.

### Colour CSV format
`--color-csv` reads a CSV with a header row. It needs a name column (`color_name`, `name` or `color`) and `r`, `g`, `b` (or `red`, `green`, `blue`) columns with values 0-255. Example:
```
color_name,r,g,b
Orange,255,165,0
Teal,0,128,128
```
Rows whose numbers cannot be parsed are skipped; a row **missing** the r/g/b columns is loaded as black. Check your header before use. [FILL: state which file you used, e.g. `wiki-color-list.txt`, and confirm its columns.]

## Datasets and how to run on them
The method needs no training; datasets are used to test the pipeline on inputs other than the live webcam. Datasets are **not stored in the repository**; download them from Kaggle (free account and API token required: https://www.kaggle.com/docs/api).

| Purpose | Dataset | Used with |
|---|---|---|
| Hand-gesture images | https://www.kaggle.com/datasets/nomihsa965/hand-detection-dataset-vocyolo-format | `--image-dir` |
| Object-tracking videos (e.g., ball, mug) | https://www.kaggle.com/datasets/angevalli/videos-for-object-tracking | `--video` |
| Colour list | https://www.kaggle.com/datasets/pypiahmad/color-detection-dataset | `--color-csv` |

```bash
pip install kaggle
mkdir -p data
kaggle datasets download -d nomihsa965/hand-detection-dataset-vocyolo-format -p data --unzip
kaggle datasets download -d angevalli/videos-for-object-tracking -p data --unzip
kaggle datasets download -d pypiahmad/color-detection-dataset -p data --unzip
```
Run the application on them:
```bash
python air_canvas.py --image-dir data/[FILL: images folder]
python air_canvas.py --video data/[FILL: video file name].mp4
python air_canvas.py --color-csv data/[FILL: csv file name]
```
Notes: the datasets do not contain a green marker by design, so adjust the HSV sliders to the colour present in the clip (or the detection will correctly report no marker). Press `s` before the input ends to save a snapshot. [FILL: describe exactly which clips and images you used and how many; check each dataset's licence.]

## Reproducing the results in the report
| Report item | How to reproduce |
|---|---|
| Webcam + HSV mask (Fig. 4.1) | Run with a green marker; tune the HSV sliders; screenshot the live view and the Role 1 mask window. |
| Centroid on frame and mask (Fig. 4.2) | Show the marker and press `d` -> `figure_4_2_centroid.png`. |
| Raw (red) vs smoothed (blue) path (Fig. 4.3) | Draw a stroke with the debug windows on, then press `s` -> `role2_live_comparison.png`. |
| Toolbar screenshot (Fig. 3.3) | Run with `--no-debug`, then press `s` -> `role3_drawing_demo.png`. |
| Stray lines from other green objects (Fig. 4.4) | Place another green object in the background and draw; compare with the jump filter's effect. |
| Image / video mode (Sec. 4.4) | Commands in the datasets section above. |
| 12-frame synthetic smoothing test (Sec. 4.2) | [FILL: script name and command. The test must be in the repository so the numbers (y-range 12 px -> 4 px) can be reproduced.] |

## Team roles
| Role | Responsibility | Code |
|---|---|---|
| Role 1 | Webcam capture, HSV thresholding, blur, morphology, HSV trackbars | `iter_frames`, mask code in `run_air_canvas`, `create_hsv_controls` |
| Role 2 | Contours, centroid, 3-point smoothing, loss handling, raw/smoothed comparison | `CentroidTracker`, `draw_preview` |
| Role 3 | Drawing canvas, toolbar and dwell selection, brush controls, jump filter | `DrawingCanvas`, `Toolbar`, `create_brush_controls` |

Members: [FILL: names and student IDs for each role]. See the report's "Contributions of Team Members" section.

## Limitations and troubleshooting
- **Other green objects** in the view are detected as the marker (the largest blob wins) and can cause stray lines; the jump filter reduces but does not remove them.
- **Lighting changes** require re-tuning the HSV sliders; thresholds are fixed otherwise.
- One marker, 2D only; no undo, redo or shape tools; the 3-point mean adds a small lag.
- *Marker not detected:* check the Role 1 mask window, widen the H range, lower the S/V minimums, or improve lighting.
- *Wrong or no camera:* use `--camera 1`; close other apps using the camera; on macOS grant camera permission to the terminal.
- *Buttons trigger by accident:* keep the marker out of the top ~114 px unless selecting.
- *Black or odd colours with `--color-csv`:* check the CSV header (see format above).y accident: keep the marker out of the top ~114 px unless selecting.
Black or odd colours with --color-csv: check the CSV header (see format above).
