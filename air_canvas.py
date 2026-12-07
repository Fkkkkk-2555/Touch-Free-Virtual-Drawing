 """Air Canvas"""

import argparse
import csv
import glob
import os
import time
from collections import deque

import cv2
import numpy as np

DEFAULT_LOW = (35, 70, 50)
DEFAULT_HIGH = (85, 255, 255)
CHANNELS = (("H", 179), ("S", 255), ("V", 255))

HSV_CONTROLS = "HSV Controls"
BRUSH_CONTROLS = "Brush Controls"
MASK_WINDOW = "Role 1 - HSV Color Mask"
COMPARISON_WINDOW = "Role 2 - Centroid Comparison"
LIVE_VIEW_WINDOW = "Role 3 - Live Air Canvas"
CANVAS_WINDOW = "Role 3 - Drawing Canvas"

BASE_PALETTE = [
    ("Blue", (235, 130, 30)),
    ("Red", (62, 63, 237)),
    ("Green", (60, 180, 75)),
    ("Yellow", (0, 215, 255)),
    ("Purple", (210, 70, 160)),
    ("White", (255, 255, 255)),
]

# Role 3 - touch-free UI buttons
# The user holds the marker over a button for DWELL_SECONDS to press it.
BRUSH_SIZES = [("S", 4), ("M", 10), ("L", 20)]
TOOLBAR_TOP = 44        # just below the status label (0-38)
TOOLBAR_BOTTOM = 94
DWELL_SECONDS = 0.4     # shorter = faster buttons
MAX_JUMP = 100          # a jump bigger than this (px) is a tracking error: don't draw it
TOOLBAR_MARGIN = 20     # extra pixels below the bar that still count as on it


def load_colors_from_csv(csv_path, max_colors=6):
    """Load (name, (B, G, R)) entries from a color dataset CSV if present."""
    if not csv_path or not os.path.exists(csv_path):
        return []

    loaded = []
    with open(csv_path, mode="r", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f)
        for row in reader:
            lowered = {k.strip().lower(): v for k, v in row.items() if k}
            name = (
                lowered.get("color_name")
                or lowered.get("name")
                or lowered.get("color")
                or f"Color {len(loaded) + 1}"
            ).strip()
            try:
                r = int(float(lowered.get("r", lowered.get("red", 0))))
                g = int(float(lowered.get("g", lowered.get("green", 0))))
                b = int(float(lowered.get("b", lowered.get("blue", 0))))
            except (TypeError, ValueError):
                continue

            bgr = (
                max(0, min(255, b)),
                max(0, min(255, g)),
                max(0, min(255, r)),
            )
            loaded.append((name[:18], bgr))
            if len(loaded) >= max_colors:
                break
    return loaded


def rgb_to_hsv_bounds(r, g, b, h_tol=15, s_tol=60, v_tol=60):
    """Convert an RGB color into (lower_hsv, upper_hsv) numpy arrays."""
    bgr_pixel = np.uint8([[[b, g, r]]])
    h, s, v = [int(x) for x in cv2.cvtColor(bgr_pixel, cv2.COLOR_BGR2HSV)[0][0]]
    lower = np.array(
        [max(0, h - h_tol), max(0, s - s_tol), max(0, v - v_tol)], dtype=np.uint8
    )
    upper = np.array(
        [min(179, h + h_tol), min(255, s + s_tol), min(255, v + v_tol)], dtype=np.uint8
    )
    return lower, upper


def iter_frames(camera_index, video_path=None, image_dir=None):
    """Yield (frame, is_webcam) from a video file, image folder, or webcam."""
    if image_dir:
        patterns = ("*.png", "*.jpg", "*.jpeg", "*.bmp")
        paths = []
        for pat in patterns:
            paths.extend(glob.glob(os.path.join(image_dir, "**", pat), recursive=True))
        for path in sorted(paths):
            img = cv2.imread(path)
            if img is not None:
                yield img, False
        return

    source = video_path if video_path else camera_index
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open video source: {source}")

    is_webcam = video_path is None
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield frame, is_webcam
    finally:
        cap.release()


class CentroidTracker:
    def __init__(self, min_area):
        self.min_area = min_area
        self.history = deque(maxlen=3)

    def update(self, mask):
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        marker = max(contours, key=cv2.contourArea, default=None)

        if marker is None or cv2.contourArea(marker) < self.min_area:
            self.history.clear()
            return None, None

        moments = cv2.moments(marker)
        if moments["m00"] == 0:
            self.history.clear()
            return None, None

        x = moments["m10"] / moments["m00"]
        y = moments["m01"] / moments["m00"]
        self.history.append((x, y))

        count = len(self.history)
        smoothed = (
            round(sum(px for px, _ in self.history) / count),
            round(sum(py for _, py in self.history) / count),
        )
        return (round(x), round(y)), smoothed


class DrawingCanvas:
    def __init__(self, palette, width=640, height=480):
        self.palette = palette
        self.width = width
        self.height = height
        self.canvas = np.zeros((height, width, 3), dtype=np.uint8)
        self.prev_point = None
        self.color_index = 0
        self.brush_size = 6

    @property
    def color_name(self):
        return self.palette[self.color_index][0]

    @property
    def color_bgr(self):
        return self.palette[self.color_index][1]

    def set_color_index(self, index):
        self.color_index = index % len(self.palette)

    def cycle_color(self):
        self.color_index = (self.color_index + 1) % len(self.palette)

    def set_brush_size(self, size):
        self.brush_size = max(1, min(40, int(size)))

    def clear(self):
        self.canvas[:] = 0
        self.prev_point = None

    def update(self, point):
        if point is None:
            self.prev_point = None
            return

        if self.prev_point is not None:
            dx = point[0] - self.prev_point[0]
            dy = point[1] - self.prev_point[1]
            if dx * dx + dy * dy > MAX_JUMP * MAX_JUMP:
                # Sudden jump = the tracker switched to another object: skip it
                self.prev_point = point
                return
            cv2.line(
                self.canvas,
                self.prev_point,
                point,
                self.color_bgr,
                thickness=self.brush_size,
                lineType=cv2.LINE_AA,
            )
            cv2.circle(
                self.canvas,
                point,
                max(1, self.brush_size // 2),
                self.color_bgr,
                -1,
                lineType=cv2.LINE_AA,
            )

        self.prev_point = point

    def render_overlay(self, frame, active_point):
        output = frame.copy()

        drawn_mask = np.any(self.canvas > 0, axis=2)
        output[drawn_mask] = self.canvas[drawn_mask]

        if active_point is not None:
            cv2.circle(
                output,
                active_point,
                max(3, self.brush_size // 2),
                self.color_bgr,
                2,
                lineType=cv2.LINE_AA,
            )
            cv2.circle(output, active_point, 3, (255, 255, 255), -1)

        status = (
            f"Color: {self.color_name} | Size: {self.brush_size}px | "
            f"{'Drawing' if active_point else 'Paused (No marker)'}"
        )
        draw_label(output, status)

        swatch_x1, swatch_x2 = output.shape[1] - 52, output.shape[1] - 12
        cv2.rectangle(output, (swatch_x1, 7), (swatch_x2, 31), self.color_bgr, -1)
        cv2.rectangle(output, (swatch_x1, 7), (swatch_x2, 31), (255, 255, 255), 1)
        return output


class Toolbar:
    """On-screen buttons for brush color, brush size and clearing.

    Buttons are pressed without touching anything: the marker must stay on
    the same button for DWELL_SECONDS. While the marker is inside the
    toolbar, drawing is paused so no lines are drawn over the buttons.
    """

    def __init__(self, width, palette):
        items = [(name, "color", i, bgr) for i, (name, bgr) in enumerate(palette)]
        items += [(name, "size", px, (200, 200, 200)) for name, px in BRUSH_SIZES]
        items += [("CLEAR", "clear", None, (60, 60, 60))]

        gap = 5
        button_w = max(20, (width - gap * (len(items) + 1)) // len(items))
        self.buttons = []
        x = gap
        for label, kind, value, fill in items:
            self.buttons.append(
                {
                    "x1": x,
                    "x2": x + button_w,
                    "label": label,
                    "kind": kind,
                    "value": value,
                    "fill": fill,
                }
            )
            x += button_w + gap

        self.hover = None
        self.hover_start = 0.0

    def contains(self, point):
        return point is not None and point[1] <= TOOLBAR_BOTTOM + TOOLBAR_MARGIN

    def update(self, point, now, drawer):
        if not self.contains(point):
            self.hover = None
            return False, False

        button = min(
            self.buttons,
            key=lambda b: abs((b["x1"] + b["x2"]) / 2 - point[0]),
        )
        if button is not self.hover:
            self.hover = button
            self.hover_start = now
            return True, False

        if button is not None and now - self.hover_start >= DWELL_SECONDS:
            self.press(button, drawer)
            self.hover_start = float("inf")
            return True, True

        return True, False

    def click(self, x, y, drawer):
        if not TOOLBAR_TOP <= y <= TOOLBAR_BOTTOM:
            return False
        for b in self.buttons:
            if b["x1"] <= x <= b["x2"]:
                self.press(b, drawer)
                return True
        return False

    @staticmethod
    def press(button, drawer):
        if button["kind"] == "color":
            drawer.set_color_index(button["value"])
        elif button["kind"] == "size":
            drawer.set_brush_size(button["value"])
        elif button["kind"] == "clear":
            drawer.clear()

    def draw(self, image, drawer, now):
        for b in self.buttons:
            x1, x2 = b["x1"], b["x2"]
            y1, y2 = TOOLBAR_TOP, TOOLBAR_BOTTOM
            selected = (
                (b["kind"] == "color" and b["value"] == drawer.color_index)
                or (b["kind"] == "size" and b["value"] == drawer.brush_size)
            )
            cv2.rectangle(image, (x1, y1), (x2, y2), b["fill"], -1)
            cv2.rectangle(
                image,
                (x1, y1),
                (x2, y2),
                (255, 255, 255) if selected else (90, 90, 90),
                3 if selected else 1,
            )

            if b is self.hover:
                progress = min((now - self.hover_start) / DWELL_SECONDS, 1.0)
                if progress > 0:
                    cv2.rectangle(
                        image,
                        (x1, y2 - 6),
                        (x1 + int((x2 - x1) * progress), y2),
                        (255, 255, 255),
                        -1,
                    )

            text_color = (0, 0, 0) if sum(b["fill"]) > 400 else (255, 255, 255)
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            if b["kind"] == "size":
                cv2.circle(image, (cx, cy), b["value"] // 2, text_color, -1)
            else:
                (tw, th), _ = cv2.getTextSize(
                    b["label"], cv2.FONT_HERSHEY_SIMPLEX, 0.35, 1
                )
                cv2.putText(
                    image,
                    b["label"],
                    (cx - tw // 2, cy + th // 2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.35,
                    text_color,
                    1,
                    cv2.LINE_AA,
                )


def create_hsv_controls(init_low, init_high):
    cv2.namedWindow(HSV_CONTROLS)
    for index, (channel, maximum) in enumerate(CHANNELS):
        cv2.createTrackbar(
            f"{channel} min",
            HSV_CONTROLS,
            int(init_low[index]),
            maximum,
            lambda _: None,
        )
        cv2.createTrackbar(
            f"{channel} max",
            HSV_CONTROLS,
            int(init_high[index]),
            maximum,
            lambda _: None,
        )


def read_hsv_controls():
    lower = [
        cv2.getTrackbarPos(f"{channel} min", HSV_CONTROLS)
        for channel, _ in CHANNELS
    ]
    upper = [
        cv2.getTrackbarPos(f"{channel} max", HSV_CONTROLS)
        for channel, _ in CHANNELS
    ]
    return np.array(lower, dtype=np.uint8), np.maximum(lower, upper).astype(np.uint8)


def create_brush_controls(drawer):
    max_idx = len(drawer.palette) - 1
    cv2.namedWindow(BRUSH_CONTROLS)
    cv2.createTrackbar(
        f"Color (0-{max_idx})",
        BRUSH_CONTROLS,
        drawer.color_index,
        max_idx,
        lambda val: drawer.set_color_index(val),
    )
    cv2.createTrackbar(
        "Brush Size",
        BRUSH_CONTROLS,
        drawer.brush_size,
        35,
        lambda val: drawer.set_brush_size(max(1, val)),
    )


def sync_brush_trackbars(drawer):
    try:
        if cv2.getWindowProperty(BRUSH_CONTROLS, cv2.WND_PROP_VISIBLE) < 0:
            return
    except cv2.error:
        return
    max_idx = len(drawer.palette) - 1
    cv2.setTrackbarPos(f"Color (0-{max_idx})", BRUSH_CONTROLS, drawer.color_index)
    cv2.setTrackbarPos("Brush Size", BRUSH_CONTROLS, drawer.brush_size)


def draw_label(image, text):
    cv2.rectangle(image, (0, 0), (image.shape[1] - 1, 38), (25, 33, 51), -1)
    cv2.putText(
        image,
        text,
        (12, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )


def draw_preview(frame, path, point, color, title):
    preview = frame.copy()
    if len(path) > 1:
        points = np.array(path, dtype=np.int32)
        cv2.polylines(preview, [points], False, color, 2)
    if point is not None:
        cv2.circle(preview, point, 6, color, -1)

    label = f"{title} {point}" if point is not None else f"{title} - Marker lost"
    draw_label(preview, label)
    return preview


def save_image(filename, image):
    if cv2.imwrite(filename, image):
        print(f"Saved {filename}")
    else:
        print(f"Could not save {filename}")


def run_air_canvas(
    camera_index,
    show_tuning,
    min_area,
    show_debug,
    brush_sliders=True,
    video_path=None,
    image_dir=None,
    color_csv=None,
):
    width, height = 640, 480
    extra_colors = load_colors_from_csv(color_csv, max_colors=4)
    palette = BASE_PALETTE + extra_colors

    init_low = np.array(DEFAULT_LOW, dtype=np.uint8)
    init_high = np.array(DEFAULT_HIGH, dtype=np.uint8)
    if extra_colors:
        _, (b0, g0, r0) = extra_colors[0]
        init_low, init_high = rgb_to_hsv_bounds(r0, g0, b0)

    tracker = CentroidTracker(min_area)
    drawer = DrawingCanvas(palette=palette, width=width, height=height)
    toolbar = Toolbar(width, palette)
    kernel = np.ones((5, 5), dtype=np.uint8)
    raw_path = deque(maxlen=60)
    smooth_path = deque(maxlen=60)

    print("=== Air Canvas Combined Controls ===")
    print(f"  1-{min(9, len(palette))} : Select color")
    print("  n     : Cycle next brush color")
    print("  + / = : Increase brush size")
    print("  - / _ : Decrease brush size")
    print("  c     : Clear canvas and paths")
    print("  d     : Save Role 1/2 centroid + mask snapshot (figure_4_2_centroid.png)")
    print("  s     : Save Role 2 comparison or Role 3 drawing snapshot")
    print("  q/Esc : Quit")
    print(f"  Buttons: click one with the mouse, or hold the marker on it for {DWELL_SECONDS} s")

    try:
        if show_tuning:
            create_hsv_controls(init_low, init_high)
        if brush_sliders:
            create_brush_controls(drawer)

        def on_mouse(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN and toolbar.click(x, y, drawer):
                sync_brush_trackbars(drawer)

        cv2.namedWindow(LIVE_VIEW_WINDOW)
        cv2.setMouseCallback(LIVE_VIEW_WINDOW, on_mouse)

        for frame, is_webcam in iter_frames(camera_index, video_path, image_dir):
            if is_webcam:
                frame = cv2.flip(frame, 1)
            frame = cv2.resize(frame, (width, height))

            lower, upper = (
                read_hsv_controls() if show_tuning else (init_low, init_high)
            )

            blurred = cv2.GaussianBlur(frame, (7, 7), 0)
            hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
            mask = cv2.inRange(hsv, lower, upper)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

            raw, smoothed = tracker.update(mask)
            if raw is None:
                raw_path.clear()
                smooth_path.clear()
            else:
                raw_path.append(raw)
                smooth_path.append(smoothed)

            now = time.time()
            in_toolbar, changed = toolbar.update(smoothed, now, drawer)
            if changed:
                sync_brush_trackbars(drawer)
            drawer.update(None if in_toolbar else smoothed)

            live_view = drawer.render_overlay(frame, smoothed)
            toolbar.draw(live_view, drawer, now)
            canvas_view = drawer.canvas.copy()
            draw_label(
                canvas_view,
                f"Canvas | Color: {drawer.color_name} | Brush: {drawer.brush_size}px",
            )

            cv2.imshow(LIVE_VIEW_WINDOW, live_view)
            cv2.imshow(CANVAS_WINDOW, canvas_view)

            comparison = None
            if show_debug:
                raw_view = draw_preview(
                    frame, raw_path, raw, (62, 63, 237), "Raw centroid"
                )
                smooth_view = draw_preview(
                    frame,
                    smooth_path,
                    smoothed,
                    (235, 130, 30),
                    "Smoothed centroid",
                )
                comparison = np.hstack((raw_view, smooth_view))
                cv2.imshow(COMPARISON_WINDOW, comparison)
                cv2.imshow(MASK_WINDOW, mask)

            delay = 1 if (is_webcam or video_path) else 150
            key = cv2.waitKey(delay) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("c"):
                drawer.clear()
                raw_path.clear()
                smooth_path.clear()
            elif key == ord("n"):
                drawer.cycle_color()
                sync_brush_trackbars(drawer)
            elif ord("1") <= key <= ord("9"):
                idx = key - ord("1")
                if idx < len(drawer.palette):
                    drawer.set_color_index(idx)
                    sync_brush_trackbars(drawer)
            elif key in (ord("+"), ord("=")):
                drawer.set_brush_size(drawer.brush_size + 2)
                sync_brush_trackbars(drawer)
            elif key in (ord("-"), ord("_")):
                drawer.set_brush_size(drawer.brush_size - 2)
                sync_brush_trackbars(drawer)
            elif key == ord("d"):
                if raw is None:
                    print("Show the marker before saving centroid snapshot.")
                else:
                    detection = draw_preview(
                        frame, [], raw, (255, 0, 0), "Detected centroid"
                    )
                    mask_view = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
                    draw_label(mask_view, "HSV Color Mask")
                    save_image(
                        "figure_4_2_centroid.png", np.hstack((detection, mask_view))
                    )
            elif key == ord("s"):
                if comparison is not None and len(raw_path) >= 2:
                    save_image("role2_live_comparison.png", comparison)
                else:
                    save_image(
                        "role3_drawing_demo.png", np.hstack((live_view, canvas_view))
                    )
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--video", type=str, default=None, help="Path to tracking video file")
    parser.add_argument("--image-dir", type=str, default=None, help="Path to gesture/image folder")
    parser.add_argument("--color-csv", type=str, default=None, help="Path to RGB color CSV")
    parser.add_argument("--no-tuning", action="store_true")
    parser.add_argument("--min-area", type=float, default=150)
    parser.add_argument(
        "--no-debug",
        action="store_true",
        help="Hide Role 1 mask and Role 2 comparison windows for a cleaner demo.",
    )
    parser.add_argument(
        "--no-brush-sliders",
        action="store_true",
        help="Hide the Brush Controls slider window (the on-screen buttons still work).",
    )
    args = parser.parse_args()

    if args.min_area <= 0:
        parser.error("--min-area must be positive.")

    run_air_canvas(
        args.camera,
        not args.no_tuning,
        args.min_area,
        not args.no_debug,
        not args.no_brush_sliders,
        video_path=args.video,
        image_dir=args.image_dir,
        color_csv=args.color_csv,
    )
