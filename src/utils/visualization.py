"""Drawing boxes with labels like  'Cone, 1.5m'.

Labels are de-cluttered: when several boxes overlap (e.g. a row of cones),
the labels would normally land on top of each other and become unreadable.
We remember every label rectangle already drawn and, if a new one collides,
push it down a line at a time until it sits in a clear spot.
"""
import cv2

COLORS = {"cone": (0, 140, 255), "barrier": (0, 200, 0), "stop_sign": (0, 0, 255)}


def pretty(name: str) -> str:
    return name.replace("_", " ").title()  # stop_sign -> Stop Sign


def _overlaps(a, b):
    """a, b = (x1, y1, x2, y2). True if the two rectangles intersect."""
    return not (a[2] <= b[0] or a[0] >= b[2] or a[3] <= b[1] or a[1] >= b[3])


def draw(image, detections, distances):
    """detections: list[Detection]; distances: list[float | None] (same order)."""
    out = image.copy()
    h, w = out.shape[:2]

    # Font scales with image size so labels stay in proportion.
    scale = max(0.4, min(0.7, w / 1200.0))
    thick = 1

    # 1) Draw all boxes first, so no box is painted over a label.
    pairs = list(zip(detections, distances))
    for det, _ in pairs:
        color = COLORS.get(det.cls_name, (255, 255, 0))
        cv2.rectangle(out, (int(det.x1), int(det.y1)), (int(det.x2), int(det.y2)), color, 2)

    # 2) Place labels top-to-bottom; stack downward when they collide.
    pairs.sort(key=lambda p: p[0].y1)
    placed = []  # rectangles of labels already drawn
    for det, dist in pairs:
        color = COLORS.get(det.cls_name, (255, 255, 0))
        label = pretty(det.cls_name) + (f", {dist:.1f}m" if dist is not None else "")
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        box_h = th + base + 4
        x = min(int(det.x1), w - tw - 6)
        x = max(x, 0)

        # Start just above the box, then step down a line at a time if blocked.
        y_top = max(int(det.y1) - box_h, 0)
        step = box_h + 2
        for _ in range(40):
            rect = (x, y_top, x + tw + 6, y_top + box_h)
            if not any(_overlaps(rect, r) for r in placed) and y_top + box_h <= h:
                break
            y_top += step
            if y_top + box_h > h:               # ran off the bottom: give up, clamp
                y_top = max(h - box_h, 0)
                break

        rect = (x, y_top, x + tw + 6, y_top + box_h)
        placed.append(rect)
        cv2.rectangle(out, (rect[0], rect[1]), (rect[2], rect[3]), color, -1)
        cv2.putText(out, label, (x + 3, y_top + th + 2),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thick, cv2.LINE_AA)
    return out
