"""Drawing boxes with labels like  'Cone, 1.5m'."""
import cv2

COLORS = {"cone": (0, 140, 255), "barrier": (0, 200, 0), "stop_sign": (0, 0, 255)}


def pretty(name: str) -> str:
    return name.replace("_", " ").title()  # stop_sign -> Stop Sign


def draw(image, detections, distances):
    """detections: list[Detection]; distances: list[float | None] (same order)."""
    out = image.copy()
    for det, dist in zip(detections, distances):
        color = COLORS.get(det.cls_name, (255, 255, 0))
        p1, p2 = (int(det.x1), int(det.y1)), (int(det.x2), int(det.y2))
        cv2.rectangle(out, p1, p2, color, 2)

        label = pretty(det.cls_name) + (f", {dist:.1f}m" if dist is not None else "")
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        y_top = max(p1[1] - th - base - 4, 0)
        cv2.rectangle(out, (p1[0], y_top), (p1[0] + tw + 6, y_top + th + base + 4), color, -1)
        cv2.putText(out, label, (p1[0] + 3, y_top + th + 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return out
