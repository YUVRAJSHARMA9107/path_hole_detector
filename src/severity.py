
CLASS_WEIGHTS = {
    "pothole": 3.0, "d40": 3.0,
    "alligator": 2.5, "d20": 2.5,
    "transverse": 1.5, "d10": 1.5,
    "longitudinal": 1.0, "d00": 1.0,
}
DEFAULT_WEIGHT = 1.0


def _weight(class_name):
    name = class_name.lower()
    for key, w in CLASS_WEIGHTS.items():
        if key in name:
            return w
    return DEFAULT_WEIGHT


def compute_priority(detections):
    """Returns (label, score). Score = sum(weight * confidence * (1 + 10 * area_ratio))."""
    if not detections:
        return "No damage detected", 0.0
    score = sum(
        _weight(d["class_name"]) * d["confidence"] * (1 + 10 * d["area_ratio"])
        for d in detections
    )
    if score < 2:
        label = "Low Priority"
    elif score < 5:
        label = "Medium Priority"
    else:
        label = "High Priority"
    return label, round(score, 2)