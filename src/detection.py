import time
from pathlib import Path

from PIL import Image
from ultralytics import YOLO

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "best.pt"
ROAD_KEYWORDS = ("crack", "pothole", "d00", "d10", "d20", "d40", "damage")


def load_model(path=MODEL_PATH):
   
    path = Path(path)
    if not path.exists():
        return None, f"Model file not found at {path}"
    try:
        model = YOLO(str(path))
    except Exception as e:
        return None, f"Could not load model: {e}"

  
    names = [str(n).lower() for n in model.names.values()]
    if not any(k in n for n in names for k in ROAD_KEYWORDS):
        return None, f"Model classes are not road-damage classes: {model.names}"
    return model, None


def detect(model, image: Image.Image, conf=0.05):
    """Run inference. Returns annotated RGB image, detections list, time in ms."""
    image = image.convert("RGB")
    width, height = image.size

    start = time.perf_counter()
    result = model.predict(image, conf=conf, verbose=False)[0]
    elapsed_ms = (time.perf_counter() - start) * 1000

    detections = []
    for box in result.boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        detections.append({
            "class_name": model.names[int(box.cls[0])],
            "confidence": round(float(box.conf[0]), 3),
            "bbox": [round(x1), round(y1), round(x2), round(y2)],
            "area_ratio": ((x2 - x1) * (y2 - y1)) / (width * height),
        })

    annotated = result.plot()[:, :, ::-1]  # BGR -> RGB
    return annotated, detections, elapsed_ms