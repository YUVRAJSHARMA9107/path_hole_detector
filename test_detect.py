from PIL import Image
from src.detection import load_model, detect
from src.severity import compute_priority

model, err = load_model()
if err:
    raise SystemExit(err)
print("Classes:", model.names)

img = Image.open("test.webp")  # put a road image named test.jpg in the project root
annotated, dets, ms = detect(model, img)
print(f"{len(dets)} detections in {ms:.0f} ms")
for d in dets:
    print(d)
print(compute_priority(dets))
Image.fromarray(annotated).save("test_output.jpg")