from pathlib import Path
from ultralytics import YOLO

BASE = Path(__file__).resolve().parent      # the folder this script lives in

model = YOLO("models/best.pt")  # load a pretrained YOLOv8n model

results = model.predict(
    str(BASE / "input_videos" / "08fd33_4.mp4"),
    save=True,
    project=str(BASE / "runs" / "detect"),
    name="predict",
    exist_ok=True,
)
print("Saved to:", results[0].save_dir)
print(results[0])
print('================================')

for box in results[0].boxes:
    print(box)