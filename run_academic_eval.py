import os
from ultralytics import YOLO, YOLOWorld

# Absolute tracking path assignment
video_source = "test_sample.mp4"

if not os.path.exists(video_source):
    raise FileNotFoundError(f"Missing local evaluation video! Make sure '{video_source}' is present.")

print(f"\n[INFO] Bypassing connection array. Processing file asset locally: {video_source}")
coco_targets = [0, 58]  # Baseline: Humans (0) and Potted Plants (58)

print("\n--- Running Approach 1: YOLOv8 Baseline ---")
model_v8 = YOLO('yolov8m.pt')
model_v8.track(source=video_source, classes=coco_targets, save=True, name="yolov8_eval")

print("\n--- Running Approach 2: YOLOv10 Latency Evaluation ---")
model_v10 = YOLO('yolov10m.pt') 
model_v10.track(source=video_source, classes=coco_targets, save=True, name="yolov10_eval")

print("\n--- Running Approach 3: YOLO-World Open-Vocabulary ---")
model_world = YOLOWorld('yolov8m-world.pt')
model_world.set_classes(["human", "tree", "plant", "backpack", "jacket"])
model_world.track(source=video_source, save=True, name="yoloworld_eval")

print("\n========================================================")
print("Complete! Check your output videos inside 'runs/detect/' folder.")
print("========================================================")
