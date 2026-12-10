

import os
import cv2
from ultralytics import YOLO, YOLOWorld

# Ensure input video exists before running
video_path = "sample_video.mp4"
if not os.path.exists(video_path):
    raise FileNotFoundError(f"Please place your test video at: {os.path.abspath(video_path)}")

# Target structural categories for evaluation
coco_classes = [0, 58]  # 0: Person, 58: Potted Plant

# =====================================================================
# APPROACH 1: Standard Object Detection (YOLOv8 - Baseline)
# =====================================================================
print("\n--- Running Approach 1: YOLOv8 Baseline ---")
model_v8 = YOLO('yolov8m.pt')
results_v8 = model_v8.track(source=video_path, classes=coco_classes, save=True, name="yolov8_eval")

# =====================================================================
# APPROACH 2: NMS-Free Real-Time Detection (YOLOv10 - Latency Focus)
# =====================================================================
print("\n--- Running Approach 2: YOLOv10 Efficiency Evaluation ---")
model_v10 = YOLO('yolov10m.pt') 
results_v10 = model_v10.track(source=video_path, classes=coco_classes, save=True, name="yolov10_eval")

# =====================================================================
# APPROACH 3: Open-Vocabulary Detection (YOLO-World - Custom Taxonomy)
# =====================================================================
print("\n--- Running Approach 3: YOLO-World (Trees & Specific Features) ---")
model_world = YOLOWorld('yolov8m-world.pt')
# Dynamically defining specific feature database classes
model_world.set_classes(["human", "tree", "plant", "backpack", "jacket"])
results_world = model_world.track(source=video_path, save=True, name="yoloworld_eval")

print("\n========================================================")
print("Processing complete! Check the 'runs/detect/' folder for output videos.")
print("========================================================")
