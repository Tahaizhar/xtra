# YOLO video evaluation

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/Tahaizhar/xtra?quickstart=1)

Compares three object-detection approaches on one video, tracking people and plants:

1. **YOLOv8** – standard detection baseline
2. **YOLOv10** – NMS-free, lower latency
3. **YOLO-World** – open vocabulary (custom classes: human, tree, plant, backpack, jacket)

## Run

```bash
pip install -r requirements.txt
# put your own clip next to the script as sample_video.mp4 (evaluate.py)
# or test_sample.mp4 (run_academic_eval.py)
python evaluate.py
```

Model weights (`yolov8m.pt`, `yolov10m.pt`, `yolov8m-world.pt`) download automatically on first run.
Output videos are saved in `runs/detect/`. Videos and weights are not stored in this repo.


## Run it in the browser

Click **Open in GitHub Codespaces** at the top. Drag a short video into the file list, rename it `sample_video.mp4`, then run `python evaluate.py`. Results appear in `runs/detect/`.
