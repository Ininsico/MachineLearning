# Model weights

Weights are not committed. `scripts/download_weights.py` fills this folder, and
`ClothChanger` searches it in a fixed order.

## What gets used

| File | Role | Priority |
| --- | --- | --- |
| `clothseg.pt` | your fine-tuned clothing segmentation | highest |
| `clothseg-seg.pt` | same, alternative name | highest |
| `yolo11n-seg.pt` | pretrained person segmentation | default |
| `yolov8n-seg.pt` | older fallback | low |
| `clothpose.pt` | fine-tuned pose | highest |
| `yolo11n-pose.pt` | pretrained 17-keypoint pose | default |

The first existing file in each list wins, and `python run.py info` prints which one
is active plus whether it is fine-tuned.

`n` (nano) sizes are preferred because inference cost dominates the frame budget on a
small GPU. To use the larger `s` models:

```bash
python scripts/download_weights.py --size s
```

then delete or rename the `n` files so the registry picks the `s` ones — or point
`model.seg_weights` / `model.pose_weights` in `config.json` at an exact path.

## Downloading

```bash
python scripts/download_weights.py          # yolo11n seg + pose
python scripts/download_weights.py --list   # show what is present
python scripts/download_weights.py --force  # re-download
```

Mirrors are tried in order (Hugging Face first, then GitHub releases) because
throughput between them varies a lot.
