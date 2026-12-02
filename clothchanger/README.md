# ClothChanger

Live virtual try-on. Point a camera at yourself, drop in photos of clothes, and see
them on you in real time — with sliders to fix the fit, and a one-click high-quality
render.

Built to run on modest hardware: **4 GB VRAM (GTX 1050 Ti) at ~15-20 FPS** on a live
camera, using YOLO segmentation + pose-driven garment warping instead of a diffusion
model (which would be one frame per minute on this GPU, not live).

## Quick start

```bash
python run.py
```

Then open **http://127.0.0.1:8000** and:

1. Drop a photo of a shirt/pants into the **Wardrobe** panel (background is removed automatically)
2. Stand in front of the camera — the garment goes on live
3. Drag the **Fit** and **Drapery** sliders until it looks right
4. Hit **Snapshot** or **High-quality render** to save a still

No camera? `python run.py serve --source demo`, or point it at any photo/video:

```bash
python run.py serve --source C:\path\to\photo.jpg
python run.py serve --source clip.mp4
```

## Commands

| Command | What it does |
| --- | --- |
| `python run.py` | Live web UI on camera 0 |
| `python run.py serve --source 1` | Use a different camera index |
| `python run.py sources` | Find working camera indexes |
| `python run.py info` | Show which model backends are available |
| `python run.py image --person me.jpg --garment shirt.png` | Try a garment on a still image |
| `python run.py video --input clip.mp4 --garment shirt.png` | Try a garment on a video file |
| `python run.py weights --size n` | (Re)download YOLO weights |
| `python run.py prepare --source photos/` | Build a clothing-segmentation dataset |
| `python run.py train --data data/clothing/dataset.yaml` | Fine-tune the segmentation model |

## How it works

```
camera frame
   │
   ├─ YOLO11-seg   → person mask
   ├─ YOLO11-pose  → 17 body keypoints (shoulders, hips, knees…)
   │
   ├─ WarpEngine
   │    · builds a placement quad from shoulder→hip landmarks
   │    · scale = body shoulder width ÷ garment shoulder width
   │    · per-row remap so the cloth hugs the body silhouette
   │    · procedural wrinkles for fold detail
   │
   ├─ Blender
   │    · edge feather + soft body limit
   │    · shading pickup (garment absorbs body shadows)
   │    · exposure match so it sits in the scene's light
   │
   └─ MJPEG → browser
```

Keypoints decide *where* the garment goes; the silhouette decides *how wide* each row
is. That split is what keeps the cloth centred on the body instead of drifting toward
whatever else is in frame.

### Why not a diffusion try-on model?

IDM-VTON / CatVTON / OOTDiffusion produce better stills but need 8-16 GB VRAM and
seconds-to-minutes per image. On a 4 GB Pascal card that is not a live experience.
This approach gives a genuinely interactive 15-20 FPS preview, and
**High-quality render** re-runs the current frame at full resolution for a clean still.

## Tuning the fit

Everything is live-adjustable in the UI; **Save settings** writes them to `config.json`.

| Slider | Use it when |
| --- | --- |
| `size` | Garment too big/small overall |
| `shift L/R`, `shift up/down` | Nudging the placement |
| `shoulder looseness` | Shirt too tight/loose across the shoulders |
| `length below hip` | Crop top vs long tee |
| `stretch to body` | Let the garment's own length win vs the body landmarks |
| `hug body silhouette` | 0 = rigid quad, 1 = fully follows your outline |
| `max width gain` | Stops sleeves ballooning when arms are out |
| `wrinkles` | Fold detail |
| `anti-jitter` | Raise if the garment jitters on fast movement |
| `shadow pickup` | Garment looks pasted on → raise |
| `exposure match` | Garment looks too bright/dark for the room → raise |
| `min confidence` | Lower if your clothes/the person aren't being detected |

## Garment photo tips

- Plain or plain-ish background works best (it gets flood-filled + GrabCut'd away)
- Lay the item flat or shoot it on a hanger, filling most of the frame
- PNG with transparency works perfectly — the alpha is used directly
- Pick the right **type** (top / pants / dress / jacket) when adding; auto-detect
  is only a guess from the shape

If cutouts are poor, install `rembg` for neural matting:

```bash
pip install rembg        # then restart; the UI will report "matting: rembg:u2net"
```

## Training better weights

The pretrained YOLO knows `person` but nothing about clothing regions. Fine-tuning
teaches it `upper_clothes`, `lower_clothes`, `dress`, `outerwear`, and so on, which
makes placement and occlusion handling noticeably sharper.

```bash
# 1. auto-label your own photos into a dataset
python run.py prepare --source my_photos --out data/clothing

# 2. fine-tune (512px / batch 4 is the sane setting for 4 GB VRAM)
python run.py train --data data/clothing/dataset.yaml --epochs 80 --batch 4 --imgsz 512
```

Training writes `models/clothseg.pt`, and the app **picks it up automatically** on the
next start (`python run.py info` will report `seg_finetuned: True`).

## Layout

```
run.py                     entry point
config.json                all tunables (written by the UI's Save settings)
clothchanger/
  config.py                dataclass config + loader
  pipeline.py              TryOnPipeline (one frame) + LiveRunner (capture thread)
  cli.py                   command line interface
  models/
    registry.py            finds weights: fine-tuned → pretrained → download
    segmenter.py           YOLO11-seg person masks (torchvision fallback)
    poser.py               YOLO11-pose keypoints + temporal smoothing
    matting.py             garment cutout (rembg → alpha → floodfill+GrabCut → SAM)
    garment.py             Garment + GarmentLibrary (thread-safe, resize cache)
    warp.py                placement quad + silhouette-aware per-row remap
    blend.py               feathering, shading transfer, exposure match
  app/
    server.py              FastAPI: MJPEG stream + REST
    static/index.html      the UI
scripts/
  download_weights.py      mirrored weight download
  prepare_dataset.py       auto-labelling dataset builder
  train_seg.py             YOLO fine-tuning
models/                    weights (downloaded/fine-tuned)
output/snapshots, output/renders
```

## API

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/status` | stats, backends, garments, tunables |
| GET | `/api/stream` | MJPEG live stream |
| GET | `/api/frame.jpg` | latest frame as a single JPEG |
| POST | `/api/garments?name=&type=` | add a garment (raw image body) |
| POST | `/api/garments/{id}/select` | wear this garment |
| DELETE | `/api/garments/{id}` | remove a garment |
| POST | `/api/params` | change warp/blend values live |
| POST | `/api/live` | pause, mirror, quality mode, change source |
| POST | `/api/snapshot` | save the current frame |
| POST | `/api/reprocess` | full-quality render of the current frame |
| GET | `/api/sources` | probe cameras |

## Requirements

Behind what's already here: `torch`, `torchvision`, `opencv`, `numpy`, `scipy`,
`fastapi`, `uvicorn`, `ultralytics`. See `requirements.txt`.

## Notes on this machine

- GTX 1050 Ti, 4.29 GB VRAM, compute 6.1 — fp32 only, no tensor cores
- Weights live in `models/` (`yolo11n-seg.pt`, `yolo11n-pose.pt`)
- `quality` mode = 640px inference, `balanced` = 528, `fast` = 416
- If FPS is low, raise `infer every` to 3-4 in the UI; tracking reuses the last
  detection between inference frames
