# MeMOT-Lite

A lightweight multi-object tracker built for FRC (FIRST Robotics Competition) match
footage, plus a from-scratch PyTorch implementation of the MeMOT architecture
(Cai et al., CVPR 2022) that motivated it.

This repository holds my individual contribution to a five-model MOT benchmark.
The full comparison, dataset, fine-tuned YOLO detector, and final results live in
the team repository:

**→ [FelixWidmann/Object_Tracking](https://github.com/FelixWidmann/Object_Tracking)**

Read that one for the benchmark itself. Read this one for how the MeMOT entry was
built and why it ended up the way it did.

---

## What's actually in here

Two things, and it's worth being precise about which is which.

**1. A MeMOT architecture implementation** (`trackers/memot/`)

A direct PyTorch implementation of the components described in the paper:

| Module | File | What it does |
| --- | --- | --- |
| Hypothesis generator | `modules/hypothesis.py` | Learned object queries → proposal boxes |
| Memory encoder | `modules/memory_encoder.py` | Wraps the aggregator |
| Memory aggregator | `modules/aggregator.py` | Short-term (`Ts=3`) and long-term (`Tl=24`) attention branches, fused into an updated track embedding |
| Memory decoder | `modules/memory_decoder.py` | 4-layer transformer decoder with bbox, objectness and uniqueness heads; confidence is `obj * uni` |
| Transformer blocks | `modules/transformer.py` | Encoder/decoder layers used by the above |

This is written to the paper's structure and is the reference point for the rest
of the work. **It is untrained** — see "Status" below.

**2. The tracker that produced the benchmark results** (`trackers/memot/tracker_wrapper.py`)

`MeMOT_Tracker` in `mode="yolo"`, which is what the run script uses. This path
does not call the transformer model. It tracks by:

- **Detection** — a YOLO checkpoint fine-tuned on Roboflow-annotated FRC frames
  (`models/best.pt`), shared with every other tracker in the benchmark
- **Association** — IoU gating (≥ 0.05) to restrict candidates, then cosine
  similarity over appearance embeddings, accepting above `app_th`
- **Appearance** — an 8×8 adaptive average pool over the resized RGB crop,
  L2-normalised. A 192-dim pooled-colour descriptor, deliberately cheap, with no
  learned re-ID network behind it
- **Lifecycle** — new tracks born from unmatched detections above `conf_th`,
  tracks aged out after `max_age` missed frames
- **Cleanup** — extra NMS on incoming detections, plus duplicate-track
  suppression when two tracks overlap above IoU 0.60 (keeps the higher-confidence
  one)

No Kalman filter and no motion model. Association is appearance and overlap only.

---

## Why the architecture isn't the thing that runs

MeMOT's hypothesis generator is not a detachable detector you can swap a
checkpoint into. It is wired directly into the transformer decoder and trained
jointly with it under the full MeMOT loss, so it cannot be fine-tuned from
pretrained weights. Training it from scratch needed roughly 20,000–50,000 densely
labelled images and on the order of 40–120 GPU hours, multi-GPU recommended.

The benchmark had a few thousand annotated FRC frames and no GPU budget of that
size, on a semester timeline.

So the design question became: what can be kept, and what has to be replaced? The
answer was to front the tracker with the same fine-tuned YOLO detector every other
model in the comparison used, and keep association lightweight. Holding one
detector constant across all five trackers was the right call for the benchmark
independently of this constraint — published MOT results pair each tracker with its
own detector, which measures detection quality as much as association logic.

The transformer implementation stayed in the repository as the reference the
lightweight tracker was derived from, and as the starting point if weights ever
get trained.

---

## Status

Honest list of what does not work, so nobody wastes time on it:

- **`mode="memot"` is not implemented.** `update()` returns an empty list for any
  mode other than `"yolo"`.
- **No trained weights.** `models/appearance_head.pth` and
  `models/memot_memory.pth` are empty placeholders. `training/` contains config
  and entry points but the dataset, loss and augmentation modules are stubs.
- **`_placeholder_backbone` returns random noise.** It exists so the MeMOT model
  can be instantiated, not so it can infer.
- Only `models/best.pt` (the fine-tuned YOLO detector) is a real checkpoint.

---

## Usage

```sh
pip install ultralytics opencv-python torch numpy

python run_memot_on_video.py \
  --video video.mp4 \
  --output output/tracks.csv \
  --use_yolo \
  --yolo_model models/best.pt \
  --display \
  --max_age 15 \
  --memory_len 24 \
  --confidence 0.1
```

`--use_yolo` is required; without it the tracker runs the unimplemented path and
returns nothing.

**Output** — one CSV row per tracked box per frame:

```
frame,timestamp,track_id,x1,y1,x2,y2,score
0,0.0000,1,1468.0,585.0,1565.0,690.0,0.7335
```

Track IDs are stable across frames, which is what the benchmark's continuity
metrics (track count, average and maximum track lifetime, gap count) are computed
from.

**Flags that matter**

| Flag | Default | Effect |
| --- | --- | --- |
| `--max_age` | 30 | Frames a track survives unmatched before deletion. Lower drops occluded robots sooner; higher risks ID reuse across different robots. |
| `--confidence` | 0.01 | Detection floor for birthing a new track. FRC footage is motion-blurred, so this runs low. |
| `--memory_len` | 24 | `Tl` for the MeMOT model. No effect in YOLO mode. |

---

## Layout

```
run_memot_on_video.py          # CLI: video → tracks.csv
trackers/memot/
  tracker_wrapper.py           # MeMOT_Tracker — the code that runs
  memot.py                     # MeMOT model assembly
  modules/                     # hypothesis, memory encoder/decoder, aggregator, transformer
training/                      # config + entry points; incomplete
models/best.pt                 # fine-tuned YOLO detector
```

---

## Reference

Jiarui Cai, Mingze Xu, Wei Li, Yuanjun Xiong, Wei Xia, Zhuowen Tu, Stefano Soatto.
*MeMOT: Multi-Object Tracking with Memory.* CVPR 2022, pp. 8090–8100.
[Paper](https://openaccess.thecvf.com/content/CVPR2022/papers/Cai_MeMOT_Multi-Object_Tracking_With_Memory_CVPR_2022_paper.pdf)

## Acknowledgment

Parts of the implementation, including refactoring, testing, commenting and
debugging, were developed with assistance from ChatGPT (OpenAI, 2025). All
architectural decisions, experimental design and final evaluation are my own.
