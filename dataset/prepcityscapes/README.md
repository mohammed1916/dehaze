# prepcityscapes

**Dataset:** Cityscapes, re-arranged

**Get it from:**

- https://www.cityscapes-dataset.com/downloads/
- https://huggingface.co/shi-labs/oneformer_ade20k_swin_tiny
- https://huggingface.co/spaces/depth-anything/Depth-Anything-V2

Use the official `leftImg8bit` and `gtFine` packages (login required). City subfolders were flattened into train/val/test: `gtFine` holds labelIds, `gtFineI` instanceIds, `gtFineS` color. `seg_model.h5` was a saved copy of the OneFormer model linked above. `Depth-Anything-V2` was a clone of the Space linked above. The notebooks load this as `/kaggle/input/prepcityscapes`.

The files are not stored in git. Original local size: 13.9 GB, 20043 files.

## Folder structure

| Folder | Files | Size | Example files |
|---|---|---|---|
| `.` | 1 | 12.2 KB | `state.db` |
| `Depth-Anything-V2` | 4 | 1.8 GB | `.gitattributes`, `app.py` |
| `Depth-Anything-V2/assets` | 2 | 14.0 MB | `DA-2K.png`, `teaser.png` |
| `Depth-Anything-V2/assets/examples` | 20 | 8.9 MB | `demo01.jpg`, `demo02.jpg` |
| `Depth-Anything-V2/assets/examples_video` | 2 | 15.0 MB | `basketball.mp4`, `ferris_wheel.mp4` |
| `Depth-Anything-V2/depth_anything_v2` | 2 | 22.6 KB | `dinov2.py`, `dpt.py` |
| `Depth-Anything-V2/depth_anything_v2/dinov2_layers` | 8 | 20.0 KB | `__init__.py`, `attention.py` |
| `Depth-Anything-V2/depth_anything_v2/util` | 2 | 10.1 KB | `blocks.py`, `transform.py` |
| `gtFine` | 0 | 0 B |  |
| `gtFine/test` | 1525 | 8.1 MB | `berlin_000000_000019_gtFine_labelIds.png`, `berlin_000001_000019_gtFine_labelIds.png` |
| `gtFine/train` | 2975 | 53.5 MB | `aachen_000000_000019_gtFine_labelIds.png`, `aachen_000001_000019_gtFine_labelIds.png` |
| `gtFine/val` | 500 | 9.4 MB | `frankfurt_000000_000294_gtFine_labelIds.png`, `frankfurt_000000_000576_gtFine_labelIds.png` |
| `gtFineI` | 0 | 0 B |  |
| `gtFineI/test` | 1525 | 11.5 MB | `berlin_000000_000019_gtFine_instanceIds.png`, `berlin_000001_000019_gtFine_instanceIds.png` |
| `gtFineI/train` | 2975 | 67.1 MB | `aachen_000000_000019_gtFine_instanceIds.png`, `aachen_000001_000019_gtFine_instanceIds.png` |
| `gtFineI/val` | 500 | 11.8 MB | `frankfurt_000000_000294_gtFine_instanceIds.png`, `frankfurt_000000_000576_gtFine_instanceIds.png` |
| `gtFineS` | 0 | 0 B |  |
| `gtFineS/test` | 1525 | 16.4 MB | `berlin_000000_000019_gtFine_color.png`, `berlin_000001_000019_gtFine_color.png` |
| `gtFineS/train` | 2975 | 83.5 MB | `aachen_000000_000019_gtFine_color.png`, `aachen_000001_000019_gtFine_color.png` |
| `gtFineS/val` | 500 | 14.6 MB | `frankfurt_000000_000294_gtFine_color.png`, `frankfurt_000000_000576_gtFine_color.png` |
| `leftImg8bit` | 0 | 0 B |  |
| `leftImg8bit/test` | 1525 | 3.5 GB | `berlin_000000_000019_leftImg8bit.png`, `berlin_000001_000019_leftImg8bit.png` |
| `leftImg8bit/train` | 2975 | 6.9 GB | `aachen_000000_000019_leftImg8bit.png`, `aachen_000001_000019_leftImg8bit.png` |
| `leftImg8bit/val` | 500 | 1.2 GB | `frankfurt_000000_000294_leftImg8bit.png`, `frankfurt_000000_000576_leftImg8bit.png` |
| `seg_model.h5` | 2 | 203.3 MB | `config.json`, `model.safetensors` |
