# prepcityscapesdepth

**Dataset:** Cityscapes depth and disparity maps

**Get it from:**

- https://www.cityscapes-dataset.com/downloads/

Official disparity package is on the Cityscapes site. The `depth` PNGs were derived data, not an official package. The notebooks load this as `/kaggle/input/prepcityscapesdepth`.

The files are not stored in git. Original local size: 6.0 GB, 10001 files.

## Folder structure

| Folder | Files | Size | Example files |
|---|---|---|---|
| `.` | 1 | 571.1 MB | `state.db` |
| `depth` | 0 | 0 B |  |
| `depth/test` | 1525 | 498.4 MB | `berlin_000000_000019_depth.png`, `berlin_000001_000019_depth.png` |
| `depth/train` | 2975 | 953.5 MB | `aachen_000000_000019_depth.png`, `aachen_000001_000019_depth.png` |
| `depth/val` | 500 | 165.8 MB | `frankfurt_000000_000294_depth.png`, `frankfurt_000000_000576_depth.png` |
| `disparity` | 0 | 0 B |  |
| `disparity/test` | 1525 | 1.2 GB | `berlin_000000_000019_disparity.png`, `berlin_000001_000019_disparity.png` |
| `disparity/train` | 2975 | 2.2 GB | `aachen_000000_000019_disparity.png`, `aachen_000001_000019_disparity.png` |
| `disparity/val` | 500 | 376.7 MB | `frankfurt_000000_000294_disparity.png`, `frankfurt_000000_000576_disparity.png` |
