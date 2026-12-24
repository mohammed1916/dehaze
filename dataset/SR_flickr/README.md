# SR_flickr

**Dataset:** Flickr2K, filtered for super-resolution (derived)

**Get it from:**

- https://www.kaggle.com/datasets/daehoyang/flickr2k

Derived data: `filtered_HR` / `filtered_LR` / `filtered_LR_2` were made from Flickr2K (see `dehaze-and-multi-task.ipynb`). The notebooks load it as `/kaggle/input/sr-flickr` and `/kaggle/input/flickr-p`.

The files are not stored in git. Original local size: 837.1 MB, 7951 files.

## Folder structure

| Folder | Files | Size | Example files |
|---|---|---|---|
| `.` | 0 | 0 B |  |
| `kaggle` | 1 | 419.3 MB | `flickr_p.zip` |
| `kaggle/working` | 0 | 0 B |  |
| `kaggle/working/filtered_HR` | 2650 | 308.5 MB | `000001.png`, `000002.png` |
| `kaggle/working/filtered_LR` | 0 | 0 B |  |
| `kaggle/working/filtered_LR/X4` | 2650 | 22.4 MB | `000001x4.png`, `000002x4.png` |
| `kaggle/working/filtered_LR_2` | 2650 | 86.9 MB | `000001.png`, `000002.png` |
