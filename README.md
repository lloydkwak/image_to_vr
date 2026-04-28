# Panorama360

Takes a 360° rotation video and stitches it into a seamless panorama with an interactive VR-like viewer.

## How It Works

1. **Frame Extraction** — evenly samples N frames from the video
2. **Cylindrical Projection** — warps frames onto a cylinder so rotation = horizontal translation
3. **ORB + BFMatcher** — feature detection and matching with ratio test
4. **RANSAC Translation** — estimates (dx, dy) between consecutive frames (from scratch)
5. **360° Loop Detection** — matches first/last frames to find where the loop closes, trims excess
6. **Y-Drift Correction + Smoothing** — removes vertical drift and jitter for a straight horizon
7. **Edge Feathering** — narrow blend zone at frame borders keeps centers sharp
8. **Loop Blending** — left/right edges cross-faded for seamless 360° wrap
9. **360° Viewer** — cylindrical ray-casting with mouse pan, tilt, and zoom

## Usage

```bash
python image_stitching.py video.mp4 --viewer
python image_stitching.py video.mp4 --frames 30 --viewer     # more frames
python image_stitching.py video.mp4 --focal 800 -o pano.jpg  # custom focal
```

## Viewer Controls

| Input | Action |
|-------|--------|
| Mouse drag | Pan / tilt |
| Scroll | Zoom |
| `R` | Reset view |
| `F` | Fullscreen |
| `S` | Save view |
| `Q` / `ESC` | Quit |

## Requirements

```bash
pip install opencv-python numpy
```

## Recording Tips

- Stand in one spot and **rotate slowly** for one full turn
- Keep the camera steady (tripod helps)
- ~25 frames (default) works for most videos

## Screenshots

![result](panorama.jpg)
![viewer](demo.gif)