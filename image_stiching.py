import cv2
import numpy as np
import argparse, sys


def extract_frames(video_path, n_frames=50):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Cannot open {video_path}"); return []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    indices = np.linspace(0, total - 1, n_frames, dtype=int)
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret: frames.append(frame)
    cap.release()
    print(f"Extracted {len(frames)} frames ({frames[0].shape[1]}x{frames[0].shape[0]})")
    return frames


def cylindrical_warp(img, f):
    h, w = img.shape[:2]
    cx, cy = w / 2, h / 2
    y_i, x_i = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
    theta = (x_i - cx) / f
    x_src = (f * np.tan(theta) + cx).astype(np.float32)
    y_src = ((y_i - cy) / np.cos(theta) + cy).astype(np.float32)
    warped = cv2.remap(img, x_src, y_src, cv2.INTER_LINEAR, borderValue=0)
    mask = cv2.remap(np.ones((h, w), np.uint8) * 255, x_src, y_src,
                     cv2.INTER_LINEAR, borderValue=0)
    coords = cv2.findNonZero(mask)
    if coords is not None:
        x, y, w2, h2 = cv2.boundingRect(coords)
        warped = warped[y:y+h2, x:x+w2]
    return warped


def orb_match(img1, img2):
    """Return matched point pairs."""
    orb = cv2.ORB_create(nfeatures=4000)
    kp1, d1 = orb.detectAndCompute(cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY), None)
    kp2, d2 = orb.detectAndCompute(cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY), None)
    if d1 is None or d2 is None: return None, None
    raw = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1, d2, k=2)
    matches = [m for m, n in raw if m.distance < 0.75 * n.distance]
    if len(matches) < 8: return None, None
    pts1 = np.float32([kp1[m.queryIdx].pt for m in matches])
    pts2 = np.float32([kp2[m.trainIdx].pt for m in matches])
    return pts1, pts2


def ransac_translation(pts1, pts2, iters=1000, thresh=3.0):
    """RANSAC translation estimation."""
    diffs = pts1 - pts2
    best_count, best_t = 0, None
    for _ in range(iters):
        t = diffs[np.random.randint(len(diffs))]
        inliers = np.linalg.norm(diffs - t, axis=1) < thresh
        count = inliers.sum()
        if count > best_count:
            best_count = count
            best_t = np.median(diffs[inliers], axis=0)
    return best_t, best_count


def select_keyframes(images, target_dx):
    all_dx = []
    for i in range(len(images) - 1):
        pts1, pts2 = orb_match(images[i], images[i + 1])
        if pts1 is None:
            all_dx.append(all_dx[-1] if all_dx else 30)
            continue
        t, cnt = ransac_translation(pts1, pts2)
        all_dx.append(t[0])

    cum_x = np.array([0.0] + list(np.cumsum(all_dx)))

    total_span = cum_x[-1]
    print(f"  Total horizontal span: {total_span:.0f}px")

    loop_end = len(images) - 1
    for i in range(len(images) - 1, len(images) // 2, -1):
        pts1, pts2 = orb_match(images[0], images[i])
        if pts1 is not None:
            t, cnt = ransac_translation(pts1, pts2)
            if cnt > 30 and abs(t[0]) < images[0].shape[1] * 0.5:
                loop_end = i
                break

    cum_x = cum_x[:loop_end + 1]
    total_span = cum_x[-1]
    print(f"  Loop at frame {loop_end}, span: {total_span:.0f}px")

    n_keys = max(int(total_span / target_dx), 4)
    target_positions = np.linspace(0, total_span, n_keys, endpoint=False)

    selected_idx = []
    for target in target_positions:
        idx = np.argmin(np.abs(cum_x - target))
        if not selected_idx or idx != selected_idx[-1]:
            selected_idx.append(idx)

    if selected_idx[-1] != loop_end:
        selected_idx.append(loop_end)

    selected_images = [images[i] for i in selected_idx]
    selected_x = [cum_x[i] for i in selected_idx]

    print(f"  Selected {len(selected_images)} keyframes: {selected_idx}")
    return selected_images, selected_x


def stitch_frames(frames, focal=None):
    if len(frames) < 2:
        print("Need at least 2 frames."); return None

    h0, w0 = frames[0].shape[:2]
    f = focal or max(h0, w0) * 0.9
    images = [cylindrical_warp(img, f) for img in frames]

    fw = images[0].shape[1]
    target_dx = fw * 0.7
    keyframes, offsets_x = select_keyframes(images, target_dx)

    fh = keyframes[0].shape[0]
    cw = int(np.ceil(max(offsets_x) + fw - min(offsets_x)))
    ch = fh
    sx = -min(offsets_x)
    print(f"Canvas: {cw}x{ch}")

    canvas = np.zeros((ch, cw, 3), np.float64)
    weight_sum = np.zeros((ch, cw), np.float64)

    for i, img in enumerate(keyframes):
        h, w = img.shape[:2]
        px = int(round(offsets_x[i] + sx))

        ramp_w = min(w // 6, 30)
        wt = np.ones((h, w), np.float64)
        ramp = np.linspace(0.01, 1, ramp_w)
        wt[:, :ramp_w] = ramp[None, :]
        wt[:, -ramp_w:] = ramp[::-1][None, :]

        sx0, sy0 = max(0, -px), 0
        sx1, sy1 = min(w, cw - px), min(h, ch)
        dx0, dy0 = max(0, px), 0
        dx1, dy1 = dx0 + (sx1 - sx0), dy0 + (sy1 - sy0)
        if sx1 <= sx0 or sy1 <= sy0: continue

        region = img[sy0:sy1, sx0:sx1].astype(np.float64)
        w_region = wt[sy0:sy1, sx0:sx1]
        for c in range(3):
            canvas[dy0:dy1, dx0:dx1, c] += region[:, :, c] * w_region
        weight_sum[dy0:dy1, dx0:dx1] += w_region

    mask = weight_sum > 0
    for c in range(3):
        canvas[:, :, c][mask] /= weight_sum[mask]
    canvas = np.clip(canvas, 0, 255).astype(np.uint8)

    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    row_fill = (gray > 0).sum(axis=1) / cw
    valid = np.where(row_fill > 0.95)[0]
    if len(valid) > 0:
        canvas = canvas[valid[0]:valid[-1]+1]

    ch2, cw2 = canvas.shape[:2]
    blend_w = min(cw2 // 15, 40)
    if blend_w > 5:
        alpha = np.linspace(1, 0, blend_w)[None, :, None]
        left = canvas[:, :blend_w].astype(np.float64)
        right = canvas[:, -blend_w:].astype(np.float64)
        blended = right * alpha + left * (1 - alpha)
        canvas[:, :blend_w] = np.clip(blended, 0, 255).astype(np.uint8)
        canvas[:, -blend_w:] = np.clip(blended, 0, 255).astype(np.uint8)

    print(f"Result: {canvas.shape[1]}x{canvas.shape[0]}")
    return canvas


class PanoViewer:
    def __init__(self, pano, w=1280, h=720):
        self.pano = pano.astype(np.float32)
        self.ph, self.pw = pano.shape[:2]
        self.w, self.h = w, h
        self.yaw = self.pitch = 0.0
        self.fov = 90.0
        self.drag = False
        self.lx = self.ly = 0

    def render(self):
        f = self.w / (2 * np.tan(np.radians(self.fov / 2)))
        u, v = np.meshgrid(np.arange(self.w) - self.w/2,
                           np.arange(self.h) - self.h/2)
        yr = v * np.cos(self.pitch) - f * np.sin(self.pitch)
        zr = v * np.sin(self.pitch) + f * np.cos(self.pitch)
        theta = np.arctan2(u, zr)
        hc = yr / np.sqrt(u**2 + zr**2)
        px = ((theta + self.yaw) / (2*np.pi) * self.pw % self.pw).astype(np.float32)
        py = np.clip(hc * self.pw/(2*np.pi) + self.ph/2, 0, self.ph-1).astype(np.float32)
        return cv2.remap(self.pano, px, py, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REFLECT).astype(np.uint8)

    def mouse_cb(self, ev, x, y, flags, _):
        if ev == cv2.EVENT_LBUTTONDOWN:
            self.drag, self.lx, self.ly = True, x, y
        elif ev == cv2.EVENT_LBUTTONUP:
            self.drag = False
        elif ev == cv2.EVENT_MOUSEMOVE and self.drag:
            s = self.fov / self.w * 0.005
            self.yaw -= (x - self.lx) * s
            self.pitch = np.clip(self.pitch + (y - self.ly) * s, -1.0, 1.0)
            self.lx, self.ly = x, y
        elif ev == cv2.EVENT_MOUSEWHEEL:
            self.fov = np.clip(self.fov + (-5 if flags > 0 else 5), 30, 120)

    def run(self):
        win = "Panorama360 Viewer"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, self.w, self.h)
        cv2.setMouseCallback(win, self.mouse_cb)
        fs = False
        while True:
            frame = self.render()
            info = f"Yaw:{np.degrees(self.yaw)%360:.0f} Pitch:{np.degrees(self.pitch):.0f} FOV:{self.fov:.0f}"
            cv2.putText(frame, info, (10, self.h-12), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (255,255,255), 1, cv2.LINE_AA)
            cv2.imshow(win, frame)
            k = cv2.waitKey(16) & 0xFF
            if k in (ord('q'), 27): break
            elif k == ord('r'): self.yaw = self.pitch = 0.0; self.fov = 90.0
            elif k == ord('f'):
                fs = not fs
                cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN,
                    cv2.WINDOW_FULLSCREEN if fs else cv2.WINDOW_NORMAL)
            elif k == ord('s'):
                cv2.imwrite("view.jpg", frame); print("Saved view.jpg")
        cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description="Panorama360: Video to 360 Panorama & Viewer")
    ap.add_argument("video", help="Video file (mp4, avi, etc.)")
    ap.add_argument("--focal", type=float, default=None)
    ap.add_argument("--viewer", action="store_true")
    ap.add_argument("-o", "--output", default="panorama_result.jpg")
    args = ap.parse_args()

    frames = extract_frames(args.video)
    if len(frames) < 2:
        print("Need at least 2 frames."); sys.exit(1)

    result = stitch_frames(frames, focal=args.focal)
    if result is None: sys.exit(1)

    cv2.imwrite(args.output, result, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f"Saved: {args.output}")

    if args.viewer:
        PanoViewer(result).run()
    else:
        try:
            disp = result
            if result.shape[1] > 1600:
                s = 1600 / result.shape[1]
                disp = cv2.resize(result, None, fx=s, fy=s)
            cv2.imshow("Panorama", disp)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        except cv2.error:
            print("(No display available)")


if __name__ == "__main__":
    main()