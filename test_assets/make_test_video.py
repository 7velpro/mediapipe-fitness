import cv2, numpy as np, os
ROOT = os.path.dirname(os.path.abspath(__file__))
def load(n): return cv2.imdecode(np.fromfile(os.path.join(ROOT, n), dtype=np.uint8), cv2.IMREAD_COLOR)
def fit(img, W=640, H=480):
    h, w = img.shape[:2]; s = min(W / w, H / h); nw, nh = int(w * s), int(h * s)
    canvas = np.full((H, W, 3), 235, np.uint8); canvas[(H-nh)//2:(H-nh)//2+nh, (W-nw)//2:(W-nw)//2+nw] = cv2.resize(img, (nw, nh)); return canvas
pair = load("squat_pair.jpg"); h, w = pair.shape[:2]
stand = fit(pair[:, 0:int(w * 0.47)]); bottom = fit(load("squat_bottom.jpg"))
seq = ([stand] * 14 + [bottom] * 14) * 4 + [stand] * 10
vw = cv2.VideoWriter(os.path.join(ROOT, "demo_squat.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 20, (640, 480))
for f in seq: vw.write(f)
vw.release(); print("frames:", len(seq))
