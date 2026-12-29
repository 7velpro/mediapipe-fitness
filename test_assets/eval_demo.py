# -*- coding: utf-8 -*-
"""自测脚本：在演示视频上逐帧记录关节角度与计数，输出统计表和曲线图（供实验报告使用）"""
import os, sys
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
import fitness_counter as fc
import mediapipe as mp
from mediapipe.tasks.python import vision

VIDEO = os.path.join(BASE, "test_assets", "demo_squat.mp4")
OUT_PNG = os.path.join(BASE, "docs", "count_curve.png")
os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)

cfg = fc.ACTIONS["squat"]
counter = fc.RepCounter("squat")
cap = cv2.VideoCapture(VIDEO)
fps_in = cap.get(cv2.CAP_PROP_FPS) or 20.0
opts = vision.PoseLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_buffer=open(fc.MODEL_PATH, "rb").read()),
    running_mode=vision.RunningMode.VIDEO, num_poses=1)
lm = vision.PoseLandmarker.create_from_options(opts)

frames, angles, counts, states = [], [], [], []
events = []  # (frame, count, min_angle, feedback)
i = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)), int(i * 1000 / fps_in))
    angle, lean = None, None
    if res.pose_landmarks:
        p = res.pose_landmarks[0]
        angle, _ = fc.measure_angle(p, w, h, cfg)
        lean = fc.measure_lean(p, w, h)
        before = counter.count
        done = counter.update(angle, lean, i / fps_in)
        if done:
            events.append([i, counter.count, counter.feedback])
    frames.append(i); angles.append(angle if angle is not None else np.nan); counts.append(counter.count)
    i += 1
cap.release(); lm.close()

print("frame,count,min_angle,feedback")
rows = []
prev = -1
for k, (fr, cnt, fb) in enumerate(events):
    seg = angles[prev + 1: fr + 1]
    mn = float(np.nanmin(seg))
    rows.append((fr, cnt, mn, fb))
    print(f"{fr},{cnt},{mn:.1f},{fb}")
    prev = fr

# ---------------- 绘图 ----------------
# 中文字体：按 Windows / macOS / Linux 顺序找第一个存在的，都没有就用默认字体
CANDIDATES = ["C:/Windows/Fonts/msyh.ttc", "/System/Library/Fonts/PingFang.ttc",
              "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]
font_path = next((p for p in CANDIDATES if os.path.exists(p)), None)
fp = fm.FontProperties(fname=font_path) if font_path else fm.FontProperties()
plt.rcParams["axes.unicode_minus"] = False
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 5.2), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
ax1.plot(frames, angles, color="#1f77b4", lw=1.8, label="膝关节角度")
ax1.axhline(160, color="#2ca02c", ls="--", lw=1.2, label="还原阈值 160°")
ax1.axhline(110, color="#d62728", ls="--", lw=1.2, label="下放阈值 110°")
ax1.axhline(90, color="#ff7f0e", ls=":", lw=1.2, label="标准深度 90°")
ax1.set_ylim(30, 195); ax1.set_ylabel("膝关节角度 / (°)", fontproperties=fp)
ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), prop=fp, fontsize=8, ncol=4, framealpha=0.9)
ax1.grid(alpha=0.3)
ax2.step(frames, counts, where="post", color="#9467bd", lw=1.8)
ax2.set_ylim(-0.3, 5); ax2.set_yticks(range(0, 5))
ax2.set_ylabel("累计计数 / 次", fontproperties=fp); ax2.set_xlabel("视频帧序号", fontproperties=fp)
ax2.grid(alpha=0.3)
for ax in (ax1, ax2):
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_fontproperties(fp)
fig.tight_layout()
fig.savefig(OUT_PNG, dpi=200)
print("saved", OUT_PNG)