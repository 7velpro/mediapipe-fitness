# -*- coding: utf-8 -*-
"""
基于 MediaPipe Pose 的健身动作计数系统
======================================
在 MediaPipe 官方姿态估计示例（只输出 33 个关键点）的基础上扩展实现：
  1. 深蹲 / 俯卧撑两种动作自动计数（关节角度 + 状态机，带迟滞防抖）
  2. 动作质量判定：动作幅度是否到位、深蹲时躯干是否过度前倾，并给出文字反馈
  3. 实时绘制骨架、关节角度、计数面板、FPS
  4. 支持摄像头（--source 0）或视频文件（--source xxx.mp4），可保存结果视频（--save）
  5. 快捷键：q 退出    r 计数清零    s 截图

运行示例：
  python fitness_counter.py --action squat  --source 0
  python fitness_counter.py --action pushup --source 0
  python fitness_counter.py --action squat  --source demo.mp4 --save result.mp4 --no-show
"""
import argparse
import math
import os
import sys
import threading
import time
import urllib.request

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

os.environ.setdefault("GLOG_minloglevel", "2")  # 少打印一些模型加载日志
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import mediapipe as mp
from mediapipe.tasks.python import vision

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "pose_landmarker_lite.task")
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task")

# ----------------------------------------------------------------------------
# MediaPipe Pose 33 个关键点中本项目用到的索引
# ----------------------------------------------------------------------------
L_SHOULDER, R_SHOULDER = 11, 12
L_ELBOW, R_ELBOW = 13, 14
L_WRIST, R_WRIST = 15, 16
L_HIP, R_HIP = 23, 24
L_KNEE, R_KNEE = 25, 26
L_ANKLE, R_ANKLE = 27, 28

# 骨架连线（与 MediaPipe 官方 POSE_CONNECTIONS 一致）
CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10),
    (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20), (11, 23),
    (12, 24), (23, 24), (23, 25), (24, 26), (25, 27), (26, 28), (27, 29),
    (28, 30), (29, 31), (30, 32), (27, 31), (28, 32),
]

# ----------------------------------------------------------------------------
# 动作配置：关节三元组 (近端, 顶点, 远端)，角度在“顶点”处计算
#   down_angle：角度小于它 → 视为下放到位
#   up_angle  ：角度大于它 → 视为还原到位，完成一次计数
#   good_angle：最低点角度不大于它 → 动作标准
#   max_lean  ：躯干与竖直方向的最大夹角（度），超过则提示（仅深蹲）
# ----------------------------------------------------------------------------
ACTIONS = {
    "squat": {
        "name": "深蹲",
        "joints": [(L_HIP, L_KNEE, L_ANKLE), (R_HIP, R_KNEE, R_ANKLE)],
        "down_angle": 110, "up_angle": 160, "good_angle": 90, "max_lean": 55,
        "up_state": "站立", "down_state": "下蹲中",
        "good_text": "√ 动作标准", "ok_text": "√ 深度到位",
        "shallow_text": "！深度略浅，再蹲低一点", "lean_text": "！背部过于前倾",
    },
    "pushup": {
        "name": "俯卧撑",
        "joints": [(L_SHOULDER, L_ELBOW, L_WRIST), (R_SHOULDER, R_ELBOW, R_WRIST)],
        "down_angle": 110, "up_angle": 160, "good_angle": 90, "max_lean": None,
        "up_state": "撑起", "down_state": "下放中",
        "good_text": "√ 动作标准", "ok_text": "√ 幅度到位",
        "shallow_text": "！下放略浅，胸部再贴近地面", "lean_text": "",
    },
}


# ============================== 基础工具 ====================================
def ensure_model():
    """模型不存在时自动下载（约 5.7 MB）"""
    if os.path.exists(MODEL_PATH) and os.path.getsize(MODEL_PATH) > 1_000_000:
        return
    print("未找到姿态模型 pose_landmarker_lite.task，开始下载（约 5.7 MB）...")
    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    except Exception as e:  # 网络不通时给出明确提示
        sys.exit(f"模型下载失败：{e}\n请手动下载 {MODEL_URL}\n并保存为：{MODEL_PATH}")
    print("模型已保存到：", MODEL_PATH)


def calc_angle(a, b, c):
    """计算 a-b-c 在 b 点的夹角（度），a/b/c 为像素坐标"""
    ba = (a[0] - b[0], a[1] - b[1])
    bc = (c[0] - b[0], c[1] - b[1])
    denom = math.hypot(*ba) * math.hypot(*bc)
    if denom < 1e-6:
        return 0.0
    cos_val = (ba[0] * bc[0] + ba[1] * bc[1]) / denom
    return math.degrees(math.acos(max(-1.0, min(1.0, cos_val))))


def measure_angle(landmarks, w, h, cfg):
    """左右两侧各算一次，取可见度更高的一侧；返回 (角度, 三元组)，无人/不可见返回 (None, None)"""
    best_angle, best_vis, best_triple = None, 0.0, None
    for triple in cfg["joints"]:
        a, b, c = triple
        vis = min(landmarks[a].visibility, landmarks[b].visibility, landmarks[c].visibility)
        if vis < 0.5:
            continue
        pa = (landmarks[a].x * w, landmarks[a].y * h)
        pb = (landmarks[b].x * w, landmarks[b].y * h)
        pc = (landmarks[c].x * w, landmarks[c].y * h)
        ang = calc_angle(pa, pb, pc)
        if vis > best_vis:
            best_angle, best_vis, best_triple = ang, vis, triple
    return best_angle, best_triple


def measure_lean(landmarks, w, h):
    """躯干（髋→肩）与竖直方向的夹角，0 为完全直立；侧身时该角度即躯干前倾角"""
    best_leaning, best_vis = None, 0.0
    for s_idx, h_idx in ((L_SHOULDER, L_HIP), (R_SHOULDER, R_HIP)):
        vis = min(landmarks[s_idx].visibility, landmarks[h_idx].visibility)
        if vis < 0.5:
            continue
        dx = (landmarks[s_idx].x - landmarks[h_idx].x) * w
        dy = (landmarks[s_idx].y - landmarks[h_idx].y) * h  # 竖直向上为负
        lean = math.degrees(math.atan2(abs(dx), -dy))
        if vis > best_vis:
            best_leaning, best_vis = lean, vis
    return best_leaning


# ============================== 计数状态机 ==================================
class RepCounter:
    """维护 “还原 → 下放 → 还原” 两段状态：
       在“还原”状态且角度 < down_angle 时进入“下放”；
       在“下放”状态且角度 > up_angle 时计数 +1，并给出动作质量反馈。
       迟滞区间（down_angle ~ up_angle）避免角度在阈值附近抖动导致误计数。"""

    def __init__(self, action_key):
        self.cfg = ACTIONS[action_key]
        self.state = "up"
        self.count = 0
        self.min_angle = 180.0     # 本次动作的最低点角度
        self.min_lean = 0.0        # 最低点处的躯干前倾角
        self.feedback = ""         # 最近一次反馈文字
        self.feedback_time = 0.0   # 反馈产生的时刻（秒）

    def reset(self):
        self.count = 0
        self.state = "up"
        self.min_angle = 180.0
        self.feedback = ""

    def update(self, angle, lean, now):
        """返回 True 表示本次调用完成了一次计数"""
        if angle is None:
            return False
        cfg = self.cfg
        if self.state == "up":
            if angle < cfg["down_angle"]:
                self.state = "down"
                self.min_angle = angle
                self.min_lean = lean if lean is not None else 0.0
            return False
        # state == "down"
        if angle < self.min_angle:
            self.min_angle = angle
            self.min_lean = lean if lean is not None else 0.0
        if angle > cfg["up_angle"]:
            self.count += 1
            self.feedback = self._judge()
            self.feedback_time = now
            self.state = "up"
            self.min_angle = 180.0
            return True
        return False

    def _judge(self):
        cfg = self.cfg
        m = self.min_angle
        if m <= cfg["good_angle"]:
            text = cfg["good_text"]
        elif m <= (cfg["good_angle"] + cfg["down_angle"]) / 2:
            text = cfg["ok_text"]
        else:
            text = cfg["shallow_text"]
        if cfg["max_lean"] and self.min_lean > cfg["max_lean"]:
            text = text + "  " + cfg["lean_text"]
        return text


# ============================== 画面绘制 ====================================
_FONT_CACHE = {}


def get_font(size):
    if size in _FONT_CACHE:
        return _FONT_CACHE[size]
    candidates = [
        r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\simsun.ttc", "/System/Library/Fonts/PingFang.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    ]
    font = None
    for path in candidates:
        if os.path.exists(path):
            try:
                font = ImageFont.truetype(path, size)
                break
            except Exception:
                pass
    if font is None:
        font = ImageFont.load_default()
    _FONT_CACHE[size] = font
    return font


def draw_skeleton(frame, landmarks, w, h, highlight=None):
    """画骨架连线 + 关节点；highlight 为当前计角用的 (a,b,c) 三元组，顶点会加粗标出"""
    pts = [(int(p.x * w), int(p.y * h)) for p in landmarks]
    for a, b in CONNECTIONS:
        if landmarks[a].visibility > 0.5 and landmarks[b].visibility > 0.5:
            cv2.line(frame, pts[a], pts[b], (0, 255, 0), 2, cv2.LINE_AA)
    for i, p in enumerate(landmarks):
        if p.visibility > 0.5:
            cv2.circle(frame, pts[i], 4, (0, 0, 255), -1, cv2.LINE_AA)
            cv2.circle(frame, pts[i], 4, (255, 255, 255), 1, cv2.LINE_AA)
    if highlight:
        vertex = pts[highlight[1]]
        cv2.circle(frame, vertex, 14, (0, 215, 255), 3, cv2.LINE_AA)
    return pts


def draw_overlay(frame, hud_lines, labels, feedback, fb_seconds):
    """用 PIL 在画面上写中文：左上角信息面板、关节角度标签、底部动作反馈"""
    pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil, "RGBA")
    hf, wf = frame.shape[:2]

    # ---- 左上角信息面板 ----
    x0, y0, pad = 12, 12, 14
    fonts = [get_font(size) for _, _, size in hud_lines]
    panel_w = max(int(draw.textlength(t, font=f)) for (t, _, _), f in zip(hud_lines, fonts)) + pad * 2
    panel_h = sum(size + 12 for _, _, size in hud_lines) + pad * 2 - 12
    draw.rounded_rectangle([x0, y0, x0 + panel_w, y0 + panel_h], radius=12, fill=(0, 0, 0, 150))
    y = y0 + pad
    for (text, color, size), font in zip(hud_lines, fonts):
        draw.text((x0 + pad, y), text, font=font, fill=color)
        y += size + 12

    # ---- 关节角度标签 ----
    for text, pos, color in labels:
        font = get_font(26)
        draw.text(pos, text, font=font, fill=color, stroke_width=3, stroke_fill=(0, 0, 0))

    # ---- 底部动作反馈（最近一次计数后显示 2 秒）----
    if feedback and fb_seconds < 2.0:
        font = get_font(30)
        bbox = draw.textbbox((0, 0), feedback, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        cx, cy = (wf - tw) // 2, hf - 76
        draw.rounded_rectangle([cx - 18, cy - 10, cx + tw + 18, cy + th + 14], radius=12,
                               fill=(0, 0, 0, 160))
        draw.text((cx, cy), feedback, font=font, fill=(255, 200, 0))

    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


# ============================== 主流程 ======================================
def parse_args():
    ap = argparse.ArgumentParser(description="基于 MediaPipe Pose 的健身动作计数系统")
    ap.add_argument("--action", choices=list(ACTIONS.keys()), default="squat",
                    help="动作类型：squat 深蹲（默认）/ pushup 俯卧撑")
    ap.add_argument("--source", default="0",
                    help="输入源：0 表示本机摄像头（默认），也可填视频文件路径")
    ap.add_argument("--save", default="", help="把带标注的结果视频保存到该路径（可选）")
    ap.add_argument("--no-show", action="store_true", help="不弹出预览窗口（后台处理视频时用）")
    ap.add_argument("--max-width", type=int, default=960, help="处理前把画面宽度限制到该值以内")
    return ap.parse_args()


def main():
    args = parse_args()
    ensure_model()
    cfg = ACTIONS[args.action]
    counter = RepCounter(args.action)

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        sys.exit(f"无法打开输入源：{args.source}")

    # 视频帧率（摄像头读不到时按 30 处理），同时用作 detect_for_video 的时间戳步长
    fps_in = cap.get(cv2.CAP_PROP_FPS)
    if not fps_in or fps_in != fps_in or fps_in > 240:  # 读不到或为 NaN 时按 30 帧/秒处理
        fps_in = 30.0

    options = vision.PoseLandmarkerOptions(
        # 用“字节缓冲”而不是文件路径加载模型：Windows 中文用户名路径下直接传路径会加载失败
        base_options=mp.tasks.BaseOptions(model_asset_buffer=open(MODEL_PATH, "rb").read()),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    landmarker = vision.PoseLandmarker.create_from_options(options)

    writer = None
    frame_idx = 0
    t_last = time.time()
    fps_show = 0.0
    shot_dir = os.path.join(BASE_DIR, "screenshots")

    print(f"开始运行：动作={cfg['name']}，输入={args.source}，按 q 退出 / r 清零 / s 截图")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if isinstance(source, int):  # 摄像头画面左右翻转，像照镜子一样自然
                frame = cv2.flip(frame, 1)
            h0, w0 = frame.shape[:2]
            if w0 > args.max_width:
                scale = args.max_width / w0
                frame = cv2.resize(frame, (args.max_width, int(h0 * scale)))
            h, w = frame.shape[:2]

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
            timestamp_ms = int(frame_idx * 1000.0 / fps_in)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            angle, triple, lean = None, None, None
            labels = []
            detected = bool(result.pose_landmarks)
            if detected:
                lm = result.pose_landmarks[0]
                angle, triple = measure_angle(lm, w, h, cfg)
                if cfg["max_lean"]:
                    lean = measure_lean(lm, w, h)
                pts = draw_skeleton(frame, lm, w, h, highlight=triple if angle is not None else None)
                if angle is not None:
                    vertex = pts[triple[1]]
                    labels.append((f"{angle:.0f}°", (vertex[0] + 18, vertex[1] - 34), (0, 255, 180)))
                    counter.update(angle, lean, time.time())

            # 平滑 FPS（0.9 滑动平均）
            now = time.time()
            cur_fps = 1.0 / max(now - t_last, 1e-3)
            t_last = now
            fps_show = cur_fps if fps_show == 0 else fps_show * 0.9 + cur_fps * 0.1

            if not detected:
                state_text = "未检测到人体"
            else:
                state_text = cfg["down_state"] if counter.state == "down" else cfg["up_state"]
            hud = [
                (f"动作：{cfg['name']}    状态：{state_text}", (255, 255, 255), 22),
                (f"计数：{counter.count}", (0, 255, 170), 34),
                (f"关节角度：{angle:.0f}°" if angle is not None else "关节角度：--", (255, 255, 255), 22),
                (f"FPS：{fps_show:.1f}", (200, 200, 200), 18),
            ]
            frame = draw_overlay(frame, hud, labels, counter.feedback, now - counter.feedback_time)

            if args.save:
                if writer is None:
                    writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (w, h))
                writer.write(frame)

            if not args.no_show:
                cv2.imshow("Fitness Counter (MediaPipe Pose)", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("r"):
                    counter.reset()
                    print("计数已清零")
                if key == ord("s"):
                    os.makedirs(shot_dir, exist_ok=True)
                    shot_name = time.strftime("%H%M%S") + f"_{int(time.time() * 1000) % 1000:03d}"
                    shot_path = os.path.join(shot_dir, f"shot_{shot_name}.png")
                    # 中文路径用 imencode + tofile 保存，cv2.imwrite 在中文路径下会失败
                    cv2.imencode(".png", frame)[1].tofile(shot_path)
                    print("截图已保存：", shot_path)

            frame_idx += 1
    finally:
        if writer is not None:
            writer.release()
        cap.release()
        if not args.no_show:
            cv2.destroyAllWindows()
        # MediaPipe 的 close() 在部分 Windows 电脑上会空等约 40 秒才返回；
        # 放到后台线程里、最多等 1.5 秒就继续，程序可以立刻退出，资源由系统回收
        closer = threading.Thread(target=landmarker.close, daemon=True)
        closer.start()
        closer.join(timeout=1.5)

    print(f"处理结束：共处理 {frame_idx} 帧，完成 {cfg['name']} {counter.count} 次")
    if args.save:
        print("结果视频已保存：", os.path.abspath(args.save))


if __name__ == "__main__":
    main()