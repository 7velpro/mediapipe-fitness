# mediapipe-fitness：基于 MediaPipe Pose 的健身动作计数系统

开源项目课程作业。在 [MediaPipe](https://github.com/google-ai-edge/mediapipe) 官方姿态估计（Pose Landmarker）示例的基础上，扩展实现了一个可交互的健身动作计数应用：**深蹲 / 俯卧撑自动计数 + 动作质量判定 + 实时信息面板**。

![站立状态](docs/preview_stand.png)
![下蹲状态](docs/preview_squat.png)

## 1. 功能说明

| 功能 | 说明 |
| --- | --- |
| 动作计数 | 深蹲（髋—膝—踝夹角）、俯卧撑（肩—肘—腕夹角），一次完整“下放→还原”计 1 次 |
| 动作质量判定 | 记录每次动作最低点角度：≤90° 为标准，≤100° 为到位，其余提示“幅度略浅”；深蹲另检测躯干前倾角，超过 55° 提示“背部过于前倾” |
| 实时可视化 | 骨架连线、关节角度标签、当前动作与状态、累计计数、FPS |
| 输入源 | 摄像头（`--source 0`）或视频文件（`--source xxx.mp4`），摄像头画面自动左右镜像 |
| 结果保存 | `--save result.mp4` 导出带标注的结果视频；`--no-show` 后台批处理不弹窗 |
| 交互按键 | `q` 退出、`r` 计数清零、`s` 截图（存到 `screenshots/`） |
| 中文界面 | 用 Pillow 加载系统字体绘制中文，自动适配 Windows（微软雅黑）/ Linux（Noto CJK） |

## 2. 相对原开源项目示例的扩展内容

官方 MediaPipe Pose 示例只完成“读图 → 输出 33 个关键点坐标”这一步。本项目的扩展包括：

1. **角度计算与关键点筛选**：把归一化坐标换算为像素坐标，按向量点积求关节夹角；左右两侧各算一次，自动取可见度更高的一侧，低于 0.5 的一侧直接丢弃。
2. **计数状态机（带迟滞防抖）**：`还原 → 下放中 → 还原` 两段状态，角度 < 110° 才算下放，> 160° 才算还原，避免在阈值附近抖动导致重复计数；同时记录每次动作的最低角度。
3. **动作质量评估与反馈**：基于最低角度给出“动作标准 / 深度到位 / 深度略浅”文字反馈，并计算髋→肩向量与竖直方向夹角评估深蹲时的躯干前倾。
4. **动作可配置**：`ACTIONS` 字典统一描述关节三元组与阈值，修改配置即可新增动作（已内置深蹲、俯卧撑两种）。
5. **多输入源 + 视频导出 + 交互**：支持摄像头与视频文件、保存标注结果视频、按键清零与截图。

## 3. 环境要求与安装

- 系统：Windows 10/11、Linux 或 macOS（Windows 11 实测：Python 3.13，MediaPipe 1.5.0，OpenCV 5.1.0，Pillow 13.0.0；Ubuntu 22.04 实测：Python 3.12，Pillow 10.4.0）
- 硬件：普通 CPU 即可实时运行，不需要独立显卡
- Python：3.10 及以上（在 3.12、3.13 上实测通过）

```bash
# 1. 进入项目目录，创建并激活虚拟环境（以 Windows PowerShell 为例）
python -m venv .venv
.venv\Scripts\Activate.ps1

# 2. 安装依赖（如下载慢可加 -i https://pypi.tuna.tsinghua.edu.cn/simple）
pip install -r requirements.txt
```

依赖只有 `mediapipe`、`pillow`、`numpy` 三个。OpenCV 由 `mediapipe` 自带的依赖 `opencv-contrib-python` 提供（`import cv2` 直接可用），**不要另外安装 `opencv-python`**，否则两个包会同时提供 `cv2` 而互相覆盖。

姿态模型 `pose_landmarker_lite.task`（约 5.7 MB）已随仓库附带；若删除，程序首次运行时会自动从 Google 官方地址下载到脚本同目录：

```
https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task
```

## 4. 运行方式

```bash
# 深蹲计数（摄像头），弹窗实时显示
python fitness_counter.py --action squat --source 0

# 俯卧撑计数（摄像头）
python fitness_counter.py --action pushup --source 0

# 处理视频文件并导出结果视频
python fitness_counter.py --action squat --source demo.mp4 --save result.mp4 --no-show
```

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--action` | `squat` | 动作类型：`squat` 深蹲 / `pushup` 俯卧撑 |
| `--source` | `0` | 输入源：`0` 为默认摄像头，也可填视频文件路径 |
| `--save` | 空 | 保存带标注结果视频的路径（可选） |
| `--no-show` | 关闭 | 不弹出预览窗口，适合后台批量处理视频 |
| `--max-width` | `960` | 处理前把画面宽度限制到该值以内，兼顾速度与清晰度 |

## 5. 项目结构

```
mediapipe-fitness/
├── fitness_counter.py            # 主程序（单文件，约 410 行）
├── requirements.txt              # 依赖列表
├── pose_landmarker_lite.task     # 姿态模型（首次运行可自动下载）
├── docs/                         # README 与实验报告用图
├── screenshots/                  # 运行时按 s 保存的截图
└── test_assets/                  # 自测素材与自测脚本
```

## 6. 实现要点

- **关节角度**：设顶点为 B，两侧端点为 A、C，则
  `θ = arccos( (BA·BC) / (|BA|·|BC|) )`，取值 0°～180°。
- **计数逻辑**（以深蹲为例）：站立时膝关节约 170°；下蹲到底约 55°～90°。角度跌破 110° 进入“下放中”，回升超过 160° 时计数加一，并依据这一轮的最低角度给出质量评价。
- **阈值可调**：全部阈值集中在 `fitness_counter.py` 顶部的 `ACTIONS` 字典中，可按个人动作幅度微调 `down_angle / up_angle / good_angle / max_lean`。

## 7. 自测

`test_assets/eval_demo.py` 用 `test_assets/demo_squat.mp4`（4 次“站立—深蹲”循环）逐帧测试计数逻辑，结果为计数 4 次、每次最低角度 48.6°～54.1°，并对“角度—帧序号”曲线与计数阶梯曲线作图：`docs/count_curve.png`。运行该脚本需额外安装画图库：`pip install matplotlib`（只有这个自测脚本用，主程序 `fitness_counter.py` 不需要）。

## 8. 常见问题

1. **中文用户名路径下模型加载失败**（`FileNotFoundError: Unable to open file ...`）：MediaPipe 的 C++ 层无法打开含中文的路径。本项目用 `model_asset_buffer` 以字节方式传入模型，已规避该问题，不要改回 `model_asset_path`。
2. **模型下载慢或失败**：手动下载上面的模型地址，保存为 `pose_landmarker_lite.task` 放在 `fitness_counter.py` 同目录即可。
3. **摄像头打不开**：确认没有被其他程序占用；外接摄像头可尝试 `--source 1`。
4. **计数不准**：摄像头应拍到全身，侧身（约 45°～90°）效果最好，避免宽松衣物遮挡膝盖；光线不足会影响关键点可见度。
5. **启动时打印的 `INFO / WARNING` 日志**：MediaPipe 加载模型时的正常提示，不影响使用。
6. **`cv2` 相关报错或功能异常**：多半是同时装了 `opencv-python` 和 `opencv-contrib-python`，执行 `pip uninstall opencv-python` 后重装 `pip install -r requirements.txt` 即可。
7. **按 q 后窗口关闭、黑窗口还要等一会儿才结束**：程序退出时最多等 1.5 秒让 MediaPipe 释放模型资源（部分 Windows 电脑上它自带的关闭函数会空等约 40 秒，已用后台线程规避），等 1～2 秒黑窗口自动结束即可正常交作业；处理速度看画面左上角 FPS（测试机约 60～80 帧/秒，远高于 30 帧/秒）。

## 9. 参考

- MediaPipe 官方仓库：<https://github.com/google-ai-edge/mediapipe>
- MediaPipe Pose Landmarker（Python 指南）：<https://developers.google.com/mediapipe/solutions/vision/pose_landmarker/python>
- Bazarevsky V 等. BlazePose: On-device Real-time Body Pose tracking[EB/OL]. arXiv:2006.10204, 2020.