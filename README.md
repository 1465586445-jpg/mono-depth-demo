# 单目实时深度点云演示（Mono Depth Demo）

单目视频 → YOLO26m-depth 米制深度估计 → 伪彩深度图 + Polyscope 实时彩色点云，
全部呈现在一个可最大化的窗口中（仿 ROS RViz 三区域布局）。

![运行截图](docs/screenshot.png)

## 功能特性

- **单目米制深度**：Ultralytics YOLO26m-depth 直接输出与输入帧对齐的 (H, W) float32 米制深度，无需相机标定与尺度恢复
- **单窗口三区域**：左上伪彩深度图（OpenGL 纹理嵌入 imgui）、左下 Controls 控制面板、右侧 Polyscope 3D 点云画布，同窗口实时刷新
- **双数据源**：本地视频文件（播完自动循环）/ UVC 摄像头（DirectShow），运行时下拉切换，失败自动回退并显示错误；`Browse...` 按钮弹 Windows 原生文件选择框选视频
- **播放控制**：暂停/继续（视频与摄像头通用）、视频进度条拖动 seek、`cur/total` 帧号与时间码显示、Loop 开关（关掉后播完进入 Finished，按 Play 从头重播）
- **实时彩色点云**：深度 + RGB 针孔反投影，stride 网格采样，固定点数原位更新；鼠标拖动旋转、滚轮缩放
- **STL 模型点云**：点击“数据采集完成”后暂停实时采集，将马头 STL 模型按面积均匀采样为 12 万个小球点并自动对准；再次点击恢复实时点云
- **现代中文界面（Stage 9）**：微软雅黑 21px 大字号（黑体兜底）、深色现代主题（#1c1f26 面板 + #3b82f6 强调色）、8px 圆角与宽松间距、数据源/播放控制/显示参数/状态分组、加大播放按钮、主操作按钮高亮
- **性能**：RTX 5080 Laptop 上 640×480 视频源稳态约 48 FPS（推理 imgsz=768、FP16）

## 环境要求

- Windows 10/11（摄像头走 `cv2.CAP_DSHOW`；自动化窗口截图钩子为 Win32 实现）
- Python 3.11（已验证 3.11.16）
- [uv](https://docs.astral.sh/uv/) 包管理器（已验证 0.13.6）
- NVIDIA GPU + CUDA 12.8 版 PyTorch：**RTX 50 系（Blackwell, sm_120）必须安装 cu128 wheel**（PyTorch ≥ 2.7 才原生支持 sm_120），PyPI 默认 wheel 无法使用

## 安装步骤

```powershell
# 仓库根目录 E:\23G-Omin&EiA 下执行

# 1. 创建虚拟环境
uv venv --python 3.11

# 2. 先安装 cu128 版 torch（务必在 ultralytics 之前，避免被 PyPI wheel 覆盖）
uv pip install torch --index-url https://download.pytorch.org/whl/cu128

# 3. 安装其余依赖
uv pip install numpy opencv-python polyscope==2.6.1 PyOpenGL "ultralytics>=8.4" Pillow
```

> pyproject.toml 已配置 `[tool.uv.sources]` 将 torch 固定解析到 PyTorch 官方 cu128
> 索引，因此也可以直接用 `uv sync` 一次性完成全部安装。
>
> 验证环境：`.venv\Scripts\python.exe tests\verify_env.py`

## 快速开始

```powershell
# 默认：内置合成测试视频循环播放
.venv\Scripts\python.exe main.py

# 指定视频文件
.venv\Scripts\python.exe main.py --source video --path videos/test_synthetic.mp4

# UVC 摄像头（索引 0）
.venv\Scripts\python.exe main.py --source camera --index 0
```

首次运行会自动下载 yolo26m-depth.pt（约 47 MB）到 `models/`，需要联网。

常用参数（完整列表见 `--help`）：

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--source` | `video` | 初始数据源：`video` / `camera` |
| `--path` | `videos/test_synthetic.mp4` | 视频文件路径（`--source video` 时生效） |
| `--index` | `0` | UVC 摄像头序号（`--source camera` 时生效） |
| `--fov` | `60` | 水平视场角（度），用于反投影内参 fx=fy=W/(2·tan(FOV/2)) |
| `--stride` | `4` | 点云网格采样步长（2~8）：越小点越密，越大越流畅 |
| `--z-max` | `10.0` | 深度显示上限（米），同时控制伪彩着色范围与点云剔除 |
| `--window-width` / `--window-height` | `1600` / `900` | 初始窗口尺寸（像素） |

## 操作说明

- 窗口可直接最大化 / 全屏；左侧两个面板锚定左上角，右侧 3D 画布占满剩余区域。
- 点云交互（Polyscope 默认）：鼠标左键拖动旋转视角，滚轮缩放。
- **运行时切换数据源**：在 Controls 面板的 `Source` 下拉选择 `Video file` 或
  `UVC camera`，编辑对应的路径 / 摄像头序号后点击 `Apply` 生效。
  切换失败（路径不存在、摄像头打不开等）会自动回退到原数据源，并在面板下方
  以红字显示原因。
- **本地文件选择**：`Browse...` 弹出 Windows 原生打开文件对话框（ctypes 直调
  `comdlg32.GetOpenFileNameW`，过滤常见视频格式；tkinter 仅作兜底）。选中后自动填入
  Path 并立即切换播放；取消则不做任何改动。
- **播放控制**（Stage 8）：
  - `Play`/`Pause`：暂停时冻结最后一帧的伪彩图与点云（面板照常刷新，FPS 区域显示
    `Paused`），视频与摄像头源均可用。
  - 视频源专属：进度条显示并跟随当前帧位置，拖动即 seek；右侧文本为
    `当前帧/总帧数 (当前时间/总时长)`；`Loop` 复选框默认开启（播完无缝循环），关闭后
    播放到末尾进入 `Finished` 状态（正常结束，不算读帧故障），此时按 `Play` 从第 0 帧
    重新播放。摄像头为实时流，不显示进度条与 Loop。
- 滑条即时生效，无需重启：
  - `FOV (deg)`：水平视场角（30~120），改变反投影焦距；与真实相机 FOV 接近时点云比例最自然。
  - `Stride`：点云采样步长（2~8）。640×480 输入、stride=4 时约 1.9 万个点。
  - `Depth max (m)`：深度上限（1~30 米）。超过范围的像素在伪彩图中涂黑，点云中驻留原点并涂黑（固定点数更新的需要，视觉上不可见）。
- 面板底部实时显示：FPS（瞬时值与启动以来平均值）、已处理帧数、当前点数、当前输入源与分辨率。
- **模型点云切换**：点击底部“数据采集完成”胶囊按钮，右侧实时点云切换为 `STL model/the Horse Head.stl` 的采样点云，同时暂停视频读取和深度推理；按钮变为“返回实时点云”，再次点击恢复之前的实时点云和播放状态。

## 播放完毕接口（预留）

`src/source.py` 的 `Source` 暴露了"播放完毕"事件钩子，供后续功能（如自动连播、
录制收尾、外部状态机）接入。**当前程序内部尚无消费者**，UI 只读 `is_finished`
用于显示 `Finished` 状态。

接口契约：

- `loop` 属性默认 `True`（无缝循环，永远不会 finished）；置 `False` 后视频读到
  EOF 即结束：`read()` 返回 `(False, None)` 且 `is_finished` 置 `True`。
- `set_on_finished(cb)` 注册回调，每个"完毕回合"**恰好触发一次**，调用形式
  `cb(source)`；之后继续 `read()` 不会重复触发。
- 回调在**调用 `read()` 的同一线程**（本应用即主线程，同时持有 GL 上下文）内
  同步执行，可安全操作 UI/GL 状态；应保持简短，异常会抛回 `read()` 调用方。
- `seek()` 成功或重新打开源会复位 `is_finished` 并重新武装回调（再次播完会再
  触发一次）；把 `loop` 重新设回 `True` 也会复位并恢复无缝循环。
- 摄像头是实时流：无 `frame_count`/`position`（均为 0），`seek()` 安全忽略返回
  `False`，永不 finished。

方式一：回调注册

```python
from source import Source

src = Source("video", "videos/clip.mp4")
src.loop = False

def on_finished(source):
    print(f"playback finished: {source.value}")

src.set_on_finished(on_finished)   # fires exactly once at EOF
while True:
    ok, frame = src.read()         # on_finished runs inside this read()
    if not ok:
        break
```

方式二：轮询 `is_finished`

```python
src = Source("video", "videos/clip.mp4")
src.loop = False

while True:
    ok, frame = src.read()
    if src.is_finished:            # True from the first EOF read on
        src.seek(0)                # reset + rearm, replay from the start
        continue
    if not ok:
        break                      # genuine read failure
```

## 已知限制

- **摄像头帧率**：本机 UVC 摄像头经 DirectShow 采集恒定约 10 FPS（设置
  `CAP_PROP_FPS=30` 无效），为摄像头硬件/驱动限制，非程序 bug；视频文件源不受影响。
- **首次启动**：CUDA warm-up 约 3~4 秒（首帧管线耗时单独打印，不计入平均 FPS）；
  yolo26m-depth.pt 首次运行自动下载到 `models/`。
- **伪彩图偏暗**：附带的合成测试视频深度范围较窄，伪彩图整体偏暗紫属正常现象；
  真实场景（如摄像头实拍）深度层次丰富，色彩会明显更饱满。
- **点云文字镜像**：初始视角从相机后方观察（`neg_z_front` 视角约定），点云中的
  文字呈镜像为该视角下的正常表现，非缺陷；旋转到正面即可正常阅读。
- **深度精度**：深度来自单目估计，仅用于视觉演示，不作为真实测量依据。

## 测试说明

全部脚本在仓库根目录用 venv Python 直接运行，打印 PASS/FAIL 汇总，退出码 0 即通过：

| 脚本 | 用途 | 运行命令 |
| --- | --- | --- |
| `tests/verify_env.py` | 环境基线：torch/CUDA 可用性与设备名、polyscope / ultralytics / cv2 可导入、`polyscope.imgui.Image` 存在 | `.venv\Scripts\python.exe tests\verify_env.py` |
| `tests/test_source.py` | 数据源层：视频与摄像头各连续读 100 帧、播完循环回绕、无摄像头时优雅 SKIP | `.venv\Scripts\python.exe tests\test_source.py` |
| `tests/test_depth.py` | 深度推理：bus.jpg 伪彩 PNG 输出、200 帧吞吐 ≥ 25 FPS、固定范围着色确定性；若测试视频缺失会自动生成 720p 合成片段 | `.venv\Scripts\python.exe tests\test_depth.py` |
| `tests/test_pointcloud.py` | 点云反投影：针孔几何单测（不依赖模型）、bus.jpg 点云数值断言、PLY 导出、Polyscope 截图目检（设 `PC_KEEP_OPEN=1` 可保持窗口打开人工检查） | `.venv\Scripts\python.exe tests\test_pointcloud.py` |
| `tests/test_app.py` | 整体验收：子进程启动 main.py 跑 300 帧、第 150 帧执行运行时数据源切换、退出时平均 FPS ≥ 25、窗口截图 > 50 KiB、无 Python traceback | `.venv\Scripts\python.exe tests\test_app.py` |
| `tests/test_playback.py` | Stage 8 源级：seek(75) 后位置/内容校验、loop=False 读完 150 帧后 is_finished + 回调恰好一次、seek(0) 复位重播、loop=True 行为不变、摄像头无 seek | `.venv\Scripts\python.exe tests\test_playback.py` |
| `tests/test_playback_app.py` | Stage 8 应用级：DEMO_PAUSE_AT/SEEK_AT/RESUME_AT 钩子模拟暂停（帧数冻结）与 seek（帧号跳变 100→75）、Controls 截图（Browse/播放控制/进度条可见） | `.venv\Scripts\python.exe tests\test_playback_app.py` |
| `tests/test_filepicker.py` | Stage 8 文件选择框静态测试：OPENFILENAMEW 结构字段、过滤器串、Flags（不弹真实对话框） | `.venv\Scripts\python.exe tests\test_filepicker.py` |
| `tests/test_stage9_ui.py` | Stage 9 界面验收：中文字体加载（微软雅黑 21px）、中文面板标题静态检查、200 帧运行 + 现代化 UI 窗口截图（tests/output/stage9_ui.png） | `.venv\Scripts\python.exe tests\test_stage9_ui.py` |
| `tests/test_stl_model.py` | STL 采样验收：固定点数、float32、有限坐标、颜色范围、归一化尺寸、确定性与最近邻间距均匀性 | `.venv\Scripts\python.exe tests\test_stl_model.py` |
| `tests/test_model_view.py` | 模型点云切换验收：注册 12 万个小球点、暂停实时管线、截图、再次恢复实时点云 | `.venv\Scripts\python.exe tests\test_model_view.py` |

测试产物（伪彩 PNG、点云截图 / PLY、窗口截图）写入 `tests/output/`（已被 gitignore）。

## 项目结构

```
E:\23G-Omin&EiA
├── main.py                 # 入口：参数解析，组装 Source / DepthEstimator / DemoApp
├── pyproject.toml          # 依赖声明（torch 固定走 cu128 索引）
├── README.md
├── PLAN.md                 # 分阶段实施计划与验收记录（含 Stage 5 实测修正附录）
├── src/
│   ├── source.py           # 数据源抽象：视频文件（循环/seek/finished 钩子）/ UVC 摄像头（CAP_DSHOW）
│   ├── filepicker.py       # Windows 原生文件选择框（ctypes + comdlg32，tkinter 兜底）
│   ├── depth.py            # YOLO26m-depth 推理 + 固定范围伪彩着色
│   ├── pointcloud.py       # 深度 + RGB 针孔反投影 -> 彩色点云（含 PLY 导出）
│   ├── stl_model.py        # 二进制 STL 解析 + 按面积均匀采样的模型点云
│   └── ui.py               # Polyscope + imgui 单窗口 UI（面板 / GL 纹理 / 运行时切换）
├── STL model/              # the Horse Head.stl 模型点云素材
├── tests/
│   ├── verify_env.py       # Stage 1 环境验收
│   ├── test_source.py      # Stage 2 数据源验收
│   ├── test_depth.py       # Stage 3 深度推理验收
│   ├── test_pointcloud.py  # Stage 4 点云验收
│   ├── test_app.py         # Stage 5 整体验收
│   ├── test_playback.py    # Stage 8 播放控制源级验收
│   ├── test_playback_app.py# Stage 8 播放控制应用级验收
│   ├── test_filepicker.py  # Stage 8 文件选择框静态验收
│   ├── test_stage9_ui.py   # Stage 9 现代中文界面验收
│   ├── test_stl_model.py   # STL 点云采样验收
│   ├── test_model_view.py  # 实时点云 / STL 模型点云切换验收
│   ├── assets/             # 测试图片（bus.jpg）
│   └── output/             # 测试产物（gitignore）
├── models/                 # yolo26m-depth.pt（首次运行自动下载；gitignore）
├── videos/                 # 测试视频（gitignore）
└── docs/                   # README 截图等文档资源
```

## 后续可扩展（备选，暂未实现）

- **EMA 时序平滑**：对深度图做帧间指数滑动平均，抑制单目深度估计的帧间抖动。
- **TensorRT 导出加速**：将 yolo26m-depth.pt 导出为 `.engine`，进一步降低推理延迟。
- **真实场景演示视频**：录制室内/户外实拍片段替换合成测试视频，展示更丰富的深度层次。
