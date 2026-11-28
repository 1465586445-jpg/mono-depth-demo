# 单目实时深度点云演示 — 分阶段实施计划

> 总统筹：主会话制定本计划；各 Stage 由独立会话按顺序执行并验收。
> 仓库：E:\23G-Omin&EiA（git main 分支）。每个 Stage 完成后单独 commit。

## 0. 目标定义

单一可全屏窗口，三区域布局（仿 ROS RViz 截图）：

```
┌──────────────────────────────────────────────────────────┐
│ ┌─ Pseudo Depth ──────┐                                  │
│ │  伪彩深度图 (imgui) │      可视化点云 (Polyscope 3D)     │
│ └─────────────────────┘                                  │
│ ┌─ Controls ──────────┐                                  │
│ │ 数据源下拉/参数滑条  │                                  │
│ └─────────────────────┘                                  │
└──────────────────────────────────────────────────────────┘
```

功能要求：
- 数据源可选：① 提前录制的视频文件（循环播放）② UVC 摄像头（cv2.CAP_DSHOW）
- 深度模型：YOLO26m-depth（Ultralytics 官方，输出 (H,W) float32 米制深度）
- 伪彩深度图：固定 vmin/vmax 的 metric 着色，帧间颜色稳定
- 点云：深度+RGB 反投影，~3.5 万点（stride 采样），原位更新
- 精度要求：无。视觉合理即可，不需要 calibrate、不需要输出接口

## 1. 已验证的技术事实（后续会话直接采信，勿重复调研）

- Python 3.11.16 + uv 0.13.6 已就绪；GPU = RTX 5080 Laptop (Blackwell, sm_120)
- torch 必须装 cu128 wheel：`uv pip install torch --index-url https://download.pytorch.org/whl/cu128`（PyTorch ≥2.7 才原生支持 sm_120）
- ultralytics ≥8.4.x 含 YOLO26-depth；`YOLO("yolo26m-depth.pt")` 首次自动下载权重
- 推理接口：`model(frame, imgsz=768, device=0, half=True)[0].depth.data.cpu().numpy()` → (H,W) float32 米
- polyscope 2.6.1 自带 imgui 绑定，位于 `polyscope.imgui`（注意：不是 `import imgui`，是 C 风格大写 API：`Begin/End/Combo/SliderFloat/Image/SetNextWindowPos`）
- `polyscope.imgui.Image(ImTextureRef, size, uv0, uv1)` 已确认存在；`ImTextureRef(int)` 可从 GL 纹理句柄构造
- `ps.set_window_size(w,h)`、`ps.set_user_callback(cb)` 存在；callback 内可直接调 imgui
- 点云：首帧 `ps.register_point_cloud("cloud", pts)` 后，用 `cloud.update_point_positions(pts)` + `cloud.add_color_quantity("colors", cols, enabled=True)` 覆盖更新（禁止同名重复 register）
- 伪彩图嵌入窗口：OpenCV BGR→RGB → PyOpenGL 建 GL 纹理（首帧 glTexImage2D，后续 glTexSubImage2D）→ `Image(ImTextureRef(tex_id), (w,h), uv0=(0,1), uv1=(1,0))`（OpenCV 行序左上、GL 左下，用翻转 UV 解决）
- 反投影内参：fx = fy = W/(2·tan(FOV/2))，cx=W/2，cy=H/2；FOV 默认 60°，滑条可调
- 相机坐标 y 向下；显示时可将 y 取反（`y=-(v-cy)z/fy`）避免点云上下颠倒
- 米制深度直接作为 z，无需尺度系数

## 2. 推荐项目结构（Stage 完成后形成）

```
E:\23G-Omin&EiA
├── pyproject.toml / uv.lock      # Stage 1
├── main.py                       # Stage 5 的入口（最终整合）
├── src/
│   ├── source.py                 # Stage 2: 数据源抽象
│   ├── depth.py                  # Stage 3: YOLO 推理 + 伪彩
│   ├── pointcloud.py             # Stage 4: 反投影
│   └── ui.py                     # Stage 5: Polyscope/imgui 窗口
├── tests/
│   ├── verify_env.py             # Stage 1 验收脚本
│   ├── test_source.py            # Stage 2 验收脚本
│   ├── test_depth.py             # Stage 3 验收脚本
│   └── test_pointcloud.py        # Stage 4 验收脚本
├── models/                       # yolo26m-depth.pt（.gitignore 忽略）
├── videos/                       # 测试视频（.gitignore 忽略）
└── README.md                     # Stage 6 更新使用说明
```

## 3. Stage 划分

### Stage 1 — 环境基线（无依赖，最先做）
- 任务：uv init + pyproject；安装 torch(cu128)、ultralytics、opencv-python、polyscope、PyOpenGL、numpy；写 tests/verify_env.py
- 验收：`python tests/verify_env.py` 输出：torch 版本、torch.cuda.is_available()=True、设备名含 5080、polyscope/ultralytics/cv2 均可 import、pybind 的 polyscope.imgui.Image 存在
- commit：`feat: stage1 env baseline`

### Stage 2 — 数据源层（依赖 Stage 1；可与 Stage 3 并行）
- 任务：src/source.py 实现 `Source` 类：kind="video"（cv2.VideoCapture(path)，播完 set(POS_FRAMES,0) 循环）/ kind="camera"（cv2.VideoCapture(idx, cv2.CAP_DSHOW)）；统一 `read() -> (ok, bgr_frame)`；`release()`
- 验收：tests/test_source.py 对两种源各连续读 100 帧不异常；摄像头分支在无摄像头时优雅报错（标记 skip 即可）
- commit：`feat: stage2 data source layer`

### Stage 3 — 深度推理层（依赖 Stage 1；可与 Stage 2 并行）
- 任务：src/depth.py 实现 `DepthEstimator`：加载 yolo26m-depth.pt（下载到 models/），`infer(bgr_frame) -> depth(H,W) float32 米`（与原帧对齐，必要时 resize 回原帧尺寸）；`colorize(depth, vmin, vmax) -> bgr伪彩图`（固定范围，帧间颜色稳定；用 ultralytics.utils.plotting.colorize_depth 或 cv2.applyColorMap）
- 坑：Windows 首次下载权重需联网；模型加载耗时放在初始化
- 验收：tests/test_depth.py 用任意测试视频跑 200 帧，打印平均 fps ≥ 25；输出 3 张伪彩 PNG 供人工目检
- commit：`feat: stage3 depth inference`

### Stage 4 — 点云反投影（依赖 Stage 3）
- 任务：src/pointcloud.py 实现 `backproject(depth, rgb, fov_deg, stride) -> (pts(N,3) float32, cols(N,3) float32)`：网格采样、fx/cx/cy 计算、y 取反、深度>vmax 或无效值剔除
- 验收：tests/test_pointcloud.py 取一帧生成点云，用 polyscope 静态显示并 ps.screenshot 输出截图（或导出 .ply），人工目检形状合理（墙面/地面可辨、颜色对应）
- commit：`feat: stage4 point cloud backprojection`

### Stage 5 — 单窗口 UI 集成（核心；依赖 Stage 2+3+4）
- 任务：src/ui.py + main.py：
  1. ps.init；ps.set_window_size(1600, 900)；注册首帧点云
  2. GL 纹理管理（PyOpenGL）：首帧 glGenTextures+glTexImage2D，之后每帧 glTexSubImage2D；BGR→RGB 转换
  3. ps.set_user_callback 每帧：读帧→infer→伪彩→纹理更新→点云更新→imgui 绘制
  4. imgui 布局：SetNextWindowPos 固定左列两面板（上 Pseudo Depth 显示纹理；下 Controls：数据源 Combo、视频路径/摄像头 index 输入、FOV/点大小/深度max/stride 滑条、fps 显示）
  5. 数据源运行时切换：Combo 变更时安全 release 旧源并重建新源
  6. main.py argparse：--source video|camera --path/--index 作为初始值
- 坑：imgui 是 polyscope.imgui 大写 API；纹理 UV 翻转；combo 索引态保存在 app state；窗口最大化后 imgui 面板位置用左上角锚定即可
- 验收：窗口可全屏/最大化；三区域同时实时刷新 ≥25fps；切换数据源不崩溃；鼠标可旋转缩放点云；伪彩图颜色稳定不闪烁漂移
- commit：`feat: stage5 unified window UI`

### Stage 6 — 打磨收尾（依赖 Stage 5）
- 任务：README 使用文档（环境安装、运行命令、参数说明、截图）；.gitignore 补 models/ videos/ .venv/ __pycache__；可选优化：EMA 时序平滑开关（默认关）、TensorRT 导出说明；清理临时文件
- 验收：按 README 从零可复现运行；git log 各 stage 提交清晰
- commit：`docs: stage6 readme and polish`

## 4. 执行顺序与并行

```
Stage 1 → Stage 2 ──┐
        → Stage 3 → Stage 4 → Stage 5 → Stage 6
```
Stage 2 与 Stage 3 互不依赖，可两个会话并行；其余严格串行。

## 5. 总验收标准（最终）
- 一个可全屏窗口内同时看到：伪彩深度图、Controls 面板、可旋转点云
- 数据源下拉可在“录制视频/UVC 摄像头”间运行时切换
- 720p 输入下整体 ≥25fps
- README 步骤可复现

---

## 附录：Stage 5 实测修正（2026-11-28，已验证，替代第 1 节对应条目）

1. 无效点不可放 z=1e9：会污染场景包围盒 → lengthScale → 裁剪面，导致真实点云不可见。正确做法：无效点驻留原点 (0,0,0) 并涂黑（z=0 在针孔模型下自然坍缩到原点），对包围盒影响可忽略。
2. update_point_positions 确认要求固定 N（polyscope 抛 size validation 异常），必须固定网格预处理。
3. imgui.Image 的 UV 不可翻转：glTexImage2D 把 OpenCV 第 0 行传到 v=0，正确用法是 uv0=(0,0), uv1=(1,1)；用 (0,1)/(1,0) 会上下颠倒。
4. ps.screenshot(include_UI=True) 在 show() 内会阻塞（官方不支持）。含 UI 的窗口截图改用 ctypes EnumWindows（按 PID 过滤）+ GetClientRect + PIL ImageGrab。
5. 本机 UVC 摄像头 DirectShow 恒定 10.0 fps（CAP_PROP_FPS=30 无效，硬件/驱动限制）；自动化验收的运行时切换默认用重开视频文件路径（同一 release+重建代码路径），摄像头切换功能正常但帧率受硬件所限。
