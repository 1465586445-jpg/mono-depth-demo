"""Stage 1 环境基线验收脚本。

逐项检查并打印 PASS/FAIL；全部通过时退出码为 0，否则为 1。
运行方式（仓库根目录）：
    .venv\\Scripts\\python tests/verify_env.py
"""

import sys

results = []  # list[tuple[str, bool, str]]


def check(name: str, fn) -> None:
    """运行单项检查，记录 PASS/FAIL 与说明信息。"""
    try:
        ok, detail = fn()
    except Exception as exc:  # noqa: BLE001 - 验收脚本需要捕获一切异常
        ok, detail = False, f"{type(exc).__name__}: {exc}"
    results.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def version_tuple(v: str) -> tuple:
    """'2.11.0+cu128' -> (2, 11, 0)，忽略本地版本号与非数字段。"""
    core = v.split("+")[0]
    parts = []
    for p in core.split("."):
        digits = "".join(ch for ch in p if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts)


def check_python() -> tuple[bool, str]:
    v = sys.version_info
    return (v.major, v.minor) == (3, 11), f"Python {v.major}.{v.minor}.{v.micro} ({sys.executable})"


def check_torch_version() -> tuple[bool, str]:
    import torch

    ver_ok = version_tuple(torch.__version__) >= (2, 7)
    cuda_ver = torch.version.cuda or "None"
    cuda_ok = isinstance(torch.version.cuda, str) and torch.version.cuda.startswith("12.8")
    return ver_ok and cuda_ok, f"torch {torch.__version__}, torch.version.cuda={cuda_ver}"


def check_cuda_device() -> tuple[bool, str]:
    import torch

    avail = torch.cuda.is_available()
    name = torch.cuda.get_device_name(0) if avail else "<no cuda device>"
    return avail and "5080" in name, f"cuda.is_available()={avail}, device='{name}'"


def check_cuda_smoke() -> tuple[bool, str]:
    import torch

    a = torch.randn((512, 512), device="cuda")
    b = torch.randn((512, 512), device="cuda")
    c = a @ b
    torch.cuda.synchronize()
    return c.shape == (512, 512), "randn(512,512) @ randn(512,512) on cuda OK"


def check_cv2() -> tuple[bool, str]:
    import cv2

    return True, f"opencv-python {cv2.__version__}"


def check_polyscope() -> tuple[bool, str]:
    import polyscope as ps

    ver = getattr(ps, "__version__", "<unknown>")
    has_image = hasattr(ps.imgui, "Image")
    ps.imgui.ImTextureRef(5)  # Stage 5 关键 API：可从 GL 纹理句柄构造
    return ver == "2.6.1" and has_image, f"polyscope {ver}, imgui.Image={has_image}, ImTextureRef(5) OK"


def check_ultralytics() -> tuple[bool, str]:
    import ultralytics

    ver = ultralytics.__version__
    return version_tuple(ver) >= (8, 4), f"ultralytics {ver}"


def check_pyopengl() -> tuple[bool, str]:
    import OpenGL

    return True, f"PyOpenGL {OpenGL.__version__}"


def main() -> int:
    print("=== Stage 1 环境基线验收 ===")
    check("Python 3.11", check_python)
    check("torch >=2.7 且 CUDA 12.8", check_torch_version)
    check("CUDA 可用且设备含 5080", check_cuda_device)
    check("CUDA matmul 冒烟测试", check_cuda_smoke)
    check("opencv-python 可导入", check_cv2)
    check("polyscope 2.6.1 及 imgui API", check_polyscope)
    check("ultralytics >=8.4", check_ultralytics)
    check("PyOpenGL 可导入", check_pyopengl)

    passed = sum(1 for _, ok, _ in results if ok)
    total = len(results)
    print("=" * 28)
    print(f"总体结果: {passed}/{total} 通过 -> {'PASS' if passed == total else 'FAIL'}")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
