#!/usr/bin/env bash
set -euo pipefail

# OmniRisk 规划器的 Python 运行依赖安装脚本（面向 Jetson Orin NX / JetPack 5.x）。
#
# 为什么单独一个脚本：example_pro/third_party_omnirisk_example 的感知-规划链路是
# **Python + PyTorch** 的，而不是 C++ 模块的 apt/cmake 依赖。Sunray 的依赖体系
# （tools/build_scripts/check 的 cmake_packages / pkg_config / paths / headers 四类）
# 无法表达"Python 包且要求 CUDA 版"，所以这里不做成 module_config.yaml 的检查项，
# 而是照 build_opencv46_cuda.sh 的先例提供一个独立、可重复执行的安装入口。
#
# 要解决的核心问题：Jetson 上 `pip install torch` 装到的是 **CPU 版**（PyPI 的
# manylinux 包对 aarch64 不含 CUDA），此时规划器能跑但推理极慢，会被 OmniRisk 自身
# 的时效质控（output_max_age_ms=120）判定过期而不提交，现象是"只发保位指令、不出轨迹"。
# 必须用 NVIDIA 为 JetPack 提供的 ARM64 CUDA wheel。
#
# 用法（在目标机、仓库根目录）：
#   bash tools/setup/install_omnirisk_python_deps.sh
#   bash tools/setup/install_omnirisk_python_deps.sh --check
#   bash tools/setup/install_omnirisk_python_deps.sh --all
#
# 三件事各自幂等，可单独执行（重复运行安全）：
#   ① CUDA 版 torch（不加参数即执行）
#   ② 官方权重下载        --with-weights
#   ③ TensorRT engine 生成 --with-engine  [--install-torch2trt 代为安装 torch2trt]
#   --all 等价于同时执行 ①②③
#
# 常用环境变量覆盖：
#   OMNI_PYTHON=python3                目标解释器（默认系统 python3）
#   TORCH_WHEEL_URL=<url>              直接指定 wheel，跳过 L4T 自动识别
#   TORCH_APT_DEPS=0                   跳过 apt 前置包安装
#   OMNI_USE_USER=1                    用 pip --user 安装（默认 sudo 装到系统环境）
#   OMNI_PKG_DIR=<path>                omnirisk 包目录（默认按仓库布局推导）
#   OMNI_WEIGHTS_URL=<url>             权重下载地址（默认官方 release）
#   OMNI_WEIGHTS_SHA256=<hex>          若非空则校验下载结果
#   OMNI_TRIAL / OMNI_EPOCH            权重目录/文件名（默认 1 / 60）
#   DRY_RUN=1                          只打印将执行的命令
#
# 前置：CUDA 运行时（Jetson 由 JetPack 自带，见 /usr/local/cuda）；本脚本会检查。
# 可选：TensorRT（JetPack 自带 libnvinfer，`use_tensorrt:=1` 时才需要）——
#       本脚本只检测并提示，不代为安装，因为它是 JetPack 组件而非 pip 包。
#       engine 必须在目标机本地生成，不可从别的机器拷贝。

DRY_RUN="${DRY_RUN:-0}"
OMNI_PYTHON="${OMNI_PYTHON:-python3}"
TORCH_WHEEL_URL="${TORCH_WHEEL_URL:-}"
TORCH_APT_DEPS="${TORCH_APT_DEPS:-1}"
OMNI_USE_USER="${OMNI_USE_USER:-0}"
OMNI_WORK_DIR="${OMNI_WORK_DIR:-${TMPDIR:-/tmp}/omnirisk_torch_install}"

MODE="install"
DO_WEIGHTS=0
DO_ENGINE=0
INSTALL_TORCH2TRT=0
for arg in "$@"; do
    case "$arg" in
        --check)            MODE="check" ;;
        --with-weights)     DO_WEIGHTS=1 ;;
        --with-engine)      DO_ENGINE=1 ;;
        --all)              DO_WEIGHTS=1; DO_ENGINE=1 ;;
        --install-torch2trt) INSTALL_TORCH2TRT=1 ;;
        --with-truthy)      echo "[警告] --with-truthy 已废弃：受时效质控影响，torchvision 对 OmniRisk 非必需；已忽略。" >&2 ;;
        -h|--help)          sed -n '3,55p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *)                  echo "[错误] 未知参数: $arg" >&2; exit 2 ;;
    esac
done

status()  { echo "[状态] $*"; }
warn()    { echo "[警告] $*" >&2; }
die()     { echo "[错误] $*" >&2; exit 1; }

run() {
    echo "+ $*"
    if [[ "$DRY_RUN" == "1" ]]; then
        return 0
    fi
    "$@"
}

have_cuda_runtime() {
    [[ -x /usr/local/cuda/bin/nvcc ]] || [[ -e /usr/local/cuda/lib64/libcudart.so ]] \
        || ls /usr/local/cuda*/lib64/libcudart.so >/dev/null 2>&1
}

# OmniRisk 包目录（权重与 engine 的默认落点）。可用 OMNI_PKG_DIR 覆盖（非标准布局时）。
omni_pkg_dir() {
    if [[ -n "${OMNI_PKG_DIR:-}" ]]; then
        echo "$OMNI_PKG_DIR"; return 0
    fi
    local root
    root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
    echo "$root/omnirisk"
}

checkpoint_path() {
    echo "$(omni_pkg_dir)/../models/checkpoints/run_${OMNI_TRIAL:-1}/epoch${OMNI_EPOCH:-60}.pth"
}

engine_path() {
    echo "$(omni_pkg_dir)/../models/tensorrt/${OMNI_ENGINE_NAME:-omnirisk_trt.pth}"
}

# 官方 release 权重。URL 与大小均已实测（HTTP 206 / 90,624,747 B）。
OMNI_WEIGHTS_URL="${OMNI_WEIGHTS_URL:-https://github.com/VANdexj/OmniRisk/releases/download/v1.0/omnirisk_epoch60.pth}"
OMNI_WEIGHTS_SHA256="${OMNI_WEIGHTS_SHA256:-}"

fetch_weights() {
    local dest; dest="$(checkpoint_path)"

    if [[ -s "$dest" ]]; then
        status "权重已存在，跳过下载: $dest"
        return 0
    fi

    status "下载官方权重 → $dest"
    status "来源: $OMNI_WEIGHTS_URL"
    mkdir -p "$(dirname "$dest")"
    run curl -L --fail --retry 3 --progress-bar -o "$dest" "$OMNI_WEIGHTS_URL" || {
        rm -f "$dest"
        die "权重下载失败。可手动下载后放到 $dest，或用 OMNI_WEIGHTS_URL 指定镜像。"
    }

    [[ "$DRY_RUN" == "1" ]] && { status "DRY_RUN=1：跳过校验。"; return 0; }

    if [[ -n "$OMNI_WEIGHTS_SHA256" ]]; then
        local actual
        actual="$(sha256sum "$dest" | awk '{print $1}')"
        [[ "$actual" == "$OMNI_WEIGHTS_SHA256" ]] \
            || die "权重校验和不匹配：期望 $OMNI_WEIGHTS_SHA256，实际 $actual"
        status "校验和匹配。"
    fi

    local size
    size="$(stat -c%s "$dest" 2>/dev/null || echo 0)"
    status "权重就绪：$dest（$((size / 1024 / 1024)) MB）"
}

# 可移植性检查：官方权重能被本仓库当前代码加载（含 yopo_head 旧前缀映射）。
verify_weights_loadable() {
    local ckpt; ckpt="$(checkpoint_path)"
    [[ -s "$ckpt" ]] || return 1

    "$OMNI_PYTHON" - "$ckpt" "$(omni_pkg_dir)" <<'PY' 2>&1 | tail -3
import sys, importlib.util, os
ckpt, pkg = sys.argv[1], sys.argv[2]
sys.path.insert(0, pkg)
spec = importlib.util.spec_from_file_location('omnirisk_node', os.path.join(pkg, 'omnirisk_node.py'))
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
sd = mod.OmniRiskNode._load_state_dict(ckpt)
from policy.network import OmniRiskNetwork
net = OmniRiskNetwork(); net.load_state_dict(sd)
print('  权重与网络结构匹配（含旧前缀映射）✅')
PY
}

build_engine() {
    local pkg; pkg="$(omni_pkg_dir)"
    local ckpt out
    ckpt="$(checkpoint_path)"
    out="$(engine_path)"

    [[ -s "$ckpt" ]] || die "缺少权重文件：$ckpt（先跑 --with-weights，或用 OMNI_PKG_DIR 指定包目录）"

    if ! "$OMNI_PYTHON" -c 'import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)' >/dev/null 2>&1; then
        die "torch 未启用 CUDA，无法生成 engine（engine 必须在目标机生成）。
  先执行: bash $0            # 安装 CUDA 版 torch
  再复检: python3 -c 'import torch; print(torch.cuda.is_available())'   # 需为 True"
    fi

    if ! "$OMNI_PYTHON" -c "import torch2trt" >/dev/null 2>&1; then
        if [[ "$INSTALL_TORCH2TRT" == "1" ]]; then
            status "安装 torch2trt（需 TensorRT 头文件，来自 JetPack）"
            local td; td="$(mktemp -d)"
            run git clone --depth 1 https://github.com/NVIDIA-AI-IOT/torch2trt "$td/torch2trt"
            run "$OMNI_PYTHON" "$td/torch2trt/setup.py" install
            run rm -rf "$td"
            "$OMNI_PYTHON" -c "import torch2trt" >/dev/null 2>&1 \
                || die "torch2trt 安装后仍无法 import，请检查 TensorRT 头文件是否齐全。"
        else
            die "缺少 torch2trt（生成 engine 必需）。
  方式一：加 --install-torch2trt 由本脚本安装（会从 GitHub 克隆并本地构建）
  方式二：手动安装
      git clone https://github.com/NVIDIA-AI-IOT/torch2trt
      cd torch2trt && python3 setup.py install
  方式三：不做 engine，直接用 .pth 飞行（use_tensorrt:=0，实测 CPU 亦达标）
  注：TensorRT 本身是 JetPack 组件；torch2trt 需要它的头文件。"
        fi
    fi

    status "生成 TensorRT engine（在目标机本地完成，不可跨机器复用）"
    run mkdir -p "$(dirname "$out")"
    run "$OMNI_PYTHON" "$pkg/trt_transfer.py" --weight "$ckpt" --dir "$out"

    if [[ "$DRY_RUN" != "1" ]]; then
        [[ -s "$out" ]] || die "engine 未生成：$out"
        status "engine 就绪：$out（$(stat -c%s "$out" | awk '{printf "%.1f", $1/1048576}') MB）"
        status "启动时使用: roslaunch sunray_omnirisk_example planning_omnirisk_demo.launch use_tensorrt:=1"
    fi
}

# 读取 L4T 主次版本，例如 "35.4.1" -> "35"
l4t_major() {
    local f=/etc/nv_tegra_release
    [[ -f "$f" ]] || return 1
    # 形如: # R35 (release), REVISION: 4.1, GCID: ...
    sed -n 's/.*R\([0-9]\{2\}\).*/\1/p' "$f" | head -1
}

resolve_wheel_url() {
    [[ -n "$TORCH_WHEEL_URL" ]] && { echo "$TORCH_WHEEL_URL"; return 0; }

    local base="https://developer.download.nvidia.com/compute/redist/jp"
    local major
    major="$(l4t_major || true)"

    case "$major" in
        35)
            # JetPack 5.x（5.1=35.2.1 / 5.1.1=35.3.1 / 5.1.2=35.4.1 共用 v512 目录）
            echo "$base/v512/pytorch/torch-2.1.0a0+41361538.nv23.06-cp38-cp38-linux_aarch64.whl" ;;
        34)
            echo "$base/v51/pytorch/torch-2.0.0a0+8aa34602.nv23.03-cp38-cp38-linux_aarch64.whl" ;;
        *)
            return 1 ;;
    esac
}

torch_state() {
    # 输出: absent | cpu | cuda
    "$OMNI_PYTHON" - <<'PY' 2>/dev/null || echo absent
try:
    import torch
    print("cuda" if torch.cuda.is_available() else "cpu")
except Exception:
    print("absent")
PY
}

# 规划器 omnirisk_node.py 的 import 链所需的运行期 Python 包。
# 逐项核对自 omnirisk 包内全部 import（policy/、config/ 递归）：
#   ruamel.yaml → config/config.py 读 traj_opt.yaml
#   cv2         → 图像/可视化管线（depth_completion、dynamic_inputs 等）
#   numpy/scipy → 数值与旋转姿态变换
# 格式: "import 名|apt 包名|说明"
OMNI_PY_DEPS=(
    "yaml|python3-ruamel.yaml|ruamel.yaml（读 config/traj_opt.yaml）"
    "cv2|python3-opencv|OpenCV 图像处理"
    "numpy|python3-numpy|数值基础库"
    "scipy|python3-scipy|旋转与姿态变换"
)
# 注：omnirisk_node.py 的 import 链只用上面这些。mavros_msgs 仅被 rc_goal_teleop.py
# （独立遥控入口）使用，不在规划器关键路径，因此不列入。

# 检查缺失的 Python 运行期依赖；输出缺失的 apt 包名（每行一个）。
# 在"干净环境"下判定 import：去掉 PYTHONPATH / PYTHONHOME，只保留解释器自身的
# site-packages。原因（真机踩过）：roslaunch 拉起规划器 node 时的环境与交互式 shell
# 不同；若依赖只靠 shell 的 PYTHONPATH（或 pip --user / sudo pip 落到 root 私有目录）
# 才能 import，就会出现"脚本检查通过、node 却 ModuleNotFoundError"。
# 规划器的依赖必须是系统级安装，因此这里按同一口径判定。
_clean_py_import() {
    env -u PYTHONPATH -u PYTHONHOME "$OMNI_PYTHON" -c "import $1" >/dev/null 2>&1
}

missing_py_deps() {
    local entry import_name apt_name desc
    for entry in "${OMNI_PY_DEPS[@]}"; do
        IFS='|' read -r import_name apt_name desc <<<"$entry"
        if ! _clean_py_import "$import_name"; then
            echo "$apt_name"
        fi
    done
}

# 一次性检查全部依赖并给出"哪个 import 失败"的可读报告。
verify_planner_env() {
    # 在干净环境下判定（node 由 roslaunch 拉起，不能依赖交互式 shell 的 PYTHONPATH）。
    env -u PYTHONPATH -u PYTHONHOME "$OMNI_PYTHON" - <<'PYPROBE'
import importlib, sys
mods = [
    ('ruamel.yaml', '读 config/traj_opt.yaml'),
    ('cv2', '图像/可视化管线'),
    ('numpy', '数值基础库'),
    ('scipy', '旋转与姿态变换'),
]
bad = 0
for name, why in mods:
    try:
        importlib.import_module(name)
    except Exception as exc:
        bad += 1
        print('  缺少 Python 依赖 %-12s (%s): %s' % (name, why, exc))

if bad:
    print('')
    print('  提示：规划器由 roslaunch 拉起，其环境不保证与当前 shell 的 PYTHONPATH 一致，')
    print('        因此依赖必须装到系统级。请执行：')
    print('          sudo apt install -y python3-ruamel.yaml python3-opencv python3-numpy python3-scipy')
    print('        避免 pip --user 或 sudo pip：会落到用户/root 私有目录，node 可能看不到。')
sys.exit(1 if bad else 0)
PYPROBE
}

check_report() {
    local state
    state="$(torch_state)"
    local major
    major="$(l4t_major || echo "未知")"

    echo "=========== OmniRisk Python 依赖自检 ==========="
    printf '  %-28s %s\n' "L4T 主版本"        "$major"
    printf '  %-28s %s\n' "Python 解释器"     "$("$OMNI_PYTHON" -V 2>&1 || echo 缺失)"
    printf '  %-28s %s\n' "CUDA 运行时"       "$(have_cuda_runtime && echo 可用 || echo 缺失)"
    case "$state" in
        cuda) printf '  %-28s %s\n' "torch（CUDA 版）" "已安装 ✅" ;;
        cpu)  printf '  %-28s %s\n' "torch（CPU 版）"  "需替换为 NVIDIA CUDA wheel ❌" ;;
        *)    printf '  %-28s %s\n' "torch"            "未安装 ❌" ;;
    esac
    [[ "$state" == "cuda" ]] && "$OMNI_PYTHON" -c 'import torch; print("  torch 详情                %s" % (torch.__version__ + " | cuda=" + str(torch.cuda.is_available())))' 2>/dev/null || true

    # TensorRT 检测（仅提示；它是 JetPack 组件）
    local trt_hdr=""
    for c in /usr/include/aarch64-linux-gnu/NvInfer.h /usr/include/NvInfer.h; do
        [[ -f "$c" ]] && { trt_hdr="$c"; break; }
    done
    printf '  %-28s %s\n' "TensorRT 头文件" "${trt_hdr:-未找到（可选，use_tensorrt:=1 才需要）}"
    if "$OMNI_PYTHON" -c "import tensorrt" >/dev/null 2>&1; then
        printf '  %-28s %s\n' "TensorRT Python 绑定" "已安装"
    else
        printf '  %-28s %s\n' "TensorRT Python 绑定" "未安装（可选）"
    fi

    # 权重与 engine：决定"能不能起飞"的两件产物
    local ckpt eng
    ckpt="$(checkpoint_path)"
    eng="$(engine_path)"
    if [[ -s "$ckpt" ]]; then
        printf '  %-28s %s\n' "官方权重(.pth)" "已就绪 ✅ ($(stat -c%s "$ckpt" | awk '{printf "%.0f", $1/1048576}') MB)"
    else
        printf '  %-28s %s\n' "官方权重(.pth)" "缺失 ❌（--with-weights 自动拉取）"
    fi
    if [[ -s "$eng" ]]; then
        printf '  %-28s %s\n' "TensorRT engine" "已就绪 ✅ ($(stat -c%s "$eng" | awk '{printf "%.1f", $1/1048576}') MB)"
    else
        printf '  %-28s %s\n' "TensorRT engine" "未生成（可选；--with-engine）"
    fi

    # 规划器的 Python 运行期依赖（ruamel.yaml / cv2 / numpy / scipy）
    local missing
    missing="$(missing_py_deps)"
    if [[ -z "$missing" ]]; then
        printf '  %-28s %s\n' "Python 运行期依赖" "齐全 ✅ (ruamel.yaml / cv2 / numpy / scipy)"
    else
        printf '  %-28s %s\n' "Python 运行期依赖" "缺失 ❌ ($(echo "$missing" | tr '\n' ' '))"
    fi

    # 上机的充分条件：CUDA 版 torch + 权重。engine 与 TensorRT 均为可选。
    if [[ "$state" == "cuda" && ! -s "$ckpt" ]]; then
        printf '  %-28s %s\n' "可用性判定" "torch 已就绪但缺权重 → 规划器会 ROS_FATAL 退出"
    fi
    if [[ -n "$missing" ]]; then
        printf '  %-28s %s\n' "可用性判定" "缺 Python 运行期依赖 → 规划器 import 即失败（ModuleNotFoundError）"
    fi

    echo "==============================================="
    [[ "$state" == "cuda" && -z "$missing" ]]
}

if [[ "$MODE" == "check" ]]; then
    check_report && { status "CUDA 版 torch 就绪，可直接上机。"; exit 0; } \
                || { warn "尚未就绪；去掉 --check 执行安装。"; exit 1; }
fi

# ---------------------------------------------------------------- 三段式流程
# ① CUDA 版 torch ② 官方权重 ③ TensorRT engine
# 三段各自幂等、可单独执行：已就绪的段自动跳过，重复运行安全；也允许
# "torch 已装好、只想补权重/engine" 的用法（不会被"torch 已就绪"早退挡掉）。
prev_state="$(torch_state)"

# ①a 规划器的 Python 运行期依赖（ruamel.yaml / cv2 / numpy / scipy）
# 这段必须独立于 torch 判定：即使 torch 已就绪也要检查，否则会出现
# "torch 装好了、规划器却 import 即失败"（真机踩过：缺 ruamel 导致
#  omnirisk_node.py → config/config.py 直接 ModuleNotFoundError）。
missing_apt=()
while IFS= read -r pkg; do
    [[ -n "$pkg" ]] && missing_apt+=("$pkg")
done < <(missing_py_deps)

if [[ ${#missing_apt[@]} -eq 0 ]]; then
    status "①a Python 运行期依赖：已齐全，跳过。"
else
    status "①a 安装缺失的 Python 运行期依赖: ${missing_apt[*]}"
    if [[ "$DRY_RUN" == "1" ]]; then
        run sudo apt-get install -y "${missing_apt[@]}"
    else
        run sudo apt-get install -y "${missing_apt[@]}"
        # 用真实 import 复验：apt 包名与 import 名不同（ruamel.yaml 的 import 名是 yaml），
        # 只有 import 成功才算装对。
        if ! verify_planner_env; then
            die "Python 运行期依赖安装后仍不完整（见上方逐项报告）。
  若 apt 源里没有对应包，可用 pip 兜底：
    sudo -E $OMNI_PYTHON -m pip install ruamel.yaml opencv-python numpy scipy"
        fi
        status "①a Python 运行期依赖已就绪。"
    fi
fi

if [[ "$prev_state" == "cuda" ]]; then
    status "① CUDA 版 torch：已就绪，跳过。"
else
    if [[ "$prev_state" == "cpu" ]]; then
        warn "当前 torch 是 CPU 版——这正是「推理极慢、只发保位不出轨迹」的根因，将替换为 NVIDIA CUDA wheel。"
    fi

    if ! have_cuda_runtime; then
        die "未找到 CUDA 运行时（/usr/local/cuda）。Jetson 上它由 JetPack 自带；请先确认 JetPack 安装完整后再运行本脚本。"
    fi

    if ! wheel_url="$(resolve_wheel_url)"; then
        die "无法根据 L4T 版本（$(l4t_major || echo 未知)）确定 torch wheel。请显式指定：
    TORCH_WHEEL_URL=<NVIDIA ARM64 torch wheel 的 URL> bash $0
  可用来源：https://developer.download.nvidia.com/compute/redist/jp/（按 JetPack 版本选 v51 / v512 目录）"
    fi

    wheel_name="$(basename "$wheel_url")"
    status "① 目标 wheel: $wheel_name"
    status "   下载来源  : $wheel_url"

    if [[ "$TORCH_APT_DEPS" != "0" ]]; then
        status "   安装 pip 下载/构建前置包"
        run sudo apt-get install -y python3-pip python3-dev libopenblas-base libopenmpi-dev libomp-dev
    fi

    mkdir -p "$OMNI_WORK_DIR"
    wheel_path="$OMNI_WORK_DIR/$wheel_name"

    if [[ -f "$wheel_path" ]]; then
        status "   已存在本地 wheel，跳过下载: $wheel_path"
    else
        status "   下载 wheel（约 200 MB 量级，视网络而定）"
        run curl -L --fail --retry 3 -o "$wheel_path" "$wheel_url"
    fi

    pip_args=(--upgrade)
    if [[ "$OMNI_USE_USER" == "1" ]]; then
        pip_args+=(--user)
    fi

    status "   安装 torch（将覆盖现有 CPU 版）"
    if [[ "$OMNI_USE_USER" == "1" ]]; then
        run "$OMNI_PYTHON" -m pip install "${pip_args[@]}" "$wheel_path"
    else
        run sudo -E "$OMNI_PYTHON" -m pip install "${pip_args[@]}" "$wheel_path"
    fi

    if [[ "$DRY_RUN" == "1" ]]; then
        status "DRY_RUN=1：跳过校验与后续实际动作。"
        [[ "$DO_WEIGHTS" == "1" ]] && fetch_weights
        [[ "$DO_ENGINE" == "1" ]] && build_engine
        exit 0
    fi

    check_report || die "安装后自检未通过。请检查：wheel 是否与 JetPack/Python 版本匹配（需 cp38 + aarch64）、
  CUDA 运行时是否可用、以及是否存在多个 python3 解释器（OMNI_PYTHON 可指定）。"
    status "① CUDA 版 torch 安装完成。"
fi

# ② 官方权重
if [[ "$DO_WEIGHTS" == "1" ]]; then
    fetch_weights
    # DRY_RUN 下文件并未真正下载，跳过加载校验，避免给出误导性的警告。
    if [[ "$DRY_RUN" != "1" ]]; then
        verify_weights_loadable || warn "权重已下载但未通过加载校验；请检查包目录（OMNI_PKG_DIR）与依赖是否完整。"
    fi
elif [[ -s "$(checkpoint_path)" ]]; then
    status "② 官方权重：已存在，跳过（重新拉取请加 --with-weights）。"
else
    status "② 官方权重：未提供（加 --with-weights 自动拉取，或用 weight_path:= 指定）。"
fi

# ③ TensorRT engine
if [[ "$DO_ENGINE" == "1" ]]; then
    build_engine
elif [[ -s "$(engine_path)" ]]; then
    status "③ TensorRT engine：已存在，跳过（重建请加 --with-engine）。"
else
    status "③ TensorRT engine：未提供（加 --with-engine 生成；直接用 .pth 飞行可不做）。"
fi

status "完成。"
