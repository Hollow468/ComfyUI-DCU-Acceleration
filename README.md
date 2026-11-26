# ComfyUI-DCU-Acceleration

ComfyUI 硬件加速插件，专为**海光（Hygon）BW 系列深度计算卡（DCU）**定制优化。

本插件采用**无侵入式运行时补丁（Monkey Patch）**与**原生硬件算子（HIP C++ / Triton）**相结合的设计，无需修改 ComfyUI 官方主干代码，即可在海光 DCU 上开箱激活硬件级性能加速。

---

## 🚀 核心加速特性

1. **SDPA 与 FlashAttention 统一路由 (`patches/patch_sdpa.py`, `ops/int8_attn.py`)**：
   - 自动检测并加载 `flash_attn_2_cuda*.so`，开启 PyTorch 原生 Flash SDP。
   - 优先调度硬件级 INT8 FlashAttention（`int8_flash_attn_func`），提升自注意力吞吐。
   - 智能识别标准因果掩码转 `is_causal=True`，避免显式注意力掩码带来的额外显存开销。
   - 针对超大激活回退 MATH 计算时自动执行按行分块，彻底防止 OOM。

2. **INT8 动态量化与旋转加速 (`ops/int8_ops.py`, `patches/patch_kitchen.py`)**：
   - **2D 连续展平 Hadamard 旋转**：将高维微型小算子合并为 2D 连续大 GEMM，大幅降低调度延迟。
   - **片上 SwiGLU + Dynamic Quant 门控量化融合**：减少中间激活读写。
   - 注册 `hygon` 专属 INT8 后端至 `comfy_kitchen` 注册表。

3. **Sol-Attn 与 Partial RMS-RoPE 算子 (`ops/sol_attn.py`, `ops/rms_rope.py`, `ops/triton_kernels.py`)**：
   - 提供适用于 `gfx936` 的 Native Wave64 HIP C++ 与 Triton Sol-Attn / RMS-RoPE 双通道实现。
   - 包含 Wave64 原生 HIP C++ 融合内核（0 LDS、0 Spill、无锁 Warp-Shuffle Reduction），提供开箱即用的预编译二进制。

4. **xFormers 运行时兼容 (`patches/patch_xformers.py`)**：
   - 在 prestartup 阶段自动适配 Triton 后端，解除 ComfyUI 对原生 C++ 动态库的强校验依赖。

---

## 📁 目录结构

```text
ComfyUI-DCU-Acceleration/
├── __init__.py                # 插件主入口，激活全部 DCU 运行时补丁
├── prestartup_script.py       # ComfyUI 启动前钩子（环境检测、SDPA/xFormers 注入）
├── csrc/                      # Native Wave64 HIP C++ 源码与统一构建脚本
│   ├── rms_rope/              # RMSNorm + RoPE 融合算子源码
│   │   ├── rms_rope.h
│   │   ├── rms_rope_bind.cpp
│   │   └── rms_rope_hip.hip
│   ├── sol_attn/              # Native Sol-Attn / INT8 Sol-Attn 算子源码
│   │   ├── sol_attn.h
│   │   ├── sol_attn_bind.cpp
│   │   ├── sol_attn_hip.hip
│   │   └── sol_attn_int8.hip
│   ├── int8_attn/             # INT8 FlashAttention 算子源码
│   │   └── int8_attn.hip
│   └── setup.py               # 统一多模块构建脚本
├── prebuilt/                  # 针对常见海光架构预编译的二进制动态库
│   ├── gfx936/
│   │   ├── _dcu_rms_rope.cpython-311-x86_64-linux-gnu.so
│   │   ├── _dcu_sol_attn.cpython-311-x86_64-linux-gnu.so
│   │   └── _dcu_int8_attn.cpython-311-x86_64-linux-gnu.so
│   └── gfx938/
├── ops/                       # Python 算子调用与动态加载器
│   ├── __init__.py
│   ├── rms_rope.py            # 原生 HIP / Triton RoPE 调度与加载器
│   ├── sol_attn.py            # 原生 HIP / Triton Sol-Attn 调度与加载器
│   ├── int8_attn.py           # 原生 INT8 FlashAttention 调度与加载器
│   ├── int8_ops.py            # INT8 动态量化、2D GEMM 展平旋转与 SwiGLU 融合
│   └── triton_kernels.py      # Triton JIT 算子（RoPE, Sol-Attn）
├── patches/                   # 针对生态库的动态修补 (Monkey Patch)
│   ├── __init__.py
│   ├── patch_kitchen.py       # 动态替换 comfy_kitchen 算子与后端注册
│   ├── patch_sdpa.py          # 拦截 comfy.ops.scaled_dot_product_attention 路由
│   └── patch_xformers.py      # 适配 DCU xformers
├── requirements.txt           # 基础依赖
└── README.md                  # 说明文档
```

---

## 🛠️ 兼容性要求

| 维度 | 要求 |
| :--- | :--- |
| **硬件平台** | 海光（Hygon）BW 系列深度计算卡（DCU：`gfx906`, `gfx928`, `gfx936`, `gfx938`） |
| **驱动与工具链** | Hygon DTK $\ge$ 24.04 (ROCm 兼容栈) |
| **Python** | 3.10 / 3.11 / 3.12 |
| **PyTorch** | PyTorch (DCU/ROCm 版本) $\ge$ 2.1 |
| **可选推荐** | Triton (ROCm 移植版)；`comfy-kitchen` (海光特化版) |

---

## 📦 安装与使用

### 1. 安装插件
直接将本仓库克隆至 ComfyUI 的 `custom_nodes` 目录下：

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/Hollow468/ComfyUI-DCU-Acceleration.git
```

### 2. 启动 ComfyUI
正常启动 ComfyUI 即可。控制台将自动识别海光 DCU 并输出加速激活日志：

```text
[INFO] dcu_xformers: xformers._has_cpp_library set to True
[INFO] dcu_sdpa_fix: FA_SO_PATH=/.../flash_attn_2_cuda.so (flash attention enabled)
[INFO] dcu_acceleration.patch_kitchen: Registered 'hygon_triton' backend in comfy_kitchen
[INFO] dcu_acceleration.patch_kitchen: Registered 'hygon' int8 backend in comfy_kitchen
```

### 3. 从源码编译 HIP C++ 内核（可选）
如果使用非 `gfx936` 架构或预编译库无法直接加载，可手动执行编译：

```bash
cd ComfyUI-DCU-Acceleration/csrc
HIP_ARCH=gfx936 python setup.py build_ext --inplace
```

---

## 📄 许可证

本项目遵循 Apache-2.0 许可证。
