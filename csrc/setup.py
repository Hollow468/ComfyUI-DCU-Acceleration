import os
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

# 检测 DCU 目标架构（默认 gfx936，海光 BW 系列）
arch = os.environ.get("HIP_ARCH", os.environ.get("TORCH_HIP_ARCH_LIST", "gfx936"))
extra_compile_args = {
    "cxx": ["-O3", "-std=c++17"],
    "nvcc": [
        "-O3",
        "-std=c++17",
        f"--offload-arch={arch}",
    ],
}

setup(
    name="_dcu_rms_rope",
    ext_modules=[
        CUDAExtension(
            name="_dcu_rms_rope",
            sources=[
                "rms_rope_bind.cpp",
                "rms_rope_hip.hip",
            ],
            extra_compile_args=extra_compile_args,
        )
    ],
    cmdclass={
        "build_ext": BuildExtension
    }
)
