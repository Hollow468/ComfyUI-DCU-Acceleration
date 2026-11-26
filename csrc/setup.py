import os
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

arch = os.environ.get("HIP_ARCH", os.environ.get("TORCH_HIP_ARCH_LIST", "gfx936"))

extra_compile_args = {
    "cxx": ["-O3", "-std=c++17"],
    "nvcc": [
        "-O3",
        "-ffast-math",
        "-std=c++17",
        f"--offload-arch={arch}",
        "-Wno-return-type",
    ],
}

ext_modules = [
    CUDAExtension(
        name="_dcu_rms_rope",
        sources=[
            "rms_rope/rms_rope_bind.cpp",
            "rms_rope/rms_rope_hip.hip",
        ],
        extra_compile_args=extra_compile_args,
    ),
    CUDAExtension(
        name="_dcu_sol_attn",
        sources=[
            "sol_attn/sol_attn_bind.cpp",
            "sol_attn/sol_attn_hip.hip",
            "sol_attn/sol_attn_int8.hip",
        ],
        extra_compile_args=extra_compile_args,
    ),
    CUDAExtension(
        name="_dcu_int8_attn",
        sources=[
            "int8_attn/int8_attn.hip",
        ],
        extra_compile_args=extra_compile_args,
    ),
]

setup(
    name="dcu_acceleration_kernels",
    ext_modules=ext_modules,
    cmdclass={"build_ext": BuildExtension},
)
