"""Identify the single CUDA device actually visible inside a Slurm step."""

import ctypes
import uuid


def step_gpu_uuid():
    driver = ctypes.CDLL("libcuda.so.1")

    def check(status):
        if status != 0:
            raise RuntimeError(f"CUDA driver call failed with status {status}")

    check(driver.cuInit(0))
    count = ctypes.c_int()
    check(driver.cuDeviceGetCount(ctypes.byref(count)))
    if count.value != 1:
        raise RuntimeError(f"Slurm step must expose exactly one CUDA GPU, got {count.value}")
    device = ctypes.c_int()
    check(driver.cuDeviceGet(ctypes.byref(device), 0))
    identifier = (ctypes.c_ubyte * 16)()
    check(driver.cuDeviceGetUuid(ctypes.byref(identifier), device))
    return f"GPU-{uuid.UUID(bytes=bytes(identifier))}"


if __name__ == "__main__":
    print(step_gpu_uuid())
