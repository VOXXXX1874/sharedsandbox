"""Identify CUDA devices actually visible inside a Slurm step."""

import ctypes
import uuid


def step_gpu_uuids(expected_count=None):
    driver = ctypes.CDLL("libcuda.so.1")

    def check(status):
        if status != 0:
            raise RuntimeError(f"CUDA driver call failed with status {status}")

    check(driver.cuInit(0))
    count = ctypes.c_int()
    check(driver.cuDeviceGetCount(ctypes.byref(count)))
    if expected_count is not None and count.value != expected_count:
        raise RuntimeError(f"Slurm step must expose exactly one CUDA GPU, got {count.value}")
    devices = []
    for ordinal in range(count.value):
        device = ctypes.c_int()
        check(driver.cuDeviceGet(ctypes.byref(device), ordinal))
        identifier = (ctypes.c_ubyte * 16)()
        check(driver.cuDeviceGetUuid(ctypes.byref(identifier), device))
        devices.append(f"GPU-{uuid.UUID(bytes=bytes(identifier))}")
    return devices


def step_gpu_uuid():
    devices = step_gpu_uuids(expected_count=1)
    return devices[0]


if __name__ == "__main__":
    print(step_gpu_uuid())
