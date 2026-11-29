import ctypes
import unittest
from unittest.mock import Mock, patch
import uuid

from sharedsandbox.slurm_gpu import step_gpu_uuid, step_gpu_uuids


class SlurmGpuTests(unittest.TestCase):
    def driver(self, count=1):
        driver = Mock()
        driver.cuInit.return_value = 0

        def device_count(pointer):
            ctypes.cast(pointer, ctypes.POINTER(ctypes.c_int))[0] = count
            return 0

        def device_get(pointer, ordinal):
            self.assertEqual(ordinal, 0)
            ctypes.cast(pointer, ctypes.POINTER(ctypes.c_int))[0] = 7
            return 0

        def device_uuid(pointer, device):
            self.assertEqual(device.value, 7)
            ctypes.memmove(pointer, uuid.UUID('12345678-1234-5678-1234-567812345678').bytes, 16)
            return 0

        driver.cuDeviceGetCount.side_effect = device_count
        driver.cuDeviceGet.side_effect = device_get
        driver.cuDeviceGetUuid.side_effect = device_uuid
        return driver

    def test_uses_cuda_visible_device_not_host_gpu_index(self):
        with patch('sharedsandbox.slurm_gpu.ctypes.CDLL', return_value=self.driver()) as load:
            self.assertEqual(step_gpu_uuid(), 'GPU-12345678-1234-5678-1234-567812345678')
        load.assert_called_once_with('libcuda.so.1')

    def test_rejects_missing_or_multiple_devices(self):
        for count in (0, 2):
            with self.subTest(count=count), \
                    patch('sharedsandbox.slurm_gpu.ctypes.CDLL', return_value=self.driver(count)):
                with self.assertRaisesRegex(RuntimeError, 'exactly one CUDA GPU'):
                    step_gpu_uuid()

    def test_reports_cuda_initialization_failure(self):
        driver = self.driver()
        driver.cuInit.return_value = 100
        with patch('sharedsandbox.slurm_gpu.ctypes.CDLL', return_value=driver):
            with self.assertRaisesRegex(RuntimeError, 'status 100'):
                step_gpu_uuid()

    def test_enumerates_only_visible_devices_in_cuda_order(self):
        driver = self.driver(4)

        def device_get(pointer, ordinal):
            ctypes.cast(pointer, ctypes.POINTER(ctypes.c_int))[0] = 7 + ordinal
            return 0

        def device_uuid(pointer, device):
            ctypes.memmove(pointer, uuid.UUID(int=device.value).bytes, 16)
            return 0

        driver.cuDeviceGet.side_effect = device_get
        driver.cuDeviceGetUuid.side_effect = device_uuid
        with patch('sharedsandbox.slurm_gpu.ctypes.CDLL', return_value=driver):
            self.assertEqual(step_gpu_uuids(), [f'GPU-{uuid.UUID(int=ordinal)}' for ordinal in range(7, 11)])
