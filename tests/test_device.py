from unittest.mock import Mock, patch
import pytest

from trinetra.perception.device import cuda_status, resolve_device


def test_auto_uses_cpu_when_installed_cuda_cannot_execute():
    with patch("trinetra.perception.device.cuda_status", return_value=(False, "unsupported GPU")):
        assert resolve_device("auto") == "cpu"
        with pytest.raises(RuntimeError, match="--device cpu"):
            resolve_device("cuda:0")


def test_explicit_cpu_does_not_probe_cuda():
    with patch("trinetra.perception.device.cuda_status") as probe:
        assert resolve_device("cpu") == "cpu"
        probe.assert_not_called()


def test_supported_gpu_preserves_device_index():
    with patch("trinetra.perception.device.cuda_status", return_value=(True, "passed")) as probe:
        assert resolve_device("cuda:1") == "cuda:1"
        probe.assert_called_once_with(1)


def test_blackwell_unsupported_build_rejected_before_kernel_launch():
    torch = Mock(__version__="test")
    torch.cuda.is_available.return_value = True
    torch.cuda.get_device_capability.return_value = (12, 0)
    torch.cuda.get_arch_list.return_value = ["sm_80", "sm_90"]
    cuda_status.cache_clear()
    with patch.dict("sys.modules", torch=torch):
        available, reason = cuda_status()
    cuda_status.cache_clear()
    assert not available and "sm_120" in reason
    torch.ones.assert_not_called()
