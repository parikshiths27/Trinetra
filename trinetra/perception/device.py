"""Select a usable device without changing PyTorch/CUDA installations."""
from functools import lru_cache
import logging

logger = logging.getLogger(__name__)


@lru_cache(maxsize=8)
def cuda_status(index: int = 0) -> tuple[bool, str]:
    try:
        import torch
        if not torch.cuda.is_available():
            return False, "CUDA unavailable"
        major, minor = torch.cuda.get_device_capability(index)
        arches = torch.cuda.get_arch_list()
        # A newer major architecture needs compatible SASS or PTX. Avoid
        # executing an unsupported kernel and poisoning the CUDA context.
        sass = [int(a[3:]) // 10 for a in arches if a.startswith("sm_") and a[3:].isdigit()]
        ptx = [int(a[8:]) for a in arches if a.startswith("compute_") and a[8:].isdigit()]
        if sass and major not in sass and not any(a <= major * 10 + minor for a in ptx):
            return False, f"GPU sm_{major}{minor} is unsupported by installed torch {torch.__version__}"
        probe = torch.ones(1, device=f"cuda:{index}")
        _ = (probe + 1).item()
        return True, "CUDA kernel probe passed"
    except Exception as exc:
        return False, f"CUDA probe failed ({type(exc).__name__})"


def resolve_device(requested: str = "auto") -> str:
    if requested == "cpu":
        return "cpu"
    index = int(requested.split(":")[-1]) if requested.startswith("cuda:") else (int(requested) if requested.isdigit() else 0)
    available, reason = cuda_status(index)
    if available:
        return f"cuda:{index}"
    if requested == "auto":
        logger.warning("%s; using CPU. No dependencies were changed.", reason)
        return "cpu"
    raise RuntimeError(reason + "; use --device cpu or install a compatible build in a separate environment")
