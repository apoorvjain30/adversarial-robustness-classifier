"""Hardware detection and CPU-first runtime tuning for HP 15s class laptops."""

from __future__ import annotations

import os
import platform
from dataclasses import asdict, dataclass

import torch


@dataclass(frozen=True)
class HardwareProfile:
    """Detected host hardware characteristics and recommended CPU settings."""

    os_name: str
    architecture: str
    logical_cores: int
    total_ram_gb: float | None
    cuda_available: bool
    device: str
    recommended_threads: int
    recommended_batch_size: int
    hp15s_compatible_mode: bool

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable dictionary representation."""
        return asdict(self)


def _detect_total_ram_gb() -> float | None:
    """Best-effort detection of physical RAM in GiB without extra dependencies."""
    if os.name == "nt":
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return round(stat.ullTotalPhys / (1024**3), 2)
        except Exception:
            return None
    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
        phys_pages = os.sysconf("SC_PHYS_PAGES")
        return round((page_size * phys_pages) / (1024**3), 2)
    except (AttributeError, ValueError, OSError):
        return None


def get_device(prefer_cpu: bool = True) -> torch.device:
    """Return computation device, defaulting to CPU for HP 15s compatibility."""
    if not prefer_cpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def get_hardware_profile(prefer_cpu: bool = True) -> HardwareProfile:
    """Inspect system CPU/RAM/GPU and derive safe defaults for thin-and-light laptops."""
    logical_cores = os.cpu_count() or 4
    total_ram_gb = _detect_total_ram_gb()
    cuda_available = torch.cuda.is_available()
    device = str(get_device(prefer_cpu=prefer_cpu))

    # Cap threads to avoid thermal throttling and UI starvation on 4-8 core HP 15s CPUs.
    recommended_threads = max(1, min(4, logical_cores // 2 if logical_cores >= 6 else logical_cores))

    if total_ram_gb is not None and total_ram_gb <= 8.5:
        recommended_batch_size = 16
    elif total_ram_gb is not None and total_ram_gb <= 16.5:
        recommended_batch_size = 32
    else:
        recommended_batch_size = 32 if device == "cpu" else 64

    return HardwareProfile(
        os_name=f"{platform.system()} {platform.release()}",
        architecture=platform.machine(),
        logical_cores=logical_cores,
        total_ram_gb=total_ram_gb,
        cuda_available=cuda_available,
        device=device,
        recommended_threads=recommended_threads,
        recommended_batch_size=recommended_batch_size,
        hp15s_compatible_mode=(device == "cpu"),
    )


def configure_cpu_runtime(num_threads: int | None = None, prefer_cpu: bool = True) -> HardwareProfile:
    """Apply CPU thread limits to keep memory and thermals stable on HP 15s laptops."""
    profile = get_hardware_profile(prefer_cpu=prefer_cpu)
    threads = num_threads if num_threads is not None else profile.recommended_threads
    threads = max(1, threads)
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(max(1, min(2, threads)))
    except RuntimeError:
        # Inter-op threads can only be configured once per process before parallel work starts.
        pass
    return profile
