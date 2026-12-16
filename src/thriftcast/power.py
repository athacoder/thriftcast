"""Power helpers for long runs on a Windows laptop."""

from __future__ import annotations

import sys


def keep_awake() -> None:
    """Stop Windows sleeping while this process runs; it lapses when the process exits.

    Idle sleep ignores GPU work, and a sleep mid-run already cost Noticetrail's QLoRA run
    hours. This asks per process instead of changing the machine's power settings.
    """
    # sys.platform, not platform.system(): mypy only narrows on the former, so Linux CI
    # does not flag ctypes.windll
    if sys.platform == "win32":
        import ctypes

        es_continuous, es_system_required = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(es_continuous | es_system_required)


def on_mains_power() -> bool | None:
    """True on mains, False on battery, None if unknown. Battery runs throttle the GPU."""
    if sys.platform != "win32":
        return None
    import ctypes

    class SystemPowerStatus(ctypes.Structure):
        _fields_ = [("ac_line", ctypes.c_byte), ("battery_flag", ctypes.c_byte),
                    ("battery_percent", ctypes.c_byte), ("reserved", ctypes.c_byte),
                    ("battery_seconds", ctypes.c_ulong), ("full_seconds", ctypes.c_ulong)]

    status = SystemPowerStatus()
    if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)):
        return None
    return {0: False, 1: True}.get(status.ac_line)
