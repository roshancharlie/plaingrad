"""Keep training on the fast cores of Windows computers with hybrid CPUs.

Intel CPUs since 2021 mix performance cores with slower efficiency cores. When other programs
keep the performance cores busy, Windows moves work it treats as background (such as a script in
a terminal that is not in focus) onto efficiency cores, where this code ran 1.5-3 times slower.
Opting out of power throttling keeps it on the performance cores.
"""
import ctypes
import sys
from contextlib import contextmanager

_POWER_THROTTLING = 4  # ProcessPowerThrottling, a PROCESS_INFORMATION_CLASS value
_EXECUTION_SPEED = 1   # PROCESS_POWER_THROTTLING_EXECUTION_SPEED


class _Throttling(ctypes.Structure):
    _fields_ = [("version", ctypes.c_ulong), ("control_mask", ctypes.c_ulong),
                ("state_mask", ctypes.c_ulong)]


def _process_information(function_name, control=0, state=0):
    """Call Get/SetProcessInformation on this process; None where Windows lacks it."""
    if sys.platform != "win32":
        return None
    kernel32 = ctypes.windll.kernel32
    function = getattr(kernel32, function_name, None)
    if function is None:  # before Windows 8
        return None
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    function.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong]
    info = _Throttling(1, control, state)
    if not function(kernel32.GetCurrentProcess(), _POWER_THROTTLING, ctypes.byref(info),
                    ctypes.sizeof(info)):
        return None  # before Windows 10 version 1709
    return info.control_mask, info.state_mask


def throttling_state():
    """(control_mask, state_mask) of this process, or None off Windows."""
    return _process_information("GetProcessInformation")


def use_fast_cores():
    """Ask Windows never to slow this process down to save power."""
    _process_information("SetProcessInformation", _EXECUTION_SPEED, 0)


@contextmanager
def fast_cores():
    """use_fast_cores() while inside, then the process's previous setting again."""
    previous = throttling_state()
    use_fast_cores()
    try:
        yield
    finally:
        if previous is not None:
            _process_information("SetProcessInformation", *previous)
