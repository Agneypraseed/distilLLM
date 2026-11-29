"""Sample the Windows memory counters of the launched llama-server process."""

from contextlib import contextmanager
import ctypes
from ctypes import wintypes
import os
import platform
from threading import Event, Lock, Thread


GIB = 1024**3


class ProcessCounters(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
        (name, ctypes.c_size_t) for name in (
            "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
            "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage",
            "PrivateUsage",
        )
    ]


def hardware():
    import winreg

    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
        processor = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    ram_kib = ctypes.c_ulonglong()
    sysmem = ctypes.WinDLL("kernel32", use_last_error=True).GetPhysicallyInstalledSystemMemory
    sysmem.argtypes = [ctypes.POINTER(ctypes.c_ulonglong)]
    sysmem.restype = wintypes.BOOL
    known = sysmem(ctypes.byref(ram_kib))
    return {"os": platform.platform(), "architecture": platform.machine(), "processor": processor,
            "logical_processors": os.cpu_count(), "installed_ram_gib": ram_kib.value * 1024 / GIB if known else None}


class Window:
    def __init__(self):
        self.samples = 0
        self.peaks = [0, 0, 0]

    def add(self, counters):
        self.samples += 1
        values = (counters.WorkingSetSize, counters.PrivateUsage, counters.PeakWorkingSetSize)
        self.peaks = [max(old, new) for old, new in zip(self.peaks, values, strict=True)]

    def result(self):
        names = ("sampled_peak_working_set_gib", "sampled_peak_private_commit_gib", "process_lifetime_peak_working_set_gib")
        return {"samples": self.samples, **{name: value / GIB if self.samples else None
                                          for name, value in zip(names, self.peaks, strict=True)}}


class MemorySampler:
    def __init__(self, pid, interval):
        windows = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        open_process = windows.OpenProcess
        open_process.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        open_process.restype = wintypes.HANDLE
        self.close_handle = windows.CloseHandle
        self.close_handle.argtypes = [wintypes.HANDLE]
        self.close_handle.restype = wintypes.BOOL
        self.get_counters = psapi.GetProcessMemoryInfo
        self.get_counters.argtypes = [wintypes.HANDLE, ctypes.POINTER(ProcessCounters), wintypes.DWORD]
        self.get_counters.restype = wintypes.BOOL
        self.handle = open_process(0x1010, False, pid)
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())
        self.interval = interval
        self.lock = Lock()
        self.finished = Event()
        self.lifetime = Window()
        self.current = None
        self.failed_reads = 0
        self.thread = Thread(target=self.poll, name="llama-memory", daemon=True)
        self.thread.start()

    def sample(self):
        values = ProcessCounters(cb=ctypes.sizeof(ProcessCounters))
        if self.get_counters(self.handle, ctypes.byref(values), values.cb):
            self.lifetime.add(values)
            if self.current is not None:
                self.current.add(values)
        else:
            self.failed_reads += 1

    def poll(self):
        while not self.finished.is_set():
            with self.lock:
                self.sample()
            self.finished.wait(self.interval)

    @contextmanager
    def window(self):
        with self.lock:
            self.current = Window()
            self.sample()
        result = {}
        try:
            yield result
        finally:
            with self.lock:
                self.sample()
                result.update(self.current.result())
                self.current = None

    def close(self):
        self.finished.set()
        self.thread.join()
        self.sample()
        self.close_handle(self.handle)
        return {**self.lifetime.result(), "failed_reads": self.failed_reads}
