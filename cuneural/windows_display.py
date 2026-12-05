"""Ensure Windows keyboard/mouse input targets the launched game process."""
import ctypes
from ctypes import wintypes


def require_foreground(expected_pid):
    user32 = ctypes.windll.user32
    user32.GetForegroundWindow.restype = wintypes.HWND
    user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    pid = wintypes.DWORD()
    window = user32.GetForegroundWindow()
    if window:
        user32.GetWindowThreadProcessId(window, ctypes.byref(pid))
    if pid.value != expected_pid:
        raise RuntimeError("The C:U window does not own keyboard focus.")
