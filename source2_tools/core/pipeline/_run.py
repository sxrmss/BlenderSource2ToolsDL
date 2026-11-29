"""Subprocess helper: hidden window, captured output, clear errors.  No Maya imports."""
from __future__ import annotations

import os
import subprocess
import sys
from typing import List, Optional, Sequence, Tuple


class ToolError(RuntimeError):
    """An external tool failed; ``.output`` holds its captured text, ``.returncode`` its exit code."""

    def __init__(self, message: str, output: str = "", returncode: Optional[int] = None):
        RuntimeError.__init__(self, message)
        self.output = output
        self.returncode = returncode


def run_tool(cmd: Sequence[str], cwd: Optional[str] = None, timeout: Optional[float] = None,
             check: bool = True) -> Tuple[int, str]:
    """Run ``cmd``; return ``(returncode, combined stdout+stderr text)``.

    Raises :class:`ToolError` when the executable is missing, the call times out or (with
    ``check``) the exit code is non-zero.
    """
    kwargs = {}
    if sys.platform == "win32":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    try:
        p = subprocess.run(list(cmd), cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           timeout=timeout, **kwargs)
    except FileNotFoundError:
        raise ToolError("Executable not found: %s" % cmd[0])
    except subprocess.TimeoutExpired as ex:
        out = ex.stdout.decode("utf-8", "replace") if ex.stdout else ""
        raise ToolError("Timed out after %ss: %s" % (timeout, os.path.basename(cmd[0])), out)
    text = p.stdout.decode("utf-8", "replace") if p.stdout else ""
    if check and p.returncode != 0:
        tail = "\n".join(text.strip().splitlines()[-15:])
        raise ToolError("%s exited with code %d\n%s" % (os.path.basename(cmd[0]), p.returncode, tail),
                        text, p.returncode)
    return p.returncode, text
