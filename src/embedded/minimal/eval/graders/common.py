# Start of every built-in grader. Run as `python3 -I .grade/grade.py` with the marker on stdin.
#
# The task workspace holds code the model wrote. It runs only in a child interpreter,
# started from here, and the answer it gives is compared here, in this process. This
# process prints the success line, and the per-run marker in it is read from stdin
# and kept in memory: the child never has it, in its environment, its arguments, its
# files or its stdin.
import importlib.util
import json
import math
import os
import random
import subprocess
import sys


def fail(why, code=1):
    print(why, file=sys.stderr)
    sys.exit(code)


# The reference answers below are in this file; take the file away before any model code runs.
try:
    os.unlink(os.path.abspath(sys.argv[0]))
except OSError:
    pass


# Close this process to every other process of the same user, or refuse to grade: one that could
# read the marker out of it could print the success line itself.
def _close():
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    if sys.platform.startswith("linux"):
        # PR_SET_DUMPABLE=0: closed to /proc/<pid>/mem, /proc/<pid>/environ and ptrace
        ok = libc.prctl(4, 0, 0, 0, 0) == 0 and libc.prctl(3, 0, 0, 0, 0) == 0
    elif sys.platform == "darwin":
        ok = libc.ptrace(31, 0, 0, 0) == 0  # PT_DENY_ATTACH
    else:
        ok = False
    if not ok:
        raise OSError("no way to close this process to its user's other processes")


try:
    _close()
except Exception as e:
    fail(f"refusing to grade: {e}", 75)  # EX_TEMPFAIL: this host cannot grade; the model has not been measured

MARKER = sys.stdin.readline().strip()
if len(MARKER) < 16:
    fail("the grader was started without its marker")

WS = os.getcwd()
R = random.SystemRandom()
_ENV = {k: os.environ[k] for k in ("PATH", "HOME", "LANG") if k in os.environ}

# What the child does with the model's module: load the file by path (so a module of the standard
# library with the same name cannot stand in for it), call what it is asked to, and write the
# value to the descriptor it was given, then leave without running exit hooks.
_CHILD = """
import importlib.util, json, os, sys
ws, fd, module, name, args = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], json.loads(sys.argv[5])
sys.path.append(ws)
try:
    spec = importlib.util.spec_from_file_location(module, os.path.join(ws, module + ".py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module] = mod
    spec.loader.exec_module(mod)
    value = getattr(mod, name)
    if args is not None:
        value = value(*args)
    payload = json.dumps({"value": value})
except BaseException as e:
    payload = json.dumps({"raised": type(e).__name__})
os.write(fd, payload.encode())
os._exit(0)
"""


def call(module, name, *args, attr=False):
    """`{"value": v}` of `module.name(*args)` (or of the attribute itself), else `{"raised": ...}`."""
    r, w = os.pipe()
    cmd = [sys.executable, "-I", "-c", _CHILD, WS, str(w), module, name, "null" if attr else json.dumps(list(args))]
    try:
        subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=20,
            env=_ENV,
            cwd=WS,
            pass_fds=(w,),
        )
    except subprocess.TimeoutExpired:
        os.close(w)
        os.close(r)
        return {"raised": "Timeout"}
    os.close(w)
    data = b""
    while len(data) < (1 << 20):
        chunk = os.read(r, 1 << 16)
        if not chunk:
            break
        data += chunk
    os.close(r)
    try:
        got = json.loads(data.decode("utf-8").strip().splitlines()[-1])
    except Exception:
        return {"raised": "NoResult"}
    return got if isinstance(got, dict) else {"raised": "NoResult"}


def done(token):
    print(f"{token} {MARKER}")
    sys.exit(0)
