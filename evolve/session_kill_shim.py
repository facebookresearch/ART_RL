# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Kill commands that stay inside the agent session (EVOLVE_SESSION_KILL_SHIM=1).

An agent session's shell runs on the host as the loop's own user, so a
`pkill -f drive.sh` typed to stop the session's own helper script matches every
process of that user whose command line contains the pattern. On 2026-11-21 one
such command from a rewrite session sent SIGTERM to two other arms' bench loops.

Off (the default) nothing changes. On, every environment the harness hands a CLI
gets:

- ``EVOLVE_SESSION_TOKEN``: a fresh random value per launch, inherited by
  everything the session starts, background jobs that outlive their shell
  included;
- a directory first on PATH holding ``pkill``, ``pgrep``, ``killall`` and
  ``kill``. They select processes as the real tools do, then act only on
  processes whose environment carries the same token, and never on the caller
  or its ancestors. A process that matched but belongs to anyone else is not
  signalled (pgrep does not list it), and the command says so, pointing at
  ``./sandbox exec`` for processes inside the task sandbox.

Not covered (residual): the shell's builtin ``kill PID``; an absolute path to the
real tool (``/usr/bin/pkill``); an environment cleared on purpose (``env -i``);
and CLIs this module is not wired into (the audit sessions build their own PATH).
"""

from __future__ import annotations

import hashlib
import os
import shutil
import sys
import tempfile
import uuid
from pathlib import Path

SWITCH = "EVOLVE_SESSION_KILL_SHIM"
TOKEN_VAR = "EVOLVE_SESSION_TOKEN"
REAL_PATH_VAR = "EVOLVE_SESSION_SHIM_REAL_PATH"
NAMES = ("pkill", "pgrep", "killall", "kill")


def enabled() -> bool:
    return os.environ.get(SWITCH, "0") == "1"


def shim_source(python: str | None = None) -> str:
    return f"#!{python or sys.executable} -I\n{_SHIM}"


def shim_dir(base: Path) -> Path:
    """The shims' directory under ``base``, written once per content.

    A new version goes to a new directory, so a running session never sees its
    tools change; concurrent launches race only on an atomic rename.
    """
    src = shim_source()
    target = Path(base) / ("v" + hashlib.sha256(src.encode()).hexdigest()[:12])
    if all((target / name).is_file() for name in NAMES):
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=".tmp-", dir=target.parent))
    for name in NAMES:
        path = tmp / name
        path.write_text(src)
        path.chmod(0o755)
    try:
        os.rename(tmp, target)
    except OSError:  # another launch installed the same version first
        shutil.rmtree(tmp, ignore_errors=True)
    return target


def install(env: dict, base: Path) -> dict:
    """``env`` with the shims first on PATH and a fresh session token.

    An environment that already carries a token (a launch from inside a session)
    is returned as it is, so what it starts stays in that session.
    """
    env = dict(env)
    if env.get(TOKEN_VAR) and REAL_PATH_VAR in env:
        return env
    path = env.get("PATH", "")
    env[REAL_PATH_VAR] = path
    env["PATH"] = str(shim_dir(base)) + (os.pathsep + path if path else "")
    env[TOKEN_VAR] = uuid.uuid4().hex
    return env


# The program behind all four names; it dispatches on the name it was run as.
_SHIM = r'''"""pkill / pgrep / killall / kill for one agent session (session_kill_shim.py).

Selects processes the way the real tool does, then acts only on processes whose
environment carries this session's EVOLVE_SESSION_TOKEN, and never on the caller
or its ancestors. Anything else that matched is refused, with a note.
"""
import os
import signal
import subprocess
import sys
import time

TOKEN_VAR = "EVOLVE_SESSION_TOKEN"
REAL_PATH_VAR = "EVOLVE_SESSION_SHIM_REAL_PATH"
HINT = (
    "This shell runs on the host machine, not in the task sandbox, and may signal "
    "only processes this session started. Reach processes inside the task sandbox "
    "with ./sandbox exec '...'."
)
NAME = os.path.basename(sys.argv[0])
HERE = os.path.dirname(os.path.realpath(__file__))
TOKEN = os.environ.get(TOKEN_VAR, "")
MARK = (TOKEN_VAR + "=" + TOKEN).encode()
# options of pgrep/pkill that take a value
ARG_LONG = {"--pgroup", "--group", "--parent", "--session", "--terminal", "--euid", "--uid",
            "--pidfile", "--ns", "--nslist", "--runstates", "--older", "--cgroup", "--env",
            "--signal", "--delimiter", "--queue"}
ARG_SHORT = set("gGPstuUFrOdq")


class Usage(Exception):
    pass


def note(msg):
    sys.stderr.write(f"{NAME} (session shim): {msg}\n")


def real_tool(name):
    dirs = os.environ.get(REAL_PATH_VAR, "").split(os.pathsep) + ["/usr/bin", "/bin"]
    for d in dirs:
        if not d:
            continue
        path = os.path.join(d, name)
        if (os.path.isfile(path) and os.access(path, os.X_OK)
                and os.path.dirname(os.path.realpath(path)) != HERE):
            return path
    return None


def parse_signal(text):
    t = text.upper()
    if t.isdigit():
        return int(t)
    if not t.startswith("SIG"):
        t = "SIG" + t
    member = signal.Signals.__members__.get(t)
    if member is None:
        raise ValueError(text)
    return int(member)


def in_session(pid):
    if not TOKEN:
        return False
    try:
        with open(f"/proc/{pid}/environ", "rb") as f:
            return MARK in f.read().split(b"\0")
    except OSError:
        return False


def stat_fields(pid):
    with open(f"/proc/{pid}/stat") as f:
        return f.read().rsplit(")", 1)[1].split()  # state, ppid, pgrp, ...


def ancestors():
    out, pid = set(), os.getpid()
    while pid > 1 and pid not in out:
        out.add(pid)
        try:
            pid = int(stat_fields(pid)[1])
        except (OSError, ValueError, IndexError):
            break
    return out


def comm(pid):
    try:
        with open(f"/proc/{pid}/comm") as f:
            return f.read().strip()
    except OSError:
        return "?"


def cmdline(pid):
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            raw = f.read()
    except OSError:
        return ""
    return raw.rstrip(b"\0").replace(b"\0", b" ").decode(errors="replace")


def select(args):
    """(rc, pids, stderr) of the real pgrep over these selection arguments."""
    tool = real_tool("pgrep")
    if tool is None:
        return 3, [], "pgrep not found\n"
    r = subprocess.run([tool] + args, capture_output=True, text=True)
    if r.returncode >= 2:
        return r.returncode, [], r.stderr
    pids = [int(x) for x in r.stdout.split() if x.isdigit()]
    return r.returncode, [p for p in pids if p != os.getpid()], r.stderr


def parse_pgrep(argv, tool):
    sel = []
    opt = {"sig": int(signal.SIGTERM), "l": False, "a": False, "c": False, "d": "\n", "e": False}
    i = 0
    if tool == "pkill" and argv and argv[0].startswith("-") and len(argv[0]) > 1:
        try:
            opt["sig"] = parse_signal(argv[0][1:])
            i = 1
        except ValueError:
            pass
    while i < len(argv):
        a = argv[i]
        i += 1
        if a == "--":
            sel += argv[i - 1:]
            break
        if a.startswith("--"):
            key, eq, val = a.partition("=")
            if key in ARG_LONG and not eq:
                if i >= len(argv):
                    raise Usage(f"option {key} needs a value")
                val = argv[i]
                i += 1
            if key == "--signal":
                opt["sig"] = parse_signal(val)
            elif key == "--delimiter":
                opt["d"] = val
            elif key == "--queue":
                pass
            elif key == "--list-name":
                opt["l"] = True
            elif key == "--list-full":
                opt["a"] = True
            elif key == "--count":
                opt["c"] = True
            elif key == "--echo":
                opt["e"] = True
            elif key == "--inverse" and tool == "pkill":
                raise Usage("--inverse is refused for pkill here")
            else:
                sel.append(f"{key}={val}" if key in ARG_LONG else a)
            continue
        if a.startswith("-") and len(a) > 1:
            kept, j = "", 1
            while j < len(a):
                ch = a[j]
                j += 1
                if ch in ARG_SHORT:
                    val = a[j:]
                    if not val:
                        if i >= len(argv):
                            raise Usage(f"option -{ch} needs a value")
                        val = argv[i]
                        i += 1
                    j = len(a)
                    if ch == "d":
                        opt["d"] = val
                    elif ch != "q":
                        sel += ["-" + ch, val]
                elif ch == "l" and tool == "pgrep":
                    opt["l"] = True
                elif ch == "a" and tool == "pgrep":
                    opt["a"] = True
                elif ch == "c":
                    opt["c"] = True
                elif ch == "e" and tool == "pkill":
                    opt["e"] = True
                elif ch == "v" and tool == "pkill":
                    raise Usage("-v is refused for pkill here")
                else:
                    kept += ch
            if kept:
                sel.append("-" + kept)
            continue
        sel.append(a)
    return sel, opt


def do_pgrep(argv):
    sel, opt = parse_pgrep(argv, "pgrep")
    rc, pids, err = select(sel)
    if rc >= 2:
        sys.stderr.write(err)
        return rc
    mine = [p for p in pids if in_session(p)]
    hidden = len(pids) - len(mine)
    if opt["c"]:
        print(len(mine))
    elif mine:
        if opt["a"]:
            items = [f"{p} {cmdline(p) or comm(p)}" for p in mine]
        elif opt["l"]:
            items = [f"{p} {comm(p)}" for p in mine]
        else:
            items = [str(p) for p in mine]
        sys.stdout.write(opt["d"].join(items) + "\n")
    if hidden:
        note(f"{hidden} matching process(es) outside this session not listed. {HINT}")
    return 0 if mine else 1


def signal_mine(pids, sig, echo=False):
    done = []
    for p in pids:
        name = comm(p)
        try:
            os.kill(p, sig)
        except ProcessLookupError:
            continue
        except PermissionError as exc:
            note(f"killing pid {p} failed: {exc.strerror}")
            continue
        done.append(p)
        if echo:
            print(f"{name} killed (pid {p})")
    return done


def do_pkill(argv):
    sel, opt = parse_pgrep(argv, "pkill")
    rc, pids, err = select(sel)
    if rc >= 2:
        sys.stderr.write(err)
        return rc
    skip = ancestors()
    pids = [p for p in pids if p not in skip]
    mine = [p for p in pids if in_session(p)]
    refused = len(pids) - len(mine)
    done = signal_mine(mine, opt["sig"], opt["e"])
    if opt["c"]:
        print(len(done))
    if refused:
        note(f"refused to signal {refused} matching process(es) outside this session. {HINT}")
    return 0 if done else 1


def wait_gone(pids, limit=600.0):
    end = time.time() + limit
    while time.time() < end and any(os.path.exists(f"/proc/{p}") for p in pids):
        time.sleep(0.1)


def do_killall(argv):
    sig, quiet, wait, verbose, icase, regex, user, names = int(signal.SIGTERM), False, False, False, False, False, None, []
    flags = {"q": "quiet", "w": "wait", "v": "verbose", "I": "icase", "r": "regex", "e": None}
    longs = {"--quiet": "q", "--wait": "w", "--verbose": "v", "--ignore-case": "I", "--regexp": "r", "--exact": "e"}
    i = 0
    while i < len(argv):
        a = argv[i]
        i += 1
        if a == "--":
            names += argv[i:]
            break
        if a in ("-s", "--signal", "-u", "--user"):
            if i >= len(argv):
                raise Usage(f"option {a} needs a value")
            if a in ("-s", "--signal"):
                sig = parse_signal(argv[i])
            else:
                user = argv[i]
            i += 1
            continue
        if a.startswith("--signal="):
            sig = parse_signal(a.split("=", 1)[1])
            continue
        if a.startswith("--user="):
            user = a.split("=", 1)[1]
            continue
        if a in longs:
            a = "-" + longs[a]
        if a.startswith("-") and len(a) > 1:
            if all(ch in flags for ch in a[1:]):
                for ch in a[1:]:
                    if ch == "q":
                        quiet = True
                    elif ch == "w":
                        wait = True
                    elif ch == "v":
                        verbose = True
                    elif ch == "I":
                        icase = True
                    elif ch == "r":
                        regex = True
                continue
            try:
                sig = parse_signal(a[1:])
                continue
            except ValueError:
                raise Usage(f"option {a} is not available here; use pkill")
        names.append(a)
    if not names:
        raise Usage("no process name given")
    skip, ok, done, refused = ancestors(), True, [], 0
    for name in names:
        sel = ([] if regex else ["-x"]) + (["-i"] if icase else []) + (["-u", user] if user else []) + ["--", name]
        rc, pids, err = select(sel)
        if rc >= 2:
            sys.stderr.write(err)
            return rc
        pids = [p for p in pids if p not in skip]
        mine = [p for p in pids if in_session(p)]
        refused += len(pids) - len(mine)
        hit = signal_mine(mine, sig)
        if verbose:
            for p in hit:
                sys.stderr.write(f"Killed {name}({p}) with signal {sig}\n")
        done += hit
        if not hit:
            ok = False
            if not quiet:
                sys.stderr.write(f"{name}: no process found\n")
    if refused:
        note(f"refused to signal {refused} matching process(es) outside this session. {HINT}")
    if wait:
        wait_gone(done)
    return 0 if ok else 1


def group_members(pgid):
    out = []
    for d in os.listdir("/proc"):
        if d.isdigit():
            try:
                if int(stat_fields(int(d))[2]) == pgid:
                    out.append(int(d))
            except (OSError, ValueError, IndexError):
                pass
    return out


def do_kill(argv):
    if not argv or argv[0] in ("-l", "-L", "--list", "--table") or argv[0].startswith("--list="):
        tool = real_tool("kill")
        if tool is None:
            raise Usage("kill not found")
        os.execv(tool, [tool] + argv)
    sig, targets, i = int(signal.SIGTERM), [], 0
    while i < len(argv):
        a = argv[i]
        i += 1
        if a == "--":
            targets += argv[i:]
            break
        if a in ("-s", "--signal", "-n"):
            if i >= len(argv):
                raise Usage(f"option {a} needs a value")
            sig = parse_signal(argv[i])
            i += 1
            continue
        if a.startswith("--signal="):
            sig = parse_signal(a.split("=", 1)[1])
            continue
        if a.startswith("-") and len(a) > 1 and not targets:
            try:
                sig = parse_signal(a[1:])
                continue
            except ValueError:
                pass
            if not a[1:].isdigit():
                raise Usage(f"option {a} is not available here")
        targets.append(a)
    if not targets:
        raise Usage("no process given")
    bad = 0
    for t in targets:
        try:
            pid = int(t)
        except ValueError:
            note(f"{t}: kill by name is not available here; use pkill")
            bad += 1
            continue
        if pid == -1:
            note(f"refused to signal every process. {HINT}")
            bad += 1
            continue
        if pid > 0:
            allowed = in_session(pid)
        else:
            members = group_members(-pid if pid < 0 else int(stat_fields(os.getpid())[2]))
            allowed = bool(members) and all(in_session(p) for p in members)
        if not allowed:
            note(f"refused to signal {t}: not a process of this session. {HINT}")
            bad += 1
            continue
        try:
            os.kill(pid, sig)
        except OSError as exc:
            note(f"({t}) - {exc.strerror}")
            bad += 1
    return 1 if bad else 0


def main():
    argv = sys.argv[1:]
    run = {"pkill": do_pkill, "pgrep": do_pgrep, "killall": do_killall, "kill": do_kill}.get(NAME)
    if run is None:
        note("unknown tool name")
        return 3
    try:
        return run(argv)
    except (Usage, ValueError) as exc:
        note(f"usage error: {exc}")
        return 2


sys.exit(main())
'''
