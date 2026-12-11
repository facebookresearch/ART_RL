# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Bake a task's verifier into its image under /opt/tmax-verifier.

About half the training rows grade by running, inside a fresh sandbox,
``curl astral.sh/uv/<ver>/install.sh | sh`` and then
``uvx -p 3.13 -w pytest==8.4.1 -w pytest-json-ctrf==0.3.5 [-w ...] pytest ...``,
so every grading downloads uv, a CPython build and the wheels; each of those
downloads has produced false zeros.
``bake`` moves the three downloads to image build time:

- the Dockerfile gains a step (``build.sh``, shipped in ``environment/verifier/``)
  that installs a uv-managed CPython inside /opt/tmax-verifier, and exactly the
  packages test.sh names (the ``pytest`` tool plus every ``-w``/``--with``),
  resolved once with the uv version test.sh pins into a hash-pinned lock that
  ships in the package;
- the interpreter's version is the one uvx would have run: uvx takes the first
  CPython on PATH that satisfies ``-p`` (python3.X, python3, python in each
  PATH directory) and downloads one only when none does, so the step installs
  that interpreter's exact patch version when the image has one, and else the
  build test.sh's pinned uv downloads for the request (its newest patch). It
  is still a copy of its own, never the image's interpreter, which the agent
  can change;
- /opt/tmax-verifier is a venv owned by root, not group/other-writable, never
  on PATH. Its name is its own: some images (the CalibForge TB2 base) already
  carry an /opt/verifier the solver itself runs on;
- the step ends by writing /opt/tmax-verifier.manifest (one line per entry of
  the tree) and /opt/tmax-verifier.sha256 (sha256 of that manifest), for the
  harness to check before grading (``TREE_MANIFEST_PY`` computes the same
  manifest);
- test.sh loses its uv bootstrap and runs
  ``/opt/tmax-verifier/bin/python -B -P -m pytest`` with the same pytest
  arguments, so the same tests write the same CTRF report and reward. As under
  uvx, /opt/tmax-verifier/bin is first on PATH for that one command
  (``PYTEST_CALL``). Plugin autoload is off
  for it, and the plugins the baked env installed are named with ``-p``
  (``PLUGIN_ARGS``), so a dist-info found anywhere else on sys.path loads
  nothing.

An image that already has a solver-shared /opt/verifier, graded by
``"$PYTHON" -m pytest`` with ``PYTHON=/opt/verifier/bin/python``, is baked the
same way from what that venv holds (``shared`` mode): the step copies its
site-packages, as the image built them, onto a fresh interpreter of the same
CPython version in /opt/tmax-verifier, and test.sh grades with that copy
(``SHARED_PYTEST_CALL``, PATH left as it was, so a test that starts ``python``
still gets the solver's, as it did). The solver keeps its /opt/verifier. The workspace
and /opt/verifier's site-packages stay on the grading sys.path, after the
copy's own entries, because tests import the solver's modules from there; so
the solver can still add a module the tests import, but not replace pytest,
its plugins or the standard library.

``-P`` keeps the working directory (the agent's workspace) off sys.path, as
the ``pytest`` script uvx ran did; without it a ``pytest.py`` the agent left
in the workspace would replace pytest. ``-B`` keeps grading from writing
bytecode into /opt/tmax-verifier, which would change its hash.

Only the shapes recognised below are converted. Anything else -- a uvx option
other than the Python and ``--with`` requests, a value built at run time, a
bootstrap line this module does not know -- is left unchanged with the
reason, never guessed.

``plan`` is pure (reads the package, returns a request or a skip); ``bake``
adds the lock, which needs a resolver (``uv_lock`` by default, network) and
returns the files to write; ``write`` writes them.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

BAKE_VERSION = 6
MARKER = f"# tmax verifier_bake v{BAKE_VERSION}"
_ANY_MARKER_RE = re.compile(r"(?m)^# tmax verifier_bake v(\d+)$")
VENV = "/opt/tmax-verifier"
PYTHON = f"{VENV}/bin/python"
TREE_MANIFEST = f"{VENV}.manifest"
TREE_SHA256 = f"{VENV}.sha256"
BUILD_DIR = f"{VENV}-build"
# The verifier venv some images already carry and let the solver use.
SHARED_VENV = "/opt/verifier"
CONTEXT_DIR = "verifier"  # under environment/, the build context
LOCK_NAME = "requirements.lock"
MANIFEST_NAME = "manifest.json"
TREE_SCRIPT_NAME = "tree_manifest.py"
BUILD_SCRIPT_NAME = "build.sh"
INDEX_URL = "https://pypi.org/simple"
# The uv that builds the env. Not the version test.sh pins (that one resolves
# the lock): it has to know every CPython patch an image carries, and 0.9.x
# cannot install 3.13.18 or 3.11.15, which images in the corpus have.
BUILD_UV = "0.13.7"
# The platform the rows run on (Daytona, amd64). Version choice does not depend
# on wheel tags (uv picks the newest version with any usable file), only on
# markers, so one linux-x86_64 resolution is what uvx resolves in any image.
LOCK_PLATFORM = "x86_64-unknown-linux-gnu"
# pytest loads every pytest11 entry point it finds on sys.path, and a shared
# row's sys.path ends in the workspace and the solver's /opt/verifier (the
# fall-through .pth), where a planted dist-info would load as a plugin. So the
# baked call turns that autoload off and names, with -p, exactly the plugins
# the baked env itself installed; build.sh writes that list (``-p module``
# words) to PLUGIN_ARGS inside the tree, which the manifest covers.
PLUGIN_ARGS = f"{VENV}/pytest-plugin-args"
# A shared-/opt/verifier row ran `"$PYTHON" -m pytest` with PATH as the image
# set it (the solver's venv first); its baked call leaves PATH alone.
SHARED_PYTEST_CALL = f"PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 {PYTHON} -B -P -s -m pytest $(cat {PLUGIN_ARGS})"
# uvx puts the tool environment's bin first on PATH for the command it runs,
# so a bare python, python3 or pytest a test starts gets the verifier's
# interpreter; tests rely on it (an image with no `python` at all, or whose
# python has no pytest), so the uvx rows' baked call does the same, for that
# command only. Leaving PATH alone failed four reference solutions that pass
# under uvx.
PYTEST_CALL = f'PATH="{VENV}/bin:$PATH" {SHARED_PYTEST_CALL}'

# The manifest the harness compares against: one line per entry under the
# root, sorted by path bytes. ``F <mode> <sha256> <path>`` for a file,
# ``L <target> <path>`` for a symlink, ``D <mode> <path>`` for a directory.
# The tree's hash is sha256 of these bytes. Run it with -I -B.
TREE_MANIFEST_PY = r'''import hashlib, os, stat, sys

def manifest(root):
    entries = []
    for dirpath, dirnames, filenames in os.walk(root):
        for name in dirnames + filenames:
            path = os.path.join(dirpath, name)
            rel = os.path.relpath(path, root).encode("utf-8", "surrogateescape")
            st = os.lstat(path)
            mode = "%o" % stat.S_IMODE(st.st_mode)
            if stat.S_ISLNK(st.st_mode):
                line = b"L " + os.readlink(path).encode("utf-8", "surrogateescape")
            elif stat.S_ISDIR(st.st_mode):
                line = b"D " + mode.encode()
            elif stat.S_ISREG(st.st_mode):
                h = hashlib.sha256()
                with open(path, "rb") as f:
                    for block in iter(lambda: f.read(1 << 20), b""):
                        h.update(block)
                line = b"F " + mode.encode() + b" " + h.hexdigest().encode()
            else:
                line = b"X " + mode.encode()
            entries.append((rel, line + b" " + rel + b"\n"))
    return b"".join(line for _, line in sorted(entries))

if __name__ == "__main__":
    sys.stdout.buffer.write(manifest(sys.argv[1]))
'''

# The image build step, run as root from BUILD_DIR with the build uv beside it.
#   build.sh uvx <python request> [index options]   the packages in requirements.lock
#   build.sh shared                                 a copy of what /opt/verifier holds
BUILD_SH = r'''#!/bin/sh
# Written by tmax verifier_bake: builds the grading env at /opt/tmax-verifier.
set -eu
V=/opt/tmax-verifier
B=/opt/tmax-verifier-build
UV=$B/uv
# The image's own uv settings are for the solver (the TB2 base sets
# UV_PYTHON_DOWNLOADS=never); none of them applies to this build.
for var in $(env | sed -n 's/^\(UV_[A-Za-z0-9_]*\)=.*/\1/p'); do
  unset "$var"
done
export UV_NO_CONFIG=1 UV_PYTHON_INSTALL_DIR=$V/python UV_PYTHON_PREFERENCE=only-managed UV_CACHE_DIR=$B/cache

cpython_version() {
  "$1" -I -c 'import platform, sys; print(platform.python_version() if sys.implementation.name == "cpython" else "")' 2>/dev/null || true
}

mode=$1
shift
if [ "$mode" = uvx ]; then
  want=$1
  shift
  # The interpreter uvx -p "$want" runs in a sandbox with no uv-managed Python:
  # the first CPython on PATH that satisfies the request, looking for
  # python3.X, python3 and python in each directory.
  minor=$(echo "$want" | cut -d. -f1,2)
  found=""
  old_ifs=$IFS
  IFS=:
  for d in $PATH; do
    IFS=$old_ifs
    for n in "python$minor" python3 python; do
      x=$d/$n
      if [ -x "$x" ] && [ ! -d "$x" ]; then
        v=$(cpython_version "$x")
        case "$v" in
          "$want" | "$want".*) found=$v; break 2 ;;
        esac
      fi
    done
  done
  IFS=$old_ifs
  echo "verifier_bake: image Python ${found:-none} for request $want"
  # Without one, uvx downloads the newest patch test.sh's own uv knows (the
  # harness prestages the same build): install the request with that uv. The
  # image's patch needs the newer build uv, which knows more releases.
  py=$want
  if [ -n "$found" ] && "$UV" python install --no-bin "$found"; then
    py=$found
  else
    "$B/uv-pinned" python install --no-bin "$want"
  fi
  "$UV" venv --allow-existing --python "$py" "$V"  # $V/python holds the interpreter
  "$UV" pip sync --python "$V/bin/python" --require-hashes --compile-bytecode "$@" "$B/requirements.lock"
elif [ "$mode" = shared ]; then
  src=/opt/verifier/bin/python
  py=$(cpython_version "$src")
  if [ -z "$py" ]; then
    echo "verifier_bake: $src is not a CPython" >&2
    exit 1
  fi
  site='import sysconfig; print(sysconfig.get_paths()["purelib"])'
  src_site=$("$src" -I -c "$site")
  echo "verifier_bake: copying /opt/verifier (CPython $py):"
  "$UV" pip freeze --python "$src"
  "$UV" python install --no-bin "$py"
  "$UV" venv --allow-existing --python "$py" "$V"  # $V/python holds the interpreter
  # The distributions exactly as the image installed them, whichever index
  # they came from (torch from download.pytorch.org, say): copied, not
  # reinstalled. A .pth naming a path (an editable install) would lead the
  # grading back to files the solver can change.
  dst_site=$("$V/bin/python" -I -c "$site")
  cp -a "$src_site/." "$dst_site/"
  if cat "$dst_site"/*.pth 2>/dev/null | grep -v '^import' | grep -q /; then
    echo "verifier_bake: a .pth in /opt/verifier names a path" >&2
    exit 1
  fi
  # The tests ran with the workspace first on sys.path (python -m) and could
  # import what the solver put in /opt/verifier. Both stay reachable, after
  # the copy: a module the tests import from /app or from the solver's
  # installs still resolves, and nothing there can stand in for pytest, its
  # plugins or the standard library.
  printf 'import sys, os; sys.path.append(os.getcwd()); sys.path.append("%s")\n' "$src_site" \
    > "$dst_site/zz_tmax_verifier_fallthrough.pth"
else
  echo "verifier_bake: unknown mode $mode" >&2
  exit 1
fi
# `site` imports sitecustomize (and usercustomize) by searching sys.path after
# the .pth files ran, so in shared mode one planted in the workspace or in
# /opt/verifier's site-packages would run inside the grading interpreter. An
# empty one of the env's own, first on sys.path, shadows them (a copied
# /opt/verifier that has its own keeps that); the call also passes -s.
own=$("$V/bin/python" -I -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
for m in sitecustomize usercustomize; do
  [ -e "$own/$m.py" ] || : > "$own/$m.py"
done
# The plugins this env installed (pytest11 entry points of its own
# site-packages, not of anything a .pth appends), as -p words for test.sh.
"$V/bin/python" -I -B -c '
import importlib.metadata as m, sysconfig
own = sysconfig.get_paths()["purelib"]
mods = sorted({ep.value.split(":")[0].strip() for d in m.distributions(path=[own])
               for ep in d.entry_points if ep.group == "pytest11"})
print(" ".join("-p " + x for x in mods))' > "$V/pytest-plugin-args"
echo "verifier_bake: pytest plugins: $(cat "$V/pytest-plugin-args")"
chown -R 0:0 "$V"
chmod -R go-w "$V"
"$V/bin/python" -I -B "$B/tree_manifest.py" "$V" > "$V.manifest"
"$V/bin/python" -I -B -c "import hashlib, sys; print(hashlib.sha256(open(sys.argv[1], 'rb').read()).hexdigest())" "$V.manifest" > "$V.sha256"
chmod 0444 "$V.manifest" "$V.sha256"
rm -rf "$B"
'''


@dataclass(frozen=True)
class Request:
    """What test.sh's uvx call asks for."""

    uv_version: str
    python: str  # as test.sh writes it: "3.13", "3.12.4"
    requirements: tuple[str, ...]  # "pytest" (the tool) then each --with, in order
    index_args: tuple[str, ...] = ()  # uvx's index options, flag and value, as given

    def resolver_args(self) -> list[str]:
        """Index options for resolving and installing, as uvx had them: PyPI
        as the default index unless test.sh replaced it."""
        args = list(self.index_args)
        if not {"--index-url", "--default-index"} & set(args[::2]):
            args = ["--default-index", INDEX_URL] + args
        return args


@dataclass
class Plan:
    request: Request | None  # None in shared mode: the packages come from /opt/verifier
    test_sh: str  # the rewritten script
    uvx_calls: list[str]  # the original uvx command text, for the record
    # Lines of the rewritten test.sh that still reach the network when grading
    # (an apt install the tests need, say); the bake leaves them as they were.
    residual_network: list[str] = field(default_factory=list)
    mode: str = "uvx"  # "uvx" | "shared"


@dataclass
class Skip:
    reason: str


@dataclass
class Bake:
    status: str  # "baked" | "already_baked" | "skipped"
    reason: str = ""
    files: dict[str, str] = field(default_factory=dict)  # package-relative path -> text
    manifest: dict | None = None


# --------------------------------------------------------------------------
# Shell words with their spans
# --------------------------------------------------------------------------

_OPERATORS = ("&&", "||", ";;", "|", "&", ";", "(", ")", "<", ">", "\n")


@dataclass
class _Word:
    text: str  # raw source text
    start: int
    end: int
    op: bool = False


def _words(src: str, pos: int) -> list[_Word]:
    """Shell words from ``pos`` to the end of the command line (a newline that
    is not escaped, or a control operator), with their raw spans. Quotes are
    kept in ``text``; ``\\<newline>`` is whitespace."""
    out: list[_Word] = []
    i, n = pos, len(src)
    while i < n:
        c = src[i]
        if c in " \t":
            i += 1
            continue
        if src.startswith("\\\n", i):
            i += 2
            continue
        if c == "#" and (i == pos or src[i - 1] in " \t\n"):
            while i < n and src[i] != "\n":
                i += 1
            continue
        op = next((o for o in _OPERATORS if src.startswith(o, i)), None)
        if op is not None:
            out.append(_Word(op, i, i + len(op), op=True))
            if op in ("\n", ";", "&&", "||", "|", "&"):
                return out
            i += len(op)
            continue
        start = i
        while i < n:
            c = src[i]
            if c in " \t\n" or any(src.startswith(o, i) for o in _OPERATORS):
                break
            if src.startswith("\\\n", i):
                break
            if c == "\\":
                i += 2
            elif c == "'":
                j = src.find("'", i + 1)
                if j < 0:
                    raise ValueError("unterminated single quote")
                i = j + 1
            elif c == '"':
                j = i + 1
                while j < n and src[j] != '"':
                    j += 2 if src[j] == "\\" else 1
                if j >= n:
                    raise ValueError("unterminated double quote")
                i = j + 1
            elif src.startswith("$(", i) or src.startswith("${", i):
                close = ")" if src[i + 1] == "(" else "}"
                depth, j = 0, i + 1
                while j < n:
                    if src[j] == src[i + 1]:
                        depth += 1
                    elif src[j] == close:
                        depth -= 1
                        if depth == 0:
                            break
                    j += 1
                i = j + 1
            else:
                i += 1
        out.append(_Word(src[start:i], start, i))
    return out


_VAR_RE = re.compile(r"^\$(?:\{(\w+)\}|(\w+))$")
_LITERAL_RE = re.compile(r"^[A-Za-z0-9_.,:=<>!~+@/\-\[\]]*$")


def _assignments(script: str, name: str) -> list[str]:
    """Every value ``name`` is assigned in the script, raw."""
    pat = re.compile(
        rf"^\s*(?:readonly\s+|export\s+|declare\s+-r\s+|local\s+)?{name}=(.*?)\s*$",
        re.M,
    )
    return pat.findall(script)


def _value(word: str, script: str) -> str | None:
    """The literal a word stands for: unquoted, or a variable assigned exactly
    once to a literal. None when it is built at run time."""
    try:
        parts = shlex.split(word)
    except ValueError:
        return None
    if len(parts) != 1:
        return None
    text = parts[0]
    unquoted_var = _VAR_RE.match(word.strip('"'))
    if unquoted_var and not word.startswith("'"):
        name = unquoted_var.group(1) or unquoted_var.group(2)
        vals = _assignments(script, name)
        if len(vals) != 1:
            return None
        return _value(vals[0], script)
    if "$" in text or "`" in text or not _LITERAL_RE.match(text):
        return None
    return text


# --------------------------------------------------------------------------
# test.sh
# --------------------------------------------------------------------------

_UVX_EXE_RE = re.compile(r"^(?:(?:\$HOME|\$\{HOME\}|~|/root)/\.local/bin/|/usr/local/bin/)?uvx$")
_INSTALLER_RE = re.compile(r"https://astral\.sh/uv/(\d+\.\d+\.\d+)/install\.sh")
_PY_REQ_RE = re.compile(r"^(?:cpython-?|python)?(3\.\d+(?:\.\d+)?)$")


def _is_uvx_exe(word: str, script: str) -> bool:
    raw = word.strip('"')
    if _UVX_EXE_RE.match(raw):
        return True
    m = _VAR_RE.match(raw)
    if not m:
        return False
    vals = _assignments(script, m.group(1) or m.group(2))
    return bool(vals) and all(
        re.fullmatch(r'"?\$\(command -v uvx[^)]*\)"?|"?\$\{?\w+\}?/uvx"?', v.strip())
        for v in vals
    )


# What may stand before a word for it to be the command being run.
_COMMAND_POSITION = re.compile(
    r"(?:^|[;&|(]|\b(?:then|do|else|if|!|time))\s*(?:\w+=\S*\s+)*$"
)


_INDEX_FLAGS = ("--index", "--default-index", "--index-url", "--extra-index-url", "--index-strategy")


def _parse_uvx(
    script: str, words: list[_Word]
) -> tuple[str | None, list[str], list[str], int] | str:
    """(python request, --with values, index options, index of the ``pytest``
    word) or a skip reason. ``words[0]`` is the uvx executable."""
    python: str | None = None
    withs: list[str] = []
    index: list[str] = []
    i = 1
    while i < len(words):
        w = words[i]
        if w.op:
            return f"uvx call ends before a command ({w.text!r})"
        flag, eq, inline = w.text.partition("=")
        if flag in ("-p", "--python", "-w", "--with") + _INDEX_FLAGS:
            if eq:
                raw = inline
            else:
                if i + 1 >= len(words) or words[i + 1].op:
                    return f"uvx {flag} without a value"
                i += 1
                raw = words[i].text
            val = _value(raw, script)
            if val is None:
                return f"uvx {flag} {raw} is not a literal"
            if flag in ("-p", "--python"):
                if python is not None and python != val:
                    return "uvx names two Pythons"
                python = val
            elif flag in _INDEX_FLAGS:
                index += [flag, val]
            else:
                if "," in val:
                    return f"uvx --with {val!r} lists several packages in one value"
                withs.append(val)
            i += 1
            continue
        if w.text.startswith("-"):
            return f"uvx option {w.text} is not handled"
        cmd = _value(w.text, script)
        if cmd != "pytest":
            return f"uvx runs {w.text}, not pytest"
        return python, withs, index, i
    return "uvx call has no command"


# A top-level block is removed whole when every line in it belongs to fetching
# and installing uv, and nothing else.
# The sys.path hardening the corpus puts in front of its `python -c` code
# Upstream datasets occasionally include empty or "." entries: drop "" and "." and append the working
# directory, so nothing in the workspace replaces an installed module. Its
# parent revision (ea3b0427) dropped them without the append.
_SYS_PATH_PREFIX = (
    r"import sys; sys\.path\[:\]=\[p for p in sys\.path if p not in \([\"'][\"'],[\"']\.[\"']\)\]; "
    r"(?:sys\.path\.append\(__import__\([\"']os[\"']\)\.getcwd\(\)\); )?"
)
# The same data replaced `source $HOME/.local/bin/env` with putting uv's bin
# dir on PATH and clearing the two variables that inject pytest options and
# plugins. The PATH half is uv bootstrap; the unset half is kept.
_PATH_UV = r'export PATH="?(?:\$HOME|\$\{HOME\})/\.(?:local|cargo)/bin:\$\{?PATH\}?"?'
_UNSET_PYTEST = r"unset PYTEST_ADDOPTS PYTEST_PLUGINS"
_PATH_UNSET_RE = re.compile(
    rf"(?m)^(\s*){_PATH_UV} && {_UNSET_PYTEST}"
    rf"(?: 2>/dev/null)?(?: \|\| true| \|\| {_PATH_UV}(?: && {_UNSET_PYTEST})?)?[ \t]*$"
)

_BOOTSTRAP_LINE = [
    r"",
    r"then|else|fi|\{|\}|done|do|break",
    r"(el)?if !? ?(command -v|which|type) (uvx?|curl|wget|apt-get|python3?)\b[^;]*; then",
    r"(el)?if !? ?\[\[? !? ?-[fxe] \"?(\$HOME|\$\{HOME\})/(\.local/bin/(uvx?|env)|\.cargo/env)\"? \]\]?; then",
    r"(el)?if \[\[? (-z|-n) \"?\$\{?CF_UVX_BIN\}?\"? \]\]?; then",
    r"if !? ?\w+_uvx?; then",
    r"\w*_?uvx?\(\) \{|function \w*_?uvx? \{",
    r"(command -v|which) uvx? (>|&>) ?/dev/null( 2>&1)?",
    r"return \d+",
    r"exit \d+",
    r"sleep \d+",
    r"for \w+ in (\{\d+\.\.\d+\}|[\d ]+); do",
    r"(echo|printf) .*",
    r"(source|\.) \"?(\$HOME|\$\{HOME\})/(\.local/bin|\.cargo)/env\"?( 2>/dev/null)?"
    r"( \|\| true| \|\| export PATH=\"?(\$HOME|\$\{HOME\})/\.local/bin:\$\{?PATH\}?\"?"
    r"| \|\| (source|\.) \"?(\$HOME|\$\{HOME\})/\.cargo/env\"?)?",
    r"export PATH=\"?(/usr/local/bin:)?(\$HOME|\$\{HOME\})/\.local/bin:((\$HOME|\$\{HOME\})/\.cargo/bin:)?"
    r"(/usr/local/bin:)?\$\{?PATH\}?\"?",
    r"(readonly )?CF_BOOTSTRAP=\S+",
    r"(readonly )?CF_BIN_DIR=\S+",
    r"CF_UVX_BIN=.*uvx.*",
    r"apt-get update( -\w+)*( (>|&>) ?/dev/null( 2>&1)?)?( \|\| true)?",
    r"apt-get install( -\w+| --no-install-recommends)*( ca-certificates)? curl( ca-certificates)?( (>|&>) ?/dev/null( 2>&1)?)?( \|\| true)?",
    r"(if )?curl [^|]*https://astral\.sh/uv/\d+\.\d+\.\d+/install\.sh( 2>/dev/null)? \| (UV_INSTALL_DIR=\S+ )?sh( 2>/dev/null)?( (&&|\|\|) (break|true))?( \|\| \\)?(; then)?",
    r"(curl [^|]*)?\"https://astral\.sh/uv/\d+\.\d+\.\d+/install\.sh\" --output \S+",
    r"python3 -c '(%s)?import sys, urllib\.request; .*' \\" % _SYS_PATH_PREFIX,
    r"unset PYTEST_ADDOPTS PYTEST_PLUGINS",
    r"\"\$\{CF_BOOTSTRAP\}\" \"https://astral\.sh/uv/\d+\.\d+\.\d+/install\.sh\"",
    r"curl --fail --silent --show-error --location \\",
    r"UV_INSTALL_DIR=\S+ sh \S+",
    r"(wget|curl) [^|]*astral\.sh/uv/\d+\.\d+\.\d+/install\.sh[^|]*\| (UV_INSTALL_DIR=\S+ )?sh( 2>/dev/null)?",
    r"# .*",
]
_BOOTSTRAP_RE = re.compile("|".join(f"(?:{p})" for p in _BOOTSTRAP_LINE))
_UV_TRACE_RE = re.compile(r"\buvx?\b|astral\.sh|\.local/bin|UV_INSTALL_DIR|CF_UVX_BIN|CF_BOOTSTRAP")
_OPENERS = re.compile(r"^(if\b|for\b|while\b|until\b|case\b|\w+\s*\(\)\s*\{|function\s+\w+\s*\{|\{)")
_CLOSERS = re.compile(r"^(?:(?:fi|done|esac)\b|\})")
_CURL_APT_RE = re.compile(r"apt-get install\b.*\bcurl\b")


def _code(line: str) -> str:
    s = line.strip()
    return "" if s.startswith("#") else s


def _blocks(lines: list[str]) -> list[tuple[int, int]]:
    """Top-level statements as [start, end) line ranges, compound commands
    (if/for/while/case/functions/brace groups) as one range each."""
    out, i = [], 0
    while i < len(lines):
        s = _code(lines[i])
        j = i + 1
        if _OPENERS.match(s) and not re.search(r"\b(fi|done|esac)\s*$|\}\s*$", s):
            depth = 1
            while j < len(lines) and depth:
                t = _code(lines[j])
                if _OPENERS.match(t) and not re.search(r"\b(fi|done|esac)\s*$|\}\s*$", t):
                    depth += 1
                elif _CLOSERS.match(t):
                    depth -= 1
                j += 1
            if depth:
                raise ValueError("unbalanced compound command")
        else:
            while j <= len(lines) and lines[j - 1].rstrip().endswith("\\"):
                j += 1
        out.append((i, j))
        i = j
    return out


def _is_bootstrap(lines: list[str]) -> bool:
    text = "\n".join(lines)
    if not _UV_TRACE_RE.search(text) and not _CURL_APT_RE.search(text) and not re.search(
        r"^\s*apt-get update\b", text, re.M
    ):
        return False
    return all(_BOOTSTRAP_RE.fullmatch(line.strip()) for line in lines)


# Tests that start uv themselves (subprocess ["uv", "sync"], "uv run ...") need
# the uv test.sh installed, which the baked image does not put on PATH.
_TESTS_RUN_UV_RE = re.compile(
    r"""["'](?:uv|uvx)["']|\b(?:uv|uvx)\s+(?:run|pip|sync|tool|venv|add|python)\b"""
)
_APT_INSTALL_RE = re.compile(r"\bapt(?:-get)? +install\b")
_UPDATE_ONLY_RE = re.compile(r"apt-get update\b.*")
_INTRO_COMMENT_RE = re.compile(r"\s*# ?Install (uv|curl)\b.*")
# Grade-time steps that still reach the network after the bake.
_NETWORK_RE = re.compile(
    r"\bapt(?:-get)? +(?:update|install)\b|\bapk +add\b|\bpip3? +install\b|\bgit +clone\b"
    r"|\b(?:curl|wget)\b[^\n]*\bhttps?://(?!localhost|127\.0\.0\.1)"
)


def _code_text(script: str) -> str:
    return "\n".join(_code(x) for x in script.splitlines())


def _strip_bootstrap(script: str, *, drop_update: bool) -> tuple[str, list[str]]:
    """``script`` without its top-level uv-bootstrap statements, and the lines
    removed. A comment that only introduced a removed step goes with it."""
    lines = script.split("\n")
    keep: list[list[str]] = []
    removed: list[str] = []
    funcs: set[str] = set()
    for a, b in _blocks(lines):
        chunk = lines[a:b]
        head = _code(chunk[0])
        fm = re.match(r"(?:function\s+)?(\w+)\s*\(\)\s*\{|function\s+(\w+)\s*\{", head)
        drop = False
        if fm and _is_bootstrap(chunk):
            funcs.add(fm.group(1) or fm.group(2))
            drop = True
        elif funcs and re.fullmatch(r"if ! (%s); then" % "|".join(map(re.escape, funcs)), head):
            drop = all(_BOOTSTRAP_RE.fullmatch(x.strip()) for x in chunk[1:])
        elif any(_code(x) for x in chunk) and _is_bootstrap(chunk):
            drop = drop_update or not all(
                _UPDATE_ONLY_RE.fullmatch(_code(x)) for x in chunk if _code(x)
            )
        if drop:
            removed += chunk
            while keep and len(keep[-1]) == 1 and _INTRO_COMMENT_RE.fullmatch(keep[-1][0]):
                removed += keep.pop()
            continue
        keep.append(chunk)
    return "\n".join("\n".join(c) for c in keep), removed


def rewrite_test_sh(
    script: str, tests_text: str = "", *, image_has_curl: bool = False
) -> Plan | Skip:
    """``script`` with its uv bootstrap removed and each uvx pytest call
    replaced by the baked interpreter. The bootstrap may install curl with
    apt; when the tests (``tests_text``, the rest of tests/) or the script use
    curl too, the bootstrap goes only if the image itself installs curl."""
    if SHARED_VENV in script:
        return Skip(f"test.sh already uses {SHARED_VENV}")
    if _TESTS_RUN_UV_RE.search(tests_text):
        return Skip("the tests run uv themselves")

    # Replace every uvx call (right to left so spans stay valid).
    calls: list[tuple[int, int, str | None, tuple[str, ...], tuple[str, ...]]] = []
    for m in re.finditer(r"(?i)\"\$\{?\w*uvx\w*\}?\"|\$\{?\w*uvx\w*\}?|[^\s;&|()]*\buvx\b", script):
        line_start = script.rfind("\n", 0, m.start()) + 1
        before = script[line_start : m.start()]
        if before.lstrip().startswith("#") or not _COMMAND_POSITION.search(before):
            continue
        try:
            words = _words(script, m.start())
        except ValueError as e:
            return Skip(f"test.sh does not parse: {e}")
        if not words or words[0].start != m.start() or not _is_uvx_exe(words[0].text, script):
            continue
        parsed = _parse_uvx(script, words)
        if isinstance(parsed, str):
            return Skip(parsed)
        python, withs, index, k = parsed
        calls.append((words[0].start, words[k].end, python, tuple(withs), tuple(index)))
    if not calls:
        return Skip("test.sh runs no uvx pytest call")
    requests = {c[2:] for c in calls}
    if len(requests) != 1:
        return Skip("test.sh's uvx calls ask for different environments")
    installers = set(_INSTALLER_RE.findall(script))
    if len(installers) != 1:
        return Skip(
            "test.sh pins no uv version" if not installers else "test.sh pins several uv versions"
        )
    uv_version = installers.pop()
    python, withs, index = next(iter(requests))
    env_python = _assignments(script, "UV_PYTHON")
    if python is None and len(env_python) == 1:
        python = _value(env_python[0], script)
    if python is None:
        return Skip("test.sh names no Python, so uv's choice depends on the image")
    m = _PY_REQ_RE.match(python)
    if not m:
        return Skip(f"Python request {python!r} is not a CPython version")
    if tuple(int(x) for x in m.group(1).split(".")[:2]) < (3, 11):
        return Skip(f"Python {python} predates -P")
    out = script
    uvx_text = []
    for start, end, *_ in sorted(calls, reverse=True):
        uvx_text.append(script[start:end])
        out = out[:start] + PYTEST_CALL + out[end:]

    # Drop the bootstrap: whole top-level statements made only of it. A bare
    # `apt-get update` goes too, unless an apt install stays behind it.
    out = _PATH_UNSET_RE.sub(lambda m: m.group(1) + _UNSET_PYTEST, out)
    try:
        stripped, removed = _strip_bootstrap(out, drop_update=True)
        if _APT_INSTALL_RE.search(_code_text(stripped)):
            stripped, removed = _strip_bootstrap(out, drop_update=False)
    except ValueError as e:
        return Skip(f"test.sh does not parse: {e}")
    out = stripped
    for line in out.splitlines():
        if _code(line) and _UV_TRACE_RE.search(line):
            return Skip(f"test.sh line not recognised as uv bootstrap: {line.strip()[:120]}")
    if any(_CURL_APT_RE.search(x) for x in removed):
        used = re.search(r"\bcurl\b", "\n".join(_code(x) for x in out.splitlines())) or re.search(
            r"\bcurl\b", tests_text
        )
        if used and not image_has_curl:
            return Skip("the tests use curl, which only test.sh's uv bootstrap installs")
    requirements = ("pytest", *withs)
    return Plan(
        request=Request(
            uv_version=uv_version, python=m.group(1), requirements=requirements, index_args=index
        ),
        test_sh=out,
        uvx_calls=list(reversed(uvx_text)),
        residual_network=[x.strip() for x in _code_text(out).splitlines() if _NETWORK_RE.search(x)],
    )


_SHARED_PY = (f"{SHARED_VENV}/bin/python", f"{SHARED_VENV}/bin/python3")
# `"$PYTHON" -m pytest` (or the venv's python named directly) at the start of a line.
# The corpus's hardened form of it: pytest run as __main__ through runpy after
# the sys.path prefix, which is what -P plus the copy's fall-through .pth do.
_RUNPY_PYTEST = (
    r"-c\s+'(?:%s)?import runpy; sys\.argv\[0\]=\"pytest\"; "
    r"runpy\.run_module\(\"pytest\", run_name=\"__main__\", alter_sys=True\)'"
) % _SYS_PATH_PREFIX
_SHARED_CALL_RE = re.compile(
    r'(?m)^(\s*)("\$\{?PYTHON\}?"|\$\{?PYTHON\}?|%s)\s+(?:-m\s+pytest\b|%s)'
    % ("|".join(re.escape(x) + r"\b" for x in _SHARED_PY), _RUNPY_PYTEST)
)
_ANY_PYTEST_RUN_RE = re.compile(r"(?m)^\s*[^#\n]*(?:-m\s+pytest\b|run_module\(\s*[\"']pytest[\"'])")


def rewrite_shared_test_sh(script: str, tests_text: str = "") -> Plan | Skip:
    """``script`` grading with the image's /opt/verifier (``PYTHON`` set to
    its python, with python3/python only as fallbacks for an image without
    it), rewritten to grade with the baked copy of that venv."""
    if _TESTS_RUN_UV_RE.search(tests_text):
        return Skip("the tests run uv themselves")
    code = _code_text(script)
    if _UV_TRACE_RE.search(code):
        return Skip(f"test.sh runs uv beside {SHARED_VENV}")
    calls = _SHARED_CALL_RE.findall(code)
    if not calls:
        return Skip(f"test.sh runs no pytest call on {SHARED_VENV}")
    if any("PYTHON" in exe for _, exe in calls):
        vals = [v.strip().strip("\"'") for v in _assignments(script, "PYTHON")]
        if not vals or vals[0] not in _SHARED_PY or any(v not in ("python3", "python") for v in vals[1:]):
            return Skip(f"test.sh's PYTHON is not {SHARED_VENV}'s python first: {vals}")
    if len(_ANY_PYTEST_RUN_RE.findall(script)) != len(calls):
        return Skip("test.sh runs pytest another way too")
    out = _SHARED_CALL_RE.sub(lambda m: m.group(1) + SHARED_PYTEST_CALL, script)
    for py in _SHARED_PY:
        out = re.sub(re.escape(py) + r"\b", PYTHON, out)
    if SHARED_VENV + "/" in _code_text(out):
        line = next(x for x in out.splitlines() if SHARED_VENV + "/" in _code(x))
        return Skip(f"test.sh line names {SHARED_VENV} another way: {line.strip()[:120]}")
    return Plan(
        request=None,
        test_sh=out,
        uvx_calls=[],
        residual_network=[x.strip() for x in _code_text(out).splitlines() if _NETWORK_RE.search(x)],
        mode="shared",
    )


# --------------------------------------------------------------------------
# Dockerfile
# --------------------------------------------------------------------------


def _final_stage(dockerfile: str) -> str:
    joined = re.sub(r"\\\n", " ", dockerfile)
    stages = re.split(r"(?im)^\s*FROM\s", joined)
    return stages[-1]


def image_has_curl(dockerfile: str) -> bool:
    """The final stage installs curl, or runs it (so it is there)."""
    return any(
        re.match(r"\s*RUN\b", line, re.I) and re.search(r"\bcurl\b", line)
        for line in _final_stage(dockerfile).splitlines()
    )


def _final_user(dockerfile: str) -> str:
    user = ""
    for line in dockerfile.splitlines():
        words = line.strip().split()
        if words and words[0].upper() == "FROM":
            user = ""
        elif len(words) >= 2 and words[0].upper() == "USER":
            user = words[1]
    return user


def dockerfile_lines(req: Request | None, final_user: str = "") -> list[str]:
    """The steps appended to the task's Dockerfile; ``req`` None is shared mode."""
    ctx = [f"{CONTEXT_DIR}/{TREE_SCRIPT_NAME}", f"{CONTEXT_DIR}/{BUILD_SCRIPT_NAME}"]
    pinned: list[str] = []
    if req is None:
        args = ["shared"]
    else:
        ctx.insert(0, f"{CONTEXT_DIR}/{LOCK_NAME}")
        args = ["uvx", req.python, *req.resolver_args()]
        pinned = [f"COPY --from=ghcr.io/astral-sh/uv:{req.uv_version} /uv {BUILD_DIR}/uv-pinned"]
    lines = [
        MARKER,
        "# Grading interpreter and test packages, installed here once; test.sh runs",
        f"# {PYTHON}. Not on PATH, owned by root; {TREE_SHA256} is its hash.",
    ]
    if final_user not in ("", "root", "0"):
        lines.append("USER root")
    lines += [
        f"COPY --from=ghcr.io/astral-sh/uv:{BUILD_UV} /uv {BUILD_DIR}/uv",
        *pinned,
        f"COPY {' '.join(ctx)} {BUILD_DIR}/",
        f"RUN sh {BUILD_DIR}/{BUILD_SCRIPT_NAME} {shlex.join(args)}",
    ]
    if final_user not in ("", "root", "0"):
        lines.append(f"USER {final_user}")
    return lines


# EVOLVE_VERIFIER_BAKE_NO_FALLTHROUGH=1 (default off): shared mode copies /opt/verifier but its
# fall-through .pth appends only the workspace, not the solver's live /opt/verifier site-packages,
# so nothing the solver installs there afterwards can reach the grading interpreter. Off, BUILD_SH
# (and its recorded sha256) is byte-identical to before. Three rows still import from the live
# /opt/verifier (model-training_20260615_143956_004, model-training_20260617_104707_001,
# optimization_20260617_051646_001); they move to repair in the next data release, after which the
# next run's launcher can turn this on. The code default stays off.
NO_FALLTHROUGH_ENV = "EVOLVE_VERIFIER_BAKE_NO_FALLTHROUGH"
_FALLTHROUGH_LIVE = 'sys.path.append(os.getcwd()); sys.path.append("%s")\\n\' "$src_site"'
_FALLTHROUGH_CWD = "sys.path.append(os.getcwd())\\n'"
assert BUILD_SH.count(_FALLTHROUGH_LIVE) == 1
BUILD_SH_NO_FALLTHROUGH = BUILD_SH.replace(_FALLTHROUGH_LIVE, _FALLTHROUGH_CWD)


def no_fallthrough() -> bool:
    return os.environ.get(NO_FALLTHROUGH_ENV, "0") == "1"


def build_script(req: "Request | None") -> str:
    """The build.sh for this bake: the no-fallthrough variant only for shared mode with the flag on."""
    return BUILD_SH_NO_FALLTHROUGH if req is None and no_fallthrough() else BUILD_SH

# --------------------------------------------------------------------------
# Resolution
# --------------------------------------------------------------------------


def lock_input(req: Request) -> str:
    return "".join(f"{r}\n" for r in req.requirements)


def uv_lock(req: Request, *, uv: str = "uv", timeout: int = 600) -> str:
    """Resolve ``req`` once with the uv version test.sh pins, for CPython
    ``req.python`` on linux x86_64, with every file's hash. Network."""
    with tempfile.TemporaryDirectory(prefix="verifier-bake-") as tmp:
        src = Path(tmp) / "requirements.in"
        src.write_text(lock_input(req))
        cmd = [
            uv, "tool", "run", f"uv@{req.uv_version}", "pip", "compile",
            "--no-config", "--quiet", "--generate-hashes",
            "--python-version", req.python,
            "--python-platform", LOCK_PLATFORM,
            *req.resolver_args(),
            "--custom-compile-command", "verifier_bake (see manifest.json)",
            src.name,  # relative, so the lock's "via -r" lines name no temp dir
        ]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=tmp)
        if r.returncode != 0:
            raise RuntimeError(f"uv pip compile failed: {r.stderr.strip()[-2000:]}")
        return r.stdout


def lock_versions(lock: str) -> dict[str, str]:
    """{normalized name: version} of a compiled lock."""
    out = {}
    for m in re.finditer(r"(?m)^([A-Za-z0-9][A-Za-z0-9._-]*)==([^\s;\\]+)", lock):
        out[re.sub(r"[-_.]+", "-", m.group(1)).lower()] = m.group(2)
    return out


# --------------------------------------------------------------------------
# The package
# --------------------------------------------------------------------------


def _read(p: Path) -> str | None:
    try:
        return p.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None


def plan(package: Path) -> Plan | Skip | Bake:
    """Parse the package: a Plan to bake, a Skip with its reason, or a Bake
    with status ``already_baked``. Reads files only."""
    package = Path(package)
    dockerfile = _read(package / "environment" / "Dockerfile")
    test_sh = _read(package / "tests" / "test.sh")
    if dockerfile is None or test_sh is None:
        return Skip("package has no environment/Dockerfile or tests/test.sh")
    manifest = package / "environment" / CONTEXT_DIR / MANIFEST_NAME
    markers = set(_ANY_MARKER_RE.findall(dockerfile))
    if markers - {str(BAKE_VERSION)}:
        return Skip("the package was baked by an older verifier_bake; bake its original")
    if markers:
        if manifest.is_file() and test_sh_is_baked(test_sh):
            return Bake("already_baked", "the package is baked")
        return Skip("the package carries a bake step but not its manifest or test.sh")
    if VENV in dockerfile:
        return Skip(f"the image already has {VENV}")
    if (package / "environment" / CONTEXT_DIR).exists():
        return Skip(f"environment/{CONTEXT_DIR} already exists")
    tests_text = "\n".join(
        t
        for p in sorted((package / "tests").rglob("*"))
        if p.is_file() and p.name != "test.sh" and (t := _read(p)) is not None
    )
    if SHARED_VENV in dockerfile or "tb2-verifier-base" in dockerfile:
        return rewrite_shared_test_sh(test_sh, tests_text)
    return rewrite_test_sh(test_sh, tests_text, image_has_curl=image_has_curl(dockerfile))


def test_sh_is_baked(test_sh: str) -> bool:
    code = _code_text(test_sh)
    return (
        SHARED_PYTEST_CALL in test_sh  # also inside PYTEST_CALL
        and not _UV_TRACE_RE.search(code)
        and SHARED_VENV + "/" not in code
    )


def bake(package: Path, *, lock: Callable[[Request], str] = uv_lock) -> Bake:
    """The files that bake ``package``'s verifier into its image, or why not.
    Writes nothing; ``write`` does."""
    p = plan(package)
    if isinstance(p, Bake):
        return p
    if isinstance(p, Skip):
        return Bake("skipped", p.reason)
    req = p.request
    ctx = f"environment/{CONTEXT_DIR}"
    script = build_script(req)
    files = {f"{ctx}/{TREE_SCRIPT_NAME}": TREE_MANIFEST_PY, f"{ctx}/{BUILD_SCRIPT_NAME}": script}
    if req is None:  # shared: the packages are /opt/verifier's, read at build time
        recipe = {
            "python_request": None,
            "requirements": None,
            "copied_from": SHARED_VENV,
            "pytest_call": SHARED_PYTEST_CALL,
        }
    else:
        try:
            lock_text = lock(req)
        except Exception as e:  # noqa: BLE001 -- recorded as the reason, row left as is
            return Bake("skipped", f"resolution failed: {type(e).__name__}: {e}")
        versions = lock_versions(lock_text)
        for name in ("pytest",) + tuple(
            re.split(r"[\[<>=!~ ;]", r, maxsplit=1)[0] for r in req.requirements[1:]
        ):
            if re.sub(r"[-_.]+", "-", name).lower() not in versions:
                return Bake("skipped", f"lock lacks {name}")
        files[f"{ctx}/{LOCK_NAME}"] = lock_text
        recipe = {
            "uv": req.uv_version,
            "python_request": req.python,
            "requirements": list(req.requirements),
            "lock_platform": LOCK_PLATFORM,
            "lock_sha256": hashlib.sha256(lock_text.encode()).hexdigest(),
            "versions": versions,
            "pytest_call": PYTEST_CALL,
        }
    dockerfile = (Path(package) / "environment" / "Dockerfile").read_text()
    new_dockerfile = (
        dockerfile.rstrip("\n")
        + "\n\n"
        + "\n".join(dockerfile_lines(req, _final_user(dockerfile)))
        + "\n"
    )
    original_test_sh = (Path(package) / "tests" / "test.sh").read_text()
    manifest = {
        "bake_version": BAKE_VERSION,
        "mode": p.mode,
        # The CPython version is decided at build time (build.sh): the image's
        # patch that satisfies python_request, else the request; shared mode,
        # /opt/verifier's.
        "build_uv": BUILD_UV,
        **recipe,
        "venv": VENV,
        "tree_manifest": TREE_MANIFEST,
        "tree_sha256": TREE_SHA256,
        "tree_script_sha256": hashlib.sha256(TREE_MANIFEST_PY.encode()).hexdigest(),
        "build_script_sha256": hashlib.sha256(script.encode()).hexdigest(),
        **({"fallthrough_live_site": False} if script is BUILD_SH_NO_FALLTHROUGH else {}),
        "original_test_sh_sha256": hashlib.sha256(original_test_sh.encode()).hexdigest(),
        "original_uvx": p.uvx_calls,
        "residual_network": p.residual_network,
    }
    files["environment/Dockerfile"] = new_dockerfile
    files["tests/test.sh"] = p.test_sh
    files[f"{ctx}/{MANIFEST_NAME}"] = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    return Bake("baked", files=files, manifest=manifest)


def write(package: Path, result: Bake) -> None:
    for rel, text in result.files.items():
        path = Path(package) / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        mode = path.stat().st_mode if path.exists() else None
        path.write_text(text, encoding="utf-8")
        if mode is not None:
            path.chmod(mode)


def package_manifest(package: Path) -> dict | None:
    """The bake manifest a baked package carries, for its row."""
    text = _read(Path(package) / "environment" / CONTEXT_DIR / MANIFEST_NAME)
    return json.loads(text) if text else None
