# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Contract tests for the seams in docs/INTERFACES.md that have several implementations. Each
implementation in the tree gets the same assertions.

- Sandbox (``harness.sandbox.base``):
  - The two backends, ``DaytonaSandbox`` and ``DaytonaComposeSandbox``, implement the whole
    Protocol.
  - The three views are driven over a recording sandbox: ``tmax.harbor_env.AgentUserSandbox``,
    the tmax rollouter's ``_RootSandbox``, and ``evolve/daytona_revalidate.py``'s ``_Root``.
    Each hands on every argument the Protocol allows.
    The evolve view passes nothing else through, by design (it wraps a sandbox for one probe),
    so the data members are checked on the other two; and it predates the Protocol, so its
    signature is pinned as it is rather than held to it.
- GenerateFn (``harness.generation``): four implementations take the Protocol's arguments, with
  the same kinds and the same defaults.
  - The TorchTitan controller's router closure.
  - The rollout worker's router closure.
  - The tmax student-try controller's wrapper around the controller's.
  - Tinker's ``TinkerGenerateFn``.
  They are read from the source, so no GPU stack or Tinker SDK is needed.
- AgentFn (``harness.agents.spec``): every agent harness in ``harness/agents`` registers, and
  each is an async function of one task. Surveyed in a fresh interpreter, because the registry
  is a process-wide dict and this one must hold what the harness itself put there.

What each implementation does is tested beside it. These tests pin the shape they all share.
``_RootSandbox`` needs ``renderers`` (through the rollouter) and the evolve views need the
Daytona SDK, so those cases skip where those are missing, as in the CPU CI job.
"""

import ast
import asyncio
import importlib
import inspect
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

# harness/sandbox/__init__ imports the sandbox bridge, which imports aiohttp: without it this
# module cannot be imported at all, so the skip belongs here rather than inside a test.
pytest.importorskip("aiohttp")

from harness.generation import GenerateFn  # noqa: E402
from harness.sandbox.base import Sandbox, SandboxIssueTracker  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
P = inspect.Parameter
NO_DEFAULT = object()
AGENT_PACKAGES = ("backbone", "harness", "tmax", "evolve")


def _default(value):
    """A default comparable between a signature and a syntax tree."""
    if value is P.empty or value is None:
        return NO_DEFAULT if value is P.empty else None
    return value if isinstance(value, (bool, int, float, str, bytes)) else "<expr>"


def _shape(fn) -> list[tuple[str, object, object]]:
    """(name, kind, default) for each parameter but ``self``."""
    return [
        (p.name, p.kind, _default(p.default))
        for p in inspect.signature(fn).parameters.values()
        if p.name != "self"
    ]


def _accepts(proto_fn, impl_fn) -> None:
    """``impl_fn`` takes every call ``proto_fn`` allows, and answers it the same way."""
    assert inspect.iscoroutinefunction(impl_fn) == inspect.iscoroutinefunction(proto_fn)
    proto = _shape(proto_fn)
    impl = {name: (kind, default) for name, kind, default in _shape(impl_fn)}
    var_keyword = any(kind is P.VAR_KEYWORD for kind, _ in impl.values())
    positional_kinds = (P.POSITIONAL_ONLY, P.POSITIONAL_OR_KEYWORD)
    proto_positional = [name for name, kind, _ in proto if kind in positional_kinds]
    impl_positional = [
        name for name, (kind, _) in impl.items() if kind in positional_kinds
    ]
    # Positional arguments arrive by position: the implementation's come first, in this order.
    assert impl_positional[: len(proto_positional)] == proto_positional
    for name, kind, default in proto:
        if kind is not P.KEYWORD_ONLY:
            continue
        if name in impl:
            impl_kind, impl_default = impl[name]
            assert impl_kind in (P.KEYWORD_ONLY, P.POSITIONAL_OR_KEYWORD), name
            assert impl_default is not NO_DEFAULT or default is NO_DEFAULT, name
            if default is not NO_DEFAULT and impl_default is not NO_DEFAULT:
                assert impl_default == default, name
        else:
            assert var_keyword, name
    for name, (kind, default) in impl.items():
        if name in {n for n, _, _ in proto} or kind in (
            P.VAR_POSITIONAL,
            P.VAR_KEYWORD,
        ):
            continue
        # An extra parameter must be optional, so the Protocol's own calls still work.
        assert (
            default is not NO_DEFAULT
            or name in impl_positional[: len(proto_positional)]
        ), name


# --- Sandbox ---------------------------------------------------------------

SANDBOX_METHODS = ("__aenter__", "__aexit__", "exec", "write_file", "read_file")
SANDBOX_DATA = ("sandbox_id", "allocated_disk_gb", "issue_tracker")
VIEW_METHODS = ("exec", "write_file", "read_file")


def _assigned(cls) -> set[str]:
    """Attributes the class really sets on itself, or defines as properties: assignments in its
    own methods to that method's first parameter, plus its properties. An annotation without a
    value, or an assignment inside a nested class, sets nothing."""
    body = ast.parse(inspect.getsource(cls)).body[0].body
    names = set()
    for method in body:
        if not isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        args = method.args.posonlyargs + method.args.args
        if not args:
            continue
        this = args[0].arg
        for node in ast.walk(method):
            if isinstance(node, ast.Assign):
                targets = node.targets
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                targets = [node.target]
            else:
                continue
            names |= {
                t.attr
                for t in targets
                if isinstance(t, ast.Attribute)
                and isinstance(t.value, ast.Name)
                and t.value.id == this
            }
    return names | {
        name for name, value in vars(cls).items() if isinstance(value, property)
    }


@pytest.mark.parametrize(
    "module, name",
    [
        ("harness.sandbox.daytona", "DaytonaSandbox"),
        ("harness.sandbox.compose", "DaytonaComposeSandbox"),
    ],
)
def test_a_backend_implements_the_whole_sandbox_protocol(module, name):
    cls = getattr(importlib.import_module(module), name)
    for method in SANDBOX_METHODS:
        assert method in vars(cls), method
        _accepts(getattr(Sandbox, method), vars(cls)[method])
    assert set(SANDBOX_DATA) <= _assigned(cls)


class _Recording:
    """A sandbox that records every call and answers it from memory."""

    def __init__(self):
        self.sandbox_id = "sb-1"
        self.allocated_disk_gb = 10
        self.issue_tracker = SandboxIssueTracker()
        self.calls = []
        self.files = {}

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return None

    async def exec(self, cmd, *, user="root", env=None, timeout=120, check=False):
        self.calls.append(("exec", cmd, user, env, timeout, check))
        return (0, f"ran {cmd}", "")

    async def write_file(self, sandbox_path, content, *, user="root"):
        self.calls.append(("write_file", sandbox_path, user))
        self.files[sandbox_path] = content

    async def read_file(self, sandbox_path, *, user="root"):
        self.calls.append(("read_file", sandbox_path, user))
        return self.files[sandbox_path]


def _agent_user_view(inner, monkeypatch):
    from tmax.harbor_env import AgentUserSandbox

    return AgentUserSandbox(inner, "agent", "/home/agent")


def _root_view(inner, monkeypatch):
    pytest.importorskip("renderers")
    pytest.importorskip("torchtitan")
    from backbone.torchtitan.tmax.rollouter import _RootSandbox

    return _RootSandbox(inner)


def _probe_view(module: str):
    def make(inner, monkeypatch):
        pytest.importorskip("daytona")
        # The evolve scripts import their siblings flat.
        monkeypatch.syspath_prepend(str(REPO / "evolve"))
        return importlib.import_module(module)._Root(inner)

    return make


VIEWS = {
    "AgentUserSandbox": (_agent_user_view, True),
    "_RootSandbox": (_root_view, True),
    "daytona_revalidate._Root": (_probe_view("evolve.daytona_revalidate"), False),
}
# The evolve probe view predates the Protocol and names the path parameter its own way.
# Every caller passes the path positionally and a timeout explicitly,
# and daytona_revalidate.py is hashed into the sandbox reuse digest, so this is pinned as it
# is: the test still drives it, and notices if it drifts further.
PROBE_SIGNATURES = {
    "daytona_revalidate._Root": {
        "exec": "(self, cmd, *, check=False, **kw)",
        "write_file": "(self, dest, content, **kw)",
        "read_file": "(self, path, **kw)",
    },
}


@pytest.mark.parametrize("name", sorted(VIEWS))
def test_a_view_hands_every_call_the_protocol_allows_to_the_sandbox_beneath(
    name, monkeypatch
):
    make_view, passes_data_through = VIEWS[name]
    inner = _Recording()
    assert isinstance(inner, Sandbox)
    view = make_view(inner, monkeypatch)
    for method in VIEW_METHODS:
        impl = getattr(type(view), method)
        if name in PROBE_SIGNATURES:
            assert (
                str(inspect.signature(impl)) == PROBE_SIGNATURES[name][method]
            ), method
        else:
            _accepts(getattr(Sandbox, method), impl)

    async def use():
        result = await view.exec(
            "true", user="root", env={"A": "1"}, timeout=7, check=True
        )
        await view.write_file("/x", "hi", user="root")
        return result, await view.read_file("/x", user="root")

    result, read = asyncio.run(use())
    assert result == (0, "ran true", "") and read == "hi"
    (kind, cmd, _user, env, timeout, check), *_ = inner.calls
    assert (kind, cmd, env["A"], timeout, check) == ("exec", "true", "1", 7, True)
    assert [call[0] for call in inner.calls] == ["exec", "write_file", "read_file"]
    if passes_data_through:
        assert (view.sandbox_id, view.allocated_disk_gb) == ("sb-1", 10)
        assert view.issue_tracker is inner.issue_tracker


# --- GenerateFn ------------------------------------------------------------


def _source_shape(
    path: str, *names: str
) -> tuple[bool, list[tuple[str, object, object]]]:
    """(async, shape) of the function reached by descending through the named classes and
    functions, the last name being the function itself."""
    node = ast.parse((REPO / path).read_text(encoding="utf-8"))
    for name in names:
        node = next(
            n
            for n in ast.walk(node)
            if n is not node
            and isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
            and n.name == name
        )
    args = node.args
    positional = args.posonlyargs + args.args
    defaults = [None] * (len(positional) - len(args.defaults)) + list(args.defaults)
    shape = [
        (
            a.arg,
            P.POSITIONAL_ONLY if a in args.posonlyargs else P.POSITIONAL_OR_KEYWORD,
            _node(d),
        )
        for a, d in zip(positional, defaults)
        if a.arg != "self"
    ]
    shape += [
        (a.arg, P.KEYWORD_ONLY, _node(d))
        for a, d in zip(args.kwonlyargs, args.kw_defaults)
    ]
    if args.vararg:
        shape.append((args.vararg.arg, P.VAR_POSITIONAL, NO_DEFAULT))
    if args.kwarg:
        shape.append((args.kwarg.arg, P.VAR_KEYWORD, NO_DEFAULT))
    return isinstance(node, ast.AsyncFunctionDef), shape


def _node(default) -> object:
    if default is None:
        return NO_DEFAULT
    try:
        return _default(ast.literal_eval(default))
    except ValueError:
        return "<expr>"


@pytest.mark.parametrize(
    "path, names",
    [
        ("backbone/torchtitan/rl/controller.py", ("_make_generate_fn", "generate")),
        (
            "backbone/torchtitan/rl/actors/rollout_worker.py",
            ("_make_generate_fn", "generate"),
        ),
        (
            "backbone/torchtitan/tmax/student_try_controller.py",
            ("_evaluate_student_try", "generate"),
        ),
        ("backbone/tinker/generate.py", ("TinkerGenerateFn", "__call__")),
    ],
    ids=["controller", "rollout_worker", "student_try", "tinker"],
)
def test_a_generate_fn_takes_the_protocols_arguments(path, names):
    is_async, shape = _source_shape(path, *names)
    assert is_async
    assert shape == _shape(GenerateFn.__call__)


# --- AgentFn ---------------------------------------------------------------

_SURVEY = """
import importlib, inspect, json, pkgutil, sys
import harness.agents
from harness.agents.spec import get_agent, registered_agents

skipped = {}
for info in pkgutil.iter_modules(harness.agents.__path__):
    name = "harness.agents." + info.name
    try:
        importlib.import_module(name)
    except ModuleNotFoundError as exc:
        skipped[name] = (exc.name or "").split(".")[0]
agents = {}
for name in registered_agents():
    fn = get_agent(name)
    call = fn if inspect.isfunction(fn) else getattr(type(fn), "__call__", fn)
    agents[name] = {
        "module": getattr(fn, "__module__", ""),
        "is_async": inspect.iscoroutinefunction(call),
        "required": [
            p.kind.name
            for p in inspect.signature(fn).parameters.values()
            if p.default is inspect.Parameter.empty
            and p.kind.name not in ("VAR_POSITIONAL", "VAR_KEYWORD")
        ],
    }
print(json.dumps({"agents": agents, "skipped": skipped}))
"""


def _survey() -> dict:
    env = dict(os.environ)
    inherited = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
    env["PYTHONPATH"] = os.pathsep.join([str(REPO), *inherited])
    env["CUDA_VISIBLE_DEVICES"] = ""
    result = subprocess.run(
        [sys.executable, "-c", _SURVEY],
        capture_output=True,
        text=True,
        env=env,
        timeout=600,
        cwd=REPO,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    return json.loads(result.stdout.strip().splitlines()[-1])


def test_every_agent_harness_registers_an_async_function_of_one_task():
    registers = {
        f"harness.agents.{path.stem}"
        for path in sorted((REPO / "harness/agents").glob("*.py"))
        if "register_agent(" in path.read_text(encoding="utf-8")
        or "register_installed_agent(" in path.read_text(encoding="utf-8")
    }
    assert registers
    report = _survey()
    if report["skipped"]:
        # Not silently dropped: a harness whose own module cannot be imported here registers
        # nothing, and this test cannot say anything about it.
        pytest.skip(
            f"agent modules whose third-party packages are missing: {report['skipped']}"
        )
    agents = report["agents"]
    assert {
        "claude_code",
        "claude_code_terminal",
        "host_loop",
        "miniswe",
        "openhands",
        "terminus",
    } <= set(agents)
    for name, agent in agents.items():
        assert agent["module"].startswith("harness.agents."), (name, agent["module"])
        assert agent["is_async"], name
        assert agent["required"] in (["POSITIONAL_ONLY"], ["POSITIONAL_OR_KEYWORD"]), (
            name,
            agent,
        )
