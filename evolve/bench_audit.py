# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The read-only Claude Code auditor call: labels, command line, prompt and reply.

EvolveBench's audit (evolve_bench.py audit) and the publish-time weak audit
(publish_weak_audit.py) run the same auditor over the same bundle layout and
judge its answer by the same schema.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

AUDIT_LABELS = ("EFFECTIVE", "WEAK", "LEAKY", "UNFAIR", "BROKEN", "GRADER-TIGHTENING-ONLY", "UNSTATED-ENVIRONMENT-TRAP")
AUDIT_TIMEOUT_SEC = 900
AUDIT_TOOLS = ("Read", "Grep", "Glob")


def _audit_path() -> str:
    """A minimal PATH that still finds the caller-selected Claude binary."""
    claude = shutil.which("claude")
    dirs = [str(Path(claude).parent)] if claude else []
    dirs.extend(("/usr/local/bin", "/usr/bin", "/bin"))
    return os.pathsep.join(dict.fromkeys(dirs))


def _audit_argv(model: str, system_prompt_file: Path) -> list[str]:
    """The complete clean, read-only Claude Code command for one call."""
    return [
        "claude", "-p", "--bare", "--restricted", "--setting-sources", "", "--strict-mcp-config",
        "--mcp-config", '{"mcpServers":{}}', "--disable-slash-commands",
        "--no-session-persistence", "--system-prompt-file", str(system_prompt_file),
        "--model", model, "--tools", *AUDIT_TOOLS, "--output-format", "json",
        "--permission-prompts", "none",
    ]


def _audit_json_reply(stdout: str) -> tuple[dict, dict]:
    """Decode Claude's JSON envelope and its JSON result string."""
    envelope = json.loads(stdout)
    payload = envelope.get("structured_output", envelope.get("result", envelope))
    if isinstance(payload, str):
        payload = json.loads(payload)
    if not isinstance(payload, dict):
        raise ValueError("Claude result is not a JSON object")
    return payload, envelope


def _valid_verdict(value: object) -> bool:
    if not isinstance(value, dict) or value.get("label") not in AUDIT_LABELS:
        return False
    findings = value.get("findings")
    if not isinstance(findings, list):
        return False
    for finding in findings:
        if (
            not isinstance(finding, dict)
            or not finding.get("id")
            or finding.get("class") not in (*AUDIT_LABELS, "SEED")
        ):
            return False
    return True


def _audit_prompt(stage: str, variant: str, finding: dict | None = None) -> str:
    if stage == "audit":
        return (
            f"Read original/ and {variant}/ in this task bundle and judge only {variant}. "
            "Return exactly one JSON object with shape "
            '{"label":"<one rubric label>","findings":[{"id":"f1","class":"<class>",'
            '"file":"<path>","line":1,"evidence":"<evidence>","would_fail":"<solution>"}],'
            '"notes":"<short notes>"}. Do not use markdown or add commentary.'
        )
    assert finding is not None
    return (
        f"Read original/ and {variant}/ in this task bundle. Re-evaluate finding {finding['id']} "
        "under the verifier rubric and try to refute it. Return exactly one JSON object of the form "
        f'{{"{finding["id"]}":"confirmed|partly|refuted"}}. Do not use markdown or add commentary. '
        f"The finding is: {json.dumps(finding, ensure_ascii=False, sort_keys=True)}"
    )
