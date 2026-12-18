"""Checks on public SDK docs, README, and skill.

1. genfleet-sdk is published on PyPI, so README, skill, and docs lead with
   `pip install genfleet-sdk` (not git URLs as the primary install).
2. Public docs stay on the open surface: no gateway, egress, platform sandbox
   internals, ADR references, or wrong brand casing ("GenFleet").
"""

import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parent.parent

LEAD_DOCS = [
    ROOT / "README.md",
    ROOT / "skills" / "genfleet-sdk" / "SKILL.md",
    ROOT / "docs" / "src" / "content" / "docs" / "index.mdx",
]

PUBLIC_DOCS = [
    ROOT / "README.md",
    *sorted((ROOT / "skills").rglob("*.md")),
    *sorted((ROOT / "docs" / "guides").glob("*.md")),
    *sorted((ROOT / "docs" / "src" / "content" / "docs").rglob("*.md")),
    *sorted((ROOT / "docs" / "src" / "content" / "docs").rglob("*.mdx")),
]

PYPI_INSTALL = re.compile(r'pip install\s+"?genfleet-sdk(?:\[[^\]]+\])?"?(?:\s|$|#)')
FORBIDDEN = re.compile(r"\b(?:gateway|egress|ADR-\d+)\b", re.IGNORECASE)
# Platform sandbox wording is forbidden; `not_in_sandbox` (public error code)
# and browser iframe `sandboxed` (in views.md) are allowed.
SANDBOX_WORD = re.compile(r"(?<![a-z_])sandbox(?![a-z_])", re.IGNORECASE)


def test_lead_docs_show_pypi_install():
    missing = [
        str(path.relative_to(ROOT))
        for path in LEAD_DOCS
        if not PYPI_INSTALL.search(path.read_text())
    ]
    assert not missing, "docs missing PyPI `pip install genfleet-sdk`:\n" + "\n".join(missing)


def test_public_docs_have_no_internal_wording_or_wrong_brand_casing():
    offenders = []
    for path in PUBLIC_DOCS:
        for lineno, line in enumerate(path.read_text().splitlines(), 1):
            if FORBIDDEN.search(line):
                offenders.append(f"{path.relative_to(ROOT)}:{lineno}: forbidden term: {line.strip()}")
            if SANDBOX_WORD.search(line):
                offenders.append(f"{path.relative_to(ROOT)}:{lineno}: sandbox wording: {line.strip()}")
            if "GenFleet" in line:
                offenders.append(f"{path.relative_to(ROOT)}:{lineno}: use 'Genfleet', not 'GenFleet': {line.strip()}")
    assert not offenders, "public docs hygiene violations:\n" + "\n".join(offenders)
