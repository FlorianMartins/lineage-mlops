"""Run pip-audit over a lock file, including PyTorch CPU builds.

PyTorch CPU wheels carry a local version tag (``2.14.1+cpu``) that does not exist on
PyPI, so pip-audit cannot look them up and ``--strict`` fails. Advisories are filed
against the upstream version, so this script audits ``torch==2.14.1`` instead: the
same code, the same vulnerabilities. Every other line is passed through unchanged.

Usage: ``python scripts/audit_deps.py requirements/ml.txt``
"""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from pathlib import Path

PIN = re.compile(r"^([A-Za-z0-9_.-]+)==([^\s;\\]+)")

# Advisories accepted for now, each with its reason. An entry is removed as soon as a fixed
# release exists: the list is for "nothing to upgrade to", never for "not today".
ACCEPTED = {
    # Pillow, ImageMath integer division/modulo can raise a hardware exception (a crash, on
    # an expression the caller writes). No fixed release as of 2026-12-28 (13.0.0 is the
    # last affected and the latest); Pillow is only pulled in by matplotlib, for MLflow's
    # plots, and this project never calls ImageMath.
    "GHSA-rr9w-vmjp-9cg9": "pillow: no fixed release yet (checked 2026-12-28)",
}


def main() -> int:
    """Audit the lock file given as the first argument."""
    lock = Path(sys.argv[1])
    pins = []
    for line in lock.read_text(encoding="utf-8").splitlines():
        match = PIN.match(line)
        if match:
            name, version = match.groups()
            pins.append(f"{name}=={version.split('+', 1)[0]}")
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as handle:
        handle.write("\n".join(pins) + "\n")
        flat = handle.name
    print(f"auditing {len(pins)} pinned packages from {lock}")
    for advisory, reason in ACCEPTED.items():
        print(f"accepted advisory {advisory}: {reason}")
    return subprocess.call(
        [
            "pip-audit",
            "--strict",
            "--progress-spinner",
            "off",
            "--disable-pip",
            "--no-deps",
            *(arg for advisory in ACCEPTED for arg in ("--ignore-vuln", advisory)),
            "-r",
            flat,
        ]
    )


if __name__ == "__main__":
    sys.exit(main())
