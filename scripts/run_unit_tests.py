# Copyright (c) 2026 exportAnything. All rights reserved.
# SPDX-License-Identifier: MIT

"""Run the unit suite with the ComfyUI host configured the way a server would.

Most test modules load the package the way a running ComfyUI instance loads
it, and that imports ``comfy.model_management``, which picks its torch device
while it is importing. A process on a CPU-only torch build needs the same
``--cpu`` decision an operator would type, taken before the first host import.
Discovery order decides which module gets there first, so the decision is
taken here, at the entry point CI uses. ``python -m unittest discover`` still
works on a machine with a GPU, and the test harness applies the same rule
when it happens to load first.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "tests"))
    from comfy_test_stubs import configure_comfy_host_device

    configure_comfy_host_device()
    tests = str(ROOT / "tests")
    suite = unittest.TestLoader().discover(
        start_dir=tests,
        pattern="test_*.py",
        top_level_dir=tests,
    )
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
