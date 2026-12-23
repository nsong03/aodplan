"""Tests use a fresh kernel cache unless AODPLAN_KERNEL_DIR says otherwise, so results
never depend on what is in ~/.cache/aodplan."""

import os

os.environ.setdefault("AODPLAN_KERNEL_DIR", "")
