#!/usr/bin/env python3

"""
Entrypoint shim.

All application wiring lives in `agentlib.app`. This module remains as a stable
top-level executable for `./agent.py`.
"""

import _bootstrap

_bootstrap.ensure_runtime(__file__)

from agentlib.app import main


if __name__ == "__main__":
    main()

