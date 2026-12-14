"""Boolean environment variables of the pipeline (WALL_VERIFY, WALL_PUSH, WALL_NO_PUSH), read in one way.

`1`, `true`, `yes`, `on` are true; `0`, `false`, `no`, `off` and the empty string are false (case and surrounding
spaces ignored); an unset variable takes the default; any other value is an error, so that a typo never switches
a guard or a push silently.
"""
from __future__ import annotations

import os

TRUE = frozenset({"1", "true", "yes", "on"})
FALSE = frozenset({"0", "false", "no", "off", ""})


def env_flag(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    v = value.strip().lower()
    if v in TRUE:
        return True
    if v in FALSE:
        return False
    raise ValueError(f"environment variable {name}={value!r}: expected 1/true/yes/on or 0/false/no/off/empty")
