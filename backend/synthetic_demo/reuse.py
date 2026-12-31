"""Load the existing frame-based rule engine, tools and analyst in a private namespace.

The source files are executed unchanged. Their imports of the original schema, data source and
store are redirected to this demo's own modules, so no dataset configuration, local mapping or
stored output is imported or read. Overrides made here never affect the original modules.
"""

from __future__ import annotations

import builtins
import sys
import types
from pathlib import Path

from backend.synthetic_demo import schema

_PACKAGE = "backend.kios_sim"
_SOURCE_DIR = schema.PROJECT_ROOT / "backend" / "kios_sim"
_REUSED = ("geometry", "rules", "fixtures", "engine", "tools", "grounding", "analyst")
_modules: dict[str, types.ModuleType] = {}


def _no_store(path=None):
    raise schema.ValidationError("The synthetic demo has no database")


def _import(name, globals=None, locals=None, fromlist=(), level=0):
    if name == _PACKAGE and fromlist and all(n in _modules for n in fromlist):
        return types.SimpleNamespace(**{n: _modules[n] for n in fromlist})
    if name.startswith(_PACKAGE + "."):
        short = name.rsplit(".", 1)[1]
        if short not in _modules:
            raise ImportError(f"{name} is not available to the synthetic demo")
        return _modules[short]
    if name.startswith(("backend.kios", "backend.multiclass")):
        raise ImportError(f"{name} is not available to the synthetic demo")
    return builtins.__import__(name, globals, locals, fromlist, level)


def _load(short: str) -> types.ModuleType:
    path = Path(_SOURCE_DIR, f"{short}.py")
    mod = types.ModuleType(f"backend.synthetic_demo._reused_{short}")
    mod.__file__ = str(path)
    mod.__dict__["__builtins__"] = {**vars(builtins), "__import__": _import}
    sys.modules[mod.__name__] = mod  # dataclasses look their module up here
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), mod.__dict__)
    return mod


_store = types.ModuleType("backend.synthetic_demo._no_store")
_store.connect_readonly = _no_store
_modules.update(schema=schema, source=schema, store=_store)
for _name in _REUSED:
    _modules[_name] = _load(_name)

geometry, rules, fixtures, engine, tools, grounding, analyst = (_modules[n] for n in _REUSED)
REUSED_MODULES = _REUSED
