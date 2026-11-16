"""Pickled research caches (#134): every cache read and write goes through here.

The old notebook pickled from ``__main__``: a class it defined there is stored as
``__main__.<name>``. ``load_pickle`` reads such a name from the shared module that
defines it now.
"""

import os
import pickle
from pathlib import Path
from typing import Any

# class name pickled from the notebook's __main__ -> the module that defines it now;
# a later move adds its own classes here
MAIN_MODULES: dict[str, str] = {
    "ShortTables": "research.shared.short_window",
}


class MainRemappingUnpickler(pickle.Unpickler):
    """An Unpickler that finds the notebook's ``__main__`` classes in MAIN_MODULES."""

    def find_class(self, module: str, name: str) -> Any:
        if module == "__main__" and name in MAIN_MODULES:
            module = MAIN_MODULES[name]
        return super().find_class(module, name)


def load_pickle(path: Path) -> object:
    """The object pickled at ``path``; only for the caches this code wrote (pickle
    runs code while it loads)."""
    with path.open("rb") as file:
        return MainRemappingUnpickler(file).load()


def save_pickle(obj: object, path: Path) -> None:
    """Pickle ``obj`` to ``path``; an interrupted write leaves no file there."""
    partial = path.with_name(path.name + ".part")
    partial.write_bytes(pickle.dumps(obj))
    os.replace(partial, path)
