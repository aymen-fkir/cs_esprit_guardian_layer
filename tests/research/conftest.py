import sys
from collections.abc import Iterator

import pytest

from guardian_layer.utils.helpers import find_project_root

# research/ is not an installed package: the repository root makes it importable
_root = find_project_root()
if _root is not None and str(_root) not in sys.path:
    sys.path.insert(0, str(_root))


@pytest.fixture(autouse=True)
def reset_settings_after_test() -> Iterator[None]:
    yield
    from research.shared.settings import reset_research_settings

    reset_research_settings()
