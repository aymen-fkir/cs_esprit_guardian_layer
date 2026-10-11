from pathlib import Path


def find_project_root(
    start: Path | None = None, markers: tuple[str, ...] = (".git", "pyproject.toml")
) -> Path | None:
    """The nearest folder, from ``start`` upwards, holding a marker; None if none does.

    ``start`` defaults to this file's folder, so the answer does not depend on the
    working directory or on how deep the caller sits in the package.
    """
    start = (start or Path(__file__).parent).resolve()
    for folder in (start, *start.parents):
        if any((folder / marker).exists() for marker in markers):
            return folder
    return None
