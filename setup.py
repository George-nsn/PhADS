from pathlib import Path

import setuptools


ROOT = Path(__file__).resolve().parent


def is_excluded(relative_path: Path) -> bool:
    lowered_parts = [part.lower() for part in relative_path.parts]
    if any("__pycache__" in part or "backup" in part for part in lowered_parts):
        return True
    return relative_path.suffix.lower() in {".pyc", ".pyo"}


def add_files(data_files, source_dir: Path, target_dir: str, pattern: str) -> None:
    if not source_dir.is_dir():
        return
    for path in sorted(source_dir.rglob(pattern)):
        if not path.is_file():
            continue
        relative = path.relative_to(source_dir)
        if is_excluded(relative):
            continue
        relative_parent = relative.parent.as_posix()
        destination = target_dir if relative_parent == "." else f"{target_dir}/{relative_parent}"
        data_files.setdefault(destination, []).append(path.relative_to(ROOT).as_posix())


def collect_data_files():
    data_files = {}
    add_files(data_files, ROOT / "scripts", "share/phads/scripts", "*.py")
    add_files(data_files, ROOT / "database", "share/phads/database", "*")
    return [(destination, sorted(files)) for destination, files in sorted(data_files.items())]


setuptools.setup(data_files=collect_data_files())
