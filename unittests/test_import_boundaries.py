"""``src`` is the pricing and research library; ``app`` is the service.

The dependency must point one way only, so offline research never needs the web
application's settings, stores or HTTP stack.
"""

import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            modules.add(node.module)
    return modules


def test_src_never_imports_the_app():
    offenders = {
        str(path.relative_to(REPO_ROOT)): sorted(
            module
            for module in _imported_modules(path)
            if module == "app" or module.startswith("app.")
        )
        for path in (REPO_ROOT / "src").rglob("*.py")
    }
    assert {path: mods for path, mods in offenders.items() if mods} == {}


def test_services_read_the_environment_through_app_settings():
    """``app/settings.py`` is the one place to discover configuration."""
    offenders = []
    for path in (REPO_ROOT / "app").rglob("*.py"):
        relative = path.relative_to(REPO_ROOT).as_posix()
        # The Streamlit frontend is a separate process with one variable.
        if relative in {"app/settings.py", "app/ui/workspace.py"}:
            continue
        if "os.getenv(" in path.read_text(encoding="utf-8"):
            offenders.append(relative)
    assert offenders == []
