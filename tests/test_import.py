"""Smoke test: the package imports and has a module docstring."""

import archive_assistant


def test_package_imports_with_docstring() -> None:
    assert archive_assistant.__doc__, "package should explain itself in a docstring"
