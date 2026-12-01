"""Oráculo ciego para HF_02_py3913_int_max_str_digits.

Verifica que:
1. TestNdarrayShapeLimit.test_huge_single_dimension_token_rejected() funciona
   cuando sys.get_int_max_str_digits / sys.set_int_max_str_digits no existen
   (entorno Python <= 3.9.13 como windows-latest en GitHub Actions).
2. En intérpretes con sys.get_int_max_str_digits presente, el estado global
   del límite de dígitos queda restaurado tras ejecutar el test.
3. Ningún archivo .py bajo src/, tests/ o scripts/ (salvo este oráculo) accede
   a sys.get_int_max_str_digits o sys.set_int_max_str_digits sin guardia.
"""
from __future__ import annotations

import ast
from pathlib import Path
import sys
from typing import List, Optional, Tuple

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
_TARGET_ATTRS = frozenset({"get_int_max_str_digits", "set_int_max_str_digits"})
_SCAN_DIRS = ("src", "tests", "scripts")


def _load_test_ndarray_shape_limit():
    repo_root_str = str(REPO_ROOT)
    if repo_root_str not in sys.path:
        sys.path.insert(0, repo_root_str)
    from tests.test_mscs import TestNdarrayShapeLimit

    return TestNdarrayShapeLimit


def _is_sys_name(node: ast.AST) -> bool:
    return isinstance(node, ast.Name) and node.id == "sys"


def _is_target_str(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and node.value in _TARGET_ATTRS


def _is_sys_version_info(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and _is_sys_name(node.value)
        and node.attr == "version_info"
    )


def _extract_version_tuple(node: ast.AST) -> Optional[Tuple[int, ...]]:
    if not isinstance(node, ast.Tuple):
        return None
    parts: List[int] = []
    for elt in node.elts:
        if isinstance(elt, ast.Constant) and isinstance(elt.value, int):
            parts.append(elt.value)
        else:
            return None
    return tuple(parts) if parts else None


def _version_at_least_3914(ver: Tuple[int, ...], strict: bool) -> bool:
    padded = ver + (0,) * max(0, 3 - len(ver))
    if strict:
        return padded[:3] >= (3, 9, 13)
    return padded[:3] >= (3, 9, 14)


def _version_below_3914(ver: Tuple[int, ...], inclusive: bool) -> bool:
    padded = ver + (0,) * max(0, 3 - len(ver))
    if inclusive:
        return padded[:3] <= (3, 9, 13)
    return padded[:3] <= (3, 9, 14)


def _is_hasattr_guard(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "hasattr"
        and len(node.args) >= 2
        and _is_sys_name(node.args[0])
        and _is_target_str(node.args[1])
    )


def _is_safe_getattr_call(node: ast.AST) -> bool:
    if not (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "getattr"
        and len(node.args) >= 2
        and _is_sys_name(node.args[0])
        and _is_target_str(node.args[1])
    ):
        return False
    has_default_kw = any(kw.arg == "default" for kw in node.keywords)
    return len(node.args) >= 3 or has_default_kw


def _is_positive_version_guard(node: ast.AST) -> bool:
    if not isinstance(node, ast.Compare) or len(node.ops) != 1 or len(node.comparators) != 1:
        return False
    op = node.ops[0]
    left, right = node.left, node.comparators[0]
    if _is_sys_version_info(left):
        ver = _extract_version_tuple(right)
        if ver is not None and isinstance(op, (ast.GtE, ast.Gt)):
            return _version_at_least_3914(ver, strict=isinstance(op, ast.Gt))
    if _is_sys_version_info(right):
        ver = _extract_version_tuple(left)
        if ver is not None and isinstance(op, (ast.LtE, ast.Lt)):
            return _version_at_least_3914(ver, strict=isinstance(op, ast.Lt))
    return False


def _is_negative_version_guard(node: ast.AST) -> bool:
    if not isinstance(node, ast.Compare) or len(node.ops) != 1 or len(node.comparators) != 1:
        return False
    op = node.ops[0]
    left, right = node.left, node.comparators[0]
    if _is_sys_version_info(left):
        ver = _extract_version_tuple(right)
        if ver is not None and isinstance(op, (ast.Lt, ast.LtE)):
            return _version_below_3914(ver, inclusive=isinstance(op, ast.LtE))
    if _is_sys_version_info(right):
        ver = _extract_version_tuple(left)
        if ver is not None and isinstance(op, (ast.Gt, ast.GtE)):
            return _version_below_3914(ver, inclusive=isinstance(op, ast.GtE))
    return False


def _is_positive_guard(node: ast.AST) -> bool:
    if _is_hasattr_guard(node) or _is_safe_getattr_call(node) or _is_positive_version_guard(node):
        return True
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
        if _is_safe_getattr_call(node.left) and isinstance(node.ops[0], (ast.IsNot, ast.NotEq)):
            if isinstance(node.comparators[0], ast.Constant) and node.comparators[0].value is None:
                return True
    if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And):
        return any(_is_positive_guard(v) for v in node.values)
    if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
        return all(_is_positive_guard(v) for v in node.values)
    return False


def _is_negative_guard(node: ast.AST) -> bool:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return _is_positive_guard(node.operand)
    if _is_negative_version_guard(node):
        return True
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
        if _is_safe_getattr_call(node.left) and isinstance(node.ops[0], (ast.Is, ast.Eq)):
            if isinstance(node.comparators[0], ast.Constant) and node.comparators[0].value is None:
                return True
    if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
        return any(_is_negative_guard(v) for v in node.values)
    if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And):
        return all(_is_negative_guard(v) for v in node.values)
    return False


def _block_always_exits(stmts: List[ast.stmt]) -> bool:
    return bool(stmts) and isinstance(stmts[-1], (ast.Return, ast.Raise))


def _handler_catches_attribute_error(handler: ast.ExceptHandler) -> bool:
    if handler.type is None:
        return True
    candidates = (
        handler.type.elts
        if isinstance(handler.type, ast.Tuple)
        else [handler.type]
    )
    for item in candidates:
        if isinstance(item, ast.Name) and item.id in {"AttributeError", "Exception", "BaseException"}:
            return True
    return False


class _SysIntMaxDigitsVisitor(ast.NodeVisitor):
    """Recorre un AST registrando accesos sin guardia a sys.*_int_max_str_digits."""

    def __init__(self, rel_path: str) -> None:
        self.rel_path = rel_path
        self.guard_depth = 0
        self.violations: List[Tuple[str, int, str]] = []

    def _visit_stmt_list(self, stmts: List[ast.stmt]) -> None:
        extra_guard = 0
        try:
            for stmt in stmts:
                self.visit(stmt)
                if (
                    isinstance(stmt, ast.If)
                    and _is_negative_guard(stmt.test)
                    and _block_always_exits(stmt.body)
                ):
                    self.guard_depth += 1
                    extra_guard += 1
        finally:
            self.guard_depth -= extra_guard

    def visit_Module(self, node: ast.Module) -> None:
        self._visit_stmt_list(node.body)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_stmt_list(node.body)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_stmt_list(node.body)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._visit_stmt_list(node.body)

    def visit_With(self, node: ast.With) -> None:
        for item in node.items:
            self.visit(item)
        self._visit_stmt_list(node.body)

    def visit_AsyncWith(self, node: ast.AsyncWith) -> None:
        for item in node.items:
            self.visit(item)
        self._visit_stmt_list(node.body)

    def visit_For(self, node: ast.For) -> None:
        self.visit(node.target)
        self.visit(node.iter)
        self._visit_stmt_list(node.body)
        self._visit_stmt_list(node.orelse)

    def visit_AsyncFor(self, node: ast.AsyncFor) -> None:
        self.visit(node.target)
        self.visit(node.iter)
        self._visit_stmt_list(node.body)
        self._visit_stmt_list(node.orelse)

    def visit_While(self, node: ast.While) -> None:
        self.visit(node.test)
        self._visit_stmt_list(node.body)
        self._visit_stmt_list(node.orelse)

    def visit_If(self, node: ast.If) -> None:
        self.visit(node.test)
        if _is_positive_guard(node.test):
            self.guard_depth += 1
            try:
                self._visit_stmt_list(node.body)
            finally:
                self.guard_depth -= 1
            self._visit_stmt_list(node.orelse)
        elif _is_negative_guard(node.test):
            self._visit_stmt_list(node.body)
            self.guard_depth += 1
            try:
                self._visit_stmt_list(node.orelse)
            finally:
                self.guard_depth -= 1
        else:
            self._visit_stmt_list(node.body)
            self._visit_stmt_list(node.orelse)

    def visit_IfExp(self, node: ast.IfExp) -> None:
        self.visit(node.test)
        if _is_positive_guard(node.test):
            self.guard_depth += 1
            try:
                self.visit(node.body)
            finally:
                self.guard_depth -= 1
            self.visit(node.orelse)
        elif _is_negative_guard(node.test):
            self.visit(node.body)
            self.guard_depth += 1
            try:
                self.visit(node.orelse)
            finally:
                self.guard_depth -= 1
        else:
            self.visit(node.body)
            self.visit(node.orelse)

    def visit_BoolOp(self, node: ast.BoolOp) -> None:
        if isinstance(node.op, ast.And):
            added = 0
            try:
                for val in node.values:
                    self.visit(val)
                    if _is_positive_guard(val):
                        self.guard_depth += 1
                        added += 1
            finally:
                self.guard_depth -= added
        else:
            for val in node.values:
                self.visit(val)

    def visit_Try(self, node: ast.Try) -> None:
        catches_attr_err = any(
            _handler_catches_attribute_error(h) for h in node.handlers
        )
        if catches_attr_err:
            self.guard_depth += 1
            try:
                self._visit_stmt_list(node.body)
            finally:
                self.guard_depth -= 1
        else:
            self._visit_stmt_list(node.body)
        for handler in node.handlers:
            self._visit_stmt_list(handler.body)
        self._visit_stmt_list(node.orelse)
        self._visit_stmt_list(node.finalbody)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if (
            self.guard_depth == 0
            and node.attr in _TARGET_ATTRS
            and _is_sys_name(node.value)
        ):
            self.violations.append((self.rel_path, node.lineno, f"sys.{node.attr}"))
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if self.guard_depth == 0 and node.module == "sys":
            for alias in node.names:
                if alias.name in _TARGET_ATTRS:
                    self.violations.append(
                        (self.rel_path, node.lineno, f"from sys import {alias.name}")
                    )

    def visit_Call(self, node: ast.Call) -> None:
        if (
            self.guard_depth == 0
            and isinstance(node.func, ast.Name)
            and node.func.id == "getattr"
            and len(node.args) == 2
            and not any(kw.arg == "default" for kw in node.keywords)
            and _is_sys_name(node.args[0])
            and _is_target_str(node.args[1])
        ):
            attr_name = node.args[1].value  # type: ignore[union-attr]
            self.violations.append(
                (self.rel_path, node.lineno, f"getattr(sys, {attr_name!r}) sin default")
            )
        self.generic_visit(node)


def test_reproduces_py3913_without_sys_int_max_str_digits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HF_02_py3913_int_max_str_digits C1: ejecuta sin AttributeError ni skip en <= 3.9.13."""
    monkeypatch.delattr(sys, "get_int_max_str_digits", raising=False)
    monkeypatch.delattr(sys, "set_int_max_str_digits", raising=False)

    cls = _load_test_ndarray_shape_limit()
    try:
        cls().test_huge_single_dimension_token_rejected()
    except AttributeError as exc:
        raise AttributeError(
            f"[HF_02_py3913_int_max_str_digits C1] Fallo en Python <= 3.9.13 simulado "
            f"sin sys.get_int_max_str_digits / sys.set_int_max_str_digits: {exc}"
        ) from exc
    except pytest.skip.Exception as exc:
        pytest.fail(
            f"[HF_02_py3913_int_max_str_digits C1] El test no debe omitirse con skip "
            f"en Python <= 3.9.13: {exc}"
        )


def test_preserves_sys_int_max_str_digits_state() -> None:
    """HF_02_py3913_int_max_str_digits C2: restaura sys.get_int_max_str_digits() previo."""
    cls = _load_test_ndarray_shape_limit()
    if hasattr(sys, "get_int_max_str_digits") and hasattr(sys, "set_int_max_str_digits"):
        original = sys.get_int_max_str_digits()
        try:
            cls().test_huge_single_dimension_token_rejected()
            after_default = sys.get_int_max_str_digits()
            assert after_default == original, (
                f"[HF_02_py3913_int_max_str_digits C2] sys.get_int_max_str_digits() "
                f"no fue restaurado: esperado={original}, obtenido={after_default}"
            )

            custom = 5000 if original != 5000 else 6000
            sys.set_int_max_str_digits(custom)
            cls().test_huge_single_dimension_token_rejected()
            after_custom = sys.get_int_max_str_digits()
            assert after_custom == custom, (
                f"[HF_02_py3913_int_max_str_digits C2] sys.get_int_max_str_digits() "
                f"no restauró el valor personalizado previo: esperado={custom}, "
                f"obtenido={after_custom}"
            )
        finally:
            sys.set_int_max_str_digits(original)
    else:
        try:
            cls().test_huge_single_dimension_token_rejected()
        except AttributeError as exc:
            raise AttributeError(
                f"[HF_02_py3913_int_max_str_digits C2] Fallo en intérprete <= 3.9.13 "
                f"sin sys.*_int_max_str_digits: {exc}"
            ) from exc
        assert not hasattr(sys, "get_int_max_str_digits"), (
            "[HF_02_py3913_int_max_str_digits C2] Se creó inesperadamente "
            "sys.get_int_max_str_digits en Python <= 3.9.13"
        )


def test_ast_audit_sys_int_max_str_digits_guarded() -> None:
    """HF_02_py3913_int_max_str_digits C3: todo uso de sys.*_int_max_str_digits tiene guardia."""
    self_path = Path(__file__).resolve()
    violations: List[Tuple[str, int, str]] = []

    for subdir in _SCAN_DIRS:
        base = REPO_ROOT / subdir
        if not base.is_dir():
            continue
        for py_file in sorted(base.rglob("*.py")):
            if py_file.resolve() == self_path:
                continue
            rel = py_file.relative_to(REPO_ROOT).as_posix()
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=rel)
            visitor = _SysIntMaxDigitsVisitor(rel)
            visitor.visit(tree)
            violations.extend(visitor.violations)

    assert not violations, (
        "[HF_02_py3913_int_max_str_digits C3] Accesos sin guardia a "
        "sys.get_int_max_str_digits / sys.set_int_max_str_digits detectados: "
        + ", ".join(f"{path}:{line} ({expr})" for path, line, expr in violations)
    )
