"""Anchor tests for the Python 3.9 CI and Ruff hotfix."""

from __future__ import annotations

import ast
import importlib
import itertools
from pathlib import Path
import re
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PYPROJECT_PATH = ROOT / "pyproject.toml"
CI_WORKFLOW_PATH = ROOT / ".github" / "workflows" / "ci.yml"
TESTS_DIR = ROOT / "tests"

_VERSION_INFO_DEFAULT = (3, 9, 0)


# ---------------------------------------------------------------------------
# AST helpers for HF01
# ---------------------------------------------------------------------------


def _is_dataclass_slots_decorator(decorator: ast.expr) -> bool:
    if not isinstance(decorator, ast.Call):
        return False
    func = decorator.func
    is_dataclass = (
        isinstance(func, ast.Name) and func.id == "dataclass"
    ) or (
        isinstance(func, ast.Attribute) and func.attr == "dataclass"
    )
    if not is_dataclass:
        return False
    for kw in decorator.keywords:
        if kw.arg == "slots" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
            return True
    return False


def _mentions_version_info(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and sub.id == "version_info":
            return True
        if isinstance(sub, ast.Attribute) and sub.attr == "version_info":
            return True
    return False


def _eval_version_expr(node: ast.expr) -> Any:
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Tuple):
        return tuple(_eval_version_expr(elt) for elt in node.elts)
    if isinstance(node, ast.List):
        return [_eval_version_expr(elt) for elt in node.elts]
    if isinstance(node, ast.Name) and node.id == "version_info":
        return _VERSION_INFO_DEFAULT
    if isinstance(node, ast.Attribute) and node.attr == "version_info":
        return _VERSION_INFO_DEFAULT
    if isinstance(node, ast.Subscript):
        val = _eval_version_expr(node.value)
        if isinstance(node.slice, ast.Slice):
            lower = _eval_version_expr(node.slice.lower) if node.slice.lower else None
            upper = _eval_version_expr(node.slice.upper) if node.slice.upper else None
            step = _eval_version_expr(node.slice.step) if node.slice.step else None
            return val[slice(lower, upper, step)]
        return val[_eval_version_expr(node.slice)]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return not bool(_eval_version_expr(node.operand))
    if isinstance(node, ast.BoolOp):
        if isinstance(node.op, ast.And):
            res: Any = True
            for val_node in node.values:
                res = _eval_version_expr(val_node)
                if not res:
                    return res
            return res
        if isinstance(node.op, ast.Or):
            res = False
            for val_node in node.values:
                res = _eval_version_expr(val_node)
                if res:
                    return res
            return res
    if isinstance(node, ast.Compare):
        left = _eval_version_expr(node.left)
        for op, comp_node in zip(node.ops, node.comparators):
            right = _eval_version_expr(comp_node)
            if isinstance(op, ast.Lt):
                ok = left < right
            elif isinstance(op, ast.LtE):
                ok = left <= right
            elif isinstance(op, ast.Gt):
                ok = left > right
            elif isinstance(op, ast.GtE):
                ok = left >= right
            elif isinstance(op, ast.Eq):
                ok = left == right
            elif isinstance(op, ast.NotEq):
                ok = left != right
            else:
                raise ValueError("Unsupported comparator")
            if not ok:
                return False
            left = right
        return True
    raise ValueError("Unsupported version_info expression")


def _classify_version_if(test: ast.expr) -> tuple[bool, bool]:
    """Return (scan_body_on_py39, scan_orelse_on_py39)."""
    if not _mentions_version_info(test):
        return (True, True)
    try:
        result = bool(_eval_version_expr(test))
    except Exception:
        # Assume an unrecognized version_info guard protects its body.
        return (False, True)
    return (result, not result)


def _find_unguarded_slots_classes(stmts: list[ast.stmt], filename: str) -> list[str]:
    violations: list[str] = []
    for stmt in stmts:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if isinstance(stmt, ast.ClassDef):
            if any(_is_dataclass_slots_decorator(dec) for dec in stmt.decorator_list):
                violations.append(f"{filename}:{stmt.lineno}:{stmt.name}")
            violations.extend(_find_unguarded_slots_classes(stmt.body, filename))
            continue
        if isinstance(stmt, ast.If):
            scan_body, scan_orelse = _classify_version_if(stmt.test)
            if scan_body:
                violations.extend(_find_unguarded_slots_classes(stmt.body, filename))
            if scan_orelse:
                violations.extend(_find_unguarded_slots_classes(stmt.orelse, filename))
            continue
        for child in ast.iter_child_nodes(stmt):
            if isinstance(child, ast.stmt):
                violations.extend(_find_unguarded_slots_classes([child], filename))
            elif isinstance(child, ast.excepthandler):
                violations.extend(_find_unguarded_slots_classes(child.body, filename))
    return violations


# ---------------------------------------------------------------------------
# Stdlib-only TOML reader (tomllib/tomli with minimal stdlib fallback)
# ---------------------------------------------------------------------------


def _strip_toml_comment(line: str) -> str:
    in_quote: str | None = None
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if in_quote == '"' and ch == "\\":
            escaped = True
            continue
        if ch in ('"', "'"):
            if in_quote is None:
                in_quote = ch
            elif in_quote == ch:
                in_quote = None
        elif ch == "#" and in_quote is None:
            return line[:idx]
    return line


def _split_toml_top_level(text: str, sep: str) -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    depth_sq = 0
    depth_cur = 0
    in_quote: str | None = None
    escaped = False
    for ch in text:
        if escaped:
            buf.append(ch)
            escaped = False
            continue
        if in_quote == '"' and ch == "\\":
            buf.append(ch)
            escaped = True
            continue
        if ch in ('"', "'"):
            if in_quote is None:
                in_quote = ch
            elif in_quote == ch:
                in_quote = None
            buf.append(ch)
            continue
        if in_quote is None:
            if ch == "[":
                depth_sq += 1
            elif ch == "]":
                depth_sq -= 1
            elif ch == "{":
                depth_cur += 1
            elif ch == "}":
                depth_cur -= 1
            elif ch == sep and depth_sq == 0 and depth_cur == 0:
                parts.append("".join(buf))
                buf = []
                continue
        buf.append(ch)
    tail = "".join(buf)
    if tail or parts:
        parts.append(tail)
    return parts


def _parse_toml_key(raw_key: str) -> list[str]:
    keys: list[str] = []
    for part in _split_toml_top_level(raw_key.strip(), "."):
        token = part.strip()
        if (token.startswith('"') and token.endswith('"')) or (
            token.startswith("'") and token.endswith("'")
        ):
            keys.append(ast.literal_eval(token))
        else:
            keys.append(token)
    return keys


def _parse_toml_value(raw_val: str) -> Any:
    val = raw_val.strip()
    if val == "true":
        return True
    if val == "false":
        return False
    if (val.startswith('"') and val.endswith('"')) or (
        val.startswith("'") and val.endswith("'")
    ):
        return ast.literal_eval(val)
    if val.startswith("[") and val.endswith("]"):
        inner = val[1:-1].strip()
        if not inner:
            return []
        return [
            _parse_toml_value(item)
            for item in _split_toml_top_level(inner, ",")
            if item.strip()
        ]
    if val.startswith("{") and val.endswith("}"):
        inner = val[1:-1].strip()
        result: dict[str, Any] = {}
        if not inner:
            return result
        for item in _split_toml_top_level(inner, ","):
            if not item.strip():
                continue
            key_part, val_part = _split_toml_top_level(item, "=")
            key_path = _parse_toml_key(key_part)
            target = result
            for part in key_path[:-1]:
                target = target.setdefault(part, {})
            target[key_path[-1]] = _parse_toml_value(val_part)
        return result
    if re.fullmatch(r"[-+]?\d+", val):
        return int(val)
    if re.fullmatch(r"[-+]?\d+\.\d+", val):
        return float(val)
    return val


def _minimal_toml_loads(text: str) -> dict[str, Any]:
    root: dict[str, Any] = {}
    current: dict[str, Any] = root
    pending: list[str] = []
    depth_sq = 0
    depth_cur = 0

    for raw_line in text.splitlines():
        cleaned = _strip_toml_comment(raw_line).strip()
        if not cleaned and not pending:
            continue
        if cleaned:
            pending.append(cleaned)
            in_quote: str | None = None
            escaped = False
            for ch in cleaned:
                if escaped:
                    escaped = False
                    continue
                if in_quote == '"' and ch == "\\":
                    escaped = True
                    continue
                if ch in ('"', "'"):
                    if in_quote is None:
                        in_quote = ch
                    elif in_quote == ch:
                        in_quote = None
                elif in_quote is None:
                    if ch == "[":
                        depth_sq += 1
                    elif ch == "]":
                        depth_sq -= 1
                    elif ch == "{":
                        depth_cur += 1
                    elif ch == "}":
                        depth_cur -= 1
        if depth_sq > 0 or depth_cur > 0:
            continue

        stmt = " ".join(pending).strip()
        pending = []
        depth_sq = 0
        depth_cur = 0
        if not stmt:
            continue

        if stmt.startswith("[") and stmt.endswith("]") and "=" not in _split_toml_top_level(stmt, "=")[0]:
            header = stmt[1:-1].strip()
            target = root
            for part in _parse_toml_key(header):
                target = target.setdefault(part, {})
            current = target
            continue

        eq_parts = _split_toml_top_level(stmt, "=")
        if len(eq_parts) >= 2:
            key_path = _parse_toml_key(eq_parts[0])
            val_str = "=".join(eq_parts[1:])
            target = current
            for part in key_path[:-1]:
                target = target.setdefault(part, {})
            target[key_path[-1]] = _parse_toml_value(val_str)

    return root


def _load_toml(text: str) -> dict[str, Any]:
    for mod_name in ("tomllib", "tomli"):
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        return mod.loads(text)
    return _minimal_toml_loads(text)


# ---------------------------------------------------------------------------
# Stdlib-only YAML subset reader for .github/workflows/ci.yml
# ---------------------------------------------------------------------------


def _strip_yaml_comment(text: str) -> str:
    in_quote: str | None = None
    escaped = False
    for idx, ch in enumerate(text):
        if escaped:
            escaped = False
            continue
        if in_quote == '"' and ch == "\\":
            escaped = True
            continue
        if ch in ('"', "'"):
            if in_quote is None:
                in_quote = ch
            elif in_quote == ch:
                in_quote = None
        elif ch == "#" and in_quote is None and (idx == 0 or text[idx - 1].isspace()):
            return text[:idx].rstrip()
    return text.rstrip()


def _split_yaml_key_value(text: str) -> tuple[str, str] | None:
    in_quote: str | None = None
    escaped = False
    depth_sq = 0
    depth_cur = 0
    for idx, ch in enumerate(text):
        if escaped:
            escaped = False
            continue
        if in_quote == '"' and ch == "\\":
            escaped = True
            continue
        if ch in ('"', "'"):
            if in_quote is None:
                in_quote = ch
            elif in_quote == ch:
                in_quote = None
            continue
        if in_quote is None:
            if ch == "[":
                depth_sq += 1
            elif ch == "]":
                depth_sq -= 1
            elif ch == "{":
                depth_cur += 1
            elif ch == "}":
                depth_cur -= 1
            elif ch == ":" and depth_sq == 0 and depth_cur == 0:
                if idx + 1 == len(text) or text[idx + 1].isspace():
                    return text[:idx].strip(), text[idx + 1 :].strip()
    return None


def _parse_yaml_scalar(raw_val: str) -> Any:
    val = raw_val.strip()
    if val == "":
        return None
    if val.startswith('"') and val.endswith('"'):
        return ast.literal_eval(val)
    if val.startswith("'") and val.endswith("'"):
        return val[1:-1].replace("''", "'")
    if val.startswith("[") and val.endswith("]"):
        inner = val[1:-1].strip()
        if not inner:
            return []
        return [
            _parse_yaml_scalar(item)
            for item in _split_toml_top_level(inner, ",")
            if item.strip()
        ]
    if val.startswith("{") and val.endswith("}"):
        inner = val[1:-1].strip()
        mapping: dict[str, Any] = {}
        if not inner:
            return mapping
        for item in _split_toml_top_level(inner, ","):
            if not item.strip():
                continue
            kv = _split_yaml_key_value(item.strip())
            if kv is None:
                raise ValueError(f"Invalid YAML flow mapping item: {item!r}")
            k_str = _parse_yaml_scalar(kv[0])
            mapping[str(k_str)] = _parse_yaml_scalar(kv[1])
        return mapping
    low = val.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low in ("null", "~"):
        return None
    if re.fullmatch(r"[-+]?\d+", val):
        return int(val)
    if re.fullmatch(r"[-+]?\d+\.\d+", val):
        return float(val)
    return val


def _consume_yaml_block_scalar(
    raw_lines: list[str], idx: int, parent_indent: int, folded: bool
) -> tuple[str, int]:
    collected: list[str] = []
    block_indent: int | None = None
    while idx < len(raw_lines):
        line = raw_lines[idx]
        stripped = line.strip()
        if not stripped:
            collected.append("")
            idx += 1
            continue
        indent = len(line) - len(line.lstrip(" "))
        if indent <= parent_indent:
            break
        if block_indent is None:
            block_indent = indent
        collected.append(line[block_indent:])
        idx += 1
    joiner = " " if folded else "\n"
    return joiner.join(collected).strip("\n"), idx


def _parse_yaml_node(raw_lines: list[str], idx: int, min_indent: int) -> tuple[Any, int]:
    while idx < len(raw_lines):
        stripped = _strip_yaml_comment(raw_lines[idx]).strip()
        if stripped:
            break
        idx += 1
    if idx >= len(raw_lines):
        return None, idx

    line = raw_lines[idx]
    indent = len(line) - len(line.lstrip(" "))
    if indent < min_indent:
        return None, idx

    content = _strip_yaml_comment(line[indent:]).strip()
    if content == "-" or content.startswith("- "):
        return _parse_yaml_sequence(raw_lines, idx, indent)
    return _parse_yaml_mapping(raw_lines, idx, indent)


def _parse_yaml_sequence(raw_lines: list[str], idx: int, seq_indent: int) -> tuple[list[Any], int]:
    items: list[Any] = []
    while idx < len(raw_lines):
        raw = raw_lines[idx]
        stripped = _strip_yaml_comment(raw).strip()
        if not stripped:
            idx += 1
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        if indent < seq_indent:
            break
        if indent > seq_indent:
            break
        content = _strip_yaml_comment(raw[indent:]).strip()
        if not (content == "-" or content.startswith("- ")):
            break

        rest = content[1:].strip()
        idx += 1
        if not rest:
            val, idx = _parse_yaml_node(raw_lines, idx, seq_indent + 1)
            items.append(val)
            continue

        kv = _split_yaml_key_value(rest)
        if kv is None:
            items.append(_parse_yaml_scalar(rest))
            continue

        item_indent = indent + 2
        entry: dict[str, Any] = {}
        key_name = str(_parse_yaml_scalar(kv[0]))
        val_raw = kv[1]
        if val_raw in ("|", "|-", "|+", ">", ">-", ">+"):
            entry[key_name], idx = _consume_yaml_block_scalar(
                raw_lines, idx, indent, folded=val_raw.startswith(">")
            )
        elif val_raw == "":
            entry[key_name], idx = _parse_yaml_node(raw_lines, idx, item_indent + 1)
        else:
            entry[key_name] = _parse_yaml_scalar(val_raw)

        # Read remaining keys belonging to this same mapping item.
        while idx < len(raw_lines):
            nxt_raw = raw_lines[idx]
            nxt_stripped = _strip_yaml_comment(nxt_raw).strip()
            if not nxt_stripped:
                idx += 1
                continue
            nxt_indent = len(nxt_raw) - len(nxt_raw.lstrip(" "))
            if nxt_indent < item_indent:
                break
            if nxt_indent == seq_indent and (
                nxt_stripped == "-" or nxt_stripped.startswith("- ")
            ):
                break
            extra_map, idx = _parse_yaml_mapping(raw_lines, idx, item_indent)
            entry.update(extra_map)
            break

        items.append(entry)
    return items, idx


def _parse_yaml_mapping(raw_lines: list[str], idx: int, map_indent: int) -> tuple[dict[str, Any], int]:
    mapping: dict[str, Any] = {}
    while idx < len(raw_lines):
        raw = raw_lines[idx]
        stripped = _strip_yaml_comment(raw).strip()
        if not stripped:
            idx += 1
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        if indent < map_indent:
            break
        if indent > map_indent:
            break
        content = _strip_yaml_comment(raw[indent:]).strip()
        if content == "-" or content.startswith("- "):
            break
        kv = _split_yaml_key_value(content)
        if kv is None:
            idx += 1
            continue
        key_name = str(_parse_yaml_scalar(kv[0]))
        val_raw = kv[1]
        idx += 1
        if val_raw in ("|", "|-", "|+", ">", ">-", ">+"):
            mapping[key_name], idx = _consume_yaml_block_scalar(
                raw_lines, idx, indent, folded=val_raw.startswith(">")
            )
        elif val_raw == "":
            mapping[key_name], idx = _parse_yaml_node(raw_lines, idx, indent + 1)
        else:
            mapping[key_name] = _parse_yaml_scalar(val_raw)
    return mapping, idx


def _load_yaml(text: str) -> dict[str, Any]:
    raw_lines = text.splitlines()
    parsed, _ = _parse_yaml_node(raw_lines, 0, 0)
    assert isinstance(parsed, dict), f"Se esperaba diccionario YAML raíz, recibido {type(parsed).__name__}"
    return parsed


def _expand_gha_matrix(matrix: dict[str, Any]) -> list[dict[str, Any]]:
    axes = {
        k: v
        for k, v in matrix.items()
        if k not in ("include", "exclude") and isinstance(v, list)
    }
    if axes:
        axis_names = list(axes.keys())
        combos = [
            dict(zip(axis_names, values))
            for values in itertools.product(*(axes[name] for name in axis_names))
        ]
    else:
        combos = []

    for excl in matrix.get("exclude") or []:
        if not isinstance(excl, dict):
            continue
        combos = [
            row
            for row in combos
            if not all(row.get(k) == v for k, v in excl.items())
        ]

    for incl in matrix.get("include") or []:
        if not isinstance(incl, dict):
            continue
        matched = False
        for row in combos:
            if all(k not in row or row[k] == v for k, v in incl.items()):
                row.update(incl)
                matched = True
        if not matched:
            combos.append(dict(incl))

    return combos


# ---------------------------------------------------------------------------
# Test suite
# ---------------------------------------------------------------------------


class TestHotfixCIPy39:
    def test_hf_01_no_unguarded_dataclass_slots_in_tests(self) -> None:
        violations: list[str] = []
        for path in sorted(TESTS_DIR.glob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            violations.extend(_find_unguarded_slots_classes(tree.body, path.name))
        assert not violations, (
            "HF01 incumplido: clases con @dataclass(slots=True) sin guardia "
            f"version_info a nivel de importación en tests/: {violations}"
        )

    def test_hf_02_pyproject_and_ci_ruff_pinned_py39(self) -> None:
        pyproject = _load_toml(PYPROJECT_PATH.read_text(encoding="utf-8"))
        tool_ruff = pyproject.get("tool", {}).get("ruff", {})
        assert tool_ruff.get("target-version") == "py39", (
            "HF02 incumplido en pyproject.toml: [tool.ruff]['target-version'] debe ser 'py39', "
            f"actual={tool_ruff.get('target-version')!r}"
        )
        ruff_lint = tool_ruff.get("lint", {})
        expected_select = ["E4", "E7", "E9", "F", "B", "PLE"]
        assert ruff_lint.get("select") == expected_select, (
            f"HF02 incumplido en pyproject.toml: [tool.ruff.lint]['select'] debe ser "
            f"{expected_select!r}, actual={ruff_lint.get('select')!r}"
        )
        expected_ignores = {"__init__.py": ["F401"]}
        assert ruff_lint.get("per-file-ignores") == expected_ignores, (
            f"HF02 incumplido en pyproject.toml: [tool.ruff.lint]['per-file-ignores'] debe ser "
            f"{expected_ignores!r}, actual={ruff_lint.get('per-file-ignores')!r}"
        )

        ci = _load_yaml(CI_WORKFLOW_PATH.read_text(encoding="utf-8"))
        quality_steps = ci.get("jobs", {}).get("quality", {}).get("steps", [])
        run_cmds = [
            step["run"]
            for step in quality_steps
            if isinstance(step, dict) and isinstance(step.get("run"), str)
        ]
        pip_cmds = [cmd for cmd in run_cmds if "pip install" in cmd]
        assert any(
            re.search(r"(?<!\S)ruff==0\.8\.6(?!\S)", cmd)
            and re.search(r"(?<!\S)mypy==1\.14\.1(?!\S)", cmd)
            for cmd in pip_cmds
        ), (
            "HF02 incumplido en .github/workflows/ci.yml (job quality): "
            f"pip install debe fijar ruff==0.8.6 y mypy==1.14.1; comandos={pip_cmds!r}"
        )
        assert any("ruff check src tests scripts" in cmd for cmd in run_cmds), (
            "HF02 incumplido en .github/workflows/ci.yml (job quality): "
            f"falta 'ruff check src tests scripts'; comandos={run_cmds!r}"
        )
        assert any("mypy --strict --ignore-missing-imports src" in cmd for cmd in run_cmds), (
            "HF02 incumplido en .github/workflows/ci.yml (job quality): "
            f"falta 'mypy --strict --ignore-missing-imports src'; comandos={run_cmds!r}"
        )

    def test_hf_03_ci_never_pairs_ubuntu_latest_with_python_39(self) -> None:
        ci = _load_yaml(CI_WORKFLOW_PATH.read_text(encoding="utf-8"))
        jobs = ci.get("jobs", {})

        # Job: tests
        tests_matrix = jobs.get("tests", {}).get("strategy", {}).get("matrix", {})
        tests_combos = _expand_gha_matrix(tests_matrix)
        tests_pairs = {(row.get("os"), row.get("python")) for row in tests_combos}
        assert ("ubuntu-latest", "3.9") not in tests_pairs, (
            "HF03 incumplido en job 'tests': no debe existir la combinación ('ubuntu-latest', '3.9')"
        )
        assert ("ubuntu-24.04", "3.9") in tests_pairs, (
            "HF03 incumplido en job 'tests': falta la combinación ('ubuntu-24.04', '3.9'); "
            f"pares={sorted((str(a), str(b)) for a, b in tests_pairs)}"
        )
        tests_excludes = tests_matrix.get("exclude") or []
        assert any(
            isinstance(e, dict) and e.get("os") == "ubuntu-latest" and e.get("python") == "3.9"
            for e in tests_excludes
        ), (
            "HF03 incumplido en job 'tests': falta exclude explícito de "
            f"ubuntu-latest + '3.9'; exclude={tests_excludes!r}"
        )
        expected_ubuntu_latest_py = {"3.10", "3.11", "3.12", "3.13", "3.14"}
        expected_windows_py = {"3.9", "3.10", "3.11", "3.12", "3.13", "3.14"}
        for py in expected_ubuntu_latest_py:
            assert ("ubuntu-latest", py) in tests_pairs, (
                f"HF03 incumplido en job 'tests': falta ('ubuntu-latest', {py!r})"
            )
        for py in expected_windows_py:
            assert ("windows-latest", py) in tests_pairs, (
                f"HF03 incumplido en job 'tests': falta ('windows-latest', {py!r})"
            )

        # Job: optional
        optional_matrix = jobs.get("optional", {}).get("strategy", {}).get("matrix", {})
        optional_include = optional_matrix.get("include")
        assert isinstance(optional_include, list) and len(optional_include) == 4, (
            "HF03 incumplido en job 'optional': strategy.matrix.include debe tener "
            f"exactamente 4 entradas explícitas; actual={optional_include!r}"
        )
        expected_optional = {
            ("ubuntu-24.04", "3.9", "numpy==1.20.0", "torch==2.8.0"),
            ("windows-latest", "3.9", "numpy==1.20.0", "torch==2.8.0"),
            ("ubuntu-latest", "3.14", "numpy", "torch"),
            ("windows-latest", "3.14", "numpy", "torch"),
        }
        actual_optional = {
            (e.get("os"), e.get("python"), e.get("numpy"), e.get("torch"))
            for e in optional_include
            if isinstance(e, dict)
        }
        assert actual_optional == expected_optional, (
            f"HF03 incumplido en job 'optional': entradas include esperadas={sorted(expected_optional)}, "
            f"actual={sorted((str(a), str(b), str(c), str(d)) for a, b, c, d in actual_optional)}"
        )
        optional_pairs = {
            (row.get("os"), row.get("python")) for row in _expand_gha_matrix(optional_matrix)
        }
        assert ("ubuntu-latest", "3.9") not in optional_pairs, (
            "HF03 incumplido en job 'optional': la matriz efectiva incluye ('ubuntu-latest', '3.9')"
        )

        # Job: installed
        installed_matrix = jobs.get("installed", {}).get("strategy", {}).get("matrix", {})
        installed_include = installed_matrix.get("include")
        assert isinstance(installed_include, list) and len(installed_include) == 4, (
            "HF03 incumplido en job 'installed': strategy.matrix.include debe tener "
            f"exactamente 4 entradas explícitas; actual={installed_include!r}"
        )
        expected_installed = {
            ("ubuntu-24.04", "3.9"),
            ("windows-latest", "3.9"),
            ("ubuntu-latest", "3.14"),
            ("windows-latest", "3.14"),
        }
        actual_installed = {
            (e.get("os"), e.get("python"))
            for e in installed_include
            if isinstance(e, dict)
        }
        assert actual_installed == expected_installed, (
            f"HF03 incumplido en job 'installed': entradas include esperadas={sorted(expected_installed)}, "
            f"actual={sorted((str(a), str(b)) for a, b in actual_installed)}"
        )
        installed_pairs = {
            (row.get("os"), row.get("python")) for row in _expand_gha_matrix(installed_matrix)
        }
        assert ("ubuntu-latest", "3.9") not in installed_pairs, (
            "HF03 incumplido en job 'installed': la matriz efectiva incluye ('ubuntu-latest', '3.9')"
        )
