"""Adversarial and Hypothesis property tests for MSCS Phase 3."""

from __future__ import annotations

import ast
from collections import OrderedDict, deque
from datetime import datetime, timezone
from decimal import Decimal
import errno
import hashlib
import importlib
import importlib.util
import io
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any
from uuid import UUID

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = str(ROOT / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

mscs = importlib.import_module("mscs")

try:
    np = importlib.import_module("numpy")
except ImportError:
    np = None

try:
    torch = importlib.import_module("torch")
except ImportError:
    torch = None

_CHUNK_BOUNDARY = 65536
_TEST_HMAC_KEY = b"phase3-adversarial-hmac-key-32b!"
_TEST_HMAC_ALT = b"phase3-different-hmac-key-32byte"


class _PureBinarySink:
    """Minimal binary writer exposing only `write(data: bytes) -> int`."""

    def __init__(self, out_chunks: list[bytes]) -> None:
        self._out_chunks = out_chunks

    def write(self, data: bytes) -> int:
        assert type(data) is bytes, (
            f"sink.write() esperaba bytes exactos, recibio {type(data).__name__}"
        )
        self._out_chunks.append(data)
        return len(data)


class _FailingBinarySink:
    """Binary writer that raises OSError after a configured call or byte count."""

    def __init__(
        self,
        *,
        fail_after_calls: int | None = None,
        fail_after_bytes: int | None = None,
        exc: OSError | None = None,
    ) -> None:
        self.calls = 0
        self.bytes_written = 0
        self._fail_after_calls = fail_after_calls
        self._fail_after_bytes = fail_after_bytes
        self._exc = exc or OSError(errno.EIO, "simulated disk write failure")

    def write(self, data: bytes) -> int:
        assert type(data) is bytes, (
            f"sink.write() esperaba bytes exactos, recibio {type(data).__name__}"
        )
        self.calls += 1
        if self._fail_after_calls is not None and self.calls >= self._fail_after_calls:
            raise self._exc
        if (
            self._fail_after_bytes is not None
            and self.bytes_written + len(data) >= self._fail_after_bytes
        ):
            raise self._exc
        self.bytes_written += len(data)
        return len(data)


class _SpyBinaryReader:
    """Binary reader that records read calls to prove fail-fast validation."""

    def __init__(self, payload: bytes = b"") -> None:
        self._stream = io.BytesIO(payload)
        self.read_calls = 0

    def read(self, size: int = -1) -> bytes:
        self.read_calls += 1
        return self._stream.read(size)


class _RegisteredRecord:
    """Registered custom class used to verify registry isolation across errors."""

    def __init__(self, label: str = "", count: int = 0) -> None:
        self.label = label
        self.count = count

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, _RegisteredRecord)
            and self.label == other.label
            and self.count == other.count
        )


def _flip_bit(blob: bytes, index: int, bit_mask: int = 0x01) -> bytes:
    buf = bytearray(blob)
    buf[index] ^= bit_mask
    return bytes(buf)


def _assert_structurally_equal(actual: Any, expected: Any) -> None:
    assert type(actual) is type(expected), (
        f"Tipo distinto tras roundtrip: {type(actual)!r} vs {type(expected)!r}"
    )
    if isinstance(expected, float):
        if math.isnan(expected):
            assert math.isnan(actual)
        else:
            assert actual == expected
            assert math.copysign(1.0, actual) == math.copysign(1.0, expected)
        return
    if isinstance(expected, datetime):
        assert actual == expected
        assert actual.fold == expected.fold
        assert actual.tzinfo == expected.tzinfo
        return
    if isinstance(expected, deque):
        assert actual.maxlen == expected.maxlen
        assert len(actual) == len(expected)
        for item_a, item_e in zip(actual, expected):
            _assert_structurally_equal(item_a, item_e)
        return
    if isinstance(expected, OrderedDict):
        assert len(actual) == len(expected)
        for (ka, va), (ke, ve) in zip(actual.items(), expected.items()):
            _assert_structurally_equal(ka, ke)
            _assert_structurally_equal(va, ve)
        return
    if isinstance(expected, dict):
        assert len(actual) == len(expected)
        for key, val in expected.items():
            assert key in actual
            _assert_structurally_equal(actual[key], val)
        return
    if isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for item_a, item_e in zip(actual, expected):
            _assert_structurally_equal(item_a, item_e)
        return
    if isinstance(expected, (set, frozenset)):
        assert actual == expected
        assert len(actual) == len(expected)
        return
    assert actual == expected


def _build_nested_graph_strategy() -> st.SearchStrategy[Any]:
    hashable_leaves = st.one_of(
        st.none(),
        st.booleans(),
        st.integers(min_value=-(10**24), max_value=10**24),
        st.floats(allow_nan=False, allow_infinity=True),
        st.text(max_size=32),
        st.binary(max_size=48),
        st.uuids(),
        st.builds(
            lambda parts: Path(*parts),
            st.lists(
                st.from_regex(r"[a-zA-Z0-9_-]{1,6}", fullmatch=True),
                min_size=1,
                max_size=3,
            ),
        ),
        st.builds(
            lambda dt, fold: dt.replace(fold=fold),
            st.datetimes(
                min_value=datetime(1970, 1, 1),
                max_value=datetime(2100, 1, 1),
                timezones=st.one_of(st.none(), st.just(timezone.utc)),
            ),
            st.sampled_from([0, 1]),
        ),
    )

    leaves = st.one_of(
        hashable_leaves,
        st.floats(allow_nan=True, allow_infinity=True),
        st.sets(hashable_leaves, max_size=5),
        st.frozensets(hashable_leaves, max_size=5),
    )

    def _extend(children: st.SearchStrategy[Any]) -> st.SearchStrategy[Any]:
        return st.one_of(
            st.lists(children, max_size=5),
            st.lists(children, max_size=5).map(tuple),
            st.builds(
                lambda items, maxlen: deque(items, maxlen=maxlen),
                st.lists(children, max_size=5),
                st.one_of(st.none(), st.integers(min_value=0, max_value=8)),
            ),
            st.dictionaries(st.text(max_size=16), children, max_size=5),
            st.builds(
                OrderedDict,
                st.lists(st.tuples(hashable_leaves, children), max_size=5),
            ),
        )

    return st.recursive(leaves, _extend, max_leaves=25)


_NESTED_GRAPHS = _build_nested_graph_strategy()


def _load_pyproject() -> dict[str, Any]:
    raw = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    try:
        tomllib = importlib.import_module("tomllib")
    except ImportError:
        tomllib = None
    if tomllib is not None:
        parsed: dict[str, Any] = tomllib.loads(raw)
        return parsed

    section = ""
    project: dict[str, Any] = {}
    sdist: dict[str, Any] = {}
    for raw_line in raw.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].strip()
            continue
        if "=" not in line:
            continue
        key, val = (part.strip() for part in line.split("=", 1))
        if section == "project" and key == "version":
            project[key] = ast.literal_eval(val)
        elif section == "tool.hatch.build.targets.sdist" and key in ("include", "exclude"):
            sdist[key] = ast.literal_eval(val)
    return {
        "project": project,
        "tool": {"hatch": {"build": {"targets": {"sdist": sdist}}}},
    }


def _gitignore_pattern_to_regex(pattern: str) -> re.Pattern[str]:
    anchored = pattern.startswith("/")
    dir_only = pattern.endswith("/")
    body = pattern.strip("/")
    if not body:
        return re.compile(r"^$")
    escaped = re.escape(body).replace(r"\*", "[^/]*").replace(r"\?", "[^/]")
    if anchored:
        prefix = "^"
    else:
        prefix = r"^(?:.*/)?" if "/" not in body else "^"
    suffix = "(?:/.*)?$" if dir_only else "(?:/.*)?$"
    return re.compile(prefix + escaped + suffix)


def _matches_any(rel_posix_path: str, patterns: list[str]) -> bool:
    return any(_gitignore_pattern_to_regex(pat).match(rel_posix_path) for pat in patterns)


def _is_sdist_selected(
    rel_posix_path: str,
    include_patterns: list[str],
    exclude_patterns: list[str],
) -> bool:
    if include_patterns and not _matches_any(rel_posix_path, include_patterns):
        return False
    return not _matches_any(rel_posix_path, exclude_patterns)


# ---------------------------------------------------------------------------
# 1. Exact chunk boundaries (65536), _PureBinarySink, mixed multi-MiB, bitflips
# ---------------------------------------------------------------------------


class TestChunkBoundaryStreamingAndCorruption:
    @pytest.mark.parametrize("container_type", [bytes, bytearray])
    @pytest.mark.parametrize(
        ("mode_name", "dump_kwargs", "load_kwargs"),
        [
            ("plain", {}, {}),
            ("crc", {"with_crc": True}, {}),
            ("hmac", {"hmac_key": _TEST_HMAC_KEY}, {"hmac_key": _TEST_HMAC_KEY}),
        ],
    )
    def test_exact_chunk_threshold_range_bytes_and_bytearray(
        self,
        container_type: type[bytes] | type[bytearray],
        mode_name: str,
        dump_kwargs: dict[str, Any],
        load_kwargs: dict[str, Any],
    ) -> None:
        pattern = bytes((i * 31 + 7) & 0xFF for i in range(256))
        for size in range(_CHUNK_BOUNDARY - 16, _CHUNK_BOUNDARY + 5):
            raw = (pattern * ((size // len(pattern)) + 1))[:size]
            payload = container_type(raw)

            expected = mscs.dumps(payload, **dump_kwargs)
            chunks: list[bytes] = []
            sink = _PureBinarySink(chunks)
            for forbidden in ("seek", "tell", "flush", "getvalue", "read"):
                assert not hasattr(sink, forbidden)

            mscs.dump(payload, sink, **dump_kwargs)
            streamed = b"".join(chunks)

            assert streamed == expected, f"Parity mismatch size={size} mode={mode_name}"
            restored = mscs.load(io.BytesIO(streamed), **load_kwargs)
            assert type(restored) is container_type
            assert bytes(restored) == raw

            # Verify 1-bit flip in payload and trailer fails closed when integrity is active.
            if size in (65535, 65536, 65537) and mode_name != "plain":
                expected_exc = (
                    mscs.MSCDecodeError if mode_name == "crc" else mscs.MSCSecurityError
                )
                mid_corrupt = _flip_bit(streamed, len(streamed) // 2)
                with pytest.raises(expected_exc):
                    mscs.load(io.BytesIO(mid_corrupt), **load_kwargs)

                trailer_corrupt = _flip_bit(streamed, len(streamed) - 1)
                with pytest.raises(expected_exc):
                    mscs.load(io.BytesIO(trailer_corrupt), **load_kwargs)

                trailer_head_offset = len(streamed) - (4 if mode_name == "crc" else 32)
                trailer_head_corrupt = _flip_bit(streamed, trailer_head_offset, 0x80)
                with pytest.raises(expected_exc):
                    mscs.load(io.BytesIO(trailer_head_corrupt), **load_kwargs)

    @pytest.mark.parametrize(
        ("mode_name", "dump_kwargs", "load_kwargs"),
        [
            ("plain", {}, {}),
            ("crc", {"with_crc": True}, {}),
            ("hmac", {"hmac_key": _TEST_HMAC_KEY}, {"hmac_key": _TEST_HMAC_KEY}),
        ],
    )
    def test_total_wire_frame_hits_chunk_boundaries(
        self,
        mode_name: str,
        dump_kwargs: dict[str, Any],
        load_kwargs: dict[str, Any],
    ) -> None:
        # Calibrate bytes length so pre-trailer serialized frame crosses 65535/65536/65537.
        probe = mscs.dumps(b"")
        overhead = len(probe)
        for target_frame_len in (_CHUNK_BOUNDARY - 1, _CHUNK_BOUNDARY, _CHUNK_BOUNDARY + 1):
            body_len = target_frame_len - overhead - 4  # extra 4 bytes for uint32 length tag
            payload = {"pad": [1, 2, 3], "blob": b"Z" * body_len}
            expected = mscs.dumps(payload, **dump_kwargs)
            chunks: list[bytes] = []
            sink = _PureBinarySink(chunks)
            mscs.dump(payload, sink, **dump_kwargs)
            streamed = b"".join(chunks)

            assert streamed == expected, f"Wire boundary mismatch mode={mode_name}"
            restored = mscs.load(io.BytesIO(streamed), **load_kwargs)
            assert restored == payload

    @pytest.mark.parametrize(
        ("mode_name", "dump_kwargs", "load_kwargs"),
        [
            ("plain", {}, {}),
            ("crc", {"with_crc": True}, {}),
            ("hmac", {"hmac_key": _TEST_HMAC_KEY}, {"hmac_key": _TEST_HMAC_KEY}),
        ],
    )
    def test_mixed_scalars_and_multi_mib_blocks_parity_and_corruption(
        self,
        mode_name: str,
        dump_kwargs: dict[str, Any],
        load_kwargs: dict[str, Any],
    ) -> None:
        small_prefix = [i for i in range(400)]
        small_suffix = {
            "none": None,
            "bool": True,
            "int": -(2**90),
            "float": -0.0,
            "complex": complex(2.25, -7.5),
            "str": "fase3-utf8-\u00f1-\u2603",
            "decimal": Decimal("987654321.123456789"),
            "uuid": UUID("12345678-1234-5678-1234-567812345678"),
            "path": Path("checkpoints/epoch_01/weights.mscs"),
            "dt_fold1": datetime(2025, 11, 2, 1, 30, fold=1, tzinfo=timezone.utc),
            "deque": deque([10, 20, 30], maxlen=4),
        }
        payload: dict[str, Any] = {
            "small_prefix": small_prefix,
            "big_bytes": bytes((i % 251) for i in range(1_200_000)),
            "mid_scalars": [f"item-{i}" for i in range(2500)],
            "big_bytearray": bytearray((i % 199) for i in range(1_200_000)),
            "edge_65536": b"\xab" * _CHUNK_BOUNDARY,
            "small_suffix": small_suffix,
        }
        if np is not None:
            payload["big_ndarray"] = np.arange(300_000, dtype=np.float32).reshape(600, 500)
        if torch is not None:
            payload["big_tensor_f32"] = torch.arange(300_000, dtype=torch.float32).reshape(600, 500)
            bf16_bits = torch.arange(0, 512 * 512, dtype=torch.int32).to(torch.int16)
            payload["tensor_bf16"] = bf16_bits.view(torch.bfloat16).reshape(512, 512)

        expected = mscs.dumps(payload, **dump_kwargs)
        chunks: list[bytes] = []
        sink = _PureBinarySink(chunks)
        mscs.dump(payload, sink, **dump_kwargs)
        streamed = b"".join(chunks)

        assert len(chunks) > 4
        assert streamed == expected, f"Multi-MiB parity mismatch mode={mode_name}"
        assert hashlib.sha256(streamed).hexdigest() == hashlib.sha256(expected).hexdigest()

        restored = mscs.load(io.BytesIO(streamed), **load_kwargs)
        assert restored["small_prefix"] == small_prefix
        assert restored["big_bytes"] == payload["big_bytes"]
        assert type(restored["big_bytearray"]) is bytearray
        assert restored["big_bytearray"] == payload["big_bytearray"]
        assert restored["edge_65536"] == payload["edge_65536"]
        _assert_structurally_equal(restored["small_suffix"], small_suffix)

        if np is not None:
            assert np.array_equal(restored["big_ndarray"], payload["big_ndarray"])
        if torch is not None:
            assert torch.equal(restored["big_tensor_f32"], payload["big_tensor_f32"])
            assert restored["tensor_bf16"].dtype == torch.bfloat16
            assert torch.equal(
                restored["tensor_bf16"].view(torch.int16),
                payload["tensor_bf16"].view(torch.int16),
            )

        # Truncation by 1 byte must always fail closed.
        with pytest.raises(mscs.MSCError):
            mscs.load(io.BytesIO(streamed[:-1]), **load_kwargs)

        if mode_name != "plain":
            expected_exc = (
                mscs.MSCDecodeError if mode_name == "crc" else mscs.MSCSecurityError
            )
            with pytest.raises(expected_exc):
                mscs.load(io.BytesIO(_flip_bit(streamed, 1024)), **load_kwargs)
            with pytest.raises(expected_exc):
                mscs.load(io.BytesIO(_flip_bit(streamed, len(streamed) - 2)), **load_kwargs)


# ---------------------------------------------------------------------------
# 2. Hypothesis property tests: dump() == dumps() and roundtrip across 3 modes
# ---------------------------------------------------------------------------


class TestHypothesisStreamingParity:
    @given(obj=_NESTED_GRAPHS)
    @settings(
        max_examples=40,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow],
    )
    def test_dump_matches_dumps_and_roundtrips_all_modes(self, obj: Any) -> None:
        reg = mscs.Registry()
        reg.register(OrderedDict)

        modes: list[tuple[dict[str, Any], dict[str, Any]]] = [
            ({}, {}),
            ({"with_crc": True}, {}),
            ({"hmac_key": _TEST_HMAC_KEY}, {"hmac_key": _TEST_HMAC_KEY}),
        ]
        for dump_kwargs, load_kwargs in modes:
            expected = mscs.dumps(obj, registry=reg, **dump_kwargs)
            chunks: list[bytes] = []
            sink = _PureBinarySink(chunks)
            mscs.dump(obj, sink, registry=reg, **dump_kwargs)
            streamed = b"".join(chunks)

            assert streamed == expected
            restored = mscs.load(io.BytesIO(streamed), registry=reg, **load_kwargs)
            _assert_structurally_equal(restored, obj)


# ---------------------------------------------------------------------------
# 3. I/O error resilience, <64 KiB error zero-writes, fail-fast validations
# ---------------------------------------------------------------------------


class TestIoResilienceAndFailFast:
    @pytest.mark.parametrize(
        "dump_kwargs",
        [{}, {"with_crc": True}, {"hmac_key": _TEST_HMAC_KEY}],
    )
    @pytest.mark.parametrize(
        "fail_spec",
        [
            {"fail_after_calls": 3},
            {"fail_after_bytes": 130_000},
        ],
    )
    def test_sink_oserror_mid_stream_preserves_registries_and_recovery(
        self,
        dump_kwargs: dict[str, Any],
        fail_spec: dict[str, int],
    ) -> None:
        isolated_reg = mscs.Registry()
        isolated_reg.register(_RegisteredRecord)

        default_before = dict(mscs.list_registered())
        isolated_before = isolated_reg.list_registered()

        payload = {
            "rec": _RegisteredRecord("checkpoint", 7),
            "blocks": [bytes([i % 251]) * 70_000 for i in range(6)],
        }
        failing_exc = BrokenPipeError(errno.EPIPE, "broken sink mid-stream")
        failing_sink = _FailingBinarySink(**fail_spec, exc=failing_exc)

        with pytest.raises(BrokenPipeError, match="broken sink mid-stream") as exc_info:
            mscs.dump(payload, failing_sink, registry=isolated_reg, **dump_kwargs)
        assert exc_info.value is failing_exc

        assert mscs.list_registered() == default_before
        assert isolated_reg.list_registered() == isolated_before

        # Subsequent dump/dumps remain clean and deterministic.
        clean_expected = mscs.dumps(payload, registry=isolated_reg, **dump_kwargs)
        clean_chunks: list[bytes] = []
        mscs.dump(
            payload,
            _PureBinarySink(clean_chunks),
            registry=isolated_reg,
            **dump_kwargs,
        )
        assert b"".join(clean_chunks) == clean_expected

        load_kwargs: dict[str, Any] = {"registry": isolated_reg}
        if "hmac_key" in dump_kwargs:
            load_kwargs["hmac_key"] = dump_kwargs["hmac_key"]
        assert mscs.load(io.BytesIO(clean_expected), **load_kwargs) == payload

    @pytest.mark.parametrize(
        "dump_kwargs",
        [{}, {"with_crc": True}, {"hmac_key": _TEST_HMAC_KEY}],
    )
    def test_encode_error_under_64kib_leaves_zero_writes(
        self,
        dump_kwargs: dict[str, Any],
    ) -> None:
        # Unserializable object within buffered first < 64 KiB.
        for bad_obj in (
            object(),
            {"prefix": b"A" * 1024, "bad": object()},
            {"prefix": b"B" * 2048, "gen": (i for i in range(3))},
        ):
            chunks: list[bytes] = []
            sink = _PureBinarySink(chunks)
            with pytest.raises(mscs.MSCEncodeError):
                mscs.dump(bad_obj, sink, **dump_kwargs)
            assert chunks == []

        # Depth exceeded within first < 64 KiB.
        deep_obj: Any = 1
        for _ in range(5):
            deep_obj = [deep_obj]
        chunks_depth: list[bytes] = []
        with pytest.raises(mscs.MSCEncodeError):
            mscs.dump(deep_obj, _PureBinarySink(chunks_depth), max_depth=3, **dump_kwargs)
        assert chunks_depth == []

    def test_fail_fast_file_none_and_invalid_scalar_knobs(self) -> None:
        bad_target: Any = None
        for fn in (mscs.dump, mscs.dump_compressed):
            with pytest.raises(TypeError):
                fn([1, 2, 3], bad_target)

        for load_fn in (mscs.load, mscs.load_compressed):
            with pytest.raises(TypeError):
                load_fn(bad_target)

        for bad_level in (1.5, "6", None, False):
            chunks: list[bytes] = []
            with pytest.raises(ValueError):
                mscs.dump_compressed([1, 2, 3], _PureBinarySink(chunks), level=bad_level)
            assert chunks == []

        valid_blob = mscs.dumps({"k": "v"})
        comp_buf = io.BytesIO()
        mscs.dump_compressed({"k": "v"}, comp_buf)
        valid_comp = comp_buf.getvalue()

        for fn_load, raw_data in ((mscs.load, valid_blob), (mscs.load_compressed, valid_comp)):
            spy_size = _SpyBinaryReader(raw_data)
            with pytest.raises(ValueError):
                fn_load(spy_size, max_size=True)
            assert spy_size.read_calls == 0

            spy_hash = _SpyBinaryReader(raw_data)
            with pytest.raises(ValueError):
                fn_load(spy_hash, max_hash_work=False)
            assert spy_hash.read_calls == 0

        with pytest.raises(ValueError):
            mscs.loads(valid_blob, max_size=True)
        with pytest.raises(ValueError):
            mscs.loads(valid_blob, max_hash_work=False)


# ---------------------------------------------------------------------------
# 4. sdist exclusion and inclusion rules (pyproject.toml + real repo paths)
# ---------------------------------------------------------------------------


class TestSdistExclusionRules:
    def test_sdist_rules_synthetic_and_real_repo_paths(self) -> None:
        pyproject = _load_pyproject()
        sdist = pyproject["tool"]["hatch"]["build"]["targets"]["sdist"]
        include_patterns: list[str] = list(sdist["include"])
        exclude_patterns: list[str] = list(sdist["exclude"])

        synthetic_excluded = [
            ".forja/base/tests/test_x.py",
            ".forja/ciclos/c/obj/tests/test_y.py",
            ".forja/reportes/probador-1.json",
            "_criba/foo.py",
            "_criba/tests/test_x.py",
            "RELEASING.md",
            "docs/RELEASING.md",
            ".benchmarks/x.py",
            ".claude/settings.json",
            ".codex/config.toml",
            ".agents/state.json",
            ".cache/audit-env/lib.py",
            "untracked_notes.txt",
        ]
        synthetic_included = [
            "src/mscs/_core.py",
            "src/mscs/__init__.py",
            "src/mscs/py.typed",
            "tests/test_mscs.py",
            "tests/test_fase3_probador.py",
            "scripts/check_release.py",
            "scripts/smoke_installed.py",
            "README.md",
            "CHANGELOG.md",
            "LICENSE",
            "pyproject.toml",
            "SECURITY.md",
            ".gitignore",
        ]

        for path in synthetic_excluded:
            assert not _is_sdist_selected(path, include_patterns, exclude_patterns), (
                f"Ruta sintetica deberia quedar excluida del sdist: {path}"
            )
        for path in synthetic_included:
            assert _is_sdist_selected(path, include_patterns, exclude_patterns), (
                f"Ruta sintetica deberia quedar incluida en el sdist: {path}"
            )

        # Evaluate real files currently present in repository tree (excluding .git and
        # deep virtualenv trees under .cache, while still testing top-level .cache entries).
        real_files: list[str] = []
        for dirpath, dirnames, filenames in os.walk(ROOT):
            rel_dir = Path(dirpath).relative_to(ROOT).as_posix()
            if rel_dir == ".cache":
                for sub in dirnames:
                    real_files.append(f".cache/{sub}/probe.py")
                dirnames[:] = []
            else:
                dirnames[:] = [d for d in dirnames if d != ".git"]
            for filename in filenames:
                rel = (Path(dirpath) / filename).relative_to(ROOT).as_posix()
                real_files.append(rel)

        selected_real = {
            rel
            for rel in real_files
            if _is_sdist_selected(rel, include_patterns, exclude_patterns)
        }

        forbidden_prefixes = (
            ".forja/",
            "_criba/",
            ".claude/",
            ".codex/",
            ".agents/",
            ".benchmarks/",
            ".cache/",
        )
        for rel in selected_real:
            assert not rel.startswith(forbidden_prefixes), (
                f"Archivo real prohibido seleccionado para sdist: {rel}"
            )
            assert Path(rel).name != "RELEASING.md", (
                f"RELEASING.md real seleccionado para sdist: {rel}"
            )

        for required in (
            "src/mscs/_core.py",
            "src/mscs/__init__.py",
            "tests/test_mscs.py",
            "scripts/check_release.py",
            "README.md",
            "CHANGELOG.md",
            "pyproject.toml",
            "LICENSE",
            "SECURITY.md",
            ".gitignore",
        ):
            assert required in selected_real, f"Falta archivo requerido en sdist: {required}"

        # Cross-check with pathspec when installed natively in the active environment.
        if importlib.util.find_spec("pathspec") is not None:
            pathspec_mod = importlib.import_module("pathspec")
            inc_spec = pathspec_mod.GitIgnoreSpec.from_lines(include_patterns)
            exc_spec = pathspec_mod.GitIgnoreSpec.from_lines(exclude_patterns)
            for path in synthetic_excluded:
                assert not (inc_spec.match_file(path) and not exc_spec.match_file(path))
            for path in synthetic_included:
                assert inc_spec.match_file(path) and not exc_spec.match_file(path)

        # Cross-check with local offline hatchling/pathspec tooling when running on matching CPython.
        audit_tools = ROOT / ".cache" / "audit-tools"
        if audit_tools.is_dir() and sys.version_info[:2] == (3, 13):
            env = dict(os.environ)
            env["PYTHONPATH"] = str(audit_tools)
            code = (
                "from hatchling.builders.sdist import SdistBuilder; "
                "b = SdistBuilder('.'); "
                "files = sorted(f.distribution_path.replace('\\\\', '/') for f in b.recurse_included_files()); "
                "assert not any(p.startswith(('.forja/','_criba/','.claude/','.codex/','.agents/','.benchmarks/','.cache/')) for p in files); "
                "assert not any(p.endswith('RELEASING.md') for p in files); "
                "assert 'src/mscs/_core.py' in files and 'tests/test_mscs.py' in files and 'scripts/check_release.py' in files"
            )
            proc = subprocess.run(
                [sys.executable, "-c", code],
                cwd=str(ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == 0, f"hatchling SdistBuilder check failed: {proc.stderr}"
