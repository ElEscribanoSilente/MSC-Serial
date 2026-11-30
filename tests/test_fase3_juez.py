from __future__ import annotations

from collections import OrderedDict, defaultdict
from datetime import datetime, time, timezone
import gc
import hashlib
import io
from pathlib import Path
import re
import struct
import subprocess
import sys
import tracemalloc
from typing import Any, NamedTuple
import zoneinfo
from zoneinfo import ZoneInfo

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import mscs  # noqa: E402

try:
    import numpy as np  # type: ignore[import-not-found]
except ImportError:
    np = None  # type: ignore[assignment]

try:
    import torch  # type: ignore[import-not-found]
except ImportError:
    torch = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Module-level helper types and utilities (public API only)
# ---------------------------------------------------------------------------


class _F301Point(NamedTuple):
    x: int
    y: int


class _F301SubList(list):  # type: ignore[type-arg]
    def __init__(self, items: Any = (), *, tag: str = "") -> None:
        super().__init__(items)
        self.tag = tag


class _F301SubInt(int):
    def __new__(cls, value: int = 0, *, tag: str = "") -> _F301SubInt:
        obj = super().__new__(cls, value)
        obj.tag = tag
        return obj


class _F301Custom:
    def __init__(self, value: int = 0) -> None:
        self.value = value

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _F301Custom) and self.value == other.value


class _MinimalSink:
    """Sink minimalista con unico metodo de stream `write(bytes) -> int`."""

    def __init__(self, *, capture: bool = False) -> None:
        self.write_calls = 0
        self.bytes_written = 0
        self._hasher = hashlib.sha256()
        self._capture = capture
        self._chunks: list[bytes] = []

    def write(self, data: bytes) -> int:
        assert type(data) is bytes, (
            f"F3_01_streaming_dump: sink.write() esperaba bytes exactos, recibio {type(data).__name__}"
        )
        self.write_calls += 1
        self.bytes_written += len(data)
        self._hasher.update(data)
        if self._capture:
            self._chunks.append(data)
        return len(data)

    def hexdigest(self) -> str:
        return self._hasher.hexdigest()

    def collected_bytes(self) -> bytes:
        return b"".join(self._chunks)


class _NonCallableWrite:
    write = 123


class _NonCallableRead:
    read = 123


def _assert_raises(
    exc_type: type[BaseException] | tuple[type[BaseException], ...],
    criterion: str,
    fn: Any,
    *args: Any,
    **kwargs: Any,
) -> BaseException:
    try:
        fn(*args, **kwargs)
    except exc_type as exc:
        return exc
    expected_name = (
        "|".join(t.__name__ for t in exc_type)
        if isinstance(exc_type, tuple)
        else exc_type.__name__
    )
    pytest.fail(f"{criterion}: se esperaba {expected_name} al invocar {fn}")


def _write_hermetic_dst_tzif(tz_root: Path) -> None:
    tz_dir = tz_root / "Test"
    tz_dir.mkdir(parents=True, exist_ok=True)
    hdr = b"TZif" + b"\x00" + b"\x00" * 15 + struct.pack(">6i", 0, 0, 0, 2, 2, 8)
    times = struct.pack(">2i", 1741503600, 1762063200)
    tidx = bytes([0, 1])
    ttinfo = struct.pack(">iBB", -14400, 1, 0) + struct.pack(">iBB", -18000, 0, 4)
    abbr = b"EDT\x00EST\x00"
    (tz_dir / "DST").write_bytes(hdr + times + tidx + ttinfo + abbr)


def _load_pyproject() -> dict[str, Any]:
    raw = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    try:
        import tomllib  # type: ignore[import-not-found]
    except ImportError:
        try:
            import tomli as tomllib  # type: ignore[import-not-found,no-redef]
        except ImportError:
            tomllib = None  # type: ignore[assignment]
    if tomllib is not None:
        return tomllib.loads(raw)  # type: ignore[no-any-return]

    # Minimal stdlib fallback only when running on Python <3.11 without tomli.
    import ast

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


def _extract_yaml_job(yml_text: str, job_name: str) -> str:
    jobs_match = re.search(r"^jobs:\s*$", yml_text, re.MULTILINE)
    if not jobs_match:
        return ""
    after_jobs = yml_text[jobs_match.end():]
    start_match = re.search(rf"^  {re.escape(job_name)}:\s*(?:#.*)?$", after_jobs, re.MULTILINE)
    if not start_match:
        return ""
    body = after_jobs[start_match.start():]
    next_job = re.search(r"^  [A-Za-z0-9_-]+:\s*(?:#.*)?$", body[1:], re.MULTILINE)
    if next_job:
        return body[: next_job.start() + 1]
    return body


# ---------------------------------------------------------------------------
# F3_01: Streaming dump() con memoria acotada y validacion fail-fast
# ---------------------------------------------------------------------------


class TestF301StreamingDump:
    @pytest.mark.parametrize(
        ("mode_name", "dump_kwargs"),
        [
            ("plain", {}),
            ("with_crc", {"with_crc": True}),
            ("hmac_bytes", {"hmac_key": b"k" * 32}),
            ("hmac_bytearray", {"hmac_key": bytearray(b"k" * 32)}),
            ("hmac_memoryview", {"hmac_key": memoryview(b"k" * 32)}),
        ],
    )
    def test_f3_01_streaming_dump_byte_parity_all_modes(
        self,
        tmp_path: Path,
        mode_name: str,
        dump_kwargs: dict[str, Any],
    ) -> None:
        reg = mscs.Registry()
        for cls in (_F301Point, OrderedDict, defaultdict, _F301SubList, _F301SubInt, _F301Custom):
            reg.register(cls)

        _write_hermetic_dst_tzif(tmp_path)
        prev_tzpath = list(zoneinfo.TZPATH)
        zoneinfo.reset_tzpath([str(tmp_path)])
        try:
            cyc_list: list[Any] = [1, "a"]
            cyc_list.append(cyc_list)

            cyc_dict: dict[str, Any] = {"nested": [10, 20]}
            cyc_dict["self"] = cyc_dict

            sub_list = _F301SubList([7, 8], tag="SL")
            sub_list.append(sub_list)

            dd: defaultdict[str, list[int]] = defaultdict(list, {"x": [1, 2]})
            od = OrderedDict([("z", 1), ("a", 2)])

            payload: dict[str, Any] = {
                "cyc_list": cyc_list,
                "cyc_dict": cyc_dict,
                "dt_utc": datetime(2025, 11, 2, 1, 30, tzinfo=timezone.utc, fold=0),
                "dt_fold1": datetime(2025, 11, 2, 1, 30, fold=1),
                "time_fold1": time(1, 30, fold=1),
                "dt_zi0": datetime(2025, 11, 2, 1, 30, fold=0, tzinfo=ZoneInfo("Test/DST")),
                "dt_zi1": datetime(2025, 11, 2, 1, 30, fold=1, tzinfo=ZoneInfo("Test/DST")),
                "point": _F301Point(3, 4),
                "ordered": od,
                "default": dd,
                "sub_list": sub_list,
                "sub_int": _F301SubInt(99, tag="SI"),
                "custom": _F301Custom(42),
            }
            if np is not None:
                payload["ndarray"] = np.arange(12, dtype=np.float32).reshape(3, 4)
            if torch is not None:
                payload["tensor"] = torch.arange(12, dtype=torch.float32).reshape(3, 4)

            expected = mscs.dumps(payload, registry=reg, **dump_kwargs)
            sink = _MinimalSink(capture=True)
            mscs.dump(payload, sink, registry=reg, **dump_kwargs)
            streamed = sink.collected_bytes()

            assert streamed == expected, (
                f"F3_01_streaming_dump: paridad byte a byte rota en modo={mode_name}"
            )
            assert sink.hexdigest() == hashlib.sha256(expected).hexdigest(), (
                f"F3_01_streaming_dump: digest sha256 difiere en modo={mode_name}"
            )

            load_kwargs: dict[str, Any] = {"registry": reg}
            if "hmac_key" in dump_kwargs:
                load_kwargs["hmac_key"] = dump_kwargs["hmac_key"]
            restored = mscs.load(io.BytesIO(streamed), **load_kwargs)
            assert restored["cyc_list"][2] is restored["cyc_list"], (
                f"F3_01_streaming_dump: ciclo en lista perdido tras load() en modo={mode_name}"
            )
            assert restored["dt_zi1"].fold == 1 and isinstance(restored["dt_zi1"].tzinfo, ZoneInfo), (
                f"F3_01_streaming_dump: ZoneInfo/fold=1 perdido tras load() en modo={mode_name}"
            )
            assert type(restored["sub_list"]) is _F301SubList and restored["sub_list"].tag == "SL", (
                f"F3_01_streaming_dump: subclase registrada perdida en modo={mode_name}"
            )
        finally:
            zoneinfo.reset_tzpath(prev_tzpath)

    @pytest.mark.parametrize(
        ("mode_name", "dump_kwargs"),
        [
            ("plain", {}),
            ("with_crc", {"with_crc": True}),
            ("hmac_key", {"hmac_key": b"k" * 32}),
        ],
    )
    def test_f3_01_streaming_dump_peak_memory_under_4mib(
        self,
        mode_name: str,
        dump_kwargs: dict[str, Any],
    ) -> None:
        payload = [bytes([i % 251]) * (256 * 1024) for i in range(64)]
        blob = mscs.dumps(payload, **dump_kwargs)
        expected_digest = hashlib.sha256(blob).hexdigest()
        del blob
        gc.collect()

        sink = _MinimalSink(capture=False)
        if tracemalloc.is_tracing():
            tracemalloc.stop()
        tracemalloc.start()
        try:
            mscs.dump(payload, sink, **dump_kwargs)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        assert sink.write_calls > 1, (
            f"F3_01_streaming_dump: modo={mode_name} esperaba > 1 chunk en 16 MiB, obtuvo {sink.write_calls}"
        )
        assert sink.hexdigest() == expected_digest, (
            f"F3_01_streaming_dump: modo={mode_name} sha256 de streaming difiere de dumps()"
        )
        assert peak < 4 * 1024 * 1024, (
            f"F3_01_streaming_dump: modo={mode_name} pico tracemalloc {peak} >= 4 MiB"
        )

    def test_f3_01_fail_fast_validation_zero_writes(self) -> None:
        for fn in (mscs.dump, mscs.dump_compressed):
            sink_crc_hmac = _MinimalSink()
            _assert_raises(
                (mscs.MSCEncodeError, ValueError),
                "F3_01_streaming_dump",
                fn,
                [1, 2],
                sink_crc_hmac,
                with_crc=True,
                hmac_key=b"k" * 32,
            )
            assert sink_crc_hmac.write_calls == 0, (
                f"F3_01_streaming_dump: {fn.__name__} escribio antes de rechazar with_crc+hmac_key"
            )

            for bad_depth in (True, -1):
                sink_depth = _MinimalSink()
                _assert_raises(
                    ValueError,
                    "F3_01_streaming_dump",
                    fn,
                    [1, 2],
                    sink_depth,
                    max_depth=bad_depth,
                )
                assert sink_depth.write_calls == 0, (
                    f"F3_01_streaming_dump: {fn.__name__} escribio con max_depth={bad_depth!r}"
                )

            sink_hmac = _MinimalSink()
            _assert_raises(
                TypeError,
                "F3_01_streaming_dump",
                fn,
                [1, 2],
                sink_hmac,
                hmac_key="bad",
            )
            assert sink_hmac.write_calls == 0, (
                f"F3_01_streaming_dump: {fn.__name__} escribio con hmac_key invalido"
            )

            sink_reg = _MinimalSink()
            _assert_raises(
                TypeError,
                "F3_01_streaming_dump",
                fn,
                [1, 2],
                sink_reg,
                registry="bad",
            )
            assert sink_reg.write_calls == 0, (
                f"F3_01_streaming_dump: {fn.__name__} escribio con registry invalido"
            )

            for bad_sink in (object(), _NonCallableWrite()):
                _assert_raises(
                    TypeError,
                    "F3_01_streaming_dump",
                    fn,
                    [1, 2],
                    bad_sink,
                )

        for bad_level in (True, 10, -2):
            sink_level = _MinimalSink()
            _assert_raises(
                ValueError,
                "F3_01_streaming_dump",
                mscs.dump_compressed,
                [1, 2],
                sink_level,
                level=bad_level,
            )
            assert sink_level.write_calls == 0, (
                f"F3_01_streaming_dump: dump_compressed escribio con level={bad_level!r}"
            )

        for load_fn in (mscs.load, mscs.load_compressed):
            for bad_source in (object(), _NonCallableRead()):
                _assert_raises(
                    TypeError,
                    "F3_01_streaming_dump",
                    load_fn,
                    bad_source,
                )


# ---------------------------------------------------------------------------
# F3_02: Metadatos de release v2.7.0, sdist y documentacion
# ---------------------------------------------------------------------------


class TestF302ReleaseMetadataAndSdist:
    def test_f3_02_version_matches_pyproject(self) -> None:
        pyproject = _load_pyproject()
        project_version = pyproject["project"]["version"]
        assert mscs.__version__ == "2.7.0", (
            f"F3_02_release_metadata_y_sdist: mscs.__version__={mscs.__version__!r}, esperado '2.7.0'"
        )
        assert project_version == "2.7.0", (
            f"F3_02_release_metadata_y_sdist: pyproject version={project_version!r}, esperado '2.7.0'"
        )

    def test_f3_02_sdist_include_exclude_and_gitignore(self) -> None:
        pyproject = _load_pyproject()
        sdist = pyproject["tool"]["hatch"]["build"]["targets"]["sdist"]
        include_list = list(sdist["include"])
        exclude_list = list(sdist["exclude"])

        expected_includes = (
            "/src/mscs/",
            "/tests/",
            "/scripts/",
            "/README.md",
            "/CHANGELOG.md",
            "/LICENSE",
            "/pyproject.toml",
            "/SECURITY.md",
            "/.gitignore",
        )
        for item in expected_includes:
            assert item in include_list, (
                f"F3_02_release_metadata_y_sdist: falta ruta anclada {item!r} en sdist.include"
            )
        assert all(item.startswith("/") for item in include_list), (
            f"F3_02_release_metadata_y_sdist: sdist.include contiene rutas sin anclar en raiz: {include_list!r}"
        )

        for excluded in ("/.forja/", "/_criba/", "RELEASING.md"):
            assert excluded in exclude_list, (
                f"F3_02_release_metadata_y_sdist: falta {excluded!r} en sdist.exclude"
            )

        gitignore_lines = [
            line.strip()
            for line in (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
        ]
        assert "/.forja/" in gitignore_lines, (
            "F3_02_release_metadata_y_sdist: .gitignore debe incluir '/.forja/'"
        )

    def test_f3_02_readme_and_changelog_updated(self) -> None:
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")

        assert "**2.7.0**" in readme, (
            "F3_02_release_metadata_y_sdist: README.md debe contener '**2.7.0**'"
        )
        assert "Registry" in readme and "unregister" in readme, (
            "F3_02_release_metadata_y_sdist: README.md debe documentar Registry y unregister"
        )
        assert "## [2.7.0]" in changelog, (
            "F3_02_release_metadata_y_sdist: CHANGELOG.md debe contener '## [2.7.0]'"
        )

    def test_f3_02_check_release_script_passes_for_v270(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "check_release.py"), "--tag", "v2.7.0"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, (
            "F3_02_release_metadata_y_sdist: check_release.py --tag v2.7.0 fallo "
            f"(rc={proc.returncode}, stdout={proc.stdout!r}, stderr={proc.stderr!r})"
        )


# ---------------------------------------------------------------------------
# F3_03: Endurecimiento de workflows CI y Release
# ---------------------------------------------------------------------------


class TestF303WorkflowsHardening:
    def test_f3_03_ci_quality_job_runs_ruff_and_mypy_strict(self) -> None:
        ci_text = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        quality_block = _extract_yaml_job(ci_text, "quality")
        assert quality_block, (
            "F3_03_workflows_hardening: falta el job 'quality:' en .github/workflows/ci.yml"
        )
        assert re.search(
            r"ruff\s+check\b[^\n]*\bsrc\b[^\n]*\btests\b[^\n]*\bscripts\b",
            quality_block,
        ), (
            "F3_03_workflows_hardening: job 'quality:' debe ejecutar 'ruff check src tests scripts'"
        )
        assert re.search(
            r"mypy\b[^\n]*(?:--strict[^\n]*\bsrc\b|\bsrc\b[^\n]*--strict)",
            quality_block,
        ), (
            "F3_03_workflows_hardening: job 'quality:' debe ejecutar 'mypy --strict' sobre src"
        )

    def test_f3_03_ci_tests_and_optional_enforce_pytest_w_error(self) -> None:
        ci_text = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        tests_block = _extract_yaml_job(ci_text, "tests")
        optional_block = _extract_yaml_job(ci_text, "optional")

        assert tests_block and re.search(r"pytest\b[^\n]*-W\s*error\b", tests_block), (
            "F3_03_workflows_hardening: job 'tests:' debe ejecutar 'pytest -W error'"
        )
        assert optional_block and re.search(r"pytest\b[^\n]*-W\s*error\b", optional_block), (
            "F3_03_workflows_hardening: job 'optional:' debe ejecutar 'pytest -W error'"
        )

    def test_f3_03_ci_optional_installs_no_deps_and_validates_specs(self) -> None:
        ci_text = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        optional_block = _extract_yaml_job(ci_text, "optional")
        assert optional_block, (
            "F3_03_workflows_hardening: falta el job 'optional:' en .github/workflows/ci.yml"
        )

        numpy_match = re.search(r"pip\s+install\b[^\n]*\$NUMPY_SPEC", optional_block)
        torch_match = re.search(r"pip\s+install\b[^\n]*\$TORCH_SPEC", optional_block)
        assert numpy_match and torch_match, (
            "F3_03_workflows_hardening: job 'optional:' debe instalar $NUMPY_SPEC y $TORCH_SPEC"
        )

        editable_no_deps = re.search(
            r"pip\s+install\b[^\n]*(?:--no-deps[^\n]*-e\s+[\"']?\.[\"']?(?:\s|$)|-e\s+[\"']?\.[\"']?[^\n]*--no-deps)",
            optional_block,
        )
        assert editable_no_deps is not None, (
            "F3_03_workflows_hardening: job 'optional:' debe instalar editable '.' con --no-deps"
        )
        assert editable_no_deps.start() > max(numpy_match.end(), torch_match.end()), (
            "F3_03_workflows_hardening: instalacion editable '--no-deps' debe ir tras $NUMPY_SPEC/$TORCH_SPEC"
        )

        has_runtime_spec_assert = (
            optional_block.count("NUMPY_SPEC") >= 2
            and optional_block.count("TORCH_SPEC") >= 2
            and re.search(r"\bassert\b", optional_block) is not None
            and "numpy" in optional_block
            and "torch" in optional_block
        )
        assert has_runtime_spec_assert, (
            "F3_03_workflows_hardening: job 'optional:' debe validar en runtime NUMPY_SPEC y TORCH_SPEC con assert"
        )

    def test_f3_03_release_workflow_attestations_and_clobber(self) -> None:
        release_text = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")

        pypi_match = re.search(r"uses:\s*pypa/gh-action-pypi-publish\b", release_text)
        assert pypi_match is not None, (
            "F3_03_workflows_hardening: falta pypa/gh-action-pypi-publish en release.yml"
        )
        after_pypi = release_text[pypi_match.start():]
        next_step = re.search(r"^\s*-\s+(?:name|uses|run):|\n\s{2}[A-Za-z0-9_-]+:", after_pypi[1:], re.MULTILINE)
        pypi_step = after_pypi[: next_step.start() + 1] if next_step else after_pypi
        assert re.search(r"^\s*attestations:\s*true\b", pypi_step, re.MULTILINE), (
            "F3_03_workflows_hardening: pypa/gh-action-pypi-publish debe activar 'attestations: true'"
        )

        upload_match = re.search(r"gh\s+release\s+upload\b[^\n]*(?:\\\n[^\n]*)*", release_text)
        assert upload_match is not None and "--clobber" in upload_match.group(0), (
            "F3_03_workflows_hardening: 'gh release upload' debe incluir '--clobber'"
        )
