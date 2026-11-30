"""Oráculo ejecutable ciego para los criterios H-01 a H-07 de la Fase 1."""

from __future__ import annotations

import dataclasses
import decimal
import enum
import inspect
import io
import struct
import sys
import tracemalloc
from pathlib import Path
from typing import ClassVar

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import mscs
from mscs import _core as core

_HEADER_V2 = b"MSCS\x02\x00"


@pytest.fixture(autouse=True)
def _restore_registry():
    previous = dict(core._registry)
    yield
    core._registry.clear()
    core._registry.update(previous)


def _wire_str(s: str) -> bytes:
    raw = s.encode("utf-8")
    return core._STR + struct.pack("<I", len(raw)) + raw


def _wire_int(val: int) -> bytes:
    if val == 0:
        raw = b"\x00"
    else:
        n_bytes = (val.bit_length() + 8) // 8
        raw = val.to_bytes(n_bytes, "little", signed=True)
    return core._INT + struct.pack("<H", len(raw)) + raw


def _wire_ref(ref_id: int) -> bytes:
    return core._REF + struct.pack("<I", ref_id)


# ---------------------------------------------------------------------------
# Modelos de prueba para H-01, H-02, H-03, H-05, H-07
# ---------------------------------------------------------------------------


class _GuardedSlots:
    __slots__ = ("items",)
    seen_types: ClassVar[list[type]] = []

    def __setattr__(self, k: str, v: object) -> None:
        if k == "items":
            for elem in v:  # type: ignore[attr-defined]
                type(self).seen_types.append(type(elem))
            object.__setattr__(self, k, tuple(v))  # type: ignore[arg-type]
        else:
            object.__setattr__(self, k, v)


@dataclasses.dataclass
class _PropDataclass:
    items: object
    seen_types: ClassVar[list[type]] = []

    @property
    def items(self) -> object:
        return self._items

    @items.setter
    def items(self, v: object) -> None:
        for elem in v:  # type: ignore[attr-defined]
            type(self).seen_types.append(type(elem))
        self._items = tuple(v)  # type: ignore[arg-type]


@dataclasses.dataclass
class _Box:
    items: list


class _Reader:
    saw_pending: ClassVar[bool] = False
    setstate_calls: ClassVar[int] = 0

    def __init__(self, box: _Box) -> None:
        self.box = box
        self.snapshot: tuple = ()

    def __getstate__(self) -> dict:
        return {"box": self.box}

    def __setstate__(self, state: dict) -> None:
        type(self).setstate_calls += 1
        box = state["box"]
        for elem in box.items:
            if isinstance(elem, core._Pending):
                type(self).saw_pending = True
        self.box = box
        self.snapshot = tuple(box.items)


_MISSING_CALLS: list[object] = []


class _ProbeEnum(enum.Enum):
    A = 1

    @classmethod
    def _missing_(cls, value: object) -> object:
        _MISSING_CALLS.append(value)
        return cls.A


@dataclasses.dataclass(frozen=True)
class _FrozenKey:
    x: object = None


class _StreamList(list):
    def __len__(self) -> int:
        return 5

    def __iter__(self):
        for i in range(5):
            yield [i, i * 10]


@dataclasses.dataclass(frozen=True)
class _NoReprKey:
    val: int

    def __repr__(self) -> str:
        raise AssertionError("H03: __repr__ no debe invocarse al serializar sets")


class _StateHolder:
    saw_pending: ClassVar[bool] = False
    calls: ClassVar[int] = 0

    def __init__(self) -> None:
        self.state: object = None

    def __getstate__(self) -> object:
        return self.state

    def __setstate__(self, state: object) -> None:
        type(self).calls += 1
        if isinstance(state, core._Pending):
            type(self).saw_pending = True
        self.state = state


class _NormalObj:
    pass


class _HybridObj:
    __slots__ = ("slot_a", "__dict__")


class _SpyStream:
    def __init__(self, data: bytes = b"") -> None:
        self._bio = io.BytesIO(data)
        self.reads: list[int] = []

    def read(self, n: int = -1) -> bytes:
        self.reads.append(n)
        return self._bio.read(n)


# ---------------------------------------------------------------------------
# H-01: _Pending no escapa a métodos de usuario
# ---------------------------------------------------------------------------


def test_h01_guarded_slots_setattr_never_sees_pending():
    mscs.register(_GuardedSlots)
    _GuardedSlots.seen_types.clear()

    g = _GuardedSlots()
    t = (g,)
    object.__setattr__(g, "items", [t])

    restored = mscs.loads(mscs.dumps(t))

    assert core._Pending not in _GuardedSlots.seen_types, (
        f"H01: __setattr__ observó _Pending: {_GuardedSlots.seen_types}"
    )
    assert isinstance(restored[0].items, tuple), "H01: __setattr__ debía convertir items a tuple"
    assert not isinstance(restored[0].items[0], core._Pending), (
        "H01: restored[0].items[0] quedó como _Pending"
    )
    assert restored[0].items[0] is restored, (
        "H01: restored[0].items[0] debe referenciar a la tupla raíz restaurada"
    )


def test_h01_dataclass_property_setter_never_sees_pending():
    mscs.register(_PropDataclass)
    _PropDataclass.seen_types.clear()

    obj = _PropDataclass(())
    t = (obj,)
    obj._items = [t]

    restored = mscs.loads(mscs.dumps(t))

    assert core._Pending not in _PropDataclass.seen_types, (
        f"H01: @property.setter observó _Pending: {_PropDataclass.seen_types}"
    )
    assert isinstance(restored[0].items, tuple), "H01: @property.setter debía producir tuple"
    assert not isinstance(restored[0].items[0], core._Pending), (
        "H01: restored[0].items[0] quedó como _Pending"
    )
    assert restored[0].items[0] is restored, (
        "H01: restored[0].items[0] debe ser restored"
    )


def test_h01_setstate_with_pending_cycle_fails_closed():
    mscs.register(_Box)
    mscs.register(_Reader)
    _Reader.saw_pending = False
    _Reader.setstate_calls = 0

    box = _Box([])
    reader = _Reader(box)
    t2 = (box, reader)
    box.items.append(t2)

    payload = mscs.dumps(t2)
    with pytest.raises(mscs.MSCDecodeError):
        mscs.loads(payload)

    assert not _Reader.saw_pending, "H01: __setstate__ observó _Pending"
    assert _Reader.setstate_calls == 0, "H01: __setstate__ no debió invocarse con subgrafo pendiente"


def test_h01_enum_missing_never_invoked_on_pending_container():
    mscs.register(_ProbeEnum)
    _MISSING_CALLS.clear()

    payload = (
        _HEADER_V2
        + core._TUPLE
        + struct.pack("<I", 1)
        + core._ENUM
        + _wire_str(core._class_key(_ProbeEnum))
        + core._LIST
        + struct.pack("<I", 1)
        + _wire_ref(0)
    )

    with pytest.raises(mscs.MSCDecodeError):
        mscs.loads(payload)

    assert _MISSING_CALLS == [], f"H01: Enum._missing_ fue invocado con {_MISSING_CALLS!r}"


# ---------------------------------------------------------------------------
# H-02: Hashables con atributos diferidos hacia tupla ancestro son rechazados
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("container_tag", ["frozenset", "set", "dict"])
def test_h02_deferred_frozen_key_in_hash_container_rejected(container_tag: str):
    mscs.register(_FrozenKey)

    obj_bytes = (
        core._OBJ
        + _wire_str(core._class_key(_FrozenKey))
        + core._DICT
        + struct.pack("<I", 1)
        + _wire_str("x")
        + _wire_ref(0)
    )

    if container_tag == "frozenset":
        container_bytes = core._FROZENSET + struct.pack("<I", 1) + obj_bytes
    elif container_tag == "set":
        container_bytes = core._SET + struct.pack("<I", 1) + obj_bytes
    else:
        container_bytes = core._DICT + struct.pack("<I", 1) + obj_bytes + _wire_int(1)

    payload = _HEADER_V2 + core._TUPLE + struct.pack("<I", 1) + container_bytes

    with pytest.raises(mscs.MSCDecodeError):
        mscs.loads(payload)


# ---------------------------------------------------------------------------
# H-03: Referencias fuertes en _Encoder, sets sin repr() y Decimal > 65535
# ---------------------------------------------------------------------------


def test_h03_encoder_retains_strong_refs_for_dynamic_iterables():
    result = mscs.loads(mscs.dumps(_StreamList()))
    assert result == [[0, 0], [1, 10], [2, 20], [3, 30], [4, 40]], (
        f"H03: falso _REF por reutilización de id(): {result!r}"
    )


def test_h03_large_int_in_set_and_frozenset_roundtrip():
    big = 10**5000
    s = {big, 7}
    fs = frozenset([big, 7])

    assert mscs.loads(mscs.dumps(s)) == s, "H03: fallo round-trip set con int > 4300 dígitos"
    assert mscs.loads(mscs.dumps(fs)) == fs, "H03: fallo round-trip frozenset con int > 4300 dígitos"


def test_h03_simple_scalar_sets_deterministic_bytes():
    big = 10**5000
    s_big_alt = {7}
    s_big_alt.add(big)

    pairs = [
        ({"b", "a", "c"}, {"c", "a", "b"}),
        ({3, 1, 2}, {2, 3, 1}),
        ({big, 7}, s_big_alt),
        (frozenset(["b", "a", "c"]), frozenset(["c", "a", "b"])),
        (frozenset([3, 1, 2]), frozenset([2, 3, 1])),
        (frozenset([big, 7]), frozenset([7, big])),
    ]

    for s1, s2 in pairs:
        b1 = mscs.dumps(s1)
        b2 = mscs.dumps(s2)
        assert b1 == b2, "H03: la serialización de set/frozenset escalar no es determinista"
        assert mscs.loads(b1) == s1, "H03: round-trip inválido en set/frozenset determinista"


def test_h03_shared_deep_tuple_and_norepr_object_in_set():
    mscs.register(_NoReprKey)

    v: tuple = (0, 0)
    for _ in range(18):
        v = (v, v)
    shared_set = {v, 1}

    tracemalloc.start()
    try:
        data_shared = mscs.dumps(shared_set)
        _, peak_shared = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak_shared < 250_000, (
        f"H03: pico de memoria excesivo en set con tupla compartida: {peak_shared} bytes"
    )
    assert mscs.loads(data_shared, max_hash_work=2_000_000) == shared_set, (
        "H03: round-trip inválido en tupla compartida"
    )

    norepr_set = {_NoReprKey(1), _NoReprKey(2)}
    norepr_fset = frozenset([_NoReprKey(3), _NoReprKey(4)])

    tracemalloc.start()
    try:
        data_obj_s = mscs.dumps(norepr_set)
        data_obj_fs = mscs.dumps(norepr_fset)
        _, peak_obj = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak_obj < 250_000, f"H03: pico de memoria excesivo en set de objetos: {peak_obj} bytes"
    assert mscs.loads(data_obj_s) == norepr_set, "H03: round-trip inválido en set de _NoReprKey"
    assert mscs.loads(data_obj_fs) == norepr_fset, (
        "H03: round-trip inválido en frozenset de _NoReprKey"
    )


def test_h03_oversized_decimal_raises_encode_error():
    with decimal.localcontext() as ctx:
        ctx.prec = 70000
        big_dec = decimal.Decimal("1" * 66000)
        with pytest.raises(mscs.MSCEncodeError):
            mscs.dumps(big_dec)


# ---------------------------------------------------------------------------
# H-04: Validación estricta de meta y shape en _NDARRAY y _TENSOR
# ---------------------------------------------------------------------------


def test_h04_ndarray_meta_pipe_bomb_rejected_low_memory():
    pytest.importorskip("numpy")
    payload = _HEADER_V2 + core._NDARRAY + _wire_str("|" * 2_000_000) + struct.pack("<I", 0)

    tracemalloc.start()
    try:
        with pytest.raises(mscs.MSCDecodeError):
            mscs.loads(payload)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak < 6_000_000, f"H04: pico de memoria excesivo en _NDARRAY meta: {peak} bytes"


def test_h04_tensor_meta_pipe_bomb_rejected_low_memory():
    pytest.importorskip("torch")
    payload = _HEADER_V2 + core._TENSOR + _wire_str("|" * 2_000_000) + struct.pack("<I", 0)

    tracemalloc.start()
    try:
        with pytest.raises(mscs.MSCDecodeError):
            mscs.loads(payload)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak < 6_000_000, f"H04: pico de memoria excesivo en _TENSOR meta: {peak} bytes"


@pytest.mark.parametrize("meta", ["float32|1|0|extra", "float32|1|2"])
def test_h04_tensor_meta_fields_and_requires_grad_rejected(meta: str):
    pytest.importorskip("torch")
    raw = b"\x00\x00\x00\x00"
    payload = _HEADER_V2 + core._TENSOR + _wire_str(meta) + struct.pack("<I", len(raw)) + raw

    with pytest.raises(mscs.MSCDecodeError):
        mscs.loads(payload)


@pytest.mark.parametrize("bad_shape", ["-1", "+1", " 1 ", "1xx2", "\u0661"])
def test_h04_ndarray_strict_shape_rejected(bad_shape: str):
    pytest.importorskip("numpy")
    raw = b"\x00\x00\x00\x00"
    meta = f"float32|{bad_shape}"
    payload = _HEADER_V2 + core._NDARRAY + _wire_str(meta) + struct.pack("<I", len(raw)) + raw

    with pytest.raises(mscs.MSCDecodeError):
        mscs.loads(payload)


@pytest.mark.parametrize("bad_shape", ["-1", "+1", " 1 ", "1xx2", "\u0661"])
def test_h04_tensor_strict_shape_rejected(bad_shape: str):
    pytest.importorskip("torch")
    raw = b"\x00\x00\x00\x00"
    meta = f"float32|{bad_shape}|0"
    payload = _HEADER_V2 + core._TENSOR + _wire_str(meta) + struct.pack("<I", len(raw)) + raw

    with pytest.raises(mscs.MSCDecodeError):
        mscs.loads(payload)


# ---------------------------------------------------------------------------
# H-05: Resolución y chequeos de subgrafo iterativos sin RecursionError
# ---------------------------------------------------------------------------


def test_h05_iterative_cascade_1500_pending_tuples():
    count = 1500
    parts = [
        _HEADER_V2,
        core._TUPLE,
        struct.pack("<I", 1),
        core._LIST,
        struct.pack("<I", count),
    ]
    for i in range(count):
        target_ref = 0 if i == 0 else i + 1
        parts.append(core._TUPLE)
        parts.append(struct.pack("<I", 1))
        parts.append(_wire_ref(target_ref))

    payload = b"".join(parts)
    res = mscs.loads(payload)

    assert isinstance(res, tuple) and len(res[0]) == count, (
        "H05: estructura inesperada tras cascada de tuplas"
    )
    cur = res[0][-1]
    for _ in range(count):
        cur = cur[0]
    assert cur is res, "H05: la cadena de 1500 tuplas no encadena de vuelta hasta res"


def test_h05_iterative_pending_subgraph_check_in_obj_setstate():
    mscs.register(_StateHolder)
    _StateHolder.saw_pending = False
    _StateHolder.calls = 0

    chain_len = 1500

    # Caso 1: cadena de 1500 listas terminada en _REF(0) (pendiente) dentro de __setstate__
    pending_parts = [
        _HEADER_V2,
        core._TUPLE,
        struct.pack("<I", 2),
        core._LIST,
        struct.pack("<I", chain_len),
    ]
    for i in range(chain_len):
        pending_parts.append(core._LIST)
        pending_parts.append(struct.pack("<I", 1))
        pending_parts.append(_wire_ref(0 if i == 0 else i + 1))
    pending_parts.append(core._OBJ)
    pending_parts.append(_wire_str(core._class_key(_StateHolder)))
    pending_parts.append(_wire_ref(chain_len + 1))

    with pytest.raises(mscs.MSCDecodeError):
        mscs.loads(b"".join(pending_parts))
    assert not _StateHolder.saw_pending, "H05: __setstate__ observó _Pending"

    # Caso 2: cadena de 1500 listas sin pendientes dentro de __setstate__
    valid_parts = [
        _HEADER_V2,
        core._TUPLE,
        struct.pack("<I", 2),
        core._LIST,
        struct.pack("<I", chain_len),
    ]
    for i in range(chain_len):
        valid_parts.append(core._LIST)
        valid_parts.append(struct.pack("<I", 1))
        valid_parts.append(_wire_int(42) if i == 0 else _wire_ref(i + 1))
    valid_parts.append(core._OBJ)
    valid_parts.append(_wire_str(core._class_key(_StateHolder)))
    valid_parts.append(_wire_ref(chain_len + 1))

    res = mscs.loads(b"".join(valid_parts))
    cur = res[1].state
    for _ in range(chain_len):
        cur = cur[0]
    assert cur == 42, f"H05: cadena válida en __setstate__ alterada: {cur!r}"


# ---------------------------------------------------------------------------
# H-06: Validación de parámetros en API pública antes de leer streams/headers
# ---------------------------------------------------------------------------


def test_h06_load_and_load_compressed_reject_negative_max_size_without_reading():
    spy_load = _SpyStream(_HEADER_V2 + core._NONE)
    with pytest.raises(ValueError):
        mscs.load(spy_load, max_size=-2)
    assert spy_load.reads == [], f"H06: load leyó del stream antes de validar max_size: {spy_load.reads}"

    spy_comp = _SpyStream(_HEADER_V2 + core._NONE)
    with pytest.raises(ValueError):
        mscs.load_compressed(spy_comp, max_size=-20)
    assert spy_comp.reads == [], (
        f"H06: load_compressed leyó del stream antes de validar max_size: {spy_comp.reads}"
    )


@pytest.mark.parametrize("bad_val", [-1, True, False, 1.5, "10"])
def test_h06_non_negative_strict_int_params_rejected(bad_val: object):
    assert "max_depth" in inspect.signature(mscs.dumps).parameters, (
        "H06: dumps debe exponer max_depth"
    )
    assert {"max_size", "max_depth", "max_hash_work"} <= set(
        inspect.signature(mscs.loads).parameters
    ), "H06: loads debe exponer max_size, max_depth y max_hash_work"

    api_funcs = [
        mscs.dumps,
        mscs.dump,
        mscs.loads,
        mscs.load,
        mscs.dump_compressed,
        mscs.load_compressed,
    ]
    sample_payload = _HEADER_V2 + core._NONE

    for fn in api_funcs:
        sig = inspect.signature(fn)
        params = sig.parameters
        req_pos = sum(
            1
            for p in params.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            and p.default is inspect.Parameter.empty
        )

        for param_name in ("max_size", "max_depth", "max_hash_work"):
            if param_name not in params:
                continue
            kwargs = {param_name: bad_val}
            if fn is mscs.dumps:
                with pytest.raises(ValueError):
                    fn(None, **kwargs)
            elif fn is mscs.dump:
                with pytest.raises(ValueError):
                    fn(None, io.BytesIO(), **kwargs)
            elif fn is mscs.dump_compressed:
                if req_pos >= 2:
                    with pytest.raises(ValueError):
                        fn(None, io.BytesIO(), **kwargs)
                else:
                    with pytest.raises(ValueError):
                        fn(None, **kwargs)
            elif fn is mscs.loads:
                with pytest.raises(ValueError):
                    fn(sample_payload, **kwargs)
            else:
                spy = _SpyStream(sample_payload)
                with pytest.raises(ValueError):
                    fn(spy, **kwargs)
                assert spy.reads == [], (
                    f"H06: {fn.__name__} leyó del stream antes de validar {param_name}"
                )


@pytest.mark.parametrize("bad_key", ["texto", 123])
def test_h06_hmac_key_type_rejected_in_dumps_and_loads_including_v1(bad_key: object):
    with pytest.raises(TypeError):
        mscs.dumps(None, hmac_key=bad_key)

    with pytest.raises(TypeError):
        mscs.loads(_HEADER_V2 + core._NONE, hmac_key=bad_key)

    with pytest.raises(TypeError):
        mscs.loads(b"MSCS\x01\x00", hmac_key=bad_key)


# ---------------------------------------------------------------------------
# H-07: No clobber en claves duplicadas de _DICT y validación de estado en _OBJ
# ---------------------------------------------------------------------------


def test_h07_dict_duplicate_key_pending_does_not_clobber_later_value():
    payload = (
        _HEADER_V2
        + core._TUPLE
        + struct.pack("<I", 1)
        + core._DICT
        + struct.pack("<I", 2)
        + _wire_str("a")
        + _wire_ref(0)
        + _wire_str("a")
        + _wire_str("FINAL")
    )

    res = mscs.loads(payload)
    assert res[0]["a"] == "FINAL", (
        f"H07: fix-up de entrada previa sobreescribió 'FINAL': {res[0]!r}"
    )


@pytest.mark.parametrize("cls", [_NormalObj, _HybridObj])
def test_h07_obj_rejects_non_str_keys_and_non_dict_state(cls: type):
    mscs.register(cls)
    class_key = core._class_key(cls)

    bad_key_state = core._DICT + struct.pack("<I", 1) + _wire_int(123) + _wire_int(1)
    payload_bad_key = _HEADER_V2 + core._OBJ + _wire_str(class_key) + bad_key_state
    with pytest.raises(mscs.MSCDecodeError):
        mscs.loads(payload_bad_key)

    inner_pair = core._LIST + struct.pack("<I", 2) + _wire_str("x") + _wire_int(1)
    non_dict_state = core._LIST + struct.pack("<I", 1) + inner_pair
    payload_non_dict = _HEADER_V2 + core._OBJ + _wire_str(class_key) + non_dict_state
    with pytest.raises(mscs.MSCDecodeError):
        mscs.loads(payload_non_dict)
