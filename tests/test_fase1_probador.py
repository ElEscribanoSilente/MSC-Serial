"""Pruebas adversariales Fase 1 contra `mscs._core`."""

from __future__ import annotations

import dataclasses
import datetime
import decimal
import enum
import io
import struct
import sys
import tracemalloc
import uuid
import zlib
from pathlib import Path
from typing import ClassVar

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import mscs
from mscs import _core as core

_HEADER_V1 = b"MSCS\x01"
_HEADER_V2 = b"MSCS\x02\x00"


@pytest.fixture(autouse=True)
def _restore_registry():
    previous = dict(core._registry)
    yield
    core._registry.clear()
    core._registry.update(previous)


# ---------------------------------------------------------------------------
# Helpers de wire format y transporte
# ---------------------------------------------------------------------------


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


def _wire_frame(body: bytes, version: int = 2) -> bytes:
    if version == 1:
        return _HEADER_V1 + body
    if version == 2:
        return _HEADER_V2 + body
    raise ValueError(f"Versión no soportada en helper: {version}")


def _to_version(v2_payload: bytes, version: int) -> bytes:
    assert v2_payload.startswith(_HEADER_V2)
    return _wire_frame(v2_payload[len(_HEADER_V2):], version=version)


def _wrap_compressed(payload: bytes) -> io.BytesIO:
    comp = zlib.compress(payload)
    return io.BytesIO(struct.pack("<I", len(payload)) + comp)


def _decode_via(payload: bytes, transport: str, **kwargs):
    if transport == "loads":
        return mscs.loads(payload, **kwargs)
    if transport == "load":
        return mscs.load(io.BytesIO(payload), **kwargs)
    if transport == "load_compressed":
        return mscs.load_compressed(_wrap_compressed(payload), **kwargs)
    raise ValueError(f"Transporte desconocido: {transport}")


# ---------------------------------------------------------------------------
# Modelos de prueba
# ---------------------------------------------------------------------------


class _DefensiveSlots:
    __slots__ = ("items", "mapping", "__priv")
    seen_types: ClassVar[list[type]] = []

    def __setattr__(self, k: str, v: object) -> None:
        if k == "items":
            snapshot = []
            for elem in v:  # type: ignore[attr-defined]
                type(self).seen_types.append(type(elem))
                snapshot.append(elem)
            object.__setattr__(self, k, tuple(snapshot))
        elif k == "mapping":
            copied = {}
            for mk, mv in v.items():  # type: ignore[attr-defined]
                type(self).seen_types.append(type(mv))
                if isinstance(mv, list):
                    for sub in mv:
                        type(self).seen_types.append(type(sub))
                    copied[mk] = tuple(mv)
                else:
                    copied[mk] = mv
            object.__setattr__(self, k, copied)
        elif k == "_DefensiveSlots__priv":
            copied_priv = []
            for elem in v:  # type: ignore[attr-defined]
                type(self).seen_types.append(type(elem))
                copied_priv.append(elem)
            object.__setattr__(self, k, tuple(copied_priv))
        else:
            type(self).seen_types.append(type(v))
            object.__setattr__(self, k, v)

    def get_priv(self) -> object:
        return self.__priv

    def set_priv(self, val: object) -> None:
        object.__setattr__(self, "_DefensiveSlots__priv", val)


class _HybridBase:
    __slots__ = ("slot_a", "__base_priv")

    def get_base_priv(self) -> object:
        return self.__base_priv

    def set_base_priv(self, val: object) -> None:
        object.__setattr__(self, "_HybridBase__base_priv", val)


class _HybridSub(_HybridBase):
    __slots__ = ("__sub_priv", "__dict__")
    seen_types: ClassVar[list[type]] = []

    def __setattr__(self, k: str, v: object) -> None:
        type(self).seen_types.append(type(v))
        if isinstance(v, list):
            for elem in v:
                type(self).seen_types.append(type(elem))
            object.__setattr__(self, k, tuple(v))
        elif isinstance(v, dict):
            copied = {}
            for dk, dv in v.items():
                type(self).seen_types.append(type(dv))
                copied[dk] = dv
            object.__setattr__(self, k, copied)
        else:
            object.__setattr__(self, k, v)

    def get_sub_priv(self) -> object:
        return self.__sub_priv

    def set_sub_priv(self, val: object) -> None:
        object.__setattr__(self, "_HybridSub__sub_priv", val)


@dataclasses.dataclass
class _BoxWithList:
    items: list


class _SetstateReader:
    calls: ClassVar[int] = 0
    saw_pending: ClassVar[bool] = False

    def __init__(self, box: _BoxWithList) -> None:
        self.box = box

    def __getstate__(self) -> dict:
        return {"box": self.box}

    def __setstate__(self, state: dict) -> None:
        type(self).calls += 1
        for elem in state["box"].items:
            if isinstance(elem, core._Pending):
                type(self).saw_pending = True
        self.box = state["box"]


_ENUM_MISSING_SNAPSHOTS: list[object] = []


class _ProbeEnum(enum.Enum):
    A = 1

    @classmethod
    def _missing_(cls, value: object) -> object:
        if isinstance(value, dict):
            _ENUM_MISSING_SNAPSHOTS.append(dict(value))
        else:
            _ENUM_MISSING_SNAPSHOTS.append(value)
        return cls.A


@dataclasses.dataclass(frozen=True)
class _FrozenHashKey:
    x: object = None


class _UnregisteredObj:
    pass


class _UnregisteredCustomState:
    def __init__(self, val: object) -> None:
        self.val = val

    def __getstate__(self) -> object:
        return self.val


class _NoReprSlots:
    __slots__ = ("val",)

    def __init__(self, val: int) -> None:
        self.val = val

    def __hash__(self) -> int:
        return hash(self.val)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _NoReprSlots) and self.val == other.val

    def __repr__(self) -> str:
        raise AssertionError("No debe llamarse __repr__ sobre _NoReprSlots")


@dataclasses.dataclass(frozen=True)
class _NoReprFrozen:
    val: int

    def __repr__(self) -> str:
        raise AssertionError("No debe llamarse __repr__ sobre _NoReprFrozen")


class _PlainDictObj:
    pass


class _PureSlotsObj:
    __slots__ = ("a", "b")


class _HybridPlainObj:
    __slots__ = ("s", "__dict__")


@dataclasses.dataclass
class _SimpleDC:
    a: int
    b: str = "ok"


_OBJ_TEST_CLASSES: list[type] = [_PlainDictObj, _PureSlotsObj, _HybridPlainObj, _SimpleDC]

if sys.version_info >= (3, 10):
    @dataclasses.dataclass(slots=True)
    class _SlotsDC:
        a: int
        b: str = "ok"

    @dataclasses.dataclass(frozen=True, slots=True)
    class _FrozenSlotsDC:
        a: int
        b: str = "ok"

    _OBJ_TEST_CLASSES.extend([_SlotsDC, _FrozenSlotsDC])


class _LongNameTZ(datetime.tzinfo):
    def utcoffset(self, dt: datetime.datetime | None) -> datetime.timedelta:
        return datetime.timedelta(hours=2)

    def dst(self, dt: datetime.datetime | None) -> datetime.timedelta:
        return datetime.timedelta(0)

    def tzname(self, dt: datetime.datetime | None) -> str:
        return "Z" * 70_000


class _BigIsoDatetime(datetime.datetime):
    def isoformat(self, sep: str = "T", timespec: str = "auto") -> str:
        return super().isoformat(sep, timespec) + " " * 70_000


class _BigIsoTime(datetime.time):
    def isoformat(self, timespec: str = "auto") -> str:
        return super().isoformat(timespec) + " " * 70_000


class _SpyStream:
    def __init__(self, data: bytes) -> None:
        self._bio = io.BytesIO(data)
        self.reads: list[int] = []

    def read(self, n: int = -1) -> bytes:
        self.reads.append(n)
        return self._bio.read(n)


# ---------------------------------------------------------------------------
# 1. Paridad v1/v2, strict=True/False y transportes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.parametrize("transport", ["loads", "load", "load_compressed"])
def test_p1_deferred_attr_pending_never_leaks_across_versions_strict_and_transports(
    version: int, strict: bool, transport: str
):
    mscs.register(_DefensiveSlots)
    mscs.register(_BoxWithList)
    mscs.register(_SetstateReader)
    _DefensiveSlots.seen_types.clear()
    _SetstateReader.calls = 0
    _SetstateReader.saw_pending = False

    g = _DefensiveSlots()
    t = (g,)
    object.__setattr__(g, "items", [t])
    object.__setattr__(g, "mapping", {"k": [t]})
    g.set_priv([t])

    payload = _to_version(mscs.dumps(t), version)
    restored = _decode_via(payload, transport, strict=strict)

    assert core._Pending not in _DefensiveSlots.seen_types
    assert isinstance(restored[0].items, tuple)
    assert restored[0].items[0] is restored
    assert restored[0].mapping["k"][0] is restored
    assert restored[0].get_priv()[0] is restored

    # Ciclo hacia tupla en __setstate__ debe fallar cerrado sin invocar __setstate__
    box = _BoxWithList([])
    reader = _SetstateReader(box)
    t_fail = (box, reader)
    box.items.append(t_fail)
    fail_payload = _to_version(mscs.dumps(t_fail), version)

    with pytest.raises(mscs.MSCDecodeError):
        _decode_via(fail_payload, transport, strict=strict)
    assert _SetstateReader.calls == 0
    assert not _SetstateReader.saw_pending


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.parametrize("transport", ["loads", "load", "load_compressed"])
@pytest.mark.parametrize("container", ["set", "frozenset", "dict_key"])
def test_p1_hashable_in_window_rejected_across_versions_strict_and_transports(
    version: int, strict: bool, transport: str, container: str
):
    mscs.register(_FrozenHashKey)
    obj_bytes = (
        core._OBJ
        + _wire_str(core._class_key(_FrozenHashKey))
        + core._DICT
        + struct.pack("<I", 1)
        + _wire_str("x")
        + _wire_ref(0)
    )

    for item_bytes in (_wire_ref(0), obj_bytes):
        if container == "set":
            c_bytes = core._SET + struct.pack("<I", 1) + item_bytes
        elif container == "frozenset":
            c_bytes = core._FROZENSET + struct.pack("<I", 1) + item_bytes
        else:
            c_bytes = core._DICT + struct.pack("<I", 1) + item_bytes + _wire_int(7)
        payload = _wire_frame(core._TUPLE + struct.pack("<I", 1) + c_bytes, version=version)

        with pytest.raises(mscs.MSCDecodeError):
            _decode_via(payload, transport, strict=strict)


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.parametrize("transport", ["loads", "load", "load_compressed"])
def test_p1_enum_pending_container_rejected_across_versions_strict_and_transports(
    version: int, strict: bool, transport: str
):
    mscs.register(_ProbeEnum)
    _ENUM_MISSING_SNAPSHOTS.clear()

    pending_list = core._LIST + struct.pack("<I", 1) + _wire_ref(0)
    payload_list = _wire_frame(
        core._TUPLE
        + struct.pack("<I", 1)
        + core._ENUM
        + _wire_str(core._class_key(_ProbeEnum))
        + pending_list,
        version=version,
    )
    with pytest.raises(mscs.MSCDecodeError):
        _decode_via(payload_list, transport, strict=strict)
    assert _ENUM_MISSING_SNAPSHOTS == []

    # Objeto no registrado con lista pendiente dentro de _ENUM en strict=False
    if not strict:
        unreg_list_obj = (
            core._OBJ
            + _wire_str("fake.UnregisteredPendingList")
            + pending_list
        )
        payload_unreg_list = _wire_frame(
            core._TUPLE
            + struct.pack("<I", 1)
            + core._ENUM
            + _wire_str(core._class_key(_ProbeEnum))
            + unreg_list_obj,
            version=version,
        )
        with pytest.raises(mscs.MSCDecodeError):
            _decode_via(payload_unreg_list, transport, strict=False)
        assert _ENUM_MISSING_SNAPSHOTS == []


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("transport", ["loads", "load", "load_compressed"])
def test_p1_enum_missing_with_unregistered_direct_pending_obj_strict_false(
    version: int, transport: str
):
    """Ancla de bug: en strict=False, _OBJ no registrado con estado _REF directo
    a una tupla en ventana no marca el dict fallback como pendiente; _ENUM no
    detecta la dependencia e invoca _missing_ con {'__state__': None}."""
    mscs.register(_ProbeEnum)
    _ENUM_MISSING_SNAPSHOTS.clear()

    unreg_direct = core._OBJ + _wire_str("fake.UnregisteredDirectPending") + _wire_ref(0)
    payload = _wire_frame(
        core._TUPLE
        + struct.pack("<I", 1)
        + core._ENUM
        + _wire_str(core._class_key(_ProbeEnum))
        + unreg_direct,
        version=version,
    )

    with pytest.raises(mscs.MSCDecodeError):
        _decode_via(payload, transport, strict=False)
    assert _ENUM_MISSING_SNAPSHOTS == []


def test_p1_copy_roundtrip_with_pending_and_unregistered_fallback():
    mscs.register(_DefensiveSlots)
    _DefensiveSlots.seen_types.clear()

    g = _DefensiveSlots()
    t = (g,)
    object.__setattr__(g, "items", [t])
    object.__setattr__(g, "mapping", {"t": t})
    g.set_priv([t])

    copied = mscs.copy(t)
    assert copied is not t
    assert copied[0] is not g
    assert copied[0].items[0] is copied
    assert copied[0].mapping["t"] is copied
    assert copied[0].get_priv()[0] is copied
    assert core._Pending not in _DefensiveSlots.seen_types


# ---------------------------------------------------------------------------
# 2. Cascadas anidadas multinivel + __slots__ defensivo + clases híbridas
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("transport", ["loads", "load", "load_compressed", "copy"])
def test_p2_multilevel_pending_tuple_cascade_defensive_slots_and_hybrid(transport: str):
    mscs.register(_DefensiveSlots)
    mscs.register(_HybridSub)
    _DefensiveSlots.seen_types.clear()
    _HybridSub.seen_types.clear()

    lst_cycle: list = []
    d_slots = _DefensiveSlots()
    hybrid = _HybridSub()

    t0 = (lst_cycle, d_slots, hybrid)
    t1 = (t0, "lvl1")
    t2 = (t1, t0, "lvl2")
    t3 = (t2, t1, "lvl3")
    lst_cycle.append(t3)

    object.__setattr__(d_slots, "items", [t3, t2, t1])
    object.__setattr__(d_slots, "mapping", {"deep": [t3, t1], "top": t2})
    d_slots.set_priv([t3, t0])

    object.__setattr__(hybrid, "slot_a", [t3, t2])
    hybrid.set_base_priv([t2, t1])
    hybrid.set_sub_priv([t3, t0])
    hybrid.__dict__["dyn_list"] = [t3, t1, t0]
    hybrid.__dict__["dyn_dict"] = {"k3": t3, "k2": t2}

    if transport == "copy":
        res = mscs.copy(t0)
    else:
        res = _decode_via(mscs.dumps(t0), transport)

    assert core._Pending not in _DefensiveSlots.seen_types
    assert core._Pending not in _HybridSub.seen_types

    r_lst, r_slots, r_hyb = res
    r_t3 = r_lst[0]
    r_t2 = r_t3[0]
    r_t1 = r_t2[0]
    assert r_t1[0] is res
    assert r_t2[1] is res
    assert r_t3[1] is r_t1

    assert isinstance(r_slots.items, tuple)
    assert r_slots.items == (r_t3, r_t2, r_t1)
    assert r_slots.items[0] is r_t3 and r_slots.items[1] is r_t2 and r_slots.items[2] is r_t1
    assert r_slots.mapping["deep"][0] is r_t3 and r_slots.mapping["deep"][1] is r_t1
    assert r_slots.mapping["top"] is r_t2
    assert r_slots.get_priv()[0] is r_t3 and r_slots.get_priv()[1] is res

    assert isinstance(r_hyb.slot_a, tuple)
    assert r_hyb.slot_a[0] is r_t3 and r_hyb.slot_a[1] is r_t2
    assert isinstance(r_hyb.get_base_priv(), tuple)
    assert r_hyb.get_base_priv()[0] is r_t2 and r_hyb.get_base_priv()[1] is r_t1
    assert isinstance(r_hyb.get_sub_priv(), tuple)
    assert r_hyb.get_sub_priv()[0] is r_t3 and r_hyb.get_sub_priv()[1] is res
    assert r_hyb.__dict__["dyn_list"][0] is r_t3
    assert r_hyb.__dict__["dyn_list"][1] is r_t1
    assert r_hyb.__dict__["dyn_list"][2] is res
    assert r_hyb.__dict__["dyn_dict"]["k3"] is r_t3
    assert r_hyb.__dict__["dyn_dict"]["k2"] is r_t2


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("transport", ["loads", "load", "load_compressed", "copy"])
def test_p2_strict_false_unregistered_object_with_nested_tuple_cycle(
    version: int, transport: str
):
    lst_cycle: list = []
    u_dict = _UnregisteredObj()
    u_custom = _UnregisteredCustomState(None)

    t0 = (lst_cycle, u_dict, u_custom)
    t1 = (t0, "a")
    t2 = (t1, t0, "b")
    lst_cycle.append(t2)

    u_dict.t2 = t2
    u_dict.nested = {"lst": [t1, t2]}
    u_custom.val = t2

    raw_v2 = mscs.dumps(t0)
    if transport == "copy":
        res = mscs.copy(t0)
    else:
        payload = _to_version(raw_v2, version)
        res = _decode_via(payload, transport, strict=False)

    r_lst, r_u_dict, r_u_custom = res
    r_t2 = r_lst[0]
    r_t1 = r_t2[0]
    assert r_t1[0] is res
    assert r_t2[1] is res

    assert r_u_dict["__class__"] == core._class_key(_UnregisteredObj)
    assert r_u_dict["__state__"]["t2"] is r_t2
    assert r_u_dict["__state__"]["nested"]["lst"][0] is r_t1
    assert r_u_dict["__state__"]["nested"]["lst"][1] is r_t2

    assert r_u_custom["__class__"] == core._class_key(_UnregisteredCustomState)
    assert r_u_custom["__state__"] is r_t2


# ---------------------------------------------------------------------------
# 3. Claves duplicadas múltiples con distintos _Pending en _DICT
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("resolve_t_b_first", [False, True])
def test_p3_dict_triple_duplicate_key_distinct_pending_order_variants(
    version: int, resolve_t_b_first: bool
):
    # Grafo resoluble donde t_a (ref 3) y t_b (ref 4) están ambos pendientes al
    # decodificar dict_target (ref 5), controlando cuál se resuelve primero:
    # - resolve_t_b_first=False: t_a espera a ref 1 (inner) y t_b espera a t_a (ref 3)
    #   -> al cerrar inner (ref 1), resuelve t_a antes que t_b.
    # - resolve_t_b_first=True: t_a espera a ref 0 (outer) y t_b espera a ref 1 (inner)
    #   -> inner (ref 1) cierra antes que outer (ref 0), resolviendo t_b antes que t_a.
    if not resolve_t_b_first:
        t_a_bytes = core._TUPLE + struct.pack("<I", 2) + _wire_ref(1) + _wire_int(1)
        t_b_bytes = core._TUPLE + struct.pack("<I", 2) + _wire_ref(3) + _wire_int(2)
    else:
        t_a_bytes = core._TUPLE + struct.pack("<I", 2) + _wire_ref(0) + _wire_int(1)
        t_b_bytes = core._TUPLE + struct.pack("<I", 2) + _wire_ref(1) + _wire_int(2)

    lst_bytes = core._LIST + struct.pack("<I", 2) + t_a_bytes + t_b_bytes

    def _build_payload(dict_bytes: bytes) -> bytes:
        inner = core._TUPLE + struct.pack("<I", 2) + lst_bytes + dict_bytes
        outer = core._TUPLE + struct.pack("<I", 1) + inner
        return _wire_frame(outer, version=version)

    # Variante 1: ("k": _REF(3), "k": _REF(4), "k": "ULTIMO")
    dict_last_str = (
        core._DICT
        + struct.pack("<I", 3)
        + _wire_str("k") + _wire_ref(3)
        + _wire_str("k") + _wire_ref(4)
        + _wire_str("k") + _wire_str("ULTIMO")
    )
    payload1 = _build_payload(dict_last_str)
    res1 = mscs.loads(payload1, max_hash_work=3)
    assert res1[0][1] == {"k": "ULTIMO"}
    with pytest.raises(mscs.MSCDecodeError):
        mscs.loads(payload1, max_hash_work=2)

    # Variante 2: ("k": _REF(3), "k": "MEDIO", "k": _REF(4))
    dict_last_pending = (
        core._DICT
        + struct.pack("<I", 3)
        + _wire_str("k") + _wire_ref(3)
        + _wire_str("k") + _wire_str("MEDIO")
        + _wire_str("k") + _wire_ref(4)
    )
    payload2 = _build_payload(dict_last_pending)
    res2 = mscs.loads(payload2, max_hash_work=3)
    expected_t_b = res2[0][0][1]
    assert res2[0][1]["k"] is expected_t_b
    assert res2[0][1]["k"][1] == 2
    with pytest.raises(mscs.MSCDecodeError):
        mscs.loads(payload2, max_hash_work=2)

    # Variante 3: ("k": _REF(3), "k": _REF(4), "k": None) — None no debe confundirse con hueco
    dict_last_none = (
        core._DICT
        + struct.pack("<I", 3)
        + _wire_str("k") + _wire_ref(3)
        + _wire_str("k") + _wire_ref(4)
        + _wire_str("k") + core._NONE
    )
    payload3 = _build_payload(dict_last_none)
    res3 = mscs.loads(payload3, max_hash_work=3)
    assert res3[0][1]["k"] is None


# ---------------------------------------------------------------------------
# 4. Sets/frozensets deterministas, no escalares y límites > 65535
# ---------------------------------------------------------------------------


def test_p4_mixed_scalar_sets_deterministic_bytes_and_ref_identity():
    u_val = uuid.UUID("12345678-1234-5678-1234-567812345678")
    dt_val = datetime.datetime(2026, 3, 14, 15, 9, 26, 535897)
    d_val = datetime.date(2026, 3, 14)
    t_val = datetime.time(15, 9, 26, 535897)
    td_val = datetime.timedelta(days=3, seconds=4, microseconds=5)
    dec_val = decimal.Decimal("2.5")

    scalars = [
        2,
        "a",
        b"x",
        dec_val,
        None,
        True,
        3.5,
        (1 + 2j),
        u_val,
        dt_val,
        d_val,
        t_val,
        td_val,
    ]
    orders = [
        scalars,
        list(reversed(scalars)),
        scalars[1::2] + scalars[::2],
    ]

    set_blobs = [mscs.dumps(set(order)) for order in orders]
    fset_blobs = [mscs.dumps(frozenset(order)) for order in orders]

    assert len(set(set_blobs)) == 1
    assert len(set(fset_blobs)) == 1
    assert mscs.loads(set_blobs[0]) == set(scalars)
    assert mscs.loads(fset_blobs[0]) == frozenset(scalars)

    # Identidad `is` y contadores _REF de str/bytes compartidos dentro y fuera del set/frozenset
    s_shared = "cadena_compartida_set_ref"
    b_shared = b"bytes_compartidos_set_ref"
    tail_list = [1, 2]
    graph = [
        s_shared,
        b_shared,
        {s_shared, b_shared, "otra", b"otra_b", 99},
        frozenset([s_shared, b_shared, "otra2", b"otra_b2", 100]),
        s_shared,
        b_shared,
        tail_list,
        tail_list,
    ]
    restored = mscs.loads(mscs.dumps(graph))
    assert restored[4] is restored[0]
    assert restored[5] is restored[1]
    assert any(x is restored[0] for x in restored[2])
    assert any(x is restored[1] for x in restored[2])
    assert any(x is restored[0] for x in restored[3])
    assert any(x is restored[1] for x in restored[3])
    assert restored[7] is restored[6]

    # Set primero, referencias externas después
    graph2 = [{s_shared, b_shared, "z", b"z"}, s_shared, b_shared, tail_list, tail_list]
    restored2 = mscs.loads(mscs.dumps(graph2))
    assert any(x is restored2[1] for x in restored2[0])
    assert any(x is restored2[2] for x in restored2[0])
    assert restored2[4] is restored2[3]


def test_p4_mixed_scalar_sets_with_path_deterministic_bytes():
    """Ancla de bug: _SIMPLE_SET_SCALARS incluye `Path`, pero `Path(...)` crea
    `WindowsPath`/`PosixPath`; `type(x) in _SIMPLE_SET_SCALARS` falla y emite
    orden no determinista."""
    items_a = [Path(f"sub/archivo_{i}.bin") for i in range(60)] + [2, "a", b"x"]
    items_b = list(reversed(items_a))
    items_c = items_a[1::2] + items_a[::2]
    assert len({mscs.dumps(set(seq)) for seq in (items_a, items_b, items_c)}) == 1
    assert len({mscs.dumps(frozenset(seq)) for seq in (items_a, items_b, items_c)}) == 1


@pytest.mark.parametrize("transport", ["loads", "load", "load_compressed", "copy"])
def test_p4_mixed_non_scalar_sets_never_call_repr(transport: str):
    mscs.register(_NoReprSlots)
    mscs.register(_NoReprFrozen)
    mscs.register(_ProbeEnum)

    s = {1, "a", (2, 3), _ProbeEnum.A, _NoReprSlots(10), _NoReprFrozen(20)}
    fs = frozenset([1, "a", (2, 3), _ProbeEnum.A, _NoReprSlots(10), _NoReprFrozen(20)])

    for container in (s, fs):
        if transport == "copy":
            res = mscs.copy(container)
        else:
            res = _decode_via(mscs.dumps(container), transport)
        assert res == container
        assert type(res) is type(container)


def test_p4_oversized_decimal_datetime_time_limits():
    with decimal.localcontext() as ctx:
        ctx.prec = 70_000
        big_dec = decimal.Decimal("1" * 66_000)
        with pytest.raises(mscs.MSCEncodeError):
            mscs.dumps(big_dec)

    # tzinfo con tzname largo: isoformat() usa utcoffset, por lo que es compacto y válido
    dt_tz = datetime.datetime(2026, 1, 1, 12, 0, tzinfo=_LongNameTZ())
    assert mscs.loads(mscs.dumps(dt_tz)) == dt_tz

    # Subclases de datetime/time con isoformat() > 65535 bytes deben dar MSCEncodeError
    with pytest.raises(mscs.MSCEncodeError):
        mscs.dumps(_BigIsoDatetime(2026, 1, 1, 12, 0))
    with pytest.raises(mscs.MSCEncodeError):
        mscs.dumps(_BigIsoTime(12, 0))


# ---------------------------------------------------------------------------
# 5. Fuzzing / bordes de metadatos y límites
# ---------------------------------------------------------------------------


def test_p5_ndarray_invalid_meta_pipes_and_shapes():
    pytest.importorskip("numpy")

    for bad_meta in ("float32", "float32|1|0", "float32|1|2|3"):
        payload = _HEADER_V2 + core._NDARRAY + _wire_str(bad_meta) + struct.pack("<I", 4) + b"\x00" * 4
        with pytest.raises(mscs.MSCDecodeError):
            mscs.loads(payload)

    bomb = _HEADER_V2 + core._NDARRAY + _wire_str("|" * 1_000_000) + struct.pack("<I", 0)
    tracemalloc.start()
    try:
        with pytest.raises(mscs.MSCDecodeError):
            mscs.loads(bomb)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 6_000_000

    bad_shapes = ["x".join(["1"] * 65), "9" * 21, "2x", "x2", "-1", "+1", " 1 ", "\u0661"]
    for bad_shape in bad_shapes:
        payload = (
            _HEADER_V2
            + core._NDARRAY
            + _wire_str(f"float32|{bad_shape}")
            + struct.pack("<I", 4)
            + b"\x00" * 4
        )
        with pytest.raises(mscs.MSCDecodeError):
            mscs.loads(payload)


def test_p5_tensor_pipes_and_requires_grad_validation():
    torch = pytest.importorskip("torch")

    # 1 pipe (sin requires_grad) y 2 pipes (0/1) deben funcionar
    raw = b"\x00\x00\x80\x3f"  # float32 1.0
    t_1pipe = mscs.loads(
        _HEADER_V2 + core._TENSOR + _wire_str("float32|1") + struct.pack("<I", 4) + raw
    )
    assert isinstance(t_1pipe, torch.Tensor) and not t_1pipe.requires_grad

    t_2pipe_0 = mscs.loads(
        _HEADER_V2 + core._TENSOR + _wire_str("float32|1|0") + struct.pack("<I", 4) + raw
    )
    assert not t_2pipe_0.requires_grad

    t_2pipe_1 = mscs.loads(
        _HEADER_V2 + core._TENSOR + _wire_str("float32|1|1") + struct.pack("<I", 4) + raw
    )
    assert t_2pipe_1.requires_grad

    # 0 pipes, 3 pipes, requires_grad inválido
    for bad_meta in (
        "float32",
        "float32|1|0|extra",
        "float32|1|",
        "float32|1|true",
        "float32|1|00",
        "float32|1|01",
        "float32|1|2",
    ):
        payload = _HEADER_V2 + core._TENSOR + _wire_str(bad_meta) + struct.pack("<I", 4) + raw
        with pytest.raises(mscs.MSCDecodeError):
            mscs.loads(payload)

    bomb = _HEADER_V2 + core._TENSOR + _wire_str("|" * 1_000_000) + struct.pack("<I", 0)
    tracemalloc.start()
    try:
        with pytest.raises(mscs.MSCDecodeError):
            mscs.loads(bomb)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 6_000_000


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize(
    "cls",
    _OBJ_TEST_CLASSES,
)
def test_p5_obj_all_branches_reject_non_dict_and_non_str_keys(version: int, cls: type):
    mscs.register(cls)
    class_key = core._class_key(cls)

    non_dict_states = [
        _wire_int(42),
        _wire_str("bad"),
        core._LIST + struct.pack("<I", 1) + _wire_int(1),
    ]
    for bad_state in non_dict_states:
        payload = _wire_frame(
            core._OBJ + _wire_str(class_key) + bad_state,
            version=version,
        )
        with pytest.raises(mscs.MSCDecodeError):
            mscs.loads(payload)

    non_str_key_states = [
        core._DICT + struct.pack("<I", 1) + _wire_int(1) + _wire_int(2),
        core._DICT + struct.pack("<I", 1) + core._NONE + _wire_int(2),
        core._DICT + struct.pack("<I", 1) + core._TUPLE + struct.pack("<I", 0) + _wire_int(2),
    ]
    for bad_key_state in non_str_key_states:
        payload = _wire_frame(
            core._OBJ + _wire_str(class_key) + bad_key_state,
            version=version,
        )
        with pytest.raises(mscs.MSCDecodeError):
            mscs.loads(payload)


def test_p5_hmac_key_bytearray_and_invalid_types():
    ba_key = bytearray(b"clave-secreta-16")
    sample = {"a": [1, 2, 3]}

    # bytearray válido e interoperable con bytes en todas las APIs
    blob_ba = mscs.dumps(sample, hmac_key=ba_key)
    assert mscs.loads(blob_ba, hmac_key=bytes(ba_key)) == sample
    assert mscs.loads(mscs.dumps(sample, hmac_key=bytes(ba_key)), hmac_key=ba_key) == sample

    bio_dump = io.BytesIO()
    mscs.dump(sample, bio_dump, hmac_key=ba_key)
    bio_dump.seek(0)
    assert mscs.load(bio_dump, hmac_key=ba_key) == sample

    bio_comp = io.BytesIO()
    mscs.dump_compressed(sample, bio_comp, hmac_key=ba_key)
    bio_comp.seek(0)
    assert mscs.load_compressed(bio_comp, hmac_key=ba_key) == sample

    # Tipos inválidos -> TypeError en todas las APIs (sin leer stream en load/load_compressed)
    valid_raw = mscs.dumps(None)
    for bad_key in ("texto", 123, [1, 2, 3]):
        with pytest.raises(TypeError):
            mscs.dumps(None, hmac_key=bad_key)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            mscs.dump(None, io.BytesIO(), hmac_key=bad_key)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            mscs.dump_compressed(None, io.BytesIO(), hmac_key=bad_key)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            mscs.loads(valid_raw, hmac_key=bad_key)  # type: ignore[arg-type]

        spy_load = _SpyStream(valid_raw)
        with pytest.raises(TypeError):
            mscs.load(spy_load, hmac_key=bad_key)  # type: ignore[arg-type]
        assert spy_load.reads == []

        spy_comp = _SpyStream(b"1234")
        with pytest.raises(TypeError):
            mscs.load_compressed(spy_comp, hmac_key=bad_key)  # type: ignore[arg-type]
        assert spy_comp.reads == []


def test_p5_hmac_key_memoryview_accepted_in_dumps_and_loads():
    """Ancla de bug: _validate_hmac_key acepta memoryview explícitamente, pero
    dumps/loads pasan memoryview directo a hmac.new() que en Python 3.13 exige
    bytes o bytearray y lanza TypeError."""
    mv_key = memoryview(b"clave-secreta-16")
    sample = {"a": [1, 2, 3]}

    blob_mv = mscs.dumps(sample, hmac_key=mv_key)
    assert mscs.loads(blob_mv, hmac_key=mv_key) == sample


def test_p5_zero_and_exact_boundary_limits():
    none_blob = mscs.dumps(None, max_depth=1)
    assert mscs.loads(none_blob, max_depth=1, max_size=len(none_blob), max_hash_work=0) is None

    # max_depth=0 / exacto
    with pytest.raises(mscs.MSCEncodeError):
        mscs.dumps(None, max_depth=0)
    with pytest.raises(mscs.MSCEncodeError):
        mscs.dumps([None], max_depth=1)
    with pytest.raises(mscs.MSCDecodeError):
        mscs.loads(none_blob, max_depth=0)
    with pytest.raises(mscs.MSCDecodeError):
        mscs.load(io.BytesIO(none_blob), max_depth=0)
    with pytest.raises(mscs.MSCDecodeError):
        mscs.load_compressed(_wrap_compressed(none_blob), max_depth=0)

    # max_size=0 / exacto
    with pytest.raises(mscs.MSCDecodeError):
        mscs.loads(none_blob, max_size=0)
    with pytest.raises(mscs.MSCDecodeError):
        mscs.loads(none_blob, max_size=len(none_blob) - 1)
    with pytest.raises(mscs.MSCDecodeError):
        mscs.load(io.BytesIO(none_blob), max_size=0)
    with pytest.raises(mscs.MSCDecodeError):
        mscs.load_compressed(_wrap_compressed(none_blob), max_size=0)
    assert mscs.load(io.BytesIO(none_blob), max_size=len(none_blob)) is None
    assert mscs.load_compressed(_wrap_compressed(none_blob), max_size=len(none_blob)) is None

    # max_hash_work=0 / exacto
    assert mscs.loads(mscs.dumps({}), max_hash_work=0) == {}
    assert mscs.loads(mscs.dumps(set()), max_hash_work=0) == set()
    assert mscs.loads(mscs.dumps(frozenset()), max_hash_work=0) == frozenset()

    for hashed_obj in ({1: 2}, {1}, frozenset({1}), {(): 1}):
        blob = mscs.dumps(hashed_obj)
        with pytest.raises(mscs.MSCDecodeError):
            mscs.loads(blob, max_hash_work=0)
        assert mscs.loads(blob, max_hash_work=1) == hashed_obj
