"""Pruebas adversariales y de propiedades para la Fase 2 de `mscs`."""

from __future__ import annotations

import math
import struct
import sys
import types
import zoneinfo
from collections import OrderedDict, defaultdict, deque
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal
from enum import Enum, IntEnum
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple
from uuid import UUID
from zoneinfo import ZoneInfo

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import mscs
from mscs import _core as core

_HEADER_V2 = b"MSCS\x02\x00"


@pytest.fixture(autouse=True)
def _restore_registry() -> Any:
    prev = dict(core._registry)
    yield
    core._registry.clear()
    core._registry.update(prev)


# ---------------------------------------------------------------------------
# Helpers de clases registradas para Fase 2
# ---------------------------------------------------------------------------


class _ColorEnum(Enum):
    RED = "red"
    GREEN = "green"
    BLUE = 42


class _PriorityIntEnum(IntEnum):
    LOW = 1
    HIGH = 10


class _PointNT(NamedTuple):
    x: int
    y: str


class _MutLinkNT(NamedTuple):
    label: str
    other: Any


class _SubMutLinkNT(_MutLinkNT):
    pass


class _SubOrderedDict(OrderedDict):
    def __init__(self, *args: Any, note: str = "", **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.note = note


class _SubDefaultDict(defaultdict):
    def __init__(self, default_factory: Any = None, *args: Any, label: str = "", **kwargs: Any) -> None:
        super().__init__(default_factory, *args, **kwargs)
        self.label = label


class _SubDict(dict):
    def __init__(self, *args: Any, tag: str = "", **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.tag = tag


class _SubList(list):
    def __init__(self, items: Any = (), *, tag: str = "") -> None:
        super().__init__(items)
        self.tag = tag


class _SubDeque(deque):
    def __init__(self, items: Any = (), *, maxlen: Optional[int] = None, tag: str = "") -> None:
        super().__init__(items, maxlen=maxlen)
        self.tag = tag


class _SubSet(set):
    def __init__(self, items: Any = (), *, tag: str = "") -> None:
        super().__init__(items)
        self.tag = tag


class _SubFrozenSet(frozenset):
    def __new__(cls, items: Any = (), *, tag: str = "") -> "_SubFrozenSet":
        obj = super().__new__(cls, items)
        obj.tag = tag
        return obj


class _SubByteArray(bytearray):
    def __init__(self, data: bytes = b"", *, tag: str = "") -> None:
        super().__init__(data)
        self.tag = tag


class _SubByteArraySlots(bytearray):
    __slots__ = ("tag",)

    def __init__(self, data: bytes = b"", *, tag: str = "") -> None:
        super().__init__(data)
        self.tag = tag


class _SubInt(int):
    def __new__(cls, val: int = 0, *, tag: str = "") -> "_SubInt":
        obj = super().__new__(cls, val)
        obj.tag = tag
        return obj


class _SubIntSlots(int):
    __slots__ = ()

    def __new__(cls, val: int = 0) -> "_SubIntSlots":
        return super().__new__(cls, val)


class _SubFloat(float):
    def __new__(cls, val: float = 0.0, *, tag: str = "") -> "_SubFloat":
        obj = super().__new__(cls, val)
        obj.tag = tag
        return obj


class _SubFloatSlots(float):
    __slots__ = ("tag",)

    def __new__(cls, val: float = 0.0, *, tag: str = "") -> "_SubFloatSlots":
        obj = super().__new__(cls, val)
        obj.tag = tag
        return obj


class _SubComplex(complex):
    def __new__(cls, real: float = 0.0, imag: float = 0.0, *, tag: str = "") -> "_SubComplex":
        obj = super().__new__(cls, real, imag)
        obj.tag = tag
        return obj


class _SubStr(str):
    def __new__(cls, val: str = "", *, tag: str = "") -> "_SubStr":
        obj = super().__new__(cls, val)
        obj.tag = tag
        return obj


class _SubBytes(bytes):
    def __new__(cls, val: bytes = b"", *, tag: str = "") -> "_SubBytes":
        obj = super().__new__(cls, val)
        obj.tag = tag
        return obj


class _PureSlots:
    __slots__ = ("slot_a", "__secret")

    def __init__(self, slot_a: Any = None, secret: Any = None) -> None:
        self.slot_a = slot_a
        self.__secret = secret


class _UnregDefaultFactory:
    pass


class _RegDefaultFactory:
    def __init__(self) -> None:
        self.created = True


class _DeepEnum(Enum):
    DEEP = None


# ---------------------------------------------------------------------------
# Helpers de wire format para ataques binarios
# ---------------------------------------------------------------------------


def _wire_frame(body: bytes, flags: int = 0x00) -> bytes:
    return b"MSCS\x02" + bytes([flags]) + body


def _wire_str(s: str) -> bytes:
    raw = s.encode("utf-8")
    return core._STR + struct.pack("<I", len(raw)) + raw


def _wire_bytes(b: bytes) -> bytes:
    return core._BYTES + struct.pack("<I", len(b)) + b


def _wire_bytearray(b: bytes) -> bytes:
    return core._BYTEARRAY + struct.pack("<I", len(b)) + b


def _wire_bool(val: bool) -> bytes:
    return core._BOOL + (b"\x01" if val else b"\x00")


def _wire_int(val: int) -> bytes:
    if val == 0:
        raw = b"\x00"
    else:
        n_bytes = (val.bit_length() + 8) // 8
        raw = val.to_bytes(n_bytes, "little", signed=True)
    return core._INT + struct.pack("<H", len(raw)) + raw


def _wire_float(val: float) -> bytes:
    return core._FLOAT + struct.pack("<d", val)


def _wire_list(encoded_items: List[bytes]) -> bytes:
    return core._LIST + struct.pack("<I", len(encoded_items)) + b"".join(encoded_items)


def _wire_tuple(encoded_items: List[bytes]) -> bytes:
    return core._TUPLE + struct.pack("<I", len(encoded_items)) + b"".join(encoded_items)


def _wire_dict(pairs: List[Tuple[bytes, bytes]]) -> bytes:
    out = [core._DICT, struct.pack("<I", len(pairs))]
    for k, v in pairs:
        out.append(k)
        out.append(v)
    return b"".join(out)


def _wire_ref(ref_id: int) -> bytes:
    return core._REF + struct.pack("<I", ref_id)


def _wire_obj(cls: type[Any], encoded_state: bytes) -> bytes:
    return core._OBJ + _wire_str(core._class_key(cls)) + encoded_state


def _wire_temporal(tag: bytes, text: str) -> bytes:
    raw = text.encode("utf-8")
    return _wire_frame(tag + struct.pack("<H", len(raw)) + raw)


def _write_tzif(base_dir: Path, zone_name: str) -> None:
    tz_file = base_dir / zone_name
    tz_file.parent.mkdir(parents=True, exist_ok=True)
    hdr = b"TZif" + b"\x00" + b"\x00" * 15 + struct.pack(">6i", 0, 0, 0, 2, 2, 8)
    times = struct.pack(">2i", 1741503600, 1762063200)
    tidx = bytes([0, 1])
    ttinfo = struct.pack(">iBB", -14400, 1, 0) + struct.pack(">iBB", -18000, 0, 4)
    abbr = b"EDT\x00EST\x00"
    tz_file.write_bytes(hdr + times + tidx + ttinfo + abbr)


def _deep_tuple_dag(depth: int) -> Tuple[Any, ...]:
    node: Tuple[Any, ...] = (0, 0)
    for _ in range(depth):
        node = (node, node)
    return node


def _register_all_subclasses(reg: mscs.Registry) -> None:
    for cls in (
        _ColorEnum,
        _PriorityIntEnum,
        _PointNT,
        _MutLinkNT,
        _SubMutLinkNT,
        _SubOrderedDict,
        _SubDefaultDict,
        _SubDict,
        _SubList,
        _SubDeque,
        _SubSet,
        _SubFrozenSet,
        _SubByteArray,
        _SubByteArraySlots,
        _SubInt,
        _SubIntSlots,
        _SubFloat,
        _SubFloatSlots,
        _SubComplex,
        _SubStr,
        _SubBytes,
        _PureSlots,
        _RegDefaultFactory,
        OrderedDict,
        defaultdict,
    ):
        reg.register(cls)


# ---------------------------------------------------------------------------
# 1. Fuzzing Hypothesis extendido (-W error limpio)
# ---------------------------------------------------------------------------

_safe_path_segment = st.text(
    alphabet="abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-",
    min_size=1,
    max_size=12,
)

_safe_paths = st.builds(
    lambda parts: Path(*parts),
    st.lists(_safe_path_segment, min_size=1, max_size=4),
)

_bounded_ints = st.integers(min_value=-(1 << 63), max_value=(1 << 63) - 1)

_finite_decimals = st.decimals(
    min_value=Decimal("-1e200"),
    max_value=Decimal("1e200"),
    allow_nan=False,
    allow_infinity=False,
)

_naive_datetimes = st.datetimes(
    min_value=datetime(1970, 1, 1),
    max_value=datetime(2100, 12, 31, 23, 59, 59),
)

_naive_times = st.times()

_mixed_hashable_scalars = st.one_of(
    st.none(),
    st.booleans(),
    _bounded_ints,
    st.floats(allow_nan=False, allow_infinity=True),
    st.complex_numbers(allow_nan=False, allow_infinity=True),
    st.text(max_size=30),
    st.binary(max_size=30),
    st.uuids(),
    _safe_paths,
    _naive_datetimes,
    st.dates(min_value=date(1970, 1, 1), max_value=date(2100, 12, 31)),
    _naive_times,
    st.timedeltas(min_value=timedelta(days=-36500), max_value=timedelta(days=36500)),
    _finite_decimals,
)


@given(
    items=st.lists(_bounded_ints | st.text(max_size=20), max_size=25),
    maxlen=st.one_of(st.none(), st.integers(min_value=0, max_value=30)),
)
@settings(max_examples=80, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_fuzz_deque_roundtrip_exact(items: List[Any], maxlen: Optional[int]) -> None:
    dq: deque[Any] = deque(items, maxlen=maxlen)
    res = mscs.loads(mscs.dumps(dq))
    assert type(res) is deque
    assert res == dq
    assert res.maxlen == dq.maxlen


@given(items=st.lists(_mixed_hashable_scalars, max_size=20))
@settings(max_examples=80, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_fuzz_set_and_frozenset_mixed_scalars(items: List[Any]) -> None:
    s = set(items)
    fs = frozenset(items)
    res_s = mscs.loads(mscs.dumps(s))
    res_fs = mscs.loads(mscs.dumps(fs))
    assert type(res_s) is set and res_s == s
    assert type(res_fs) is frozenset and res_fs == fs


def test_set_and_frozenset_with_float_nan_roundtrip() -> None:
    nan_val = float("nan")
    res_s = mscs.loads(mscs.dumps({nan_val}))
    res_fs = mscs.loads(mscs.dumps(frozenset([nan_val])))
    assert type(res_s) is set and len(res_s) == 1 and math.isnan(next(iter(res_s)))
    assert type(res_fs) is frozenset and len(res_fs) == 1 and math.isnan(next(iter(res_fs)))


@given(
    val=st.one_of(
        st.decimals(allow_nan=True, allow_infinity=True),
        st.sampled_from([
            Decimal("NaN"),
            Decimal("-NaN"),
            Decimal("sNaN"),
            Decimal("-sNaN"),
            Decimal("Infinity"),
            Decimal("-Infinity"),
            Decimal("-0"),
            Decimal("1e5000"),
            Decimal("-1e-5000"),
            Decimal("9" * 100 + "." + "9" * 100),
        ]),
    )
)
@settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_fuzz_decimal_extremes_nan_infinity(val: Decimal) -> None:
    raw_str = str(val)
    if len(raw_str.encode("utf-8")) > 65535:
        with pytest.raises(mscs.MSCEncodeError):
            mscs.dumps(val)
        return
    res = mscs.loads(mscs.dumps(val))
    assert type(res) is Decimal
    assert str(res) == raw_str
    if val.is_nan():
        assert res.is_nan()
    else:
        assert res == val


@given(dt=_naive_datetimes, fold=st.sampled_from([0, 1]), use_utc=st.booleans())
@settings(max_examples=80, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_fuzz_datetime_fold_roundtrip(dt: datetime, fold: int, use_utc: bool) -> None:
    tz = timezone.utc if use_utc else None
    val = dt.replace(tzinfo=tz, fold=fold)
    res = mscs.loads(mscs.dumps(val))
    assert type(res) is datetime
    assert res == val
    assert res.fold == fold
    assert res.tzinfo == tz


@given(t=_naive_times, fold=st.sampled_from([0, 1]), use_utc=st.booleans())
@settings(max_examples=80, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_fuzz_time_fold_roundtrip(t: time, fold: int, use_utc: bool) -> None:
    tz = timezone.utc if use_utc else None
    val = t.replace(tzinfo=tz, fold=fold)
    res = mscs.loads(mscs.dumps(val))
    assert type(res) is time
    assert res == val
    assert res.fold == fold
    assert res.tzinfo == tz


@given(u=st.uuids(), p=_safe_paths)
@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_fuzz_uuid_and_path_roundtrip(u: UUID, p: Path) -> None:
    assert mscs.loads(mscs.dumps(u)) == u
    res_p = mscs.loads(mscs.dumps(p))
    assert isinstance(res_p, Path) and res_p == p


@given(
    color=st.sampled_from(list(_ColorEnum)),
    prio=st.sampled_from(list(_PriorityIntEnum)),
    x=_bounded_ints,
    y=st.text(max_size=25),
)
@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_fuzz_registered_enum_and_namedtuple(
    color: _ColorEnum,
    prio: _PriorityIntEnum,
    x: int,
    y: str,
) -> None:
    reg = mscs.Registry()
    reg.register(_ColorEnum)
    reg.register(_PriorityIntEnum)
    reg.register(_PointNT)

    pt = _PointNT(x, y)
    res = mscs.loads(mscs.dumps((color, prio, pt), registry=reg), registry=reg)
    assert res[0] is color
    assert res[1] is prio
    assert type(res[2]) is _PointNT and res[2] == pt


@given(
    pairs=st.lists(
        st.tuples(st.text(min_size=1, max_size=15), _bounded_ints | st.text(max_size=15)),
        max_size=20,
    )
)
@settings(max_examples=80, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_fuzz_registered_ordered_dict_exact_order(pairs: List[Tuple[str, Any]]) -> None:
    reg = mscs.Registry()
    reg.register(OrderedDict)
    od = OrderedDict(pairs)
    res = mscs.loads(mscs.dumps(od, registry=reg), registry=reg)
    assert type(res) is OrderedDict
    assert list(res.items()) == list(od.items())


@given(
    kind=st.sampled_from(["list", "int", "none"]),
    entries=st.dictionaries(
        st.text(min_size=1, max_size=12),
        st.lists(_bounded_ints, max_size=5),
        max_size=10,
    ),
)
@settings(max_examples=80, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_fuzz_registered_defaultdict_factories(
    kind: str,
    entries: Dict[str, List[int]],
) -> None:
    reg = mscs.Registry()
    reg.register(defaultdict)
    if kind == "list":
        dd: defaultdict[str, Any] = defaultdict(list, entries)
    elif kind == "int":
        dd = defaultdict(int, {k: len(v) for k, v in entries.items()})
    else:
        dd = defaultdict(None, entries)

    res = mscs.loads(mscs.dumps(dd, registry=reg), registry=reg)
    assert type(res) is defaultdict
    assert res.default_factory is dd.default_factory
    assert dict(res) == dict(dd)


# ---------------------------------------------------------------------------
# 2. Ataques adversariales al wire _OBJ para subclases registradas
# ---------------------------------------------------------------------------


def test_obj_attack_namedtuple_malformed_states() -> None:
    reg = mscs.Registry()
    _register_all_subclasses(reg)

    valid_tuple_wire = _wire_list([_wire_int(1), _wire_str("ok")])
    empty_state = _wire_dict([])

    forged_payloads = [
        # __tuple__ no es list
        _wire_dict([(_wire_str("__tuple__"), _wire_tuple([_wire_int(1), _wire_str("ok")])), (_wire_str("__state__"), empty_state)]),
        _wire_dict([(_wire_str("__tuple__"), _wire_str("bad")), (_wire_str("__state__"), empty_state)]),
        # longitud distinta a len(_fields) == 2
        _wire_dict([(_wire_str("__tuple__"), _wire_list([_wire_int(1)])), (_wire_str("__state__"), empty_state)]),
        _wire_dict([(_wire_str("__tuple__"), _wire_list([_wire_int(1), _wire_str("ok"), _wire_int(3)])), (_wire_str("__state__"), empty_state)]),
        # claves espurias o faltantes
        _wire_dict([(_wire_str("__tuple__"), valid_tuple_wire), (_wire_str("__state__"), empty_state), (_wire_str("extra"), _wire_int(1))]),
        _wire_dict([(_wire_str("__tuple__"), valid_tuple_wire)]),
        _wire_dict([(_wire_str("__items__"), valid_tuple_wire), (_wire_str("__state__"), empty_state)]),
        # __state__ no-dict o con clave no-str
        _wire_dict([(_wire_str("__tuple__"), valid_tuple_wire), (_wire_str("__state__"), _wire_list([]))]),
        _wire_dict([(_wire_str("__tuple__"), valid_tuple_wire), (_wire_str("__state__"), _wire_dict([(_wire_int(9), _wire_int(1))]))]),
        # state es _REF directo al objeto en construccion
        _wire_ref(0),
    ]

    for state_wire in forged_payloads:
        wire = _wire_frame(_wire_obj(_PointNT, state_wire))
        with pytest.raises(mscs.MSCDecodeError):
            mscs.loads(wire, registry=reg)


def test_obj_attack_namedtuple_member_cycle_rejected_vs_mutable_attr_cycle_ok() -> None:
    reg = mscs.Registry()
    _register_all_subclasses(reg)

    # Ciclo inyectado directamente en miembro __tuple__ (self-ref ref 0)
    self_member_wire = _wire_frame(
        _wire_obj(
            _PointNT,
            _wire_dict([
                (_wire_str("__tuple__"), _wire_list([_wire_ref(0), _wire_str("x")])),
                (_wire_str("__state__"), _wire_dict([])),
            ]),
        )
    )
    with pytest.raises(mscs.MSCDecodeError):
        mscs.loads(self_member_wire, registry=reg)

    # Ciclo mutuo via tupla externa -> NamedTuple -> tupla externa (irresoluble)
    # ref 0 = tuple, ref 1 = _PointNT
    tuple_member_cycle = _wire_frame(
        _wire_tuple([
            _wire_obj(
                _PointNT,
                _wire_dict([
                    (_wire_str("__tuple__"), _wire_list([_wire_ref(0), _wire_str("x")])),
                    (_wire_str("__state__"), _wire_dict([])),
                ]),
            )
        ])
    )
    with pytest.raises(mscs.MSCDecodeError):
        mscs.loads(tuple_member_cycle, registry=reg)

    # Ciclo valido por atributo mutable en subclase de NamedTuple
    a = _SubMutLinkNT("A", None)
    b = _SubMutLinkNT("B", a)
    a.link = b
    round_a = mscs.loads(mscs.dumps(a, registry=reg), registry=reg)
    assert type(round_a) is _SubMutLinkNT
    assert type(round_a.link) is _SubMutLinkNT
    assert round_a.link.other is round_a

    # Mismo grafo serializando desde b
    round_b = mscs.loads(mscs.dumps(b, registry=reg), registry=reg)
    assert type(round_b) is _SubMutLinkNT
    assert round_b.other.link is round_b

    # Ciclo valido en NamedTuple via campo mutable (list que referencia al propio NamedTuple)
    nt_cyc = _MutLinkNT("self", [])
    nt_cyc.other.append(nt_cyc)
    res_nt_cyc = mscs.loads(mscs.dumps(nt_cyc, registry=reg), registry=reg)
    assert type(res_nt_cyc) is _MutLinkNT
    assert res_nt_cyc.other[0] is res_nt_cyc

    # Identidad compartida (_REF) de subclase primitiva registrada y compatibilidad sin registro
    sub_s = _SubStr("shared", tag="sh")
    res_pair = mscs.loads(mscs.dumps([sub_s, sub_s], registry=reg), registry=reg)
    assert type(res_pair[0]) is _SubStr and res_pair[0] is res_pair[1] and res_pair[0].tag == "sh"

    unreg_res = mscs.loads(mscs.dumps((OrderedDict([("a", 1)]), defaultdict(list, {"b": [2]}))))
    assert type(unreg_res[0]) is dict and type(unreg_res[1]) is dict


def test_obj_attack_dict_subclasses_malformed_and_unsafe_factory() -> None:
    reg = mscs.Registry()
    _register_all_subclasses(reg)

    empty_state = _wire_dict([])
    bad_states_ordered = [
        # __items__ no-list
        _wire_dict([(_wire_str("__items__"), _wire_dict([])), (_wire_str("__state__"), empty_state)]),
        _wire_dict([(_wire_str("__items__"), _wire_int(5)), (_wire_str("__state__"), empty_state)]),
        # elementos no son par de longitud 2
        _wire_dict([(_wire_str("__items__"), _wire_list([_wire_tuple([_wire_str("a")])])), (_wire_str("__state__"), empty_state)]),
        _wire_dict([(_wire_str("__items__"), _wire_list([_wire_tuple([_wire_str("a"), _wire_int(1), _wire_int(2)])])), (_wire_str("__state__"), empty_state)]),
        _wire_dict([(_wire_str("__items__"), _wire_list([_wire_int(123)])), (_wire_str("__state__"), empty_state)]),
        # clave no-hasheable
        _wire_dict([(_wire_str("__items__"), _wire_list([_wire_tuple([_wire_list([_wire_int(1)]), _wire_int(2)])])), (_wire_str("__state__"), empty_state)]),
        # claves espurias
        _wire_dict([(_wire_str("__items__"), _wire_list([])), (_wire_str("__state__"), empty_state), (_wire_str("evil"), _wire_int(1))]),
        # __state__ con clave no-str
        _wire_dict([(_wire_str("__items__"), _wire_list([])), (_wire_str("__state__"), _wire_dict([(_wire_int(1), _wire_int(2))]))]),
    ]
    for cls in (_SubOrderedDict, _SubDict):
        for st_wire in bad_states_ordered:
            with pytest.raises(mscs.MSCDecodeError):
                mscs.loads(_wire_frame(_wire_obj(cls, st_wire)), registry=reg)

    # __default_factory__ insegura o no registrada (rechazada en strict=True y strict=False)
    for unsafe_path in (
        "builtins.eval",
        "os.system",
        core._class_key(_UnregDefaultFactory),
    ):
        dd_wire = _wire_frame(
            _wire_obj(
                _SubDefaultDict,
                _wire_dict([
                    (_wire_str("__items__"), _wire_list([])),
                    (_wire_str("__default_factory__"), _wire_str(unsafe_path)),
                    (_wire_str("__state__"), empty_state),
                ]),
            )
        )
        for strict_mode in (True, False):
            with pytest.raises(mscs.MSCSecurityError):
                mscs.loads(dd_wire, strict=strict_mode, registry=reg)

    # __default_factory__ con tipo no-str ni None y clave espuria en defaultdict
    bad_dd_states = [
        _wire_dict([
            (_wire_str("__items__"), _wire_list([])),
            (_wire_str("__default_factory__"), _wire_int(1)),
            (_wire_str("__state__"), empty_state),
        ]),
        _wire_dict([
            (_wire_str("__items__"), _wire_list([])),
            (_wire_str("__default_factory__"), core._NONE),
            (_wire_str("__state__"), empty_state),
            (_wire_str("spurious"), _wire_int(1)),
        ]),
    ]
    for st_wire in bad_dd_states:
        with pytest.raises(mscs.MSCDecodeError):
            mscs.loads(_wire_frame(_wire_obj(_SubDefaultDict, st_wire)), registry=reg)

    # Clave pendiente (tuple que contiene _REF hacia tupla raiz ref 0) en OrderedDict/SubDict
    for cls in (_SubOrderedDict, _SubDict):
        pending_key_wire = _wire_frame(
            _wire_tuple([
                _wire_obj(
                    cls,
                    _wire_dict([
                        (
                            _wire_str("__items__"),
                            _wire_list([_wire_tuple([_wire_tuple([_wire_ref(0)]), _wire_int(1)])]),
                        ),
                        (_wire_str("__state__"), empty_state),
                    ]),
                )
            ])
        )
        with pytest.raises(mscs.MSCDecodeError):
            mscs.loads(pending_key_wire, registry=reg)

    # Par forjado como list con valor _Pending en OrderedDict -> rechazado por assert_fully_resolved
    forged_list_pair_wire = _wire_frame(
        _wire_tuple([
            _wire_obj(
                _SubOrderedDict,
                _wire_dict([
                    (_wire_str("__items__"), _wire_list([_wire_list([_wire_str("k"), _wire_ref(0)])])),
                    (_wire_str("__state__"), empty_state),
                ]),
            )
        ])
    )
    with pytest.raises(mscs.MSCDecodeError):
        mscs.loads(forged_list_pair_wire, registry=reg)


def test_obj_ordered_dict_cycles_preserve_key_order_with_pending_tuples() -> None:
    reg = mscs.Registry()
    _register_all_subclasses(reg)

    od = _SubOrderedDict(note="cyclic")
    outer = (od,)
    od["first"] = 1
    od["pending_tup"] = (outer, "mid")
    od["self_od"] = od
    od["last"] = (10, 20)

    res = mscs.loads(mscs.dumps(outer, registry=reg), registry=reg)
    assert type(res) is tuple and len(res) == 1
    res_od = res[0]
    assert type(res_od) is _SubOrderedDict
    assert res_od.note == "cyclic"
    assert list(res_od.keys()) == ["first", "pending_tup", "self_od", "last"]
    assert res_od["first"] == 1
    assert res_od["pending_tup"][0] is res
    assert res_od["pending_tup"][1] == "mid"
    assert res_od["self_od"] is res_od
    assert res_od["last"] == (10, 20)


def test_obj_attack_subclasses_containers_and_primitives() -> None:
    reg = mscs.Registry()
    _register_all_subclasses(reg)

    empty_state = _wire_dict([])

    # SubDeque: maxlen negativo (-2, -1), bool, < len(__items__), clave espuria
    for bad_maxlen in (_wire_int(-2), _wire_int(-1), _wire_bool(True), _wire_str("3")):
        w = _wire_frame(
            _wire_obj(
                _SubDeque,
                _wire_dict([
                    (_wire_str("__items__"), _wire_list([])),
                    (_wire_str("__maxlen__"), bad_maxlen),
                    (_wire_str("__state__"), empty_state),
                ]),
            )
        )
        with pytest.raises(mscs.MSCDecodeError):
            mscs.loads(w, registry=reg)

    w_overflow_deque = _wire_frame(
        _wire_obj(
            _SubDeque,
            _wire_dict([
                (_wire_str("__items__"), _wire_list([_wire_int(1), _wire_int(2), _wire_int(3)])),
                (_wire_str("__maxlen__"), _wire_int(2)),
                (_wire_str("__state__"), empty_state),
            ]),
        )
    )
    with pytest.raises(mscs.MSCDecodeError):
        mscs.loads(w_overflow_deque, registry=reg)

    # SubInt / SubFloat / SubComplex / SubStr / SubBytes: __value__ de tipo erroneo (incl. bool para SubInt!)
    wrong_value_cases: List[Tuple[type[Any], bytes]] = [
        (_SubInt, _wire_str("123")),
        (_SubInt, _wire_bool(True)),
        (_SubInt, _wire_bool(False)),
        (_SubInt, _wire_float(1.0)),
        (_SubFloat, _wire_int(1)),
        (_SubFloat, _wire_str("1.5")),
        (_SubComplex, _wire_float(1.0)),
        (_SubComplex, _wire_int(1)),
        (_SubStr, _wire_int(42)),
        (_SubStr, _wire_bytes(b"abc")),
        (_SubBytes, _wire_str("abc")),
        (_SubBytes, _wire_bytearray(b"abc")),
    ]
    for cls, bad_val in wrong_value_cases:
        w = _wire_frame(
            _wire_obj(
                cls,
                _wire_dict([(_wire_str("__value__"), bad_val), (_wire_str("__state__"), empty_state)]),
            )
        )
        with pytest.raises(mscs.MSCDecodeError):
            mscs.loads(w, registry=reg)

    # SubByteArray: __bytes__ no-bytes (bytearray, str, list, int)
    for bad_bytes in (_wire_bytearray(b"ab"), _wire_str("ab"), _wire_list([_wire_int(1)]), _wire_int(7)):
        w = _wire_frame(
            _wire_obj(
                _SubByteArray,
                _wire_dict([(_wire_str("__bytes__"), bad_bytes), (_wire_str("__state__"), empty_state)]),
            )
        )
        with pytest.raises(mscs.MSCDecodeError):
            mscs.loads(w, registry=reg)

    # Clave pendiente en SubSet y SubFrozenSet
    for set_cls in (_SubSet, _SubFrozenSet):
        pending_elem_wire = _wire_frame(
            _wire_tuple([
                _wire_obj(
                    set_cls,
                    _wire_dict([
                        (_wire_str("__items__"), _wire_list([_wire_tuple([_wire_ref(0)])])),
                        (_wire_str("__state__"), empty_state),
                    ]),
                )
            ])
        )
        with pytest.raises(mscs.MSCDecodeError):
            mscs.loads(pending_elem_wire, registry=reg)

    # Clave espuria en estado top-level de SubList / SubSet / SubFrozenSet / SubByteArray / SubInt
    top_spurious_cases: List[Tuple[type[Any], List[Tuple[bytes, bytes]]]] = [
        (_SubList, [(_wire_str("__items__"), _wire_list([])), (_wire_str("__state__"), empty_state)]),
        (_SubSet, [(_wire_str("__items__"), _wire_list([])), (_wire_str("__state__"), empty_state)]),
        (_SubFrozenSet, [(_wire_str("__items__"), _wire_list([])), (_wire_str("__state__"), empty_state)]),
        (_SubByteArray, [(_wire_str("__bytes__"), _wire_bytes(b"")), (_wire_str("__state__"), empty_state)]),
        (_SubInt, [(_wire_str("__value__"), _wire_int(1)), (_wire_str("__state__"), empty_state)]),
    ]
    for cls, base_pairs in top_spurious_cases:
        spurious_pairs = base_pairs + [(_wire_str("spurious"), _wire_int(9))]
        with pytest.raises(mscs.MSCDecodeError):
            mscs.loads(_wire_frame(_wire_obj(cls, _wire_dict(spurious_pairs))), registry=reg)

    # Clave '__dict__' y clave inexistente en __state__ de clases con __slots__ puras o sin __dict__
    slots_only_cases: List[Tuple[type[Any], List[Tuple[bytes, bytes]]]] = [
        (_PointNT, [(_wire_str("__tuple__"), _wire_list([_wire_int(1), _wire_str("a")]))]),
        (_SubIntSlots, [(_wire_str("__value__"), _wire_int(7))]),
        (_SubFloatSlots, [(_wire_str("__value__"), _wire_float(2.5))]),
        (_SubByteArraySlots, [(_wire_str("__bytes__"), _wire_bytes(b"xy"))]),
    ]
    for cls, prefix in slots_only_cases:
        for bad_attr in ("__dict__", "nonexistent_slot"):
            bad_extra = _wire_dict([(_wire_str(bad_attr), _wire_dict([(_wire_str("k"), _wire_int(1))]))])
            w = _wire_frame(_wire_obj(cls, _wire_dict(prefix + [(_wire_str("__state__"), bad_extra)])))
            with pytest.raises(mscs.MSCDecodeError):
                mscs.loads(w, registry=reg)

    # PureSlots class con '__dict__' en estado debe fallar cerrado
    pure_slots_attack = _wire_frame(
        _wire_obj(
            _PureSlots,
            _wire_dict([(_wire_str("__dict__"), _wire_dict([(_wire_str("x"), _wire_int(1))]))]),
        )
    )
    with pytest.raises(mscs.MSCDecodeError):
        mscs.loads(pure_slots_attack, registry=reg)

    # Clase con __dict__ (SubList): una clave '__dict__' en __state__ NO reemplaza el __dict__ real
    hijack_dict_wire = _wire_frame(
        _wire_obj(
            _SubList,
            _wire_dict([
                (_wire_str("__items__"), _wire_list([_wire_int(1)])),
                (
                    _wire_str("__state__"),
                    _wire_dict([
                        (_wire_str("tag"), _wire_str("ok")),
                        (_wire_str("__dict__"), _wire_dict([(_wire_str("pwn"), _wire_int(99))])),
                    ]),
                ),
            ]),
        )
    )
    res_sublist = mscs.loads(hijack_dict_wire, registry=reg)
    assert type(res_sublist) is _SubList and res_sublist == [1]
    assert res_sublist.tag == "ok"
    assert not hasattr(res_sublist, "pwn")


# ---------------------------------------------------------------------------
# 3. Ataques a _DATETIME y _TIME (fold y ZoneInfo)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("tag", "payload_text"),
    [
        (core._DATETIME, "2025-11-02T01:30:00|fold=0|fold=1"),
        (core._DATETIME, "2025-11-02T01:30:00|fold=-1"),
        (core._DATETIME, "2025-11-02T01:30:00|fold=2"),
        (core._DATETIME, "2025-11-02T01:30:00|tz="),
        (core._DATETIME, "2025-11-02T01:30:00|tz=/etc/passwd"),
        (core._DATETIME, "2025-11-02T01:30:00|tz=America/../UTC"),
        (core._DATETIME, "2025-11-02T01:30:00|tz=" + ("a" * 200)),
        (core._DATETIME, "2025-11-02T01:30:00|tz=A\x00B"),
        (core._DATETIME, "2025-11-02T01:30:00|foo=bar"),
        (core._DATETIME, "2025-11-02T01:30:00||"),
        (core._DATETIME, "2025-11-02T01:30:00|tz=UTC|tz=America/New_York"),
        (core._DATETIME, "2025-11-02T01:30:00|fold=0|tz=UTC|fold=1"),
        (core._DATETIME, "2025-11"),
        (core._TIME, "01:30:00|fold=0|fold=1"),
        (core._TIME, "01:30:00|fold=-1"),
        (core._TIME, "01:30:00|fold=2"),
        (core._TIME, "01:30:00|tz="),
        (core._TIME, "01:30:00|tz=/etc/passwd"),
        (core._TIME, "01:30:00|tz=America/../UTC"),
        (core._TIME, "01:30:00|tz=" + ("a" * 200)),
        (core._TIME, "01:30:00|tz=A\x00B"),
        (core._TIME, "01:30:00|foo=bar"),
        (core._TIME, "01:30:00||"),
        (core._TIME, "01:30:00|tz=UTC|tz=America/New_York"),
        (core._TIME, "01:30:00|fold=0|tz=UTC|fold=1"),
        (core._TIME, "12:3"),
    ],
)
def test_temporal_forged_metadata_and_truncated_rejected(tag: bytes, payload_text: str) -> None:
    wire = _wire_temporal(tag, payload_text)
    with pytest.raises(mscs.MSCDecodeError):
        mscs.loads(wire)


def test_zoneinfo_missing_locally_falls_back_safely_and_preserves_fold(tmp_path: Path) -> None:
    zone_key = "HermeticTest/VanishingZone"
    _write_tzif(tmp_path, zone_key)

    prev_tzpath = list(zoneinfo.TZPATH)
    zoneinfo.reset_tzpath([str(tmp_path)])
    ZoneInfo.clear_cache()
    try:
        dt = datetime(2025, 11, 2, 1, 30, 0, fold=1, tzinfo=ZoneInfo(zone_key))
        t_val = time(1, 30, 0, fold=1, tzinfo=ZoneInfo(zone_key))
        dt_wire = mscs.dumps(dt)
        t_wire = mscs.dumps(t_val)
    finally:
        zoneinfo.reset_tzpath(prev_tzpath)
        ZoneInfo.clear_cache()

    # Forzar ausencia local de la zona durante decode
    zoneinfo.reset_tzpath([])
    ZoneInfo.clear_cache()
    try:
        res_dt = mscs.loads(dt_wire)
        assert type(res_dt) is datetime
        assert res_dt.fold == 1
        assert res_dt.utcoffset() == timedelta(hours=-5)
        assert not isinstance(res_dt.tzinfo, ZoneInfo)

        res_t = mscs.loads(t_wire)
        assert type(res_t) is time
        assert res_t.fold == 1
        assert res_t.tzinfo is None

        # Wire sintetico con zona inexistente y offset fijo explicito en _TIME
        forged_time_wire = _wire_temporal(core._TIME, "01:30:00-05:00|fold=1|tz=NoSuch/Zone999")
        res_forged_t = mscs.loads(forged_time_wire)
        assert res_forged_t.fold == 1
        assert res_forged_t.utcoffset() == timedelta(hours=-5)
    finally:
        zoneinfo.reset_tzpath(prev_tzpath)
        ZoneInfo.clear_cache()


def test_zoneinfo_key_length_limit_on_encode(tmp_path: Path) -> None:
    ok_key = "A" * 128
    too_long_key = "A" * 129
    _write_tzif(tmp_path, ok_key)
    _write_tzif(tmp_path, too_long_key)

    prev_tzpath = list(zoneinfo.TZPATH)
    zoneinfo.reset_tzpath([str(tmp_path)])
    ZoneInfo.clear_cache()
    try:
        dt_ok = datetime(2025, 1, 1, 0, 0, tzinfo=ZoneInfo(ok_key))
        res_ok = mscs.loads(mscs.dumps(dt_ok))
        assert isinstance(res_ok.tzinfo, ZoneInfo) and res_ok.tzinfo.key == ok_key

        dt_bad = datetime(2025, 1, 1, 0, 0, tzinfo=ZoneInfo(too_long_key))
        with pytest.raises(mscs.MSCEncodeError):
            mscs.dumps(dt_bad)
    finally:
        zoneinfo.reset_tzpath(prev_tzpath)
        ZoneInfo.clear_cache()


# ---------------------------------------------------------------------------
# 4. Barrido exhaustivo de los 256 valores de flags v2 (0x00..0xFF) e inspect()
# ---------------------------------------------------------------------------


def test_v2_flags_exhaustive_256_sweep_loads_and_inspect() -> None:
    key = b"k" * 32
    crc_wire = mscs.dumps(None, with_crc=True)
    hmac_wire = mscs.dumps(None, hmac_key=key)

    for flag in range(256):
        if flag == 0x00:
            wire = _wire_frame(core._NONE, flags=0x00)
            assert mscs.loads(wire) is None
            info = mscs.inspect(wire)
            assert info["valid"] is True
            assert info["has_crc"] is False
            assert info["has_hmac"] is False
        elif flag == 0x01:
            assert mscs.loads(crc_wire) is None
            info = mscs.inspect(crc_wire)
            assert info["valid"] is True
            assert info["has_crc"] is True
            assert info["has_hmac"] is False
        elif flag == 0x02:
            assert mscs.loads(hmac_wire, hmac_key=key) is None
            info = mscs.inspect(hmac_wire)
            assert info["valid"] is True
            assert info["has_crc"] is False
            assert info["has_hmac"] is True
        else:
            bad_wire = _wire_frame(core._NONE + (b"\x00" * 36), flags=flag)
            with pytest.raises(mscs.MSCDecodeError):
                mscs.loads(bad_wire)
            with pytest.raises(mscs.MSCDecodeError):
                mscs.loads(bad_wire, hmac_key=key)
            info = mscs.inspect(bad_wire)
            assert info["valid"] is False


def test_inspect_views_invalid_types_truncated_and_root_tags() -> None:
    payload = mscs.dumps({"a": [1, 2]})
    assert mscs.inspect(bytearray(payload))["valid"] is True
    mv = memoryview(b"PAD" + payload)[3:]
    info_mv = mscs.inspect(mv)
    assert info_mv["valid"] is True and info_mv["root_type"] == "dict"

    bad_inputs: List[Any] = ["MSCS\x02\x00\x00", 123, None, [1, 2]]
    for bad_input in bad_inputs:
        with pytest.raises(TypeError):
            mscs.inspect(bad_input)

    # Truncados CRC (min 11) y HMAC (min 39)
    for length in (6, 7, 8, 9, 10):
        crc_trunc = (b"MSCS\x02\x01\x00" + b"\x00" * 10)[:length]
        assert mscs.inspect(crc_trunc)["valid"] is False
    for length in (6, 7, 20, 38):
        hmac_trunc = (b"MSCS\x02\x02\x00" + b"\x00" * 40)[:length]
        assert mscs.inspect(hmac_trunc)["valid"] is False

    # Root tags invalidos: _REF (0x15) y no definidos (0x1B..0xFF)
    assert mscs.inspect(_wire_frame(_wire_ref(0)))["valid"] is False
    for bad_tag in range(0x1B, 0x100):
        assert mscs.inspect(_wire_frame(bytes([bad_tag])))["valid"] is False


# ---------------------------------------------------------------------------
# 5. Aislamiento de Registry (unregister, copy_default, copy, register_module)
# ---------------------------------------------------------------------------


def test_registry_register_module_ignores_imported_classes() -> None:
    mod = types.ModuleType("synthetic_fase2_mod")

    class LocalModel:
        def __init__(self, x: int = 1) -> None:
            self.x = x

    LocalModel.__module__ = mod.__name__
    mod.__dict__["LocalModel"] = LocalModel
    mod.__dict__["ImportedOrderedDict"] = OrderedDict
    mod.__dict__["ImportedPoint"] = _PointNT

    reg = mscs.Registry()
    registered = reg.register_module(mod)
    assert registered == [LocalModel]
    assert LocalModel in reg
    assert OrderedDict not in reg
    assert _PointNT not in reg

    bad_mod: Any = "not_a_module"
    with pytest.raises(TypeError):
        reg.register_module(bad_mod)


def test_registry_unregister_alias_base_contains_and_copy_isolation() -> None:
    class BaseItem:
        pass

    class SubItem(BaseItem):
        pass

    reg = mscs.Registry()
    reg.register(BaseItem)
    reg.register(SubItem)
    reg.register_alias("legacy.BaseItem", BaseItem)

    assert BaseItem in reg
    assert SubItem in reg
    assert "legacy.BaseItem" in reg

    # __contains__ con no-clase / no-str debe retornar False sin TypeError
    for non_key in (None, 123, 3.14, object(), [], {}, b"legacy.BaseItem"):
        assert (non_key in reg) is False

    # Identidad de clase exacta en __contains__ aunque colisione __qualname__
    clone_cls = type(BaseItem.__name__, (), {"__module__": BaseItem.__module__})
    clone_cls.__qualname__ = BaseItem.__qualname__
    assert (clone_cls in reg) is False

    # unregister de alias no borra clase base, y unregister de base no borra subclase
    assert reg.unregister("legacy.BaseItem") is True
    assert reg.unregister("legacy.BaseItem") is False
    assert "legacy.BaseItem" not in reg
    assert BaseItem in reg
    assert SubItem in reg

    assert reg.unregister(BaseItem) is True
    assert reg.unregister(BaseItem) is False
    assert BaseItem not in reg
    assert SubItem in reg

    bad_target: Any = 123
    with pytest.raises(TypeError):
        reg.unregister(bad_target)

    # Registry.copy() y Registry(copy_default=True) independientes
    snap = reg.copy()
    reg.clear()
    assert SubItem not in reg
    assert SubItem in snap

    mscs.register(BaseItem)
    from_default = mscs.Registry(copy_default=True)
    assert BaseItem in from_default
    assert mscs.unregister(BaseItem) is True
    assert BaseItem not in mscs.list_registered()
    assert BaseItem in from_default

    # list_registered retorna copia aislada
    listed = from_default.list_registered()
    listed.clear()
    assert BaseItem in from_default


def test_copy_above_max_hash_work_with_registered_subclasses() -> None:
    reg = mscs.Registry()
    _register_all_subclasses(reg)
    reg.register(_DeepEnum)

    # Profundidad 21 -> 2**21 nodos expandidos (> MAX_HASH_WORK=1_000_000)
    heavy = _deep_tuple_dag(21)

    sub_set = _SubSet([heavy, 1], tag="SS")
    sub_fset = _SubFrozenSet([heavy, 2], tag="SFS")
    sub_dict = _SubDict({heavy: "v"}, tag="SD")
    od = _SubOrderedDict([(heavy, 1), ("second", 2)], note="OD")
    dd = _SubDefaultDict(list, {heavy: [3, 4]}, label="DD")

    # loads() debe rechazar por MAX_HASH_WORK mientras mscs.copy(..., registry=reg) triunfa
    for obj in (sub_set, sub_fset, sub_dict, od, dd):
        wire = mscs.dumps(obj, registry=reg)
        with pytest.raises(mscs.MSCDecodeError):
            mscs.loads(wire, registry=reg)

        copied = mscs.copy(obj, registry=reg)
        assert type(copied) is type(obj)
        assert copied == obj
        assert copied is not obj

    copied_od = mscs.copy(od, registry=reg)
    assert list(copied_od.keys()) == [heavy, "second"]
    assert copied_od.note == "OD"

    copied_dd = mscs.copy(dd, registry=reg)
    assert copied_dd.default_factory is list
    assert copied_dd.label == "DD"
    assert copied_dd["missing"] == []

    # Enum con valor tupla DAG sobre MAX_HASH_WORK
    deep_enum = Enum("_LocalDeepEnum", {"DEEP": heavy})
    reg.register(deep_enum)
    enum_wire = mscs.dumps(deep_enum.DEEP, registry=reg)
    with pytest.raises(mscs.MSCDecodeError):
        mscs.loads(enum_wire, registry=reg)
    copied_enum = mscs.copy(deep_enum.DEEP, registry=reg)
    assert copied_enum is deep_enum.DEEP

    # Ciclos en subclases registradas via mscs.copy
    cyc_list = _SubList([], tag="CL")
    cyc_list.append(cyc_list)
    cyc_deque = _SubDeque([], maxlen=2, tag="CD")
    cyc_deque.append(cyc_deque)
    for cyc in (cyc_list, cyc_deque):
        copied_cyc = mscs.copy(cyc, registry=reg)
        assert type(copied_cyc) is type(cyc)
        assert copied_cyc is not cyc
        assert copied_cyc[0] is copied_cyc
        assert copied_cyc.tag == cyc.tag
