from __future__ import annotations

from collections import OrderedDict, defaultdict, deque
from collections.abc import Mapping
from datetime import datetime, time, timezone
import io
from pathlib import Path
import struct
import sys
import threading
from typing import Any, NamedTuple
import zoneinfo
from zoneinfo import ZoneInfo

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import mscs  # noqa: E402
from mscs import _core as core  # noqa: E402


@pytest.fixture(autouse=True)
def _restore_registry() -> Any:
    prev = dict(core._registry)
    yield
    core._registry.clear()
    core._registry.update(prev)


# ---------------------------------------------------------------------------
# Module-level helper types for F2_01 and F2_02
# ---------------------------------------------------------------------------


class _F201Item:
    def __init__(self, value: int = 0) -> None:
        self.value = value

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _F201Item) and self.value == other.value


class _F201GlobalItem:
    def __init__(self, name: str = "") -> None:
        self.name = name

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _F201GlobalItem) and self.name == other.name


_F201_THREAD_CLASSES = [
    type(f"_F201ThreadItem{i}", (), {"__init__": lambda self, v=i: setattr(self, "v", v)})
    for i in range(16)
]


class _F202Point(NamedTuple):
    x: int
    y: int


class _F202CyclicNode(NamedTuple):
    name: str
    children: list[Any]


class _F202SubList(list):  # type: ignore[type-arg]
    def __init__(self, items: Any = (), *, tag: str = "") -> None:
        super().__init__(items)
        self.tag = tag


class _F202SubListSlots(list):  # type: ignore[type-arg]
    __slots__ = ("tag",)

    def __init__(self, items: Any = (), *, tag: str = "") -> None:
        super().__init__(items)
        self.tag = tag


class _F202SubDict(dict):  # type: ignore[type-arg]
    def __init__(self, *args: Any, tag: str = "", **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.tag = tag


class _F202SubDictSlots(dict):  # type: ignore[type-arg]
    __slots__ = ("tag",)

    def __init__(self, *args: Any, tag: str = "", **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.tag = tag


class _F202SubSet(set):  # type: ignore[type-arg]
    def __init__(self, items: Any = (), *, tag: str = "") -> None:
        super().__init__(items)
        self.tag = tag


class _F202SubFrozenSet(frozenset):  # type: ignore[type-arg]
    def __new__(cls, items: Any = (), *, tag: str = "") -> _F202SubFrozenSet:
        obj = super().__new__(cls, items)
        obj.tag = tag
        return obj


class _F202SubDeque(deque):  # type: ignore[type-arg]
    def __init__(self, items: Any = (), maxlen: int | None = None, *, tag: str = "") -> None:
        super().__init__(items, maxlen=maxlen)
        self.tag = tag


class _F202SubInt(int):
    def __new__(cls, value: int = 0, *, tag: str = "") -> _F202SubInt:
        obj = super().__new__(cls, value)
        obj.tag = tag
        return obj


class _F202SubFloat(float):
    def __new__(cls, value: float = 0.0, *, tag: str = "") -> _F202SubFloat:
        obj = super().__new__(cls, value)
        obj.tag = tag
        return obj


class _F202SubFloatSlots(float):
    __slots__ = ("tag",)

    def __new__(cls, value: float = 0.0, *, tag: str = "") -> _F202SubFloatSlots:
        obj = super().__new__(cls, value)
        obj.tag = tag
        return obj


class _F202SubComplex(complex):
    def __new__(cls, real: float = 0.0, imag: float = 0.0, *, tag: str = "") -> _F202SubComplex:
        obj = super().__new__(cls, real, imag)
        obj.tag = tag
        return obj


class _F202SubStr(str):
    def __new__(cls, value: str = "", *, tag: str = "") -> _F202SubStr:
        obj = super().__new__(cls, value)
        obj.tag = tag
        return obj


class _F202SubBytes(bytes):
    def __new__(cls, value: bytes = b"", *, tag: str = "") -> _F202SubBytes:
        obj = super().__new__(cls, value)
        obj.tag = tag
        return obj


class _F202SubByteArray(bytearray):
    def __init__(self, value: Any = b"", *, tag: str = "") -> None:
        super().__init__(value)
        self.tag = tag


class _F202SubByteArraySlots(bytearray):
    __slots__ = ("tag",)

    def __init__(self, value: Any = b"", *, tag: str = "") -> None:
        super().__init__(value)
        self.tag = tag


class _F202UnregList(list):  # type: ignore[type-arg]
    pass


class _F202UnregDict(dict):  # type: ignore[type-arg]
    pass


class _SpyStream:
    def __init__(self) -> None:
        self.read_calls = 0
        self.write_calls = 0

    def read(self, n: int = -1) -> bytes:
        self.read_calls += 1
        raise AssertionError(
            "F2_01_registry_aislado_y_unregister: stream.read() ejecutado antes de validar registry"
        )

    def write(self, data: bytes) -> int:
        self.write_calls += 1
        raise AssertionError(
            "F2_01_registry_aislado_y_unregister: stream.write() ejecutado antes de validar registry"
        )


def _assert_raises(exc_type: type[BaseException], criterion: str, fn: Any, *args: Any, **kwargs: Any) -> BaseException:
    try:
        fn(*args, **kwargs)
    except exc_type as exc:
        return exc
    pytest.fail(f"{criterion}: se esperaba {exc_type.__name__} al invocar {fn}")


def _inspect_field(info: Any, name: str) -> Any:
    if isinstance(info, Mapping):
        return info[name]
    return getattr(info, name)


# ---------------------------------------------------------------------------
# F2_01: Registry aislado y unregister
# ---------------------------------------------------------------------------


def test_f2_01_isolated_registries_across_all_apis() -> None:
    reg1 = mscs.Registry()
    reg2 = mscs.Registry()
    decorated = reg1.register(_F201Item)
    assert decorated is _F201Item, "F2_01_registry_aislado_y_unregister: register debe retornar la clase"

    obj = _F201Item(42)

    raw = mscs.dumps(obj, registry=reg1)
    loaded = mscs.loads(raw, registry=reg1)
    assert type(loaded) is _F201Item and loaded == obj, (
        "F2_01_registry_aislado_y_unregister: dumps/loads con reg1 fallo"
    )

    buf = io.BytesIO()
    mscs.dump(obj, buf, registry=reg1)
    buf.seek(0)
    loaded_stream = mscs.load(buf, registry=reg1)
    assert type(loaded_stream) is _F201Item and loaded_stream == obj, (
        "F2_01_registry_aislado_y_unregister: dump/load con reg1 fallo"
    )

    comp_buf = io.BytesIO()
    mscs.dump_compressed(obj, comp_buf, registry=reg1)
    comp_bytes = comp_buf.getvalue()
    loaded_comp = mscs.load_compressed(io.BytesIO(comp_bytes), registry=reg1)
    assert type(loaded_comp) is _F201Item and loaded_comp == obj, (
        "F2_01_registry_aislado_y_unregister: dump_compressed/load_compressed con reg1 fallo"
    )

    copied = mscs.copy(obj, registry=reg1)
    assert type(copied) is _F201Item and copied == obj and copied is not obj, (
        "F2_01_registry_aislado_y_unregister: copy con reg1 fallo"
    )

    _assert_raises(
        mscs.MSCSecurityError,
        "F2_01_registry_aislado_y_unregister",
        mscs.loads,
        raw,
        registry=reg2,
    )
    _assert_raises(
        mscs.MSCSecurityError,
        "F2_01_registry_aislado_y_unregister",
        mscs.loads,
        raw,
    )
    _assert_raises(
        mscs.MSCSecurityError,
        "F2_01_registry_aislado_y_unregister",
        mscs.load,
        io.BytesIO(raw),
        registry=reg2,
    )
    _assert_raises(
        mscs.MSCSecurityError,
        "F2_01_registry_aislado_y_unregister",
        mscs.load,
        io.BytesIO(raw),
    )
    _assert_raises(
        mscs.MSCSecurityError,
        "F2_01_registry_aislado_y_unregister",
        mscs.load_compressed,
        io.BytesIO(comp_bytes),
        registry=reg2,
    )
    _assert_raises(
        mscs.MSCSecurityError,
        "F2_01_registry_aislado_y_unregister",
        mscs.load_compressed,
        io.BytesIO(comp_bytes),
    )


def test_f2_01_unregister_alias_clear_copy_default_and_globals() -> None:
    reg = mscs.Registry()
    assert len(reg) == 0, "F2_01_registry_aislado_y_unregister: Registry nuevo debe iniciar vacio"
    reg.register(_F201Item)
    assert _F201Item in reg, "F2_01_registry_aislado_y_unregister: C1 in reg debe ser True"
    assert len(reg) == 1, "F2_01_registry_aislado_y_unregister: len(reg) debe ser 1"

    listed = reg.list_registered()
    listed.clear()
    assert len(reg) == 1 and _F201Item in reg, (
        "F2_01_registry_aislado_y_unregister: mutar list_registered() no debe afectar reg"
    )

    reg.register_alias("old.C1", _F201Item)
    assert reg.get("old.C1") is _F201Item, (
        "F2_01_registry_aislado_y_unregister: register_alias debe resolver alias"
    )
    assert reg.unregister("old.C1") is True, (
        "F2_01_registry_aislado_y_unregister: unregister(alias) debe retornar True"
    )
    assert reg.unregister("old.C1") is False, (
        "F2_01_registry_aislado_y_unregister: segundo unregister(alias) debe retornar False"
    )
    assert _F201Item in reg, (
        "F2_01_registry_aislado_y_unregister: quitar alias no debe quitar la clase principal"
    )

    assert reg.unregister(_F201Item) is True, (
        "F2_01_registry_aislado_y_unregister: primer unregister(cls) debe retornar True"
    )
    assert reg.unregister(_F201Item) is False, (
        "F2_01_registry_aislado_y_unregister: segundo unregister(cls) debe retornar False"
    )
    assert _F201Item not in reg and len(reg) == 0, (
        "F2_01_registry_aislado_y_unregister: unregister debe remover clase y decrementar len"
    )

    reg.register(_F201Item)
    reg.clear()
    assert len(reg) == 0 and _F201Item not in reg, (
        "F2_01_registry_aislado_y_unregister: clear() debe vaciar Registry"
    )

    mscs.register(_F201GlobalItem)
    copied_default = mscs.Registry(copy_default=True)
    assert _F201GlobalItem in copied_default, (
        "F2_01_registry_aislado_y_unregister: Registry(copy_default=True) debe copiar global"
    )
    assert mscs.unregister(_F201GlobalItem) is True, (
        "F2_01_registry_aislado_y_unregister: mscs.unregister global debe retornar True"
    )
    assert _F201GlobalItem in copied_default, (
        "F2_01_registry_aislado_y_unregister: copy_default no debe ligarse por referencia al global"
    )

    global_list = mscs.list_registered()
    global_list.clear()
    mscs.register(_F201GlobalItem)
    assert len(mscs.list_registered()) >= 1, (
        "F2_01_registry_aislado_y_unregister: list_registered global debe ser copia aislada"
    )
    mscs.clear_registry()
    assert len(mscs.list_registered()) == 0, (
        "F2_01_registry_aislado_y_unregister: clear_registry debe vaciar registro global"
    )
    assert _F201GlobalItem in copied_default, (
        "F2_01_registry_aislado_y_unregister: clear_registry no debe vaciar copia independiente"
    )


def test_f2_01_invalid_registry_raises_typeerror_before_stream_io() -> None:
    spy_load = _SpyStream()
    _assert_raises(
        TypeError,
        "F2_01_registry_aislado_y_unregister",
        mscs.load,
        spy_load,
        registry="invalido",
    )
    assert spy_load.read_calls == 0, (
        "F2_01_registry_aislado_y_unregister: load leyo del stream antes de validar registry"
    )

    spy_dump = _SpyStream()
    _assert_raises(
        TypeError,
        "F2_01_registry_aislado_y_unregister",
        mscs.dump,
        [1, 2],
        spy_dump,
        registry="invalido",
    )
    assert spy_dump.write_calls == 0, (
        "F2_01_registry_aislado_y_unregister: dump escribio al stream antes de validar registry"
    )

    spy_load_comp = _SpyStream()
    _assert_raises(
        TypeError,
        "F2_01_registry_aislado_y_unregister",
        mscs.load_compressed,
        spy_load_comp,
        registry="invalido",
    )
    assert spy_load_comp.read_calls == 0, (
        "F2_01_registry_aislado_y_unregister: load_compressed leyo del stream antes de validar registry"
    )

    spy_dump_comp = _SpyStream()
    _assert_raises(
        TypeError,
        "F2_01_registry_aislado_y_unregister",
        mscs.dump_compressed,
        [1, 2],
        spy_dump_comp,
        registry="invalido",
    )
    assert spy_dump_comp.write_calls == 0, (
        "F2_01_registry_aislado_y_unregister: dump_compressed escribio al stream antes de validar registry"
    )

    sample = mscs.dumps([1, 2])
    for fn, args in (
        (mscs.dumps, ([1, 2],)),
        (mscs.loads, (sample,)),
        (mscs.copy, ([1, 2],)),
    ):
        _assert_raises(
            TypeError,
            "F2_01_registry_aislado_y_unregister",
            fn,
            *args,
            registry="invalido",
        )


def test_f2_01_concurrent_isolated_registries_16_threads() -> None:
    errors: list[BaseException] = []
    barrier = threading.Barrier(16)

    def worker(idx: int) -> None:
        try:
            cls = _F201_THREAD_CLASSES[idx]
            reg = mscs.Registry()
            barrier.wait(timeout=5.0)
            for round_idx in range(25):
                reg.register(cls)
                assert cls in reg
                inst = cls(round_idx)
                raw = mscs.dumps(inst, registry=reg)
                out = mscs.loads(raw, registry=reg)
                assert type(out) is cls and out.v == round_idx
                assert reg.unregister(cls) is True
                assert cls not in reg
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15.0)
        assert not t.is_alive(), "F2_01_registry_aislado_y_unregister: hilo colgado en test concurrente"

    assert not errors, f"F2_01_registry_aislado_y_unregister: errores en concurrencia: {errors!r}"


# ---------------------------------------------------------------------------
# F2_02: Subclases registradas preservadas
# ---------------------------------------------------------------------------


def test_f2_02_registered_namedtuple_and_cycle() -> None:
    reg = mscs.Registry()
    reg.register(_F202Point)
    reg.register(_F202CyclicNode)

    pt = _F202Point(7, -3)
    res_pt = mscs.loads(mscs.dumps(pt, registry=reg), registry=reg)
    assert type(res_pt) is _F202Point and (res_pt.x, res_pt.y) == (7, -3), (
        "F2_02_subclases_registradas_preservadas: NamedTuple no preservo tipo o valores"
    )

    node = _F202CyclicNode("root", [])
    node.children.append(node)
    res_node = mscs.loads(mscs.dumps(node, registry=reg), registry=reg)
    assert type(res_node) is _F202CyclicNode and res_node.name == "root", (
        "F2_02_subclases_registradas_preservadas: NamedTuple ciclica perdio tipo o nombre"
    )
    assert res_node.children[0] is res_node, (
        "F2_02_subclases_registradas_preservadas: ciclo en NamedTuple no se preservo"
    )


def test_f2_02_registered_ordereddict_and_defaultdict() -> None:
    reg = mscs.Registry()
    reg.register(OrderedDict)
    reg.register(defaultdict)

    od1 = OrderedDict([("z", 1), ("a", 2), ("m", 3)])
    od2 = OrderedDict([("m", 3), ("a", 2), ("z", 1)])
    res1 = mscs.loads(mscs.dumps(od1, registry=reg), registry=reg)
    res2 = mscs.loads(mscs.dumps(od2, registry=reg), registry=reg)
    assert type(res1) is OrderedDict and list(res1.items()) == [("z", 1), ("a", 2), ("m", 3)], (
        "F2_02_subclases_registradas_preservadas: OrderedDict no preservo tipo o orden"
    )
    assert type(res2) is OrderedDict and list(res2.items()) == [("m", 3), ("a", 2), ("z", 1)], (
        "F2_02_subclases_registradas_preservadas: OrderedDict perdio orden distinto"
    )

    dd_list: defaultdict[str, list[int]] = defaultdict(list, {"a": [1]})
    res_dd_list = mscs.loads(mscs.dumps(dd_list, registry=reg), registry=reg)
    assert type(res_dd_list) is defaultdict and res_dd_list.default_factory is list, (
        "F2_02_subclases_registradas_preservadas: defaultdict(list) perdio tipo o factory"
    )
    assert res_dd_list["a"] == [1] and res_dd_list["nuevo"] == [], (
        "F2_02_subclases_registradas_preservadas: defaultdict(list) no funciona al faltar clave"
    )

    dd_int: defaultdict[str, int] = defaultdict(int)
    dd_int["k"] = 5
    res_dd_int = mscs.loads(mscs.dumps(dd_int, registry=reg), registry=reg)
    assert type(res_dd_int) is defaultdict and res_dd_int.default_factory is int, (
        "F2_02_subclases_registradas_preservadas: defaultdict(int) perdio tipo o factory"
    )
    assert res_dd_int["k"] == 5 and res_dd_int["missing"] == 0, (
        "F2_02_subclases_registradas_preservadas: defaultdict(int) no genera 0"
    )

    dd_none: defaultdict[str, int] = defaultdict(None, {"x": 9})
    res_dd_none = mscs.loads(mscs.dumps(dd_none, registry=reg), registry=reg)
    assert type(res_dd_none) is defaultdict and res_dd_none.default_factory is None, (
        "F2_02_subclases_registradas_preservadas: defaultdict(None) perdio tipo o factory"
    )
    assert res_dd_none["x"] == 9
    _assert_raises(
        KeyError,
        "F2_02_subclases_registradas_preservadas",
        lambda d: d["missing"],
        res_dd_none,
    )

    dd_lambda: defaultdict[str, int] = defaultdict(lambda: 1)
    _assert_raises(
        mscs.MSCEncodeError,
        "F2_02_subclases_registradas_preservadas",
        mscs.dumps,
        dd_lambda,
        registry=reg,
    )


def test_f2_02_registered_builtin_subclasses_attrs_slots_and_cycles() -> None:
    reg = mscs.Registry()
    for cls in (
        _F202SubList,
        _F202SubListSlots,
        _F202SubDict,
        _F202SubDictSlots,
        _F202SubSet,
        _F202SubFrozenSet,
        _F202SubDeque,
        _F202SubInt,
        _F202SubFloat,
        _F202SubFloatSlots,
        _F202SubComplex,
        _F202SubStr,
        _F202SubBytes,
        _F202SubByteArray,
        _F202SubByteArraySlots,
    ):
        reg.register(cls)

    sub_list = _F202SubList([1, 2], tag="L1")
    sub_list.append(sub_list)
    res_list = mscs.loads(mscs.dumps(sub_list, registry=reg), registry=reg)
    assert type(res_list) is _F202SubList and res_list.tag == "L1", (
        "F2_02_subclases_registradas_preservadas: SubList perdio tipo o atributo"
    )
    assert res_list[0] == 1 and res_list[1] == 2 and res_list[2] is res_list, (
        "F2_02_subclases_registradas_preservadas: SubList perdio elementos o autorreferencia"
    )

    sub_list_slots = _F202SubListSlots(["a", "b"], tag="LS")
    res_list_slots = mscs.loads(mscs.dumps(sub_list_slots, registry=reg), registry=reg)
    assert type(res_list_slots) is _F202SubListSlots and res_list_slots.tag == "LS" and list(res_list_slots) == ["a", "b"], (
        "F2_02_subclases_registradas_preservadas: SubList con __slots__ fallo"
    )

    sub_dict = _F202SubDict({"k": 10}, tag="D1")
    sub_dict["self"] = sub_dict
    res_dict = mscs.loads(mscs.dumps(sub_dict, registry=reg), registry=reg)
    assert type(res_dict) is _F202SubDict and res_dict.tag == "D1", (
        "F2_02_subclases_registradas_preservadas: SubDict perdio tipo o atributo"
    )
    assert res_dict["k"] == 10 and res_dict["self"] is res_dict, (
        "F2_02_subclases_registradas_preservadas: SubDict perdio entradas o autorreferencia"
    )

    sub_dict_slots = _F202SubDictSlots({"x": 1}, tag="DS")
    res_dict_slots = mscs.loads(mscs.dumps(sub_dict_slots, registry=reg), registry=reg)
    assert type(res_dict_slots) is _F202SubDictSlots and res_dict_slots.tag == "DS" and dict(res_dict_slots) == {"x": 1}, (
        "F2_02_subclases_registradas_preservadas: SubDict con __slots__ fallo"
    )

    sub_set = _F202SubSet([1, 2, 3], tag="S1")
    res_set = mscs.loads(mscs.dumps(sub_set, registry=reg), registry=reg)
    assert type(res_set) is _F202SubSet and set(res_set) == {1, 2, 3} and res_set.tag == "S1", (
        "F2_02_subclases_registradas_preservadas: SubSet fallo"
    )

    sub_fset = _F202SubFrozenSet(["p", "q"], tag="FS1")
    res_fset = mscs.loads(mscs.dumps(sub_fset, registry=reg), registry=reg)
    assert type(res_fset) is _F202SubFrozenSet and frozenset(res_fset) == frozenset({"p", "q"}) and res_fset.tag == "FS1", (
        "F2_02_subclases_registradas_preservadas: SubFrozenSet fallo"
    )

    sub_dq = _F202SubDeque([10, 20], maxlen=3, tag="DQ1")
    res_dq = mscs.loads(mscs.dumps(sub_dq, registry=reg), registry=reg)
    assert type(res_dq) is _F202SubDeque and list(res_dq) == [10, 20] and res_dq.maxlen == 3 and res_dq.tag == "DQ1", (
        "F2_02_subclases_registradas_preservadas: SubDeque perdio tipo, maxlen o atributo"
    )

    cases: list[tuple[Any, type[Any], str]] = [
        (_F202SubInt(99, tag="I1"), _F202SubInt, "I1"),
        (_F202SubFloat(3.5, tag="F1"), _F202SubFloat, "F1"),
        (_F202SubFloatSlots(2.25, tag="FS"), _F202SubFloatSlots, "FS"),
        (_F202SubComplex(1.0, -2.0, tag="C1"), _F202SubComplex, "C1"),
        (_F202SubStr("hola", tag="ST1"), _F202SubStr, "ST1"),
        (_F202SubBytes(b"\x01\x02", tag="BY1"), _F202SubBytes, "BY1"),
        (_F202SubByteArray(b"\x03\x04", tag="BA1"), _F202SubByteArray, "BA1"),
        (_F202SubByteArraySlots(b"\x05\x06", tag="BAS"), _F202SubByteArraySlots, "BAS"),
    ]
    for val, expected_cls, expected_tag in cases:
        res = mscs.loads(mscs.dumps(val, registry=reg), registry=reg)
        assert type(res) is expected_cls and res == val and res.tag == expected_tag, (
            f"F2_02_subclases_registradas_preservadas: fallo en {expected_cls.__name__}"
        )


def test_f2_02_unregistered_list_dict_subclasses_remain_backwards_compatible() -> None:
    ul = _F202UnregList([1, 2, 3])
    ud = _F202UnregDict({"a": 1})

    res_ul = mscs.loads(mscs.dumps(ul), strict=True)
    res_ud = mscs.loads(mscs.dumps(ud), strict=True)

    assert type(res_ul) is list and res_ul == [1, 2, 3], (
        "F2_02_subclases_registradas_preservadas: subclase no registrada de list debe decodificar como list"
    )
    assert type(res_ud) is dict and res_ud == {"a": 1}, (
        "F2_02_subclases_registradas_preservadas: subclase no registrada de dict debe decodificar como dict"
    )


# ---------------------------------------------------------------------------
# F2_03: datetime / time fold y ZoneInfo
# ---------------------------------------------------------------------------


def test_f2_03_datetime_time_fold_and_wire_compat() -> None:
    dt_fold0 = datetime(2025, 11, 2, 1, 30, 0, fold=0)
    raw_dt0 = dt_fold0.isoformat().encode("utf-8")
    expected_wire_dt0 = b"MSCS\x02\x00\x0e" + struct.pack("<H", len(raw_dt0)) + raw_dt0
    assert mscs.dumps(dt_fold0) == expected_wire_dt0, (
        "F2_03_datetime_time_fold_y_zoneinfo: datetime con fold=0 sin ZoneInfo altero el wire exacto"
    )

    dt_utc0 = datetime(2025, 11, 2, 1, 30, 0, tzinfo=timezone.utc, fold=0)
    raw_utc0 = dt_utc0.isoformat().encode("utf-8")
    expected_wire_utc0 = b"MSCS\x02\x00\x0e" + struct.pack("<H", len(raw_utc0)) + raw_utc0
    assert mscs.dumps(dt_utc0) == expected_wire_utc0, (
        "F2_03_datetime_time_fold_y_zoneinfo: datetime UTC con fold=0 altero el wire exacto"
    )

    dt_fold1 = datetime(2025, 11, 2, 1, 30, 0, fold=1)
    res_dt0 = mscs.loads(mscs.dumps(dt_fold0))
    res_dt1 = mscs.loads(mscs.dumps(dt_fold1))
    assert res_dt0 == dt_fold0 and res_dt0.fold == 0, (
        "F2_03_datetime_time_fold_y_zoneinfo: datetime fold=0 no preservo fold"
    )
    assert res_dt1 == dt_fold1 and res_dt1.fold == 1, (
        "F2_03_datetime_time_fold_y_zoneinfo: datetime fold=1 no preservo fold"
    )

    t_fold0 = time(1, 30, 0, fold=0)
    t_fold1 = time(1, 30, 0, fold=1)
    res_t0 = mscs.loads(mscs.dumps(t_fold0))
    res_t1 = mscs.loads(mscs.dumps(t_fold1))
    assert res_t0 == t_fold0 and res_t0.fold == 0, (
        "F2_03_datetime_time_fold_y_zoneinfo: time fold=0 no preservo fold"
    )
    assert res_t1 == t_fold1 and res_t1.fold == 1, (
        "F2_03_datetime_time_fold_y_zoneinfo: time fold=1 no preservo fold"
    )


def test_f2_03_zoneinfo_hermetic_dst_fold_roundtrip(tmp_path: Path) -> None:
    tz_dir = tmp_path / "Test"
    tz_dir.mkdir(parents=True, exist_ok=True)
    hdr = b"TZif" + b"\x00" + b"\x00" * 15 + struct.pack(">6i", 0, 0, 0, 2, 2, 8)
    times = struct.pack(">2i", 1741503600, 1762063200)
    tidx = bytes([0, 1])
    ttinfo = struct.pack(">iBB", -14400, 1, 0) + struct.pack(">iBB", -18000, 0, 4)
    abbr = b"EDT\x00EST\x00"
    (tz_dir / "DST").write_bytes(hdr + times + tidx + ttinfo + abbr)

    prev_tzpath = list(zoneinfo.TZPATH)
    zoneinfo.reset_tzpath([str(tmp_path)])
    try:
        dt0 = datetime(2025, 11, 2, 1, 30, fold=0, tzinfo=ZoneInfo("Test/DST"))
        dt1 = datetime(2025, 11, 2, 1, 30, fold=1, tzinfo=ZoneInfo("Test/DST"))
        r0, r1 = mscs.loads(mscs.dumps((dt0, dt1)))

        assert isinstance(r0.tzinfo, ZoneInfo) and isinstance(r1.tzinfo, ZoneInfo), (
            "F2_03_datetime_time_fold_y_zoneinfo: tzinfo no es ZoneInfo tras round-trip"
        )
        assert r0.tzinfo.key == "Test/DST" and r1.tzinfo.key == "Test/DST", (
            "F2_03_datetime_time_fold_y_zoneinfo: ZoneInfo.key no preservo 'Test/DST'"
        )
        assert r0.fold == 0 and r1.fold == 1, (
            "F2_03_datetime_time_fold_y_zoneinfo: fold en ZoneInfo no se preservo"
        )
        assert r0.utcoffset() != r1.utcoffset(), (
            "F2_03_datetime_time_fold_y_zoneinfo: utcoffset deberia diferir entre fold=0 y fold=1"
        )
        assert r1.timestamp() - r0.timestamp() == 3600, (
            "F2_03_datetime_time_fold_y_zoneinfo: diferencia de timestamp entre folds debe ser 3600s"
        )
    finally:
        zoneinfo.reset_tzpath(prev_tzpath)


@pytest.mark.parametrize(
    ("tag", "base_iso", "suffix"),
    [
        (b"\x0e", "2025-11-02T01:30:00", "|fold=2"),
        (b"\x0e", "2025-11-02T01:30:00", "|tz=../../etc/passwd"),
        (b"\x0e", "2025-11-02T01:30:00", "|unknown=1"),
        (b"\x0e", "2025-11-02T01:30:00", "||"),
        (b"\x0e", "2025-11-02T01:30:00", "|fold=1|fold=1"),
        (b"\x10", "01:30:00", "|fold=2"),
        (b"\x10", "01:30:00", "|tz=../../etc/passwd"),
        (b"\x10", "01:30:00", "|unknown=1"),
        (b"\x10", "01:30:00", "||"),
        (b"\x10", "01:30:00", "|fold=1|fold=1"),
    ],
)
def test_f2_03_tampered_datetime_time_metadata_rejected(
    tag: bytes,
    base_iso: str,
    suffix: str,
) -> None:
    raw = (base_iso + suffix).encode("utf-8")
    wire = b"MSCS\x02\x00" + tag + struct.pack("<H", len(raw)) + raw
    _assert_raises(
        mscs.MSCDecodeError,
        "F2_03_datetime_time_fold_y_zoneinfo",
        mscs.loads,
        wire,
    )


# ---------------------------------------------------------------------------
# F2_04: copy() presupuesto de hash, max_depth y registry
# ---------------------------------------------------------------------------


def test_f2_04_copy_bypasses_hash_work_budget_while_loads_enforces_it() -> None:
    v: tuple[Any, ...] = (0, 0)
    for _ in range(20):
        v = (v, v)

    set_obj = {v, 1}
    dict_obj = {v: 1}

    _assert_raises(
        mscs.MSCDecodeError,
        "F2_04_copy_presupuesto_hash_y_registry",
        mscs.loads,
        mscs.dumps(set_obj),
    )
    _assert_raises(
        mscs.MSCDecodeError,
        "F2_04_copy_presupuesto_hash_y_registry",
        mscs.loads,
        mscs.dumps(dict_obj),
    )

    copied_set = mscs.copy(set_obj)
    assert copied_set == set_obj and copied_set is not set_obj, (
        "F2_04_copy_presupuesto_hash_y_registry: copy(set_obj) debio tener exito y preservar igualdad"
    )

    copied_dict = mscs.copy(dict_obj)
    assert copied_dict == dict_obj and copied_dict is not dict_obj, (
        "F2_04_copy_presupuesto_hash_y_registry: copy(dict_obj) debio tener exito y preservar igualdad"
    )


def test_f2_04_copy_respects_registry_and_max_depth() -> None:
    reg = mscs.Registry()
    reg.register(_F201Item)
    item = _F201Item(123)

    copied = mscs.copy(item, registry=reg)
    assert type(copied) is _F201Item and copied == item and copied is not item, (
        "F2_04_copy_presupuesto_hash_y_registry: copy(obj, registry=reg) no preservo clase registrada"
    )

    fallback = mscs.copy(item)
    assert (
        isinstance(fallback, dict)
        and isinstance(fallback["__class__"], str)
        and fallback["__class__"].endswith("_F201Item")
        and fallback["__state__"] == {"value": 123}
    ), "F2_04_copy_presupuesto_hash_y_registry: copy(item) sin registry debe retornar dict fallback"

    _assert_raises(
        mscs.MSCError,
        "F2_04_copy_presupuesto_hash_y_registry",
        mscs.copy,
        [[[1]]],
        max_depth=2,
    )

    nested = [[1]]
    copied_nested = mscs.copy(nested, max_depth=5)
    assert copied_nested == nested and copied_nested is not nested and copied_nested[0] is not nested[0], (
        "F2_04_copy_presupuesto_hash_y_registry: copy con max_depth suficiente debio copiar profundamente"
    )


# ---------------------------------------------------------------------------
# F2_05: flags v2, inspect() y benchmark()
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_flag", [0x03, 0x04, 0x08, 0x80, 0xFF])
def test_f2_05_loads_rejects_reserved_and_combined_v2_flags(bad_flag: int) -> None:
    wire = b"MSCS\x02" + bytes([bad_flag]) + b"\x00" * 37
    _assert_raises(
        mscs.MSCDecodeError,
        "F2_05_flags_v2_inspect_y_benchmark",
        mscs.loads,
        wire,
    )


def test_f2_05_inspect_flags_views_and_invalid_packets() -> None:
    hmac_wire = b"MSCS\x02\x02\x00" + b"\xaa" * 32
    for container in (hmac_wire, bytearray(hmac_wire), memoryview(hmac_wire)):
        info = mscs.inspect(container)
        assert _inspect_field(info, "has_hmac") is True, (
            "F2_05_flags_v2_inspect_y_benchmark: inspect debe reportar has_hmac=True en HMAC"
        )
        assert _inspect_field(info, "has_crc") is False, (
            "F2_05_flags_v2_inspect_y_benchmark: inspect debe reportar has_crc=False en HMAC"
        )

    plain_wire = mscs.dumps([1, 2])
    for container in (bytearray(plain_wire), memoryview(plain_wire)):
        info = mscs.inspect(container)
        assert _inspect_field(info, "valid") is True, (
            "F2_05_flags_v2_inspect_y_benchmark: inspect debe aceptar bytearray y memoryview"
        )

    invalid_packets = [
        b"MSCS\x01",
        b"MSCS\x02\x00",
        b"MSCS\x02\x01\x00",
        b"MSCS\x02\x02\x00",
        b"MSCS\x02\x03\x00" + b"\x00" * 36,
        b"MSCS\x02\x04\x00",
        b"MSCS\x02\x00\xff",
        b"MSCS\x02\x00\x15\x00\x00\x00\x00",
    ]
    for pkt in invalid_packets:
        info = mscs.inspect(pkt)
        assert _inspect_field(info, "valid") is False, (
            f"F2_05_flags_v2_inspect_y_benchmark: inspect debio devolver valid=False para {pkt!r}"
        )


@pytest.mark.parametrize("bad_rounds", [0, -1, True, 1.5])
def test_f2_05_benchmark_rejects_invalid_rounds(bad_rounds: Any) -> None:
    _assert_raises(
        ValueError,
        "F2_05_flags_v2_inspect_y_benchmark",
        mscs.benchmark,
        [1, 2],
        rounds=bad_rounds,
    )


# ---------------------------------------------------------------------------
# F2_06: Exports publicos completos
# ---------------------------------------------------------------------------


def test_f2_06_public_exports_and_version() -> None:
    expected_symbols = (
        "Registry",
        "unregister",
        "clear_registry",
        "list_registered",
        "MAGIC",
        "VERSION",
        "MAX_DEPTH",
        "MAX_SIZE",
        "MAX_COMPRESSED",
        "MAX_COLLECTION",
        "MAX_STRING",
        "MAX_INT_BYTES",
        "MAX_HASH_WORK",
        "MAX_NDARRAY_DIMS",
        "MAX_DIM_DIGITS",
        "MAX_CLASS_PATH",
    )

    for sym in expected_symbols:
        assert sym in mscs.__all__, (
            f"F2_06_exports_publicos_completos: {sym} falta en mscs.__all__"
        )
        assert hasattr(mscs, sym) and getattr(mscs, sym) is not None, (
            f"F2_06_exports_publicos_completos: getattr(mscs, {sym!r}) fallo"
        )
        assert sym in core.__all__, (
            f"F2_06_exports_publicos_completos: {sym} falta en mscs._core.__all__"
        )
        assert hasattr(core, sym) and getattr(core, sym) is not None, (
            f"F2_06_exports_publicos_completos: getattr(mscs._core, {sym!r}) fallo"
        )

    assert mscs.__version__ == "2.7.0", (
        "F2_06_exports_publicos_completos: mscs.__version__ debe ser '2.7.0'"
    )
