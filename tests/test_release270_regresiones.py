"""Anclas de las regresiones halladas al preparar la publicación de 2.7.0.

Cada clase corresponde a un defecto reproducido contra 2.7.0 (sin publicar)
con 2.6.1 (publicado) como control negativo.
"""
from __future__ import annotations

from collections import OrderedDict, defaultdict, deque
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from enum import Enum, IntEnum, IntFlag
from pathlib import Path
import struct
import sys
from typing import Any, Dict, List, Optional
from uuid import UUID

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import mscs  # noqa: E402
from mscs import _core as core  # noqa: E402

V1 = core.MAGIC + b"\x01"
V2 = core.MAGIC + core.VERSION + b"\x00"


def _roundtrip(obj: Any, *classes: type) -> Any:
    reg = mscs.Registry()
    for cls in classes:
        reg.register(cls)
    return mscs.loads(mscs.dumps(obj, registry=reg), registry=reg)


def _raw(text: str) -> bytes:
    data = text.encode("utf-8")
    return core._STR + struct.pack("<I", len(data)) + data


def _seq(tag: bytes, n: int) -> bytes:
    return tag + struct.pack("<I", n)


def _ref(i: int) -> bytes:
    return core._REF + struct.pack("<I", i)


# ---------------------------------------------------------------------------
# REG_A: subclases registradas de tipos valor pierden su valor
# ---------------------------------------------------------------------------


class _Money(Decimal):
    pass


class _Span(timedelta):
    pass


class _Stamp(datetime):
    pass


class _Day(date):
    pass


class _Clock(time):
    pass


class _Uid(UUID):
    pass


class _FilePath(type(Path())):  # type: ignore[misc]
    pass


class TestRegisteredValueSubclassKeepsValue:
    """2.7.0 enviaba toda subclase registrada por _OBJ. El valor de Decimal,
    timedelta, datetime… no vive en __dict__/__slots__: el estado viajaba vacío
    y Money('19.99') volvía como 0, sin error."""

    @pytest.mark.parametrize(
        "value, base",
        [
            (_Money("19.99"), Decimal),
            (_Span(days=5, seconds=7, microseconds=9), timedelta),
            (_Stamp(2026, 1, 2, 3, 4, 5, 6), datetime),
            (_Day(2026, 1, 2), date),
            (_Clock(1, 2, 3, 4), time),
            (_Uid(int=5), UUID),
            (_FilePath("a/b.txt"), Path),
        ],
        ids=lambda v: type(v).__name__ if not isinstance(v, type) else v.__name__,
    )
    def test_reg_a_valor(self, value: Any, base: type) -> None:
        result = _roundtrip([value], type(value))[0]
        assert result == base(value) if base in (Decimal, Path) else result == value
        assert isinstance(result, base)
        assert type(result) is type(_roundtrip([value])[0]), (
            "registrar una subclase de tipo valor no cambia su tipo wire"
        )

    def test_reg_a_valor_en_copy(self) -> None:
        reg = mscs.Registry()
        reg.register(_Money)
        assert mscs.copy({"total": _Money("19.99")}, registry=reg) == {
            "total": Decimal("19.99")
        }

    def test_reg_a_valor_ndarray(self) -> None:
        np = pytest.importorskip("numpy")

        class SubArray(np.ndarray):
            pass

        arr = np.arange(6, dtype="float32").reshape(2, 3).view(SubArray)
        result = _roundtrip(arr, SubArray)
        assert result.shape == (2, 3)
        assert np.array_equal(result, arr)

    def test_reg_a_valor_tensor(self) -> None:
        torch = pytest.importorskip("torch")
        param = torch.nn.Parameter(torch.arange(4.0))
        result = _roundtrip(param, torch.nn.Parameter)
        assert torch.equal(result, param.detach())
        assert result.requires_grad


# ---------------------------------------------------------------------------
# REG_B: contenedores con estado propio pierden sus elementos
# ---------------------------------------------------------------------------


@dataclass
class _DCList(list):  # type: ignore[type-arg]
    name: str = "n"


@dataclass
class _DCDict(dict):  # type: ignore[type-arg]
    name: str = "n"


@dataclass
class _DCSet(set):  # type: ignore[type-arg]
    name: str = "n"


class _HooksMixin:
    def __getstate__(self) -> Dict[str, Any]:
        return {"tag": getattr(self, "tag", None)}

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.tag = state["tag"]


class _HookList(_HooksMixin, list):  # type: ignore[type-arg]
    pass


class _HookDict(_HooksMixin, dict):  # type: ignore[type-arg]
    pass


class _HookDeque(_HooksMixin, deque):  # type: ignore[type-arg]
    pass


class _HookTuple(_HooksMixin, tuple):  # type: ignore[type-arg]
    pass


class _HookInt(_HooksMixin, int):
    pass


class _HookStr(_HooksMixin, str):
    pass


class _GetOnlyList(list):  # type: ignore[type-arg]
    def __getstate__(self) -> Dict[str, Any]:
        return {"tag": 1}


class _SetOnlyList(list):  # type: ignore[type-arg]
    def __setstate__(self, state: Any) -> None:
        raise AssertionError("no debe invocarse con un estado que no escribió")


class TestContainerWithOwnStateKeepsItems:
    """Una dataclass o una clase con __getstate__/__setstate__ que hereda de un
    builtin no describe en su estado los elementos del builtin."""

    @pytest.mark.parametrize(
        "value, expected",
        [
            (_DCList(), [1, 2, 3]),
            (_HookList(), [1, 2, 3]),
            (_GetOnlyList(), [1, 2, 3]),
            (_SetOnlyList(), [1, 2, 3]),
            (_HookDeque(), [1, 2, 3]),
        ],
        ids=lambda v: type(v).__name__,
    )
    def test_reg_b_contenedor_hooks_secuencias(self, value: Any, expected: List[int]) -> None:
        value.extend(expected)
        assert list(_roundtrip(value, type(value))) == expected

    @pytest.mark.parametrize("cls", [_DCDict, _HookDict])
    def test_reg_b_contenedor_hooks_dict(self, cls: type) -> None:
        value = cls()
        value.update({"a": 1, "b": [2]})
        assert dict(_roundtrip(value, cls)) == {"a": 1, "b": [2]}

    def test_reg_b_contenedor_hooks_set(self) -> None:
        value = _DCSet()
        value.update({1, 2})
        assert set(_roundtrip(value, _DCSet)) == {1, 2}

    @pytest.mark.parametrize(
        "value", [_HookTuple((1, 2)), _HookInt(41), _HookStr("hola")],
        ids=lambda v: type(v).__name__,
    )
    def test_reg_b_contenedor_hooks_inmutables(self, value: Any) -> None:
        assert _roundtrip(value, type(value)) == value

    def test_reg_b_control_subclase_simple_conserva_tipo_exacto(self) -> None:
        class Plain(list):  # type: ignore[type-arg]
            pass

        value = Plain([1, 2])
        value.extra = "x"  # type: ignore[attr-defined]
        result = _roundtrip(value, Plain)
        assert type(result) is Plain and result == [1, 2] and result.extra == "x"

    def test_reg_b_control_hooks_sin_builtin_siguen_ejecutandose(self) -> None:
        class Hooked:
            def __init__(self) -> None:
                self.v = 3

            def __getstate__(self) -> List[int]:
                return [self.v]

            def __setstate__(self, state: List[int]) -> None:
                self.v = state[0]

        result = _roundtrip(Hooked(), Hooked)
        assert type(result) is Hooked and result.v == 3


# ---------------------------------------------------------------------------
# REG_C: _OBJ hacia una clase Enum (gemelo de _ENUM)
# ---------------------------------------------------------------------------


class _Role(IntEnum):
    USER = 1
    ADMIN = 2


class _Color(str, Enum):
    RED = "red"


class _Perm(IntFlag):
    R = 1
    W = 2


class _Plain(Enum):
    A = 1


def _forge_obj(prefix: bytes, cls: type, value: bytes) -> bytes:
    # OBJ(cls) con estado {'__value__': value, '__state__': {'_name_': 'ROOT'}}
    return b"".join([
        prefix, core._OBJ, _raw(core._class_key(cls)), _seq(core._DICT, 2),
        _raw("__value__"), value,
        _raw("__state__"), _seq(core._DICT, 1), _raw("_name_"), _raw("ROOT"),
    ])


_INT_999 = core._INT + struct.pack("<H", 2) + b"\xe7\x03"


class TestObjTagRejectsEnumClass:
    """int.__new__(Role, 999) crea un 'miembro' que no existe, con el nombre
    que el payload quiera: saltaba la validación de miembros de _ENUM."""

    @pytest.mark.parametrize("prefix", [V1, V2], ids=["v1", "v2"])
    @pytest.mark.parametrize("strict", [True, False])
    @pytest.mark.parametrize(
        "cls, value",
        [(_Role, _INT_999), (_Perm, _INT_999), (_Color, _raw("no-existe")), (_Plain, _INT_999)],
        ids=lambda v: getattr(v, "__name__", "valor"),
    )
    def test_reg_c_enum_obj(self, prefix: bytes, strict: bool, cls: type, value: bytes) -> None:
        reg = mscs.Registry()
        reg.register(cls)
        with pytest.raises(mscs.MSCSecurityError, match="Enum"):
            mscs.loads(_forge_obj(prefix, cls, value), strict=strict, registry=reg)

    @pytest.mark.parametrize("member", [_Role.ADMIN, _Color.RED, _Perm.R | _Perm.W, _Plain.A])
    def test_reg_c_control_miembros_reales(self, member: Any) -> None:
        result = _roundtrip(member, type(member))
        assert result == member and type(result) is type(member)


# ---------------------------------------------------------------------------
# REG_D: el sentinela _Pending no llega a código de usuario
# ---------------------------------------------------------------------------


class _DSub(dict):  # type: ignore[type-arg]
    pass


class _ODSub(OrderedDict):  # type: ignore[type-arg]
    pass


class _DDSub(defaultdict):  # type: ignore[type-arg]
    pass


class _Spy:
    seen: List[Any] = []

    def __setstate__(self, state: Any) -> None:
        for value in state["d"].values():
            type(self).seen.append(type(value))


def _forge_list_pair(cls: type) -> bytes:
    # [ ( cls{items: [['k', REF a la tupla]]}, ), Spy({'d': REF a cls}) ]
    dd = issubclass(cls, defaultdict)
    parts = [
        V2,
        _seq(core._LIST, 2),                              # ref 0
        _seq(core._TUPLE, 1),                             # ref 1 (ventana)
        core._OBJ, _raw(core._class_key(cls)),            # ref 2
        _seq(core._DICT, 3 if dd else 2),                 # ref 3
        _raw("__items__"),                                # ref 4
        _seq(core._LIST, 1),                              # ref 5
        _seq(core._LIST, 2),                              # ref 6: par como LISTA
        _raw("k"), _ref(1),                               # ref 7
        _raw("__state__"), _seq(core._DICT, 0),           # ref 8, 9
    ]
    if dd:
        parts += [_raw("__default_factory__"), core._NONE]
    parts += [
        core._OBJ, _raw(core._class_key(_Spy)),
        _seq(core._DICT, 1), _raw("d"), _ref(2),
    ]
    return b"".join(parts)


class TestPendingNeverReachesUserCode:
    @pytest.mark.parametrize("cls", [_DSub, _ODSub, _DDSub])
    def test_reg_d_sentinela(self, cls: type) -> None:
        reg = mscs.Registry()
        reg.register(cls)
        reg.register(_Spy)
        _Spy.seen = []
        with pytest.raises(mscs.MSCDecodeError):
            mscs.loads(_forge_list_pair(cls), registry=reg)
        assert core._Pending not in _Spy.seen

    @pytest.mark.parametrize("cls", [_DSub, _ODSub, _DDSub])
    def test_reg_d_control_ciclo_legitimo_por_par(self, cls: type) -> None:
        # El encoder emite los pares como tuplas: un ciclo real por tupla
        # ancestro sigue resolviéndose.
        sub: Any = cls()
        holder: List[Any] = [sub]
        root = (holder,)
        sub["k"] = root
        reg = mscs.Registry()
        reg.register(cls)
        result = mscs.loads(mscs.dumps(root, registry=reg), registry=reg)
        assert type(result[0][0]) is cls
        assert result[0][0]["k"] is result


def _holds_pending(root: Any) -> bool:
    stack, seen = [root], set()
    while stack:
        cur = stack.pop()
        if type(cur) is core._Pending:
            return True
        if id(cur) not in seen and isinstance(cur, (list, tuple)):
            seen.add(id(cur))
            stack.extend(cur)
    return False


class _Watch:
    """Slot + __setattr__ propio: cada asignación ejecuta código de usuario."""

    __slots__ = ("a",)
    leaked: List[bool] = []

    def __setattr__(self, key: str, value: Any) -> None:
        type(self).leaked.append(_holds_pending(value))
        object.__setattr__(self, key, value)


@dataclass
class _WatchProp:
    a: Any = None


def _watch_set(self: Any, value: Any) -> None:
    _Watch.leaked.append(_holds_pending(value))
    self.__dict__["_a"] = value


_WatchProp.a = property(  # type: ignore[assignment]
    lambda self: self.__dict__.get("_a"), _watch_set
)


class TestUserSettersRunAfterStructuralPatches:
    """Grafos LEGÍTIMOS: el setter diferido se ejecutaba entre los parches de la
    misma ventana, o sin re-rastrear las que seguían abiertas."""

    @pytest.mark.parametrize("cls", [_Watch, _WatchProp])
    def test_reg_d_sentinela_hermano_sin_parchear(self, cls: type) -> None:
        sibling: List[Any] = []
        obj: Any = cls()
        root = (obj, sibling)
        sibling.append(root)
        obj.a = root
        reg = mscs.Registry()
        reg.register(cls)
        blob = mscs.dumps(root, registry=reg)
        _Watch.leaked = []
        result = mscs.loads(blob, registry=reg)
        assert _Watch.leaked == [False]
        assert result[0].a is result and result[1][0] is result

    @pytest.mark.parametrize("cls", [_Watch, _WatchProp])
    def test_reg_d_sentinela_ventana_externa_abierta(self, cls: type) -> None:
        sibling: List[Any] = []
        obj: Any = cls()
        inner = (obj, sibling)
        outer = (inner, "fin")
        sibling.append(outer)
        obj.a = inner
        reg = mscs.Registry()
        reg.register(cls)
        blob = mscs.dumps(outer, registry=reg)
        _Watch.leaked = []
        result = mscs.loads(blob, registry=reg)
        assert _Watch.leaked == [False]
        assert result[0][0].a is result[0] and result[0][1][0] is result


class _FrozenDict(dict):  # type: ignore[type-arg]
    def __hash__(self) -> int:  # type: ignore[override]
        return hash(frozenset(dict.keys(self))) + 1


class _SlotKey:
    __slots__ = ("num", "up")

    def __setattr__(self, key: str, value: Any) -> None:
        object.__setattr__(self, key, value)

    def __hash__(self) -> int:
        return len(self.up)

    def __eq__(self, other: object) -> bool:
        return self is other


class _IdentityKey:
    def __init__(self) -> None:
        self.net: Any = None


class TestLateKeysAreHashedOnce:
    """Una clave con hash de usuario se inserta cuando ya está completa: con un
    hash provisional quedaría archivada donde nadie la encuentra."""

    @pytest.mark.parametrize("cls", [_DSub, _ODSub, dict])
    def test_reg_d_clave_subclase_dict_completa(self, cls: type) -> None:
        target, key = cls(), _FrozenDict()
        root = ([target],)
        key[7] = root
        target["antes"] = 0
        target[key] = root
        target["despues"] = 1
        reg = mscs.Registry()
        reg.register(_FrozenDict)
        if cls is not dict:
            reg.register(cls)
        result = mscs.loads(mscs.dumps(root, registry=reg), registry=reg)
        loaded = result[0][0]
        keys = list(loaded)
        assert keys[0] == "antes" and keys[2] == "despues"
        assert keys[1] in loaded and loaded[keys[1]] is result
        assert keys[1][7] is result

    @pytest.mark.parametrize("cls", [_DSub, _ODSub, dict])
    def test_reg_d_clave_con_setter_completa(self, cls: type) -> None:
        target, key = cls(), _SlotKey()
        root = ([target],)
        object.__setattr__(key, "num", 1)
        object.__setattr__(key, "up", root)
        target[key] = root
        reg = mscs.Registry()
        reg.register(_SlotKey)
        if cls is not dict:
            reg.register(cls)
        result = mscs.loads(mscs.dumps(root, registry=reg), registry=reg)
        (loaded_key,) = result[0][0]
        assert loaded_key in result[0][0] and loaded_key.up is result

    def test_reg_d_set_con_clave_de_usuario_completa(self) -> None:
        key = _SlotKey()
        holder: List[Any] = []
        root = (holder,)
        object.__setattr__(key, "num", 1)
        object.__setattr__(key, "up", root)
        holder.append({key})
        reg = mscs.Registry()
        reg.register(_SlotKey)
        result = mscs.loads(mscs.dumps(root, registry=reg), registry=reg)
        (loaded_key,) = result[0][0]
        assert loaded_key in result[0][0] and loaded_key.up is result

    @pytest.mark.parametrize("kind", ["dict", "set"])
    @pytest.mark.parametrize("deep", [False, True])
    def test_reg_d_hash_por_identidad_no_se_rechaza(self, kind: str, deep: bool) -> None:
        # 2.6.1 cargaba estos grafos; 2.7.0 los rechazaba sin necesidad.
        key = _IdentityKey()
        root = ({key: "v"} if kind == "dict" else {key}, "red")
        key.net = [root] if deep else root
        reg = mscs.Registry()
        reg.register(_IdentityKey)
        result = mscs.loads(mscs.dumps(root, registry=reg), registry=reg)
        (loaded_key,) = result[0]
        assert loaded_key in result[0]
        assert (loaded_key.net[0] if deep else loaded_key.net) is result

    def test_reg_d_ciclo_irresoluble_de_hash_falla_cerrado(self) -> None:
        # Dos subclases de dict, cada una clave de la otra.
        one, two = _FrozenDict(), _FrozenDict()
        root = (one, two)
        dict.__setitem__(one, "r", root)
        dict.__setitem__(two, "r", root)
        one[two] = 1
        two[one] = 1
        reg = mscs.Registry()
        reg.register(_FrozenDict)
        blob = mscs.dumps(root, registry=reg)
        with pytest.raises(mscs.MSCDecodeError):
            mscs.loads(blob, registry=reg)


@dataclass
class _SelfReader:
    children: Any = None
    label: Any = None


def _label_set(self: Any, value: Any) -> None:
    _Watch.leaked.append(_holds_pending(self.__dict__.get("children")))
    self.__dict__["_label"] = value


_SelfReader.label = property(  # type: ignore[assignment]
    lambda self: self.__dict__.get("_label"), _label_set
)


class _ProxyList(list):  # type: ignore[type-arg]
    touched = 0

    def __iter__(self) -> Any:
        type(self).touched += 1
        return list.__iter__(self)


class _StateReader:
    def __setstate__(self, state: Any) -> None:
        self.box = state["box"]

    def __getstate__(self) -> Any:
        return {"box": self.box}


class TestUserCodeSeesCompleteObjects:
    def test_reg_d_setter_no_ve_sentinela_en_self(self) -> None:
        obj = _SelfReader()
        root = (obj,)
        obj.children = [root]
        obj.label = ["no", "hoja"]
        reg = mscs.Registry()
        reg.register(_SelfReader)
        blob = mscs.dumps(root, registry=reg)
        _Watch.leaked = []
        result = mscs.loads(blob, registry=reg)
        assert _Watch.leaked == [False]
        assert result[0].children[0] is result and result[0].label == ["no", "hoja"]

    def test_reg_d_rastreo_no_usa_iter_de_usuario(self) -> None:
        # Un __iter__ que envuelve cegaba el rastreo: el sentinela llegaba a
        # __setstate__ en un grafo legítimo.
        proxy = _ProxyList()
        reader = _StateReader()
        reader.box = proxy
        root = (proxy, reader)
        proxy.append(root)
        reg = mscs.Registry()
        reg.register(_ProxyList)
        reg.register(_StateReader)
        blob = mscs.dumps(root, registry=reg)
        _ProxyList.touched = 0
        with pytest.raises(mscs.MSCDecodeError, match="__setstate__"):
            mscs.loads(blob, registry=reg)
        assert _ProxyList.touched == 0


class _Coord:
    """Clave con setters propios y hash que exige sus atributos."""

    __slots__ = ("x",)

    def __setattr__(self, key: str, value: Any) -> None:
        object.__setattr__(self, key, value)

    def __hash__(self) -> int:
        return hash(self.x)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Coord) and self.x == other.x


def _coord(x: Any) -> _Coord:
    obj = _Coord.__new__(_Coord)
    object.__setattr__(obj, "x", x)
    return obj


@dataclass(frozen=True)
class _KeyDC:
    c: Any = None


@dataclass
class _Account:
    items: Any = None
    count: int = 0


def _items_set(self: Any, value: Any) -> None:
    self.__dict__["_items"] = value
    self.__dict__["count"] = 0


_Account.items = property(  # type: ignore[assignment]
    lambda self: self.__dict__["_items"], _items_set
)


class _Snapshot:
    def __init__(self, d: Any = None) -> None:
        self.d = d
        self.copy = dict(d or {})

    def __getstate__(self) -> Any:
        return {"d": self.d}

    def __setstate__(self, state: Any) -> None:
        self.d = state["d"]
        self.copy = dict(state["d"])


class _Owner:
    """Clave de un dict que cuelga de ella misma; su hash usa su estado."""

    def __init__(self, n: int) -> None:
        self.n = n
        self.d: Any = None
        self.t: Any = None

    def __hash__(self) -> int:
        return hash(self.n)

    def __eq__(self, other: object) -> bool:
        return self is other


class TestUnrelatedCycleDoesNotChangeSemantics:
    """Un ciclo por tupla en otra parte del documento no altera el resultado ni el
    orden de ejecución de lo que no lo alcanza."""

    CLASSES = (_Coord, _KeyDC, _Account, _Snapshot, _Owner)

    def _registry(self) -> mscs.Registry:
        reg = mscs.Registry()
        for cls in self.CLASSES:
            reg.register(cls)
        return reg

    def _load_next_to_cycle(self, value: Any) -> Any:
        reg = self._registry()
        cycle: List[Any] = []
        root = (cycle, value)
        cycle.append(root)
        result = mscs.loads(mscs.dumps(root, registry=reg), registry=reg)
        assert result[0][0] is result
        return result[1]

    def test_reg_d_varias_claves_de_usuario(self) -> None:
        keys = [_KeyDC(_coord(1)), _KeyDC(_coord((2, 3)))]
        result = self._load_next_to_cycle({k: i for i, k in enumerate(keys)})
        assert list(result.values()) == [0, 1]
        assert all(k in result for k in keys) and all(k in result for k in result)

    def test_reg_d_orden_de_atributos(self) -> None:
        obj = _Account.__new__(_Account)
        obj.__dict__.update(_items=[1, 2], count=7)
        result = self._load_next_to_cycle(obj)
        assert (result.items, result.count) == ([1, 2], 7)

    def test_reg_d_setstate_ve_el_dict_completo(self) -> None:
        source = {_coord((1, 2)): 1, _coord((3, 4)): 2, "z": 3}
        result = self._load_next_to_cycle([_Snapshot(source)])
        assert len(result[0].copy) == len(result[0].d) == 3

    def test_reg_d_frozenset_de_objetos(self) -> None:
        items = frozenset({_coord((1, 2)), _KeyDC(_coord(3))})
        assert self._load_next_to_cycle(items) == items

    def test_reg_d_dict_raiz_que_envuelve_el_ciclo(self) -> None:
        reg = self._registry()
        cycle: List[Any] = []
        inner = (cycle,)
        cycle.append(inner)
        root: Dict[Any, Any] = {
            _KeyDC(_coord(1)): "a", "t": inner, _KeyDC(_coord(2)): "b",
        }
        root["s"] = _Snapshot(root)
        result = mscs.loads(mscs.dumps(root, registry=reg), registry=reg)
        assert [v for v in result.values() if isinstance(v, str)] == ["a", "b"]
        assert list(result)[1] == "t" and all(k in result for k in result)
        assert len(result["s"].copy) == 3  # 's' aún no está insertada en sí misma

    def test_reg_d_orden_del_dict_con_clave_pospuesta(self) -> None:
        reg = self._registry()
        mapping: Dict[Any, Any] = {}
        root = (mapping,)
        late = _coord("k")
        mapping.update({"a": 0, _KeyDC(late): root, "b": 1, _KeyDC(_coord(2)): 2, "c": 3})
        result = mscs.loads(mscs.dumps(root, registry=reg), registry=reg)
        values = list(result[0].values())
        assert values[0] == 0 and values[1] is result and values[2:] == [1, 2, 3]
        assert all(k in result[0] for k in result[0])

    def test_reg_d_atributos_posteriores_a_un_setter_pospuesto(self) -> None:
        # items SÍ alcanza la tupla: se pospone, y count va detrás, no delante.
        reg = self._registry()
        obj = _Account.__new__(_Account)
        root = (obj,)
        obj.__dict__.update(_items=[root], count=7)
        result = mscs.loads(mscs.dumps(root, registry=reg), registry=reg)
        assert result[0].items[0] is result and result[0].count == 7

    def test_reg_d_clave_que_contiene_su_propio_dict(self) -> None:
        # Con un ciclo por tupla: la clave se hashea cuando ya está completa.
        reg = self._registry()
        owner = _Owner(12345)
        loop: List[Any] = []
        root = (loop, owner)
        loop.append(root)
        owner.t = root
        owner.d = {owner: "yo", "t": root}
        result = mscs.loads(mscs.dumps(root, registry=reg), registry=reg)
        loaded = result[1]
        assert loaded in loaded.d and loaded.d[loaded] == "yo"
        assert list(loaded.d)[0] is loaded


class _ParentChild:
    """Setter con efecto sobre OTRO objeto, como en vivo: solo si ya hay lista."""


@dataclass
class _Linked:
    data: Any = None
    parent: Any = None


def _parent_set(self: Any, value: Any) -> None:
    self.__dict__["_parent"] = value
    siblings = value.__dict__.get("children")
    if siblings is not None:
        siblings.append(self)


_Linked.parent = property(  # type: ignore[assignment]
    lambda self: self.__dict__.get("_parent"), _parent_set
)


class TestHooksWithSideEffects:
    def test_reg_d_setter_limpio_corre_en_su_sitio(self) -> None:
        # data alcanza la tupla, parent no: parent no debe esperar a que el padre
        # ya tenga su lista (el hijo se duplicaría en silencio).
        parent, child = _ParentChild(), _Linked.__new__(_Linked)
        parent.children = [child]  # type: ignore[attr-defined]
        child.__dict__.update(_parent=parent, data=[])
        root = (parent, "x")
        child.__dict__["data"].append(root)
        reg = mscs.Registry()
        reg.register(_ParentChild)
        reg.register(_Linked)
        result = mscs.loads(mscs.dumps(root, registry=reg), registry=reg)
        assert result[0].children == [result[0].children[0]]
        assert result[0].children[0].data[0] is result

    def test_reg_d_objeto_abierto_se_hashea_al_completarse(self) -> None:
        # La ventana se cierra DENTRO del estado de la clave: aún no tiene 'n'.
        reg = mscs.Registry()
        reg.register(_Owner)
        owner = _Owner(54321)
        loop: List[Any] = []
        owner.n, owner.d = None, None  # type: ignore[assignment]
        owner.t = (loop, {owner: "yo"})
        loop.append(owner.t)
        owner.d = 0
        blob_owner = owner
        blob = mscs.dumps(blob_owner, registry=reg)
        result = mscs.loads(blob, registry=reg)
        assert result in result.t[1] and result.t[0][0] is result.t

    def test_reg_d_clave_por_identidad_con_trabajos_propios(self) -> None:
        # Hash de object: no depende del estado, nunca se rechaza. La primera clave
        # alcanza la tupla a medias y pospone también el par siguiente.
        class Own:
            __slots__ = ("d",)

            def __setattr__(self, key: str, value: Any) -> None:
                object.__setattr__(self, key, value)

        reg = mscs.Registry()
        reg.register(Own)
        reg.register(_Owner)
        own, waiting = Own(), _Owner(7)
        loop: List[Any] = []
        root = (loop, own)
        loop.append(root)
        waiting.t = root
        object.__setattr__(own, "d", {waiting: 1, own: 2})
        result = mscs.loads(mscs.dumps(root, registry=reg), registry=reg)
        assert list(result[1].d.values()) == [1, 2]
        assert all(k in result[1].d for k in result[1].d)


class _AccSlots:
    __slots__ = ("items", "count")

    def __setattr__(self, key: str, value: Any) -> None:
        object.__setattr__(self, key, value)
        if key == "items":
            object.__setattr__(self, "count", 0)


@dataclass
class _AccProps:
    items: Any = None
    count: Any = 0


def _props_items(self: Any, value: Any) -> None:
    self.__dict__.update(_items=value, _count=0)


_AccProps.items = property(  # type: ignore[assignment]
    lambda self: self.__dict__["_items"], _props_items
)
_AccProps.count = property(  # type: ignore[assignment]
    lambda self: self.__dict__["_count"],
    lambda self, value: self.__dict__.update(_count=value),
)


@dataclass
class _Gauge:
    """value se recorta contra max, un campo plano anterior."""

    log: Any = None
    max: Any = None
    value: Any = None


def _gauge_value(self: Any, value: Any) -> None:
    self.__dict__["_value"] = min(value, self.max)


_Gauge.value = property(  # type: ignore[assignment]
    lambda self: self.__dict__["_value"], _gauge_value
)


class TestAttributeOrderWithinObject:
    """Orden de escritura dentro de un objeto que alcanza la tupla a medias."""

    @staticmethod
    def _load(obj: Any, reach: List[Any], cls: type) -> Any:
        root = (obj,)
        reach.append(root)
        reg = mscs.Registry()
        reg.register(cls)
        result = mscs.loads(mscs.dumps(root, registry=reg), registry=reg)
        return result, result[0]

    def test_reg_d_setter_tras_setter_pospuesto_en_slots(self) -> None:
        obj: Any = _AccSlots.__new__(_AccSlots)
        items: List[Any] = []
        object.__setattr__(obj, "items", items)
        object.__setattr__(obj, "count", 7)
        root, loaded = self._load(obj, items, _AccSlots)
        assert loaded.items[0] is root and loaded.count == 7

    def test_reg_d_setter_tras_setter_pospuesto_en_properties(self) -> None:
        obj: Any = _AccProps.__new__(_AccProps)
        items: List[Any] = []
        obj.__dict__.update(_items=items, _count=7)
        root, loaded = self._load(obj, items, _AccProps)
        assert loaded.items[0] is root and loaded.count == 7

    def test_reg_d_hoja_tras_escritura_inerte_pospuesta(self) -> None:
        # Solo log espera: max se escribe ya, y el setter de value lo ve.
        obj: Any = _Gauge.__new__(_Gauge)
        log: List[Any] = []
        obj.__dict__.update(log=log, max=10, _value=99)
        root, loaded = self._load(obj, log, _Gauge)
        assert loaded.log[0] is root and (loaded.max, loaded.value) == (10, 10)


# ---------------------------------------------------------------------------
# REG_E: coste cuadrático del rastreo de pendientes
# ---------------------------------------------------------------------------


@dataclass
class _Node:
    hub: Any = None
    n: int = 0


class _PlainNode:
    def __init__(self, hub: Any = None) -> None:
        self.hub = hub


class _SlotNode:
    __slots__ = ("hub",)

    def __init__(self, hub: Any = None) -> None:
        self.hub = hub


class _GuardedNode:
    def __init__(self, hub: Any = None) -> None:
        object.__setattr__(self, "_hub", hub)

    @property
    def hub(self) -> Any:
        return self._hub  # type: ignore[attr-defined]

    @hub.setter
    def hub(self, value: Any) -> None:
        object.__setattr__(self, "_hub", value)

    def __getstate__(self) -> Dict[str, Any]:
        return {"hub": self.hub}

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.hub = state["hub"]


def _cyclic_blob(cls: type, n: int, reg: mscs.Registry, open_hub: bool = False) -> bytes:
    """Tupla raíz con un ciclo y n objetos que comparten un hub de n elementos;
    con open_hub el hub alcanza un contenedor que aún se está llenando."""
    inner: List[Any] = []
    tail: List[Any] = []
    root = (inner, tail)
    hub: List[Any] = [[i] for i in range(n)]
    nodes = [cls(hub) for _ in range(n)]
    if open_hub:
        hub.append(tail)
    inner.append(root)
    tail.extend([hub, nodes])
    return mscs.dumps(root, registry=reg)


class TestPendingScanIsBounded:
    """Con una ventana abierta, cada atributo asignado recorría todo el grafo
    alcanzable: 191 KiB tardaban 5 s en decodificar (0,05 s en 2.6.1)."""

    @staticmethod
    def _visits(
        cls: type, n: int, max_hash_work: Optional[int] = None, open_hub: bool = False
    ) -> int:
        """Llamadas a funciones de _core durante loads(): coste determinista."""
        reg = mscs.Registry()
        reg.register(cls)
        blob = _cyclic_blob(cls, n, reg, open_hub)
        calls = [0]
        source = core.loads.__code__.co_filename

        def count(frame: Any, event: str, arg: Any) -> None:
            if event == "call" and frame.f_code.co_filename == source:
                calls[0] += 1

        previous = sys.getprofile()
        sys.setprofile(count)
        try:
            result = mscs.loads(blob, registry=reg, max_hash_work=max_hash_work)
        finally:
            sys.setprofile(previous)
        assert result[0][0] is result
        assert len(result[1][1]) == n
        assert all(node.hub is result[1][0] for node in result[1][1])
        return calls[0]

    @pytest.mark.parametrize("cls", [_Node, _PlainNode, _SlotNode])
    def test_reg_e_cuadratico(self, cls: type) -> None:
        small = self._visits(cls, 200)
        large = self._visits(cls, 800)
        assert large <= small * 6, f"4x de datos costó {large / small:.1f}x de visitas"

    @pytest.mark.parametrize("cls", [_Node, _PlainNode, _SlotNode, _GuardedNode])
    def test_reg_e_hub_abierto(self, cls: type) -> None:
        # El hub alcanza un contenedor abierto: no se puede memorizar como limpio.
        small = self._visits(cls, 200, open_hub=True)
        large = self._visits(cls, 800, open_hub=True)
        assert large - 4 * small <= core.MAX_HASH_WORK

    def test_reg_e_presupuesto_agotado_falla_cerrado(self) -> None:
        # Posponer lo no acotado reordenaría hooks en silencio: se rechaza, y
        # max_hash_work es el knob.
        with pytest.raises(mscs.MSCDecodeError, match="max_hash_work"):
            self._visits(_GuardedNode, 400, max_hash_work=2000, open_hub=True)
        assert self._visits(_GuardedNode, 400, open_hub=True) > 0

    def test_reg_e_hub_limpio_se_rastrea_una_vez(self) -> None:
        small = self._visits(_GuardedNode, 200)
        large = self._visits(_GuardedNode, 800)
        assert large <= small * 6

    def test_reg_e_slots_sin_asignar_se_cobran(self) -> None:
        # Leer un slot vacío cuesta como visitar un hijo: sin cobrarlo, el rastreo
        # de frozenset costaba segundos dentro del presupuesto.
        class Wide:
            __slots__ = ("a", "b", "c", "d", "e", "f", "g", "h")

        reg = mscs.Registry()
        reg.register(Wide)
        reg.register(_Owner)
        loop: List[Any] = []
        tail: List[Any] = []
        root = (loop, tail)
        loop.append(root)
        hub: List[Any] = [Wide() for _ in range(50)] + [tail]
        tail.append(hub)
        for n in range(10):
            owner = _Owner(n)
            owner.d = hub
            tail.append(frozenset({owner}))
        blob = mscs.dumps(root, registry=reg)
        assert len(mscs.loads(blob, registry=reg)[1]) == 11
        with pytest.raises(mscs.MSCDecodeError, match="max_hash_work"):
            mscs.loads(blob, registry=reg, max_hash_work=700)

    def test_reg_e_copy_confiable_no_tiene_presupuesto(self) -> None:
        reg = mscs.Registry()
        reg.register(_GuardedNode)
        inner: List[Any] = []
        root = (inner,)
        hub = list(range(300))
        inner.extend([root, hub, [_GuardedNode(hub) for _ in range(300)]])
        result = mscs.copy(root, registry=reg)
        assert result[0][0] is result
        assert all(node.hub is result[0][1] for node in result[0][2])


# ---------------------------------------------------------------------------
# REG_F: los metadatos se validan aunque falte el backend
# ---------------------------------------------------------------------------


class TestMetadataCheckedWithoutBackend:
    @staticmethod
    def _blob(tag: bytes, meta: str) -> bytes:
        return V2 + tag + _raw(meta) + struct.pack("<I", 1) + b"\x00"

    @pytest.fixture(autouse=True)
    def _no_backend(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(core, "_np", None)
        monkeypatch.setattr(core, "_torch", None)

    @pytest.mark.parametrize("tag", [core._NDARRAY, core._TENSOR], ids=["ndarray", "tensor"])
    def test_reg_f_sin_numpy_cota_de_digitos(self, tag: bytes) -> None:
        with pytest.raises(mscs.MSCDecodeError, match="d[íi]gitos"):
            mscs.loads(self._blob(tag, "uint8|" + "9" * 10_000))

    @pytest.mark.parametrize("tag", [core._NDARRAY, core._TENSOR], ids=["ndarray", "tensor"])
    def test_reg_f_sin_numpy_cota_de_dimensiones(self, tag: bytes) -> None:
        with pytest.raises(mscs.MSCDecodeError, match="dimensiones"):
            mscs.loads(self._blob(tag, "uint8|" + "x".join("1" * 100)))

    @pytest.mark.parametrize("tag", [core._NDARRAY, core._TENSOR], ids=["ndarray", "tensor"])
    def test_reg_f_sin_numpy_dtype_peligroso(self, tag: bytes) -> None:
        with pytest.raises(mscs.MSCSecurityError, match="dtype"):
            mscs.loads(self._blob(tag, "object|1"))

    @pytest.mark.parametrize("tag", [core._NDARRAY, core._TENSOR], ids=["ndarray", "tensor"])
    def test_reg_f_sin_numpy_metadatos_validos_exigen_backend(self, tag: bytes) -> None:
        with pytest.raises(mscs.MSCDecodeError, match="requerido"):
            mscs.loads(self._blob(tag, "uint8|1"))


# ---------------------------------------------------------------------------
# REG_G: la suite del sdist tiene los archivos que lee
# ---------------------------------------------------------------------------


class TestSdistIsSelfContained:
    def test_reg_g_sdist(self) -> None:
        text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        section = text.split("[tool.hatch.build.targets.sdist]", 1)[1].split("\n[", 1)[0]
        assert '"/.github/workflows/"' in section, (
            "varios tests leen .github/workflows/*.yml: deben viajar en el sdist"
        )
        for name in ("ci.yml", "release.yml"):
            assert (ROOT / ".github" / "workflows" / name).is_file()

    def test_reg_g_tests_es_paquete_regular(self) -> None:
        # Sin __init__.py, 'tests' es un namespace package y cualquier paquete
        # 'tests' de site-packages lo sombrea (from tests.test_mscs import …).
        assert (ROOT / "tests" / "__init__.py").is_file()

    def test_reg_g_check_release_acepta_el_contenido(self) -> None:
        source = (ROOT / "scripts" / "check_release.py").read_text(encoding="utf-8")
        assert ".github/workflows" in source
