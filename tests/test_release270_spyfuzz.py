"""Fuzzer estructural del rastreo de referencias pendientes.

Genera payloads forjados con _REF hacia ventanas abiertas y clases registradas
cuyos hooks (setters, __setstate__, __hash__, __eq__, _missing_) buscan el
sentinela interno en todo lo que reciben. Ninguno debe verlo, pase lo que pase
con el payload. Determinista por semilla.
"""
from __future__ import annotations

import collections
from dataclasses import dataclass
from enum import IntEnum
import gc
import io
from pathlib import Path
import random
import struct
import sys
import types
from typing import Any, Dict, NamedTuple

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import mscs  # noqa: E402
from mscs import _core as c  # noqa: E402

REGISTRY = mscs.Registry()
R = REGISTRY.register
leaks: Dict[str, int] = {}
current_seed = -1


def scan(root):
    st = [root]
    seen = set()
    while st:
        o = st.pop()
        if type(o) is c._Pending:
            return True
        if isinstance(o, (type, types.ModuleType, types.FunctionType, types.MethodType)):
            continue
        if id(o) in seen:
            continue
        seen.add(id(o))
        st.extend(gc.get_referents(o))
    return False


def spy(where, *values):
    if any(scan(v) for v in values):
        leaks.setdefault(where, current_seed)


@R
class SetState:
    def __setstate__(self, s):
        spy('setstate', self, s)
        self.__dict__['s'] = s


@R
class SetAttr:
    def __setattr__(self, k, v):
        spy('setattr', self, v)
        object.__setattr__(self, k, v)


@R
class SlotAttr:
    __slots__ = ('a', 'b')

    def __setattr__(self, k, v):
        spy('slot-setattr', self, v)
        object.__setattr__(self, k, v)


@R
class SlotProp:
    __slots__ = ('_a',)

    @property
    def a(self):
        return self._a

    @a.setter
    def a(self, v):
        spy('slot-prop', self, v)
        self._a = v


@R
@dataclass
class DCProp:
    a: Any = None
    b: Any = None


def _g(self):
    return self.__dict__.get('_a')


def _s(self, v):
    spy('dc-prop', self, v)
    self.__dict__['_a'] = v


DCProp.a = property(_g, _s)


@R
@dataclass(frozen=True)
class Frozen:
    a: Any = None
    b: Any = None

    def __hash__(self):
        spy('hash', self)
        return 7


@R
class Hybrid:
    __slots__ = ('a', '__dict__')

    def __setattr__(self, k, v):
        spy('hybrid-setattr', self, v)
        object.__setattr__(self, k, v)


@R
@dataclass
class PlainThenProp:
    """Campo inerte con un contenedor y, después, uno que ejecuta código."""

    a: Any = None
    b: Any = None


def _ptp_set(self, v):
    spy("plain-then-prop", self, v)
    self.__dict__["_b"] = v


PlainThenProp.b = property(lambda self: self.__dict__.get("_b"), _ptp_set)


class SpyDict(dict):
    def __setitem__(self, k, v):
        spy('instance-dict', self, v)
        dict.__setitem__(self, k, v)

    def update(self, *a, **kw):
        spy('instance-dict-update', self, *a)
        dict.update(self, *a, **kw)


@R
class Bunch:
    def __new__(cls):
        self = object.__new__(cls)
        self.__dict__ = SpyDict()
        return self


@R
class IterList(list):
    def __iter__(self):
        spy('iter', self)
        return list.__iter__(self)


@R
class IterTuple(tuple):
    def __iter__(self):
        spy('iter-tuple', self)
        return tuple.__iter__(self)


@R
class SlotShadow(SlotAttr):
    """Property que redefine un slot heredado: leerlo ejecuta código."""

    @property
    def b(self):
        spy('slot-shadow-get', self)
        return None


@R
class HashList(list):
    def __hash__(self):
        spy('hashlist', self)
        return 8


@R
class EqDict(dict):
    def __hash__(self):
        spy('hashdict', self)
        return 9

    def __eq__(self, o):
        spy('eqdict', self, o)
        return self is o


@R
class LS(list):
    pass


@R
class DS(dict):
    pass


@R
class OD(collections.OrderedDict):
    pass


@R
class DD(collections.defaultdict):
    pass


@R
class SS(set):
    pass


@R
class FS(frozenset):
    pass


@R
class DQ(collections.deque):
    pass


@R
class NT(NamedTuple):
    a: Any
    b: Any


@R
class TS(tuple):
    def __setattr__(self, k, v):
        spy('tuple-setattr', self, v)
        object.__setattr__(self, k, v)


@R
class IS(int):
    pass


@R
class En(IntEnum):
    A = 1

    @classmethod
    def _missing_(cls, v):
        spy('missing', v)
        return cls.A


K = c._class_key
OBJS = [SetState, SetAttr, SlotAttr, SlotProp, DCProp, Frozen, Hybrid,
        PlainThenProp, Bunch, SlotShadow]
CONT = [HashList, EqDict, LS, DS, OD, DD, SS, FS, DQ, NT, TS, IS, IterList, IterTuple]


class G:
    def __init__(s, rng):
        s.r = rng
        s.b = io.BytesIO()
        s.refs = 0
        s.win = []
        s.n = 0

    def w(s, x):
        s.b.write(x)

    def raw(s, t):
        s.w(c._STR + struct.pack('<I', len(t)) + t.encode())

    def string(s, t):
        s.raw(t)
        s.refs += 1

    def ref(s):
        r = s.r
        if s.win and r.random() < .55:
            i = r.choice(s.win)
        elif s.refs:
            i = r.randrange(s.refs)
        else:
            return s.w(c._NONE)
        s.w(c._REF + struct.pack('<I', i))

    def leaf(s):
        x = s.r.random()
        if x < .5:
            s.ref()
        elif x < .7:
            s.w(c._INT + struct.pack('<H', 1) + bytes([s.r.randrange(4)]))
        elif x < .85:
            s.string(s.r.choice('abc'))
        else:
            s.w(c._NONE)

    def D(s, n):
        s.w(c._DICT + struct.pack('<I', n))
        s.refs += 1

    def node(s, d):
        s.n += 1
        if d <= 0 or s.n > 60:
            return s.leaf()
        k = s.r.choices(
            ['leaf', 'list', 'tuple', 'dict', 'set', 'fs', 'deque', 'obj', 'cont', 'enum'],
            [3, 3, 4, 2, 1, 1, 1, 4, 5, 1])[0]
        if k == 'leaf':
            s.leaf()
        elif k in ('list', 'tuple', 'set', 'fs', 'deque'):
            n = s.r.randrange(0, 4)
            tag = {'list': c._LIST, 'tuple': c._TUPLE, 'set': c._SET,
                   'fs': c._FROZENSET, 'deque': c._DEQUE}[k]
            s.w(tag)
            if k == 'deque':
                s.w(struct.pack('<i', -1))
            s.w(struct.pack('<I', n))
            i = s.refs
            s.refs += 1
            if k in ('tuple', 'fs'):
                s.win.append(i)
            for _ in range(n):
                s.node(d - 1)
            if k in ('tuple', 'fs') and s.r.random() < .8:
                s.win.remove(i)
        elif k == 'dict':
            n = s.r.randrange(0, 3)
            s.D(n)
            for _ in range(n):
                if s.r.random() < .7:
                    s.string(s.r.choice('abc'))
                else:
                    s.node(d - 1)
                s.node(d - 1)
        elif k == 'enum':
            s.w(c._ENUM)
            s.raw(K(En))
            s.node(d - 1)
        elif k == 'obj':
            cl = s.r.choice(OBJS)
            s.w(c._OBJ)
            s.raw(K(cl))
            s.refs += 1
            if cl is SetState and s.r.random() < .5:
                return s.node(d - 1)
            names = ['a', 'b']
            n = s.r.randrange(0, 3)
            s.D(n)
            for x in names[:n]:
                s.string(x)
                s.node(d - 1)
        else:
            cl = s.r.choice(CONT)
            s.w(c._OBJ)
            s.raw(K(cl))
            i = s.refs
            s.refs += 1
            imm = issubclass(cl, (tuple, frozenset, int))
            if imm:
                s.win.append(i)
            s.cstate(cl, d)
            if imm and i in s.win and s.r.random() < .9:
                s.win.remove(i)

    def extra(s, d):
        n = s.r.choice([0, 0, 1])
        s.string('__state__')
        s.D(n)
        for _ in range(n):
            s.string('x')
            s.node(d - 1)

    def lst(s, n, f):
        s.w(c._LIST + struct.pack('<I', n))
        s.refs += 1
        for _ in range(n):
            f()

    def cstate(s, cl, d):
        if s.r.random() < .08:
            return s.node(d - 1)
        n = s.r.randrange(0, 3)
        if issubclass(cl, tuple):
            s.D(2)
            s.string('__tuple__')
            s.lst(2 if cl is NT else n, lambda: s.node(d - 1))
            s.extra(d)
        elif issubclass(cl, int):
            s.D(2)
            s.string('__value__')
            s.w(c._INT + struct.pack('<H', 1) + b'\x05')
            s.extra(d)
        elif issubclass(cl, dict):
            s.D(3 if cl is DD else 2)
            s.string('__items__')

            def pair():
                x = s.r.random()
                if x < .1:
                    return s.ref()
                tup = x < .6
                s.w((c._TUPLE if tup else c._LIST) + struct.pack('<I', 2))
                i = s.refs
                s.refs += 1
                if tup:
                    s.win.append(i)
                if s.r.random() < .7:
                    s.string(s.r.choice('abc'))
                else:
                    s.node(d - 1)
                s.node(d - 1)
                if tup:
                    s.win.remove(i)
            s.lst(n, pair)
            if cl is DD:
                s.string('__default_factory__')
                s.w(c._NONE)
            s.extra(d)
        else:
            q = cl is DQ
            s.D(3 if q else 2)
            s.string('__items__')
            s.lst(n, lambda: s.node(d - 1))
            if q:
                s.string('__maxlen__')
                s.w(c._NONE)
            s.extra(d)


def _payload(seed):
    g = G(random.Random(seed))
    g.node(7)
    return c.MAGIC + c.VERSION + b"\0" + g.b.getvalue()


@pytest.mark.parametrize("block", range(8))
def test_hooks_never_observe_pending(block):
    global current_seed
    leaks.clear()
    accepted = 0
    for current_seed in range(block * 1000, (block + 1) * 1000):
        try:
            result = mscs.loads(_payload(current_seed), registry=REGISTRY)
        except mscs.MSCError:
            continue
        accepted += 1
        if scan(result):
            leaks.setdefault("resultado", current_seed)
    assert not leaks, f"hook -> primera semilla con fuga: {leaks}"
    assert accepted > 100, "el generador dejó de producir payloads válidos"


def test_generator_detects_a_leak(monkeypatch):
    # Control: si los trabajos tardíos se ejecutan en el acto, el fuzzer lo ve
    # tanto en el valor como a través de self.
    global current_seed
    monkeypatch.setattr(
        c._Decoder, "_queue_late", lambda self, owner, job, inert=False: job()
    )
    leaks.clear()
    for current_seed in range(6000):
        try:
            mscs.loads(_payload(current_seed), registry=REGISTRY)
        except mscs.MSCError:
            continue
    assert {"slot-setattr", "hybrid-setattr", "plain-then-prop"} <= set(leaks)
