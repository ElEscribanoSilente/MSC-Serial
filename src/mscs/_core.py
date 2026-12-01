"""
MSC Serial v2.7
===============
Reemplazo personal y seguro de pickle.

Soporta: dict, list, tuple, set, frozenset, deque, str, int, float,
         complex, bool, None, bytes, bytearray, datetime, date, time,
         timedelta, Decimal, UUID, Path, Enum, numpy arrays, torch.Tensor,
         dataclasses, objetos con __slots__, objetos custom registrados,
         referencias circulares.

API compatible con pickle:
  msc.dump(obj, file)         # streaming incremental (memoria acotada)
  msc.load(file)
  msc.dumps(obj) -> bytes
  msc.loads(data) -> obj
  msc.dump_compressed(obj, file)
  msc.load_compressed(file)

Extras:
  msc.Registry()              # registro aislado por instancia
  msc.register(cls)           # registrar clase segura para deserialización
  msc.register_alias(old, c)  # alias para clases renombradas (backward compat)
  msc.register_module(mod)    # registrar todas las clases de un módulo
  msc.unregister(cls)         # desregistrar clase del registro global
  msc.clear_registry()        # limpiar registro global
  msc.list_registered()       # listar clases registradas
  msc.inspect(data) -> dict   # metadata sin deserializar
  msc.benchmark(obj) -> dict  # medir rendimiento
  msc.copy(obj) -> obj        # deep copy via round-trip

Seguridad:
  - No ejecuta código arbitrario al deserializar
  - Solo reconstruye objetos de clases explícitamente registradas
  - Límites de profundidad y tamaño configurables
  - Formato auditable con magic bytes + versión
  - Sin importlib dinámico en deserialización
  - Validación de numpy dtypes contra whitelist
  - Protección anti zip-bomb en load_compressed
  - NOTA: la seguridad del registry depende de que solo se registren
    clases confiables. __setstate__ de clases registradas SE EJECUTA.
  - NOTA: ref tracking usa id(obj); como el encoder mantiene refs a
    todos los objetos serializados, los IDs no se reutilizan durante
    una sola llamada a encode().

Changelog v2.5.0:
  - SECURITY: MAX_SIZE ahora acota el blob TOTAL, no solo cada campo. loads()
              no comprobaba el tamaño total: los topes por campo (MAX_STRING,
              MAX_COLLECTION, MAX_SIZE por array) se cumplían mientras su SUMA
              quedaba sin acotar, y load() materializaba el archivo entero con
              file.read() antes de cualquier chequeo. loads() rechaza ahora
              len(data)>max_size antes del dispatch de versión (v1 y v2); load()
              lee como máximo max_size+1 bytes; load_compressed() acota TANTO
              la salida descomprimida como la lectura comprimida a max_size. El
              tope es sobre el blob total (datos + framing): copy() acota su
              round-trip confiable a la longitud exacta del blob. El pico de
              memoria sigue siendo un múltiplo de max_size (overhead de objetos
              Python ~6x): ajústalo bajo para entrada no confiable.
  - SECURITY: load_compressed valida la integridad del contenedor con la
              misma estrictez que loads() aplica al payload. Antes no verificaba
              el fin del stream zlib (decompressor.eof), no rechazaba bytes tras
              el stream (unused_data), no comparaba el tamaño real con orig_size,
              un header truncado filtraba struct.error y un stream corrupto
              filtraba zlib.error crudo. Así un stream truncado (sin parte del
              ADLER32), un orig_size forjado, basura final o dos contenedores
              concatenados pasaban como válidos. Ahora cada caso falla cerrado
              con MSCDecodeError (zlib.error envuelto). La lectura comprimida se
              acota por compressBound(max_size) — los datos incompresibles
              crecen al comprimirse, así que acotar al tamaño crudo rechazaba
              round-trips legítimos con max_size ajustado.
  - SECURITY: límites configurables de verdad, por llamada. dumps/dump aceptan
              max_depth; loads/load/load_compressed aceptan max_size y max_depth
              (default = constante del módulo). Reasignar mscs.MAX_DEPTH /
              mscs.MAX_SIZE no tenía efecto (nombres re-exportados, no los
              globals que lee _core); los parámetros per-call son el knob
              soportado.
  - FIX: pérdida silenciosa de atributos __slots__. Tres formas fallaban sin
         error: __slots__ declarado como string (iterado carácter a carácter
         → estado vacío), clases híbridas (base con slots + subclase con
         __dict__ → los slots heredados se perdían y el decoder los escribía
         en __dict__, donde el descriptor los sombrea), y slots privados
         (__nombre buscado sin name-mangling). _collect_slot_names() recorre
         el MRO con el __slots__ propio de cada clase (str/iterable/dict),
         aplica el mangling de CPython y excluye __dict__/__weakref__; el
         encoder fusiona slots + __dict__ en híbridas y el decoder enruta
         cada clave a su almacén: slots vía descriptor (setattr) y el resto
         directo al __dict__ de instancia — setattr indiscriminado dejaría
         que una clave espuria '__dict__' reemplazara el dict del objeto.
  - FIX: corrupción silenciosa de referencias circulares a través de tuplas
         y de objetos registrados. El decoder reservaba None como placeholder
         antes de decodificar hijos y _REF lo devolvía tal cual: los ciclos
         vía tupla y las auto/mutuas referencias de objetos decodificaban con
         None incrustado, sin error. Ahora los objetos se crean y publican
         ANTES de decodificar su estado (identidad primero, como pickle) y
         las refs hacia tuplas en construcción se resuelven con fix-ups
         diferidos que parchean el sitio de inserción en cascada.
  - SECURITY: payloads forjados con _REF hacia slots en construcción en
              posiciones no parcheables (clave de dict, set/frozenset, tupla
              raíz auto-referente, Enum value, estado bajo __setstate__
              custom) fallan cerrado con MSCDecodeError en vez de corromper.
              loads() verifica en ambas ramas de versión (v1 y v2) que
              ningún placeholder sobreviva al decode.
  - SECURITY: el código de usuario (__setattr__ sobrescrito, properties/
              descriptors, __setstate__) jamás observa el sentinela interno:
              un valor pendiente nunca se asigna — el fix-up realiza la
              primera y única asignación con el valor real.
  - Retrocompatible: formato intacto (encoder sin cambios); payloads v2.x y
    v1.0 válidos siguen cargando — los grafos cíclicos que antes cargaban
    corruptos ahora cargan correctos desde los mismos bytes.

Changelog v2.4.1:
  - SECURITY: loads() rechaza payloads v1 cuando se pasa hmac_key (fail-closed).
              Antes despachaba v1 antes de la verificación HMAC, ignorando la
              clave por completo y evadiendo la autenticación (downgrade). v1
              ahora respeta el strict del llamante en vez de forzar strict=False.
  - SECURITY: load_compressed descomprime incrementalmente con tope MAX_SIZE.
              Antes materializaba toda la salida antes de validar el tamaño,
              permitiendo una zip-bomb que agotaba memoria pese al límite.
  - SECURITY: el tag ENUM verifica issubclass(cls, Enum) antes de instanciar.
              Antes hacía cls(value) para cualquier clase registrada (confusión
              de tipos que invocaba constructores arbitrarios).
  - FIX: round-trip de dataclass frozen — el decoder usa object.__setattr__ en
         vez de setattr (que FrozenInstanceError prohíbe en instancias frozen).
  - Retrocompatible con payloads v2.4, v2.3, v2.2, v2.1, v2.0 y v1.0

Changelog v2.4.0:
  - FIX: __getstate__/__setstate__ ahora tiene prioridad sobre dataclass
         field walking — antes, dataclasses que definían __getstate__ eran
         serializados recorriendo fields directamente, lo que causaba
         MSCEncodeError si algún field contenía tipos no soportados (ej. deque).
         La prioridad ahora es: __getstate__/__setstate__ > dataclass fields > __slots__ > __dict__
  - ADD: Soporte nativo collections.deque (tag 0x1A) — preserva maxlen
         y soporta referencias circulares
  - Retrocompatible con payloads v2.3, v2.2, v2.1, v2.0 y v1.0

Changelog v2.3.0:
  - ADD: HMAC-SHA256 autenticación criptográfica (hmac_key= en dumps/loads)
  - ADD: Protección anti-downgrade (payload sin HMAC + clave = rechazado)
  - ADD: Validación de trailing bytes (basura al final del payload = error)
  - ADD: MAX_INT_BYTES=8192 — previene CPU exhaustion con ints enormes
  - ADD: Rechazo de null bytes en Path (MSCSecurityError)
  - ADD: Thread-safe registry con threading.Lock
  - ADD: Test suite con pytest (169 tests) + fuzzing con Hypothesis
  - FIX: Refs de tuple/frozenset desincronizadas encoder↔decoder
  - FIX: id() reuse de dicts temporales en OBJ anidados (dataclasses)
  - FIX: OBJ decoder no reservaba ref slot antes de decodear hijos
  - FIX: Imports de numpy/torch movidos a top-level (elimina try/except
         repetido en cada llamada a encode/decode)
  - FIX: load_compressed usa read con límite (no lee archivo completo)
  - Retrocompatible con payloads v2.2, v2.1, v2.0 y v1.0

Changelog v2.2:
  - FIX: timedelta usa tag dedicado _TIMEDELTA2 (0x19) — elimina la
         ambiguedad heuristica entre formatos v2.0 y v2.1
  - FIX: _encode_str ahora valida longitud contra MAX_STRING
  - FIX: load_compressed protegido contra zip bombs (valida tamaño
         comprimido Y descomprimido)
  - ADD: soporte nativo torch.Tensor (tag 0x18) — serializa dtype,
         shape, requires_grad sin conversión manual a numpy
  - ADD: register_alias(old_path, cls) para backward-compat con
         checkpoints de clases renombradas/movidas
  - Retrocompatible con payloads v2.1, v2.0 y v1.0

Changelog v2.1:
  - FIX: timedelta ahora codifica days/seconds/microseconds por separado
         (v2.0 perdía precisión al usar total_seconds() como float)
  - FIX: validación de numpy dtype contra whitelist de tipos seguros
  - ADD: soporte UUID nativo
  - ADD: soporte pathlib.Path nativo
  - ADD: register_module() para registro masivo de clases
  - ADD: copy() — deep copy vía serialización round-trip
  - ADD: inspect() ahora muestra nombre del tag raíz
  - ADD: contexto de ruta en errores de decode (breadcrumbs)
  - Retrocompatible con payloads v2.0 y v1.0

Changelog v2.0:
  - Registry de clases seguras (elimina importlib dinámico)
  - Soporte: complex, frozenset, datetime/date/time/timedelta, Decimal, Enum
  - Detección y manejo de referencias circulares
  - Límites de profundidad y tamaño máximo
  - Streaming encode/decode para objetos grandes
  - Mejor manejo de errores con excepciones tipadas
  - Soporte bytearray nativo
  - Benchmark integrado
  - Validación de integridad con CRC32 opcional
"""

import hashlib
import hmac
import inspect as _inspect_mod
import io
import re as _re
import struct
import sys
import threading
import zlib
import dataclasses
import enum as _enum
from collections import OrderedDict, defaultdict, deque
from datetime import datetime, date, time, timedelta
from decimal import Decimal
from enum import Enum
from pathlib import Path, PosixPath, WindowsPath, PurePath, PurePosixPath, PureWindowsPath
from types import MemberDescriptorType, ModuleType
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Optional,
    Protocol,
    Set,
    Tuple,
    Type,
    TypeVar,
    Union,
    cast,
)
from uuid import UUID
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

# ─────────────── OPTIONAL DEPENDENCIES (top-level) ───────────────

try:
    import numpy as _np
except ImportError:
    _np = None

try:
    import torch as _torch
except ImportError:
    _torch = None

__version__ = "2.7.0"
__all__ = [
    "__version__",
    "dump", "load", "dumps", "loads",
    "dump_compressed", "load_compressed",
    "copy",
    "Registry", "register", "register_alias", "register_module",
    "unregister", "clear_registry", "list_registered",
    "inspect", "benchmark",
    "MSCError", "MSCEncodeError", "MSCDecodeError", "MSCSecurityError",
    "MAGIC", "VERSION",
    "MAX_DEPTH", "MAX_SIZE", "MAX_COMPRESSED", "MAX_COLLECTION",
    "MAX_STRING", "MAX_INT_BYTES", "MAX_HASH_WORK",
    "MAX_NDARRAY_DIMS", "MAX_DIM_DIGITS", "MAX_CLASS_PATH",
]


class _BinaryReader(Protocol):
    def read(self, size: int = ..., /) -> bytes: ...


class _BinaryWriter(Protocol):
    def write(self, data: bytes, /) -> Any: ...

# ─────────────────────── EXCEPTIONS ───────────────────────────────

class MSCError(Exception):
    """Base para errores de MSC Serial."""

class MSCEncodeError(MSCError):
    """Error durante serialización."""

class MSCDecodeError(MSCError):
    """Error durante deserialización."""

class MSCSecurityError(MSCError):
    """Intento de deserializar clase no registrada."""

# ─────────────────────── TYPE TAGS ────────────────────────────────

_NONE       = b'\x00'
_BOOL       = b'\x01'
_INT        = b'\x02'
_FLOAT      = b'\x03'
_STR        = b'\x04'
_BYTES      = b'\x05'
_LIST       = b'\x06'
_TUPLE      = b'\x07'
_DICT       = b'\x08'
_SET        = b'\x09'
_NDARRAY    = b'\x0A'
_OBJ        = b'\x0B'
_COMPLEX    = b'\x0C'
_FROZENSET  = b'\x0D'
_DATETIME   = b'\x0E'
_DATE       = b'\x0F'
_TIME       = b'\x10'
_TIMEDELTA  = b'\x11'
_DECIMAL    = b'\x12'
_ENUM       = b'\x13'
_BYTEARRAY  = b'\x14'
_REF        = b'\x15'
_UUID       = b'\x16'
_PATH       = b'\x17'
_TENSOR     = b'\x18'
_TIMEDELTA2 = b'\x19'  # v2.2: timedelta sin ambiguedad
_DEQUE      = b'\x1A'  # v2.4: collections.deque nativo

_TAG_NAMES: Dict[int, str] = {
    0x00: 'None',    0x01: 'bool',      0x02: 'int',       0x03: 'float',
    0x04: 'str',     0x05: 'bytes',     0x06: 'list',      0x07: 'tuple',
    0x08: 'dict',    0x09: 'set',       0x0A: 'ndarray',   0x0B: 'object',
    0x0C: 'complex', 0x0D: 'frozenset', 0x0E: 'datetime',  0x0F: 'date',
    0x10: 'time',    0x11: 'timedelta', 0x12: 'Decimal',   0x13: 'Enum',
    0x14: 'bytearray', 0x15: 'ref',    0x16: 'UUID',      0x17: 'Path',
    0x18: 'tensor',  0x19: 'timedelta2', 0x1A: 'deque',
}

MAGIC   = b'MSCS'
VERSION = b'\x02'  # formato binario sigue siendo v2; cambios son aditivos

# ─────────────────────── LIMITS ───────────────────────────────────

MAX_DEPTH       = 256
MAX_SIZE        = 512 * 1024 * 1024  # 512 MB
MAX_COMPRESSED  = 512 * 1024 * 1024  # 512 MB (compressed input limit, anti zip-bomb)
MAX_COLLECTION  = 10_000_000
MAX_STRING      = 100 * 1024 * 1024  # 100 MB
MAX_INT_BYTES   = 8192              # ~19,700 dígitos decimales
MAX_HASH_WORK   = 1_000_000         # coste acumulado de hash de claves/items
MAX_NDARRAY_DIMS = 64              # límite de numpy (NPY_MAXDIMS); un shape con
                                   # más dimensiones se rechaza SIN materializar
                                   # el split (anti-DoS de amplificación)
MAX_DIM_DIGITS  = 20               # una dimensión real cabe en un int64 (≤19
                                   # dígitos); acota la longitud de cada token
                                   # antes de int() — sin esto un solo token
                                   # gigante fuerza int() O(n²) (DoS de CPU),
                                   # sin depender de sys.int_max_str_digits
MAX_CLASS_PATH  = 4096

_HMAC_DIGEST_SIZE = 32  # SHA-256


def _validate_limit(value: Any, default: int, name: str) -> int:
    resolved = default if value is None else value
    if type(resolved) is not int or resolved < 0:
        raise ValueError(f"{name} debe ser un entero no negativo")
    return resolved


def _validate_hmac_key(hmac_key: Any) -> Optional[bytes]:
    if hmac_key is None:
        return None
    if isinstance(hmac_key, bytes):
        return hmac_key
    if isinstance(hmac_key, (bytearray, memoryview)):
        return bytes(hmac_key)
    raise TypeError("hmac_key debe ser bytes, bytearray o memoryview")

# ─────────────────── NUMPY DTYPE WHITELIST ────────────────────────

_SAFE_NUMPY_DTYPES: Set[str] = {
    # Enteros
    'int8', 'int16', 'int32', 'int64',
    'uint8', 'uint16', 'uint32', 'uint64',
    # Flotantes
    'float16', 'float32', 'float64', 'float128',
    # Complejos
    'complex64', 'complex128', 'complex256',
    # Bool y bytes
    'bool', 'bool_',
    # Strings fijos
    # (aceptamos S<n> y U<n> por regex abajo)
}


# Solo dtypes numéricos seguros: f(loat), i(nt), u(int), b(ool), c(omplex)
# NO incluir S(tring), U(nicode), V(oid) — estos permiten datos arbitrarios.
_RE_DTYPE_SHORT = _re.compile(r'[fiubc]\d+')
_RE_DTYPE_LONG  = _re.compile(r'(int|uint|float|complex|bool)\d*_?')


# Dtypes no-numéricos: S(tring), U(nicode), V(oid) en notación corta.
# Solo las versiones MAYÚSCULAS y 'v' minúscula son peligrosas.
# 'u' minúscula es uint (u1=uint8, u2=uint16, etc.) — SEGURO.
# 's' minúscula no existe como dtype válido en numpy, pero no es peligroso.
_RE_UNSAFE_SHORTHAND = _re.compile(r'[<>=|!]?[SUV]\d+')
_RE_UNSAFE_VOID_LOW  = _re.compile(r'[<>=|!]?v\d+')


def _is_safe_dtype(dtype_str: str) -> bool:
    """Valida que un dtype string sea seguro (no structured/object/void/string)."""
    clean = dtype_str.strip()
    # Rechazar explícitamente tipos peligrosos (case-insensitive)
    low = clean.lower()
    if low in ('object', 'o', 'void', 'v', 's', 'u'):
        return False
    # Rechazar string/unicode/void shorthand: S<n>, U<n>, V<n>
    # (con o sin prefijo byteorder: <U8, >S16, |V32, etc.)
    # Esto previene que un payload con dtype='U8' sea aceptado como
    # 'u8' (uint64) tras lowercase pero interpretado como Unicode por numpy.
    if _RE_UNSAFE_SHORTHAND.fullmatch(clean):
        return False
    # Rechazar void minúscula: v<n> (ej: v8)
    if _RE_UNSAFE_VOID_LOW.fullmatch(clean):
        return False
    # Con prefijo de byteorder: <f4, >i8, =f8, |b1, etc.
    stripped = low
    if len(stripped) > 1 and stripped[0] in '<>=|!':
        stripped = stripped[1:]
    # Tipos simples directos (en minúsculas)
    if low in _SAFE_NUMPY_DTYPES:
        return True
    # Numpy shorthand numérico: f4, f8, i4, i8, u2, b1, c8, c16
    if _RE_DTYPE_SHORT.fullmatch(stripped):
        return True
    # Nombre completo con bitsize: float32, int64, etc.
    if _RE_DTYPE_LONG.fullmatch(stripped):
        return True
    return False


# ─────────────────────── TEMPORAL METADATA ────────────────────────

_RE_TZ_KEY = _re.compile(
    r'[A-Za-z0-9_+-]+(?:\.[A-Za-z0-9_+-]+)*(?:/[A-Za-z0-9_+-]+(?:\.[A-Za-z0-9_+-]+)*)*'
)


def _format_temporal_iso(obj: Union[datetime, time]) -> str:
    ts = obj.isoformat()
    if obj.fold == 1:
        ts += '|fold=1'
    tz = obj.tzinfo
    if isinstance(tz, ZoneInfo) and tz.key:
        key = tz.key
        if len(key) > 128 or not _RE_TZ_KEY.fullmatch(key):
            raise MSCEncodeError(f"Clave ZoneInfo inválida: {key!r}")
        ts += f'|tz={key}'
    return ts


def _parse_temporal_meta(raw_str: str) -> Tuple[str, Optional[int], Optional[str]]:
    if '|' not in raw_str:
        return raw_str, None, None
    if raw_str.count('|') > 2:
        raise MSCDecodeError("Metadatos temporales inválidos: demasiados segmentos")
    parts = raw_str.split('|')
    iso_str = parts[0]
    fold_val: Optional[int] = None
    tz_key: Optional[str] = None
    for seg in parts[1:]:
        if seg in ('fold=0', 'fold=1'):
            if fold_val is not None:
                raise MSCDecodeError("Metadato 'fold' duplicado")
            fold_val = 1 if seg == 'fold=1' else 0
        elif seg.startswith('tz='):
            if tz_key is not None:
                raise MSCDecodeError("Metadato 'tz' duplicado")
            key = seg[3:]
            if not (1 <= len(key) <= 128) or not _RE_TZ_KEY.fullmatch(key):
                raise MSCDecodeError(f"Clave de zona horaria inválida: {key!r}")
            tz_key = key
        else:
            raise MSCDecodeError(f"Metadato temporal desconocido o malformado: {seg!r}")
    return iso_str, fold_val, tz_key


# ─────────────────────── REGISTRY ─────────────────────────────────

_T = TypeVar("_T", bound=Type[Any])


def _class_key(cls: Type[Any]) -> str:
    return f"{cls.__module__}.{cls.__qualname__}"


class Registry:
    """Registro aislado y thread-safe de clases permitidas para deserialización."""

    __slots__ = ('_lock', '_map')

    def __init__(self, *, copy_default: bool = False) -> None:
        self._lock = threading.RLock()
        self._map: Dict[str, Type[Any]] = (
            _default_registry.list_registered() if copy_default else {}
        )

    def register(self, cls: _T) -> _T:
        """
        Registra una clase como segura para deserialización.
        Puede usarse como decorador.

        NOTA: __setstate__ de clases registradas SE EJECUTA durante
        deserialización. Solo registra clases confiables.
        """
        if not isinstance(cls, type):
            raise TypeError(
                f"Se esperaba una clase (type), se obtuvo {type(cls).__name__}"
            )
        key = _class_key(cls)
        with self._lock:
            self._map[key] = cls
        return cls

    def register_alias(self, alias: str, cls: Type[Any]) -> None:
        """Registra un alias para una clase (backward-compat con checkpoints viejos)."""
        if not isinstance(alias, str):
            raise TypeError(f"alias debe ser str, se obtuvo {type(alias).__name__}")
        if not alias:
            raise ValueError("alias no puede estar vacío")
        if not isinstance(cls, type):
            raise TypeError(
                f"Se esperaba una clase (type), se obtuvo {type(cls).__name__}"
            )
        with self._lock:
            self._map[alias] = cls

    def register_module(self, module: ModuleType) -> List[Type[Any]]:
        """Registra todas las clases definidas en un módulo."""
        if not isinstance(module, ModuleType):
            raise TypeError(
                f"module debe ser un módulo (ModuleType), se obtuvo {type(module).__name__}"
            )
        registered: List[Type[Any]] = []
        members = _inspect_mod.getmembers(module, _inspect_mod.isclass)
        with self._lock:
            for _name, obj in members:
                if obj.__module__ == module.__name__:
                    self._map[_class_key(obj)] = obj
                    registered.append(obj)
        return registered

    def unregister(self, target: Union[Type[Any], str]) -> bool:
        """Elimina una clase o alias del registro; retorna True si existía."""
        if isinstance(target, type):
            key = _class_key(target)
        elif isinstance(target, str):
            key = target
        else:
            raise TypeError(
                f"target debe ser una clase (type) o str, se obtuvo {type(target).__name__}"
            )
        with self._lock:
            return self._map.pop(key, None) is not None

    def clear(self) -> None:
        """Vacía el registro."""
        with self._lock:
            self._map.clear()

    def get(self, class_path: str) -> Optional[Type[Any]]:
        """Retorna la clase registrada para class_path o None."""
        with self._lock:
            return self._map.get(class_path)

    def resolve(self, class_path: str) -> Type[Any]:
        """Retorna la clase registrada para class_path o lanza MSCSecurityError."""
        with self._lock:
            cls = self._map.get(class_path)
        if cls is None:
            raise MSCSecurityError(
                f"Clase no registrada: {class_path!r}. "
                f"Usa msc.register({class_path.rsplit('.', 1)[-1]}) antes de deserializar."
            )
        return cls

    def is_registered_class(self, cls: Type[Any]) -> bool:
        """True si cls está registrada bajo su clave canónica."""
        with self._lock:
            return self._map.get(_class_key(cls)) is cls

    def list_registered(self) -> Dict[str, Type[Any]]:
        """Retorna una copia aislada del mapa de clases registradas."""
        with self._lock:
            return dict(self._map)

    def copy(self) -> "Registry":
        """Retorna un nuevo Registry con copia atómica del contenido actual."""
        new_reg = Registry()
        with self._lock:
            new_reg._map.update(self._map)
        return new_reg

    def __contains__(self, item: object) -> bool:
        if isinstance(item, type):
            key = _class_key(item)
            with self._lock:
                return self._map.get(key) is item
        if isinstance(item, str):
            with self._lock:
                return item in self._map
        return False

    def __len__(self) -> int:
        with self._lock:
            return len(self._map)


_default_registry = Registry()
_registry: Dict[str, Type[Any]] = _default_registry._map
_registry_lock = _default_registry._lock


def _validate_registry(registry: Optional[Registry]) -> Registry:
    if registry is None:
        return _default_registry
    if not isinstance(registry, Registry):
        raise TypeError(
            f"registry debe ser Registry o None, se obtuvo {type(registry).__name__}"
        )
    return registry


def register(cls: _T) -> _T:
    """
    Registra una clase como segura para deserialización.
    Puede usarse como decorador:

        @msc.register
        @dataclass
        class MiObjeto:
            x: float
            y: float

    NOTA: __setstate__ de clases registradas SE EJECUTA durante
    deserialización. Solo registra clases confiables.
    """
    return _default_registry.register(cls)


def register_module(module: ModuleType) -> List[Type[Any]]:
    """
    Registra todas las clases definidas en un módulo.
    Retorna lista de clases registradas.

        import my_models
        msc.register_module(my_models)

    NOTA: __setstate__ de clases registradas SE EJECUTA durante
    deserialización. Solo registra módulos confiables.
    """
    return _default_registry.register_module(module)


def register_alias(alias: str, cls: Type[Any]) -> None:
    """
    Registra un alias para una clase (backward-compat con checkpoints viejos).

        # La clase se renombro de OldName a NewName
        msc.register_alias("my_module.OldName", NewName)
    """
    _default_registry.register_alias(alias, cls)


def unregister(target: Union[Type[Any], str]) -> bool:
    """Elimina una clase o alias del registro global; retorna True si existía."""
    return _default_registry.unregister(target)


def clear_registry() -> None:
    """Vacía el registro global."""
    _default_registry.clear()


def list_registered() -> Dict[str, Type[Any]]:
    """Retorna una copia aislada del registro global."""
    return _default_registry.list_registered()


def _collect_slot_names(cls: Type[Any]) -> Tuple[str, ...]:
    """Nombres reales (post name-mangling) de todos los __slots__ del MRO,
    excluyendo __dict__ y __weakref__. Acepta __slots__ declarado como str
    (un solo slot), como iterable o como dict (se usan las claves)."""
    names: List[str] = []
    seen: Set[str] = set()
    for klass in cls.__mro__:
        slots = klass.__dict__.get('__slots__', ())
        if isinstance(slots, str):
            slots = (slots,)
        for s in slots:
            if s in ('__dict__', '__weakref__'):
                continue
            if s.startswith('__') and not s.endswith('__'):
                # Regla de CPython: _NombreClase__slot, con los underscores
                # iniciales del nombre de la clase eliminados; si el nombre
                # queda vacío (clase '_'), no se aplica mangling.
                stripped = klass.__name__.lstrip('_')
                if stripped:
                    s = f'_{stripped}{s}'
            if s not in seen:
                seen.add(s)
                names.append(s)
    return tuple(names)


def _get_registered(class_path: str) -> Type[Any]:
    return _default_registry.resolve(class_path)


def _generated_dataclass_state(cls: Type[Any]) -> bool:
    """Distingue los hooks field-only generados de los hooks del usuario."""
    getstate = getattr(dataclasses, '_dataclass_getstate', None)
    setstate = getattr(dataclasses, '_dataclass_setstate', None)
    return (getstate is not None and setstate is not None
            and getattr(cls, '__getstate__', None) is getstate
            and getattr(cls, '__setstate__', None) is setstate)


def _has_state_hook(cls: Type[Any], name: str) -> bool:
    """True si cls (o un ancestro distinto de object) define el hook."""
    return any(name in c.__dict__ for c in cls.__mro__ if c is not object)


# ──────────────────────── ENCODER ─────────────────────────────────

_SIMPLE_SET_SCALARS = (
    type(None), bool, int, float, complex, str, bytes,
    UUID, Path, PosixPath, WindowsPath, datetime, date, time, timedelta, Decimal,
)

_EXACT_WIRE_TYPES = (
    type(None), bool, int, float, complex, str, bytes, bytearray,
    UUID, Path, PosixPath, WindowsPath, PurePath, PurePosixPath, PureWindowsPath,
    datetime, date, time, timedelta, Decimal,
    deque, list, tuple, frozenset, set, dict,
)

# Tipos cuyo valor NO vive en __dict__/__slots__ y que _OBJ no sabe reconstruir:
# una subclase registrada viaja por el tag nativo (conserva el valor).
_VALUE_WIRE_BASES: Tuple[Type[Any], ...] = (
    UUID, Path, datetime, date, time, timedelta, Decimal,
)

# Builtins cuyo contenido _encode_obj extrae y _decode_obj reconstruye.
_OBJ_BUILTIN_BASES: Tuple[Type[Any], ...] = (
    tuple, frozenset, int, float, complex, str, bytes,
    dict, list, set, deque, bytearray,
)


def _preserves_exact_type(cls: Type[Any]) -> bool:
    """True si _OBJ transporta el contenido completo de una instancia de cls.

    Las excepciones usan el tag nativo de su base, como una subclase sin
    registrar: perder el subtipo es recuperable, perder el valor no. El estado
    de una dataclass o de __getstate__/__setstate__ no incluye los elementos
    del builtin del que hereda.
    """
    if issubclass(cls, _VALUE_WIRE_BASES):
        return False
    if _np is not None and issubclass(cls, _np.ndarray):
        return False
    if _torch is not None and issubclass(cls, _torch.Tensor):
        return False
    if issubclass(cls, _OBJ_BUILTIN_BASES):
        return not (
            dataclasses.is_dataclass(cls)
            or _has_state_hook(cls, '__getstate__')
            or _has_state_hook(cls, '__setstate__')
        )
    return True


_SAFE_FACTORY_TYPES: Tuple[Type[Any], ...] = (
    list, dict, set, frozenset, tuple, deque, OrderedDict, defaultdict,
    int, float, complex, bool, str, bytes, bytearray,
)
_SAFE_DEFAULT_FACTORIES: Dict[str, Callable[[], Any]] = {
    _class_key(t): t for t in _SAFE_FACTORY_TYPES
}


class _Encoder:
    __slots__ = ('buf', 'depth', 'refs', 'ref_counter', 'use_refs', '_pinned',
                 'max_depth', 'registry')

    def __init__(self, buf: _BinaryWriter, *, use_refs: bool = True,
                 max_depth: Optional[int] = None,
                 registry: Optional[Registry] = None) -> None:
        self.buf: _BinaryWriter = buf
        self.depth = 0
        self.refs: Dict[int, int] = {}   # id(obj) -> ref_id
        self.ref_counter = 0
        self.use_refs = use_refs
        self._pinned: List[Any] = []  # prevent GC of temporary objects (id reuse)
        # Capturado por instancia: el default es el módulo, pero un llamante
        # puede acotarlo por llamada (reasignar mscs.MAX_DEPTH no tendría
        # efecto — es un nombre re-exportado, no el global que lee _core).
        self.max_depth = _validate_limit(max_depth, MAX_DEPTH, 'max_depth')
        self.registry = _validate_registry(registry)

    def encode(self, obj: Any) -> None:
        self.depth += 1
        if self.depth > self.max_depth:
            raise MSCEncodeError(
                f"Profundidad máxima excedida ({self.max_depth}). "
                f"¿Referencia circular no detectada?"
            )
        try:
            self._encode(obj)
        finally:
            self.depth -= 1

    def _assign_ref(self, obj: Any) -> bool:
        """Retorna True si el objeto ya fue serializado (escribe REF)."""
        if not self.use_refs:
            return False
        oid = id(obj)
        if oid in self.refs:
            self.buf.write(_REF)
            self.buf.write(struct.pack('<I', self.refs[oid]))
            return True
        self.refs[oid] = self.ref_counter
        self.ref_counter += 1
        self._pinned.append(obj)
        return False

    def _write_length(self, n: int, max_val: int = MAX_COLLECTION, label: str = "colección") -> None:
        if n > max_val:
            raise MSCEncodeError(f"Tamaño de {label} excede límite: {n:,} > {max_val:,}")
        self.buf.write(struct.pack('<I', n))

    def _ordered_set_items(self, obj: Any) -> List[Any]:
        items = list(obj)
        if len(items) > 1 and all(type(x) in _SIMPLE_SET_SCALARS for x in items):
            pairs: List[Tuple[bytes, Any]] = []
            for item in items:
                tmp = io.BytesIO()
                _Encoder(
                    tmp,
                    use_refs=False,
                    max_depth=self.max_depth,
                    registry=self.registry,
                ).encode(item)
                pairs.append((tmp.getvalue(), item))
            pairs.sort(key=lambda p: p[0])
            return [item for _frag, item in pairs]
        return items

    def _encode_set_items(self, obj: Any) -> None:
        self._write_length(len(obj))
        if len(obj) <= 1:
            for item in obj:
                self.encode(item)
            return
        items = list(obj)
        if all(type(x) in _SIMPLE_SET_SCALARS for x in items):
            pairs: List[Tuple[bytes, Any]] = []
            for item in items:
                tmp = io.BytesIO()
                _Encoder(
                    tmp,
                    use_refs=False,
                    max_depth=self.max_depth,
                    registry=self.registry,
                ).encode(item)
                pairs.append((tmp.getvalue(), item))
            pairs.sort(key=lambda p: p[0])
            for frag, item in pairs:
                if type(item) in (str, bytes):
                    self.encode(item)
                else:
                    if self.depth + 1 > self.max_depth:
                        raise MSCEncodeError(
                            f"Profundidad máxima excedida ({self.max_depth}). "
                            f"¿Referencia circular no detectada?"
                        )
                    self.buf.write(frag)
            return
        for item in items:
            self.encode(item)

    @staticmethod
    def _collect_obj_extra(obj: Any, cls: Type[Any]) -> Dict[str, Any]:
        extra: Dict[str, Any] = {}
        try:
            inst_dict = object.__getattribute__(obj, '__dict__')
        except AttributeError:
            inst_dict = None
        if isinstance(inst_dict, dict):
            extra.update(inst_dict)
        for s in _collect_slot_names(cls):
            if hasattr(obj, s):
                extra[s] = getattr(obj, s)
        return extra

    def _encode_obj(self, obj: Any) -> None:
        if self._assign_ref(obj):
            return

        cls = type(obj)
        self.buf.write(_OBJ)
        self._encode_str(_class_key(cls))

        generated_state = _generated_dataclass_state(cls)
        state: Any
        if not generated_state and _has_state_hook(cls, '__getstate__'):
            state = obj.__getstate__()
        elif dataclasses.is_dataclass(obj) and not isinstance(obj, type):
            fields = dataclasses.fields(obj)
            state = {f.name: getattr(obj, f.name) for f in fields}
            for s in _collect_slot_names(cls):
                if hasattr(obj, s):
                    state[s] = getattr(obj, s)
            if generated_state and len(state) == len(fields):
                state = [state[f.name] for f in fields]
        elif issubclass(cls, tuple):
            state = {
                '__tuple__': list(tuple.__iter__(obj)),
                '__state__': self._collect_obj_extra(obj, cls),
            }
        elif issubclass(cls, dict):
            extra = self._collect_obj_extra(obj, cls)
            dict_items = (
                list(OrderedDict.items(obj))
                if issubclass(cls, OrderedDict)
                else list(dict.items(obj))
            )
            if issubclass(cls, defaultdict):
                df = obj.default_factory
                if df is None:
                    df_enc: Optional[str] = None
                elif isinstance(df, type) and (
                    _class_key(df) in _SAFE_DEFAULT_FACTORIES
                    or self.registry.is_registered_class(df)
                ):
                    df_enc = _class_key(df)
                else:
                    raise MSCEncodeError(
                        f"default_factory no permitido para defaultdict: {df!r}"
                    )
                state = {
                    '__items__': dict_items,
                    '__default_factory__': df_enc,
                    '__state__': extra,
                }
            else:
                state = {
                    '__items__': dict_items,
                    '__state__': extra,
                }
        elif issubclass(cls, list):
            state = {
                '__items__': list(list.__iter__(obj)),
                '__state__': self._collect_obj_extra(obj, cls),
            }
        elif issubclass(cls, deque):
            state = {
                '__items__': list(deque.__iter__(obj)),
                '__maxlen__': obj.maxlen,
                '__state__': self._collect_obj_extra(obj, cls),
            }
        elif issubclass(cls, (set, frozenset)):
            state = {
                '__items__': self._ordered_set_items(obj),
                '__state__': self._collect_obj_extra(obj, cls),
            }
        elif issubclass(cls, bytearray):
            state = {
                '__bytes__': bytes(bytearray.__getitem__(obj, slice(None))),
                '__state__': self._collect_obj_extra(obj, cls),
            }
        elif issubclass(cls, (int, float, complex, str, bytes)):
            extra = self._collect_obj_extra(obj, cls)
            if issubclass(cls, int):
                base_val: Any = int.__int__(obj)
            elif issubclass(cls, float):
                base_val = float.__float__(obj)
            elif issubclass(cls, complex):
                base_val = complex(float(obj.real), float(obj.imag))
            elif issubclass(cls, str):
                base_val = str.__str__(obj)
            else:
                base_val = bytes.__getitem__(obj, slice(None))
            state = {'__value__': base_val, '__state__': extra}
        else:
            slot_names = _collect_slot_names(cls)
            if slot_names:
                state = dict(obj.__dict__) if hasattr(obj, '__dict__') else {}
                for s in slot_names:
                    if hasattr(obj, s):
                        state[s] = getattr(obj, s)
            elif hasattr(obj, '__dict__'):
                state = obj.__dict__
            else:
                raise MSCEncodeError(f"No se puede serializar: {cls!r}")

        # Pin temporary state dicts to prevent id() reuse. CPython may
        # reuse the id of a temporary dict after it goes out of scope,
        # causing false ref hits on subsequent OBJ state dicts.
        self._pinned.append(state)
        self.encode(state)

    def _encode(self, obj: Any) -> None:
        buf = self.buf

        # ── Singletons y primitivos inmutables (sin ref tracking) ──

        if obj is None:
            buf.write(_NONE)
            return

        if isinstance(obj, bool):  # antes de int
            buf.write(_BOOL)
            buf.write(b'\x01' if obj else b'\x00')
            return

        # Enum precede a sus posibles mixins primitivos (IntEnum, str, float).
        if isinstance(obj, Enum):
            buf.write(_ENUM)
            self._encode_str(_class_key(type(obj)))
            self.encode(obj.value)
            return

        cls = type(obj)
        if (
            cls not in _EXACT_WIRE_TYPES
            and self.registry.is_registered_class(cls)
            and _preserves_exact_type(cls)
        ):
            self._encode_obj(obj)
            return

        if isinstance(obj, int):
            buf.write(_INT)
            if obj == 0:
                buf.write(struct.pack('<H', 1))
                buf.write(b'\x00')
            else:
                n_bytes = (obj.bit_length() + 8) // 8
                if n_bytes > MAX_INT_BYTES:
                    raise MSCEncodeError(
                        f"Entero demasiado grande: {n_bytes:,} bytes "
                        f"(límite: {MAX_INT_BYTES:,})"
                    )
                raw = obj.to_bytes(n_bytes, 'little', signed=True)
                buf.write(struct.pack('<H', len(raw)))
                buf.write(raw)
            return

        if isinstance(obj, float):
            buf.write(_FLOAT)
            buf.write(struct.pack('<d', obj))
            return

        if isinstance(obj, complex):
            buf.write(_COMPLEX)
            buf.write(struct.pack('<dd', obj.real, obj.imag))
            return

        # ── Strings y bytes (ref tracking para grandes) ──

        if isinstance(obj, str):
            if self._assign_ref(obj):
                return
            buf.write(_STR)
            raw = obj.encode('utf-8')
            self._write_length(len(raw), MAX_STRING, "string")
            buf.write(raw)
            return

        if isinstance(obj, bytearray):
            if self._assign_ref(obj):
                return
            buf.write(_BYTEARRAY)
            self._write_length(len(obj), MAX_STRING, "bytearray")
            buf.write(bytes(obj))
            return

        if isinstance(obj, bytes):
            if self._assign_ref(obj):
                return
            buf.write(_BYTES)
            self._write_length(len(obj), MAX_STRING, "bytes")
            buf.write(obj)
            return

        # ── UUID ──

        if isinstance(obj, UUID):
            buf.write(_UUID)
            buf.write(obj.bytes)  # siempre 16 bytes
            return

        # ── Path ──

        if isinstance(obj, Path):
            buf.write(_PATH)
            raw = str(obj).encode('utf-8')
            self._write_length(len(raw), MAX_STRING, "path")
            buf.write(raw)
            return

        # ── Tipos temporales ──

        if isinstance(obj, datetime):
            buf.write(_DATETIME)
            ts = _format_temporal_iso(obj)
            raw = ts.encode('utf-8')
            if len(raw) > 65535:
                raise MSCEncodeError(f"Representación excede límite uint16: {len(raw):,} > 65,535")
            buf.write(struct.pack('<H', len(raw)))
            buf.write(raw)
            return

        if isinstance(obj, date):
            buf.write(_DATE)
            buf.write(struct.pack('<HBB', obj.year, obj.month, obj.day))
            return

        if isinstance(obj, time):
            buf.write(_TIME)
            ts = _format_temporal_iso(obj)
            raw = ts.encode('utf-8')
            if len(raw) > 65535:
                raise MSCEncodeError(f"Representación excede límite uint16: {len(raw):,} > 65,535")
            buf.write(struct.pack('<H', len(raw)))
            buf.write(raw)
            return

        if isinstance(obj, timedelta):
            # v2.2: tag dedicado sin ambiguedad con v2.0
            buf.write(_TIMEDELTA2)
            buf.write(struct.pack('<iiI', obj.days, obj.seconds, obj.microseconds))
            return

        if isinstance(obj, Decimal):
            buf.write(_DECIMAL)
            raw = str(obj).encode('utf-8')
            if len(raw) > 65535:
                raise MSCEncodeError(f"Representación excede límite uint16: {len(raw):,} > 65,535")
            buf.write(struct.pack('<H', len(raw)))
            buf.write(raw)
            return

        # ── Colecciones (con ref tracking) ──

        if isinstance(obj, deque):
            if self._assign_ref(obj):
                return
            buf.write(_DEQUE)
            maxlen = obj.maxlen
            buf.write(struct.pack('<i', -1 if maxlen is None else maxlen))
            self._write_length(len(obj))
            for item in obj:
                self.encode(item)
            return

        if isinstance(obj, list):
            if self._assign_ref(obj):
                return
            buf.write(_LIST)
            self._write_length(len(obj))
            for item in obj:
                self.encode(item)
            return

        if isinstance(obj, tuple):
            if self._assign_ref(obj):
                return
            buf.write(_TUPLE)
            self._write_length(len(obj))
            for item in obj:
                self.encode(item)
            return

        if isinstance(obj, frozenset):
            if self._assign_ref(obj):
                return
            buf.write(_FROZENSET)
            self._encode_set_items(obj)
            return

        if isinstance(obj, set):
            if self._assign_ref(obj):
                return
            buf.write(_SET)
            self._encode_set_items(obj)
            return

        if isinstance(obj, dict):
            if self._assign_ref(obj):
                return
            buf.write(_DICT)
            self._write_length(len(obj))
            for k, v in obj.items():
                self.encode(k)
                self.encode(v)
            return

        # ── Numpy ──

        if _np is not None and isinstance(obj, _np.ndarray):
            if self._assign_ref(obj):
                return
            dtype_s = str(obj.dtype)
            if not _is_safe_dtype(dtype_s):
                raise MSCEncodeError(
                    f"numpy dtype no permitido: {dtype_s!r}. "
                    f"Solo se permiten dtypes numéricos simples."
                )
            buf.write(_NDARRAY)
            shape_s = 'x'.join(map(str, obj.shape)) if obj.shape else ''
            meta = f"{dtype_s}|{shape_s}"
            self._encode_str(meta)
            raw = obj.tobytes()
            self._write_length(len(raw), MAX_SIZE, "ndarray data")
            buf.write(raw)
            return

        # ── PyTorch Tensor ──

        if _torch is not None and isinstance(obj, _torch.Tensor):
            if self._assign_ref(obj):
                return
            t = obj.detach().cpu().resolve_conj().resolve_neg().contiguous()
            if t.dtype == _torch.bfloat16:
                # NumPy no tiene bfloat16 nativo: transportar los bits, sin
                # conversión a float32 ni pérdida de payloads NaN. Wire: LE16.
                arr = t.view(_torch.int16).numpy().astype(_np.dtype('<i2'), copy=False)
                dtype_s = 'bfloat16'
            else:
                arr = t.numpy()
                dtype_s = str(arr.dtype)
            if dtype_s != 'bfloat16' and not _is_safe_dtype(dtype_s):
                raise MSCEncodeError(
                    f"torch dtype no permitido: {obj.dtype} (numpy: {dtype_s!r})"
                )
            buf.write(_TENSOR)
            shape_s = 'x'.join(map(str, arr.shape)) if arr.shape else ''
            requires_grad = '1' if obj.requires_grad else '0'
            meta = f"{dtype_s}|{shape_s}|{requires_grad}"
            self._encode_str(meta)
            raw = arr.tobytes()
            self._write_length(len(raw), MAX_SIZE, "tensor data")
            buf.write(raw)
            return

        # ── Objeto registrado ──

        self._encode_obj(obj)

    def _encode_str(self, s: str) -> None:
        """Encode string directamente sin ref tracking (para metadata interna)."""
        self.buf.write(_STR)
        raw = s.encode('utf-8')
        if len(raw) > MAX_STRING:
            raise MSCEncodeError(f"Metadata string excede limite: {len(raw):,} > {MAX_STRING:,}")
        self.buf.write(struct.pack('<I', len(raw)))
        self.buf.write(raw)


# ──────────────────────── DECODER ─────────────────────────────────

# Marcador para un slot de ref reservado cuyo contenedor aún se está
# construyendo (la ventana entre reservar el slot y materializar una
# tupla/frozenset, o crear la instancia de un objeto). Solo vive dentro
# de _Decoder.refs; nadie más lo ve.
_PENDING_SLOT = object()


_LEAF_SUBGRAPH_TYPES = (
    type(None), bool, int, float, complex, str, bytes, bytearray,
    UUID, Path, PosixPath, WindowsPath, datetime, date, time, timedelta, Decimal, Enum, type,
)


# Veredictos de _Decoder._scan() sobre lo que un código de usuario podría ver.
_SCAN_CLEAN = 0     # completo y sin nada pendiente: lo estará para siempre
_SCAN_OPEN = 1      # nada pendiente ahora, pero alcanza un contenedor abierto
_SCAN_LATE = 2      # alcanza algo pospuesto
_SCAN_PENDING = 3   # alcanza el sentinela o un atributo que espera una ventana

_NATIVE_HASHES = tuple(
    c.__hash__ for c in (object, Enum, int, float, complex, str, bytes)
)
_NATIVE_EQS = tuple(
    c.__eq__ for c in (object, int, float, complex, str, bytes)
)


def _hash_is_inert(value: Any) -> bool:
    """True si hash()/== sobre value no puede ejecutar código de usuario.
    Conservador: una tupla larga o anidada se da por no inerte (O(1) por clave)."""
    def inert(cls: Any) -> bool:
        if cls in _LEAF_SUBGRAPH_TYPES:
            return True
        if cls.__hash__ is object.__hash__ and cls.__eq__ is object.__eq__:
            return True
        return bool(
            issubclass(cls, Enum)
            and any(cls.__hash__ is h for h in _NATIVE_HASHES)
            and any(cls.__eq__ is e for e in _NATIVE_EQS)
        )

    if type(value) in (tuple, frozenset):
        return len(value) <= 32 and all(inert(type(item)) for item in value)
    return inert(type(value))


class _Pending:
    """Sentinela que _REF devuelve al apuntar a un slot aún en ventana
    (ciclo hacia una tupla ancestro en construcción). Nunca escapa del
    decoder: o se sustituye vía fix-ups o el decode aborta."""
    __slots__ = ('ref_id',)

    def __init__(self, ref_id: int):
        self.ref_id = ref_id


class _Decoder:
    __slots__ = ('buf', 'depth', 'refs', 'strict', 'path', '_fixups',
                 '_open_windows', 'max_depth', '_hash_remaining', '_hash_costs',
                 '_pending_objs', '_resolve_queue', '_resolving', '_saw_pending',
                 '_dirty', '_late', '_late_objs', '_late_hooks', '_open',
                 '_open_objs', '_clean',
                 '_scan_remaining',
                 '_slot_cache', 'registry')

    def __init__(self, buf: io.BytesIO, *, strict: bool = True,
                 max_depth: Optional[int] = None,
                 max_hash_work: Optional[int] = None,
                 registry: Optional[Registry] = None) -> None:
        self.buf = buf
        self.depth = 0
        self.refs: Dict[int, Any] = {}
        self.strict = strict
        self.path: List[str] = []  # breadcrumbs para errores
        self._fixups: Dict[int, List[Callable[[Any], None]]] = {}
        self._open_windows = 0              # slots _PENDING_SLOT vivos en refs
        self._resolve_queue: deque[Tuple[int, Any]] = deque()
        self._resolving = False
        self._saw_pending = False           # se emitió algún sentinela en este decode
        # _dirty: se emitió un sentinela y aún queda alguna ventana abierta. Solo
        # entonces hay que decidir, antes de ejecutar código de usuario, si lo que
        # puede ver alcanza algo a medias. Si no lo alcanza se ejecuta en el acto;
        # si lo alcanza espera en _late, en orden de decodificación, hasta que no
        # quede ventana abierta (ningún sentinela) ni objeto a medio construir
        # (ninguna clave con hash provisional).
        self._dirty = False
        self._late: deque[Tuple[Any, Callable[[], None]]] = deque()
        self._late_objs: Dict[int, int] = {}     # id -> trabajos sin ejecutar
        self._late_hooks: Set[int] = set()       # de ellos, con código de usuario
        self._open: List[int] = []               # contenedores que se están llenando
        self._open_objs = 0                      # de ellos, objetos registrados
        # id -> objeto con todo su subgrafo completo y limpio. El decoder no vuelve a
        # escribir en él; los enlaces que un hook añada a mano no se rastrean.
        self._clean: Dict[int, Any] = {}
        self._pending_objs: Dict[int, int] = {}  # id -> atributos que esperan ventana
        self._slot_cache: Dict[Type[Any], Tuple[Any, ...]] = {}
        self.max_depth = _validate_limit(max_depth, MAX_DEPTH, 'max_depth')
        self._hash_remaining = _validate_limit(max_hash_work, MAX_HASH_WORK, 'max_hash_work')
        # Trabajo de rastreo en todo el decode. Agotarlo falla cerrado: posponer lo
        # que no se pudo acotar cambiaría en silencio el orden de los hooks.
        self._scan_remaining = self._hash_remaining * 4
        self.registry = _validate_registry(registry)
        # id -> (objeto retenido, coste expandido, altura). No se hashea el
        # objeto al inspeccionarlo; el coste suma cada REF aunque el recorrido
        # memorice cada contenedor una sola vez.
        self._hash_costs: Dict[int, Tuple[Any, int, int]] = {}

    def _check_hash_work(self, obj: Any) -> None:
        """Acota hash recursivo de builtins antes de entrar en código nativo.

        No acota __hash__/__eq__ de clases registradas ni las colisiones.
        El recorrido iterativo también detecta cadenas profundas vía REF,
        cuya profundidad semántica no limita el parser del blob.
        """
        remaining = self._hash_remaining

        def check(cost: int, height: int) -> None:
            if cost > remaining or height > self.max_depth:
                raise MSCDecodeError(
                    f'Límite de hash excedido en {self._path_str()} '
                    f'(max_hash_work restante: {remaining}, max_depth: {self.max_depth})'
                )

        def known(value: Any) -> Optional[Tuple[Any, int, int]]:
            vtype: Type[Any] = type(value)
            if not (
                issubclass(vtype, (tuple, frozenset))
                and getattr(vtype, '__hash__', None) in (tuple.__hash__, frozenset.__hash__)
            ):
                return (value, 1, 0)
            return self._hash_costs.get(id(value))

        metric = known(obj)
        if metric is None:
            # Cada frame retiene solo un iterador; no expande un DAG ni copia
            # los hijos de una colección ancha para recorrerla.
            def items_of(value: Any) -> Any:
                # Como el hash nativo: sin pasar por un __iter__ de usuario.
                base: Any = tuple if issubclass(type(value), tuple) else frozenset
                return base.__iter__(value)

            stack: List[List[Any]] = [[obj, items_of(obj), 1, 1]]
            while stack:
                frame = stack[-1]
                check(int(frame[2]), max(int(frame[3]), len(stack)))
                try:
                    child = next(frame[1])
                except StopIteration:
                    metric = (frame[0], int(frame[2]), int(frame[3]))
                    self._hash_costs[id(frame[0])] = metric
                    stack.pop()
                    if stack:
                        stack[-1][2] += metric[1]
                        stack[-1][3] = max(int(stack[-1][3]), metric[2] + 1)
                    continue
                child_metric = known(child)
                if child_metric is None:
                    stack.append([child, items_of(child), 1, 1])
                else:
                    frame[2] += child_metric[1]
                    frame[3] = max(int(frame[3]), child_metric[2] + 1)
        assert metric is not None
        check(metric[1], metric[2])
        self._hash_remaining -= metric[1]

    def _set_dict_item(self, result: Dict[Any, Any], key: Any, value: Any) -> None:
        self._check_hash_work(key)
        result[key] = value

    def _resolve_enum(self, cls: Type[Enum], value: Any) -> Any:
        """Resolve members without Enum.__new__ rendering rejected values.

        Catching ValueError after cls(value) is too late: stdlib has already
        expanded repr(value), possibly exponentially through shared refs.
        Registered _missing_ hooks remain trusted user code. A metaclass
        __call__ is not a member-deserialization hook.
        """
        if type(value) is cls:
            return value
        self._check_hash_work(value)
        try:
            return cls._value2member_map_[value]
        except KeyError:
            pass
        except TypeError:
            # Python 3.13+ supports unhashable value aliases separately.
            for name, values in getattr(cls, '_unhashable_values_map_', {}).items():
                if value in values:
                    return cls._member_map_[name]
            for member in cls._member_map_.values():
                if member._value_ == value:
                    return member
        if not cls._member_map_:
            raise MSCDecodeError('Enum sin miembros en ' + self._path_str())
        missing = cls._missing_
        function = getattr(missing, '__func__', missing)
        flag_hook = getattr(_enum.Flag._missing_, '__func__', _enum.Flag._missing_)
        intflag_hook = getattr(_enum.IntFlag._missing_, '__func__', _enum.IntFlag._missing_)
        # Builtin Flag hooks also use repr(value) when it is not an integer.
        if function in (flag_hook, intflag_hook) and not isinstance(value, int):
            raise MSCDecodeError('Valor no entero para Flag en ' + self._path_str())
        result = missing(value)
        if isinstance(result, cls):
            return result
        eject = getattr(_enum, 'EJECT', None)
        if (eject is not None and issubclass(cls, _enum.Flag)
                and getattr(cls, '_boundary_', None) is eject
                and isinstance(result, int)):
            return result
        # Neither the input nor an invalid hook result is formatted here.
        if result is None:
            raise MSCDecodeError('Valor Enum no reconocido en ' + self._path_str())
        raise MSCDecodeError('_missing_ de Enum devolvió un tipo inválido en ' + self._path_str())

    def decode(self) -> Any:
        self.depth += 1
        if self.depth > self.max_depth:
            raise MSCDecodeError(
                f"Profundidad máxima excedida ({self.max_depth}) en {self._path_str()}"
            )
        try:
            return self._decode()
        except (MSCDecodeError, MSCSecurityError):
            raise
        except Exception as e:
            raise MSCDecodeError(
                f"Error en {self._path_str()}: {e}"
            ) from e
        finally:
            self.depth -= 1

    def _path_str(self) -> str:
        return ' → '.join(self.path) if self.path else '<root>'

    def _read(self, n: int) -> bytes:
        data = self.buf.read(n)
        if len(data) < n:
            raise MSCDecodeError(
                f"Fin inesperado en {self._path_str()}: "
                f"esperaba {n} bytes, obtuvo {len(data)}"
            )
        return data

    def _read_length(self, max_val: int = MAX_COLLECTION) -> int:
        n = int(struct.unpack('<I', self._read(4))[0])
        if n > max_val:
            raise MSCDecodeError(
                f"Tamaño excede límite en {self._path_str()}: {n:,} > {max_val:,}"
            )
        return n

    def _parse_shape(self, shape_str: str) -> Tuple[int, ...]:
        """Parsea 'AxBxC' a tuple de ints con dos cotas, ambas ANTES de la
        conversión cara: (1) el NÚMERO de dimensiones (`count('x')`, O(n) en C
        sin crear objetos) — sin él un shape_str de millones de 'x' dentro de
        MAX_STRING materializaría millones de substrings (DoS de memoria); y
        (2) la LONGITUD de cada token antes de int() — sin ella un único token
        gigante (ndim=1, que pasa la cota anterior) fuerza una conversión
        int() O(n²) (DoS de CPU), y no dependemos de sys.int_max_str_digits
        (global mutable, ausente en Python <3.11). Es la misma cota de tamaño
        que _INT ya aplica con MAX_INT_BYTES. Aplicado por igual a _NDARRAY y
        _TENSOR (paridad entre ramas gemelas)."""
        if not shape_str:
            return ()
        ndim = shape_str.count('x') + 1
        if ndim > MAX_NDARRAY_DIMS:
            raise MSCDecodeError(
                f"shape excede el número máximo de dimensiones: "
                f"{ndim:,} > {MAX_NDARRAY_DIMS} en {self._path_str()}"
            )
        dims: List[int] = []
        for tok in shape_str.split('x'):
            if len(tok) > MAX_DIM_DIGITS:
                raise MSCDecodeError(
                    f"dimensión de shape con demasiados dígitos: "
                    f"{len(tok):,} > {MAX_DIM_DIGITS} en {self._path_str()}"
                )
            if not tok or not tok.isascii() or not tok.isdigit():
                raise MSCDecodeError(
                    f"dimensión de shape inválida: {tok!r} en {self._path_str()}"
                )
            dims.append(int(tok))
        return tuple(dims)

    def _store_ref(self, obj: Any) -> Any:
        self.refs[len(self.refs)] = obj
        return obj

    def _reserve_ref(self) -> int:
        """Reserva el próximo slot de ref con el marcador de ventana (el
        orden de slots debe coincidir con el orden de asignación del
        encoder)."""
        ref_id = len(self.refs)
        self.refs[ref_id] = _PENDING_SLOT
        self._open_windows += 1
        return ref_id

    def _resolve_ref(self, ref_id: int, obj: Any) -> None:
        """Publica el valor final de un slot pendiente y aplica los fix-ups
        que esperaban por él (huecos dejados por _REF durante la ventana).

        Los fix-ups son estructurales: ninguno ejecuta código de usuario. Lo que
        sí lo haría espera en _late a que se cierre la última ventana."""
        self._resolve_queue.append((ref_id, obj))
        if self._resolving:
            return
        self._resolving = True
        try:
            while self._resolve_queue:
                rid, val = self._resolve_queue.popleft()
                self.refs[rid] = val
                self._open_windows -= 1
                if self._fixups:
                    for fixup in self._fixups.pop(rid, ()):
                        fixup(val)
        finally:
            self._resolving = False
        self._settle()

    def _queue_late(
        self, owner: Any, job: Callable[[], None], *, inert: bool = False
    ) -> None:
        """Pospone job sobre owner hasta _settle(). Mientras tanto owner está
        incompleto: todo lo que pueda verlo se pospone también, detrás, así que el
        orden relativo se conserva. inert: job no ejecuta código de usuario."""
        oid = id(owner)
        if not inert:
            self._late_hooks.add(oid)
        self._late_objs[oid] = self._late_objs.get(oid, 0) + 1
        self._late.append((owner, job))

    def _settle(self) -> None:
        """Ejecuta lo pospuesto si ya no queda nada a medias."""
        if not self._dirty or self._open_windows or self._open_objs:
            return
        self._dirty = False
        while self._late:
            owner, job = self._late.popleft()
            job()
            oid = id(owner)
            left = self._late_objs[oid] - 1
            if left:
                self._late_objs[oid] = left
            else:
                del self._late_objs[oid]
        self._late_hooks.clear()

    def _defer(self, pending: _Pending, fixup: Callable[[Any], None]) -> None:
        """Programa fixup(valor) para cuando pending.ref_id se resuelva."""
        self._fixups.setdefault(pending.ref_id, []).append(fixup)

    def _defer_seq_slot(
        self, pending: _Pending, setter: Callable[[Any, int, Any], None],
        container: Any, index: int,
    ) -> None:
        def _fixup(val: Any) -> None:
            setter(container, index, val)

        self._defer(pending, _fixup)

    def _defer_dict_slot(
        self, pending: _Pending, container: Dict[Any, Any], key: Any
    ) -> None:
        def _fixup(val: Any) -> None:
            if container.get(key) is pending:
                container[key] = val

        self._defer(pending, _fixup)

    def _mark_obj_pending(self, obj: Any) -> None:
        oid = id(obj)
        self._pending_objs[oid] = self._pending_objs.get(oid, 0) + 1

    def _unmark_obj_pending(self, obj: Any) -> None:
        oid = id(obj)
        rem = self._pending_objs.get(oid, 0) - 1
        if rem <= 0:
            self._pending_objs.pop(oid, None)
        else:
            self._pending_objs[oid] = rem

    def _subgraph_children(self, node: Any) -> Iterable[Any]:
        """Hijos directos de node sin ejecutar código de usuario: métodos de los
        builtins sin enlazar y slots leídos por su descriptor (no por nombre, que
        una property de la subclase podría haber redefinido)."""
        node_type = type(node)
        if node_type in (list, tuple, deque, set, frozenset):
            return cast(Iterable[Any], node)
        if node_type is dict:
            return list(node.keys()) + list(node.values())
        if node_type in _LEAF_SUBGRAPH_TYPES or issubclass(node_type, (Enum, type)):
            return ()
        if _np is not None and node_type is _np.ndarray:
            return ()
        if _torch is not None and node_type is _torch.Tensor:
            return ()
        children: List[Any] = []
        if issubclass(node_type, dict):
            children.extend(dict.keys(node))
            children.extend(dict.values(node))
        else:
            for base in (list, tuple, deque, set, frozenset):
                if issubclass(node_type, base):
                    children.extend(base.__iter__(node))
                    break
        try:
            d = object.__getattribute__(node, '__dict__')
        except AttributeError:
            d = None
        if isinstance(d, dict):
            children.extend(dict.values(d))
        members = self._slot_cache.get(node_type)
        if members is None:
            members = tuple(
                desc for klass in node_type.__mro__ for desc in klass.__dict__.values()
                if type(desc) is MemberDescriptorType
            )
            self._slot_cache[node_type] = members
        for desc in members:
            try:
                children.append(desc.__get__(node, node_type))
            except AttributeError:
                pass
        return children

    def _scan(self, root: Any, *, hashes: bool = False) -> int:
        """Veredicto sobre ejecutar ya código de usuario que puede observar root.

        El recorrido es O(grafo alcanzable) y se repite por operación: los
        subgrafos completos y limpios se memorizan, y el resto se cobra de un
        presupuesto acumulado que, al agotarse, falla cerrado.
        hashes: quien llama hashea ya y no puede esperar (frozenset, Enum); un
        objeto con atributos sin asignar cuenta como pendiente."""
        if not self._dirty or type(root) in _LEAF_SUBGRAPH_TYPES or id(root) in self._clean:
            return _SCAN_CLEAN
        open_ids = set(self._open)
        verdict = _SCAN_CLEAN
        stack: List[Any] = [root]
        seen: Dict[int, Any] = {}
        while stack:
            cur = stack.pop()
            if type(cur) is _Pending:
                return _SCAN_PENDING
            cur_id = id(cur)
            if cur_id in seen or cur_id in self._clean or type(cur) in _LEAF_SUBGRAPH_TYPES:
                continue
            seen[cur_id] = cur
            if cur_id in self._pending_objs:
                if hashes:
                    return _SCAN_PENDING
                verdict = max(verdict, _SCAN_OPEN)
            if cur_id in self._late_objs:
                verdict = _SCAN_LATE
            elif cur_id in open_ids:
                verdict = max(verdict, _SCAN_OPEN)
            before = len(stack)
            stack.extend(self._subgraph_children(cur))
            # Un slot sin asignar no aporta hijo, pero leerlo cuesta lo mismo.
            self._scan_remaining -= (
                1 + len(stack) - before + len(self._slot_cache.get(type(cur), ()))
            )
            if self._scan_remaining < 0:
                raise MSCDecodeError(
                    f'Límite de rastreo de referencias pendientes excedido en '
                    f'{self._path_str()}: sube max_hash_work si el dato es confiable'
                )
        if verdict == _SCAN_CLEAN:
            self._clean.update(seen)
        return verdict

    def _reaches_pending(self, root: Any) -> bool:
        """Rastreo final, único y sin presupuesto, sobre el resultado."""
        stack: List[Any] = [root]
        seen: Set[int] = set()
        while stack:
            cur = stack.pop()
            if type(cur) is _Pending:
                return True
            if id(cur) not in seen:
                seen.add(id(cur))
                stack.extend(self._subgraph_children(cur))
        return False

    @staticmethod
    def _write_is_inert(cls: Type[Any], key: str, setter: Callable[..., None]) -> bool:
        """True si setter(obj, key, v) no puede ejecutar código de usuario: sin
        __setattr__ propio y sin data descriptor salvo el de un __slots__."""
        own_setattr: Any = getattr(cls, '__setattr__', None)
        if setter is not object.__setattr__ and own_setattr is not object.__setattr__:
            return False
        for klass in cls.__mro__:
            if key in klass.__dict__:
                desc = klass.__dict__[key]
                return (
                    type(desc) is MemberDescriptorType
                    or not hasattr(type(desc), '__set__')
                )
        return True

    def _assign_obj_attr(
        self,
        obj: Any,
        key: str,
        value: Any,
        setter: Callable[[Any, str, Any], None],
        *,
        inert: Optional[bool] = None,
        hooked: bool = False,
    ) -> None:
        """Asigna obj.key. Un _Pending nunca se asigna. Con sentinelas vivos, una
        escritura que ejecuta código de usuario se pospone si value o lo ya asignado
        en obj alcanzan algo a medias; desde ahí, todo lo posterior de obj va detrás,
        en su orden. Una escritura inerte guarda el contenedor, que sus fix-ups
        parchean en su sitio.
        hooked: otro atributo de obj sí ejecuta código, que vería este a través de
        self: si alcanza el sentinela se pospone solo este, y los demás de obj siguen
        en su sitio."""
        is_pending = type(value) is _Pending
        if not is_pending and not self._dirty:
            setter(obj, key, value)
            return
        if inert is None:
            inert = self._write_is_inert(type(obj), key, setter)
        if id(obj) not in self._late_hooks:
            if inert and is_pending:
                self._mark_obj_pending(obj)

                def _apply(val: Any) -> None:
                    self._unmark_obj_pending(obj)
                    setter(obj, key, val)

                self._defer(value, _apply)
                return
            if inert:
                if not hooked or self._scan(value) < _SCAN_PENDING:
                    setter(obj, key, value)
                    return
            elif not is_pending:
                visible = (value, *self._subgraph_children(obj))
                if self._scan(visible) < _SCAN_LATE:
                    setter(obj, key, value)
                    return
        box = [value]
        if is_pending:
            self._defer_seq_slot(value, list.__setitem__, box, 0)
        self._queue_late(obj, lambda: setter(obj, key, box[0]), inert=inert)

    def _put_late(
        self, owner: Any, put: Callable[[Any, Any], None], pair: List[Any]
    ) -> None:
        """Pospone la inserción de un par (o, en un set, de un item)."""
        def _job() -> None:
            k, v = pair
            self._check_hash_work(k)
            # k contiene al contenedor donde es clave y aún le quedan trabajos: un
            # hash de usuario sería provisional y nadie volvería a encontrarla.
            parts = k if type(k) in (tuple, frozenset) else (k,)
            if any(
                id(part) in self._late_objs and not _hash_is_inert(part) for part in parts
            ):
                raise MSCDecodeError(
                    "Una clave necesita su propio hash para construirse — ciclo irresoluble"
                )
            put(k, v)

        self._queue_late(owner, _job)

    def _keys_allow_insert(self, container: Any) -> bool:
        """True si insertar en container no puede llamar al __eq__ de una clave ya
        presente que alcance algo a medias."""
        exposed = [k for k in container if not _hash_is_inert(k)]
        return not exposed or self._scan(exposed) == _SCAN_CLEAN

    def _must_put_late(self, key: Any) -> bool:
        return not _hash_is_inert(key) and self._scan(key) != _SCAN_CLEAN

    def _reject_if_pending(self, value: Any, what: str) -> None:
        if type(value) is _Pending:
            raise MSCDecodeError(
                f"{what} referencia un contenedor en construcción en "
                f"{self._path_str()} — payload corrupto o forjado"
            )

    def _validate_obj_extra(self, extra: Any, class_path: str) -> Dict[str, Any]:
        if type(extra) is not dict:
            raise MSCDecodeError(
                f"Estado de objeto inválido en {class_path} en {self._path_str()}"
            )
        if id(extra) in self._late_objs:
            # Un dict de estado a medio llenar solo sale de claves no-str.
            raise MSCDecodeError(
                f"Clave de estado debe ser str en {class_path} en {self._path_str()}"
            )
        for k in extra:
            if type(k) is not str:
                raise MSCDecodeError(
                    f"Clave de estado debe ser str en {class_path} en {self._path_str()}"
                )
        return cast(Dict[str, Any], extra)

    def _apply_obj_extra(
        self, obj: Any, cls: Type[Any], extra: Any, class_path: str
    ) -> None:
        extra_dict = self._validate_obj_extra(extra, class_path)
        if not extra_dict:
            return
        slot_names = _collect_slot_names(cls)
        try:
            inst_dict = object.__getattribute__(obj, '__dict__')
            has_dict = True
        except AttributeError:
            inst_dict = None
            has_dict = False
        if not slot_names and has_dict and not self._dirty:
            inst_dict.update(extra_dict)
            return
        # Un __dict__ de una subclase de dict ejecutaría su __setitem__.
        dict_is_inert = type(inst_dict) is dict
        slot_set = set(slot_names)
        hooked = self._dirty and any(
            not self._write_is_inert(cls, k, setattr) if k in slot_set or not has_dict
            else not dict_is_inert
            for k in extra_dict
        )
        for k, v in extra_dict.items():
            if k in slot_set or not has_dict:
                self._assign_obj_attr(obj, k, v, setattr, hooked=hooked)
            else:
                self._assign_obj_attr(
                    obj, k, v,
                    lambda o, attr, val: object.__getattribute__(o, '__dict__').__setitem__(attr, val),
                    inert=dict_is_inert, hooked=hooked,
                )

    def assert_fully_resolved(self, result: Any) -> Any:
        """Rechaza payloads que dejaron refs sin resolver. Un payload
        legítimo siempre termina con todos los slots materializados; uno
        forjado puede dejar placeholders colgando (p. ej. una tupla que
        se referencia a sí misma sin ancestro que la resuelva)."""
        if (type(result) is _Pending or self._open_windows or self._fixups
                or self._late or self._pending_objs
                or (self._saw_pending and self._reaches_pending(result))):
            raise MSCDecodeError(
                "Payload con referencias sin resolver hacia contenedores "
                "nunca completados — corrupto o forjado."
            )
        return result

    def _decode_immutable_subclass(
        self, ref_id: int, cls: Type[Any], class_path: str
    ) -> Any:
        self.path.append(class_path.rsplit('.', 1)[-1])
        state = self.decode()
        self.path.pop()
        if type(state) is _Pending:
            raise MSCDecodeError(
                f"El estado de {class_path} referencia un contenedor "
                f"en construcción en {self._path_str()} — irresoluble"
            )
        if type(state) is not dict:
            raise MSCDecodeError(
                f"Estado de objeto inválido en {class_path} en {self._path_str()}"
            )

        if issubclass(cls, tuple):
            if set(state.keys()) != {'__tuple__', '__state__'}:
                raise MSCDecodeError(
                    f"Estado de subclase tuple inválido en {class_path} en {self._path_str()}"
                )
            items = state['__tuple__']
            extra = state['__state__']
            if type(items) is not list or len(items) > MAX_COLLECTION:
                raise MSCDecodeError(
                    f"Items de subclase tuple inválidos en {class_path} en {self._path_str()}"
                )
            self._validate_obj_extra(extra, class_path)
            fields = getattr(cls, '_fields', None)
            if fields is not None and len(items) != len(fields):
                raise MSCDecodeError(
                    f"Número de campos inválido para {class_path}: "
                    f"esperaba {len(fields)}, obtuvo {len(items)}"
                )
            pending_slots = [i for i, item in enumerate(items) if type(item) is _Pending]
            if not pending_slots:
                built = tuple.__new__(cls, items)
                self._apply_obj_extra(built, cls, extra, class_path)
                self._resolve_ref(ref_id, built)
                return built
            remaining = [len(pending_slots)]

            def _fill_tuple_slot(idx: int) -> Callable[[Any], None]:
                def _fixup(value: Any) -> None:
                    items[idx] = value
                    remaining[0] -= 1
                    if remaining[0] == 0:
                        final_obj = tuple.__new__(cls, items)
                        self._apply_obj_extra(final_obj, cls, extra, class_path)
                        self._resolve_ref(ref_id, final_obj)
                return _fixup

            for idx in pending_slots:
                self._defer(items[idx], _fill_tuple_slot(idx))
            return _Pending(ref_id)

        if issubclass(cls, frozenset):
            if set(state.keys()) != {'__items__', '__state__'}:
                raise MSCDecodeError(
                    f"Estado de subclase frozenset inválido en {class_path} en {self._path_str()}"
                )
            items = state['__items__']
            extra = state['__state__']
            if type(items) is not list or len(items) > MAX_COLLECTION:
                raise MSCDecodeError(
                    f"Items de subclase frozenset inválidos en {class_path} en {self._path_str()}"
                )
            self._validate_obj_extra(extra, class_path)
            self._check_frozenset_items(items)
            built_fs = frozenset.__new__(cls, items)
            self._apply_obj_extra(built_fs, cls, extra, class_path)
            self._resolve_ref(ref_id, built_fs)
            return built_fs

        for base_cls in (int, float, complex, str, bytes):
            if issubclass(cls, base_cls):
                if set(state.keys()) != {'__value__', '__state__'}:
                    raise MSCDecodeError(
                        f"Estado de subclase {base_cls.__name__} inválido en "
                        f"{class_path} en {self._path_str()}"
                    )
                val = state['__value__']
                extra = state['__state__']
                if type(val) is not base_cls:
                    raise MSCDecodeError(
                        f"Valor de subclase {base_cls.__name__} inválido en "
                        f"{class_path} en {self._path_str()}"
                    )
                self._validate_obj_extra(extra, class_path)
                built_prim = cast(Any, base_cls).__new__(cls, val)
                self._apply_obj_extra(built_prim, cls, extra, class_path)
                self._resolve_ref(ref_id, built_prim)
                return built_prim

        raise MSCDecodeError(f"Subclase inmutable no soportada: {class_path}")

    def _check_frozenset_items(self, items: List[Any]) -> None:
        """Un frozenset se hashea al construirse: no puede esperar en _late."""
        for item in items:
            if type(item) is _Pending:
                raise MSCDecodeError(
                    f"frozenset referencia un contenedor en construcción en "
                    f"{self._path_str()} — payload corrupto o forjado"
                )
            self._check_hash_work(item)
        if self._dirty:
            exposed = [item for item in items if not _hash_is_inert(item)]
            if self._scan(exposed, hashes=True) >= _SCAN_LATE:
                raise MSCDecodeError(
                    f"frozenset referencia un contenedor en construcción en "
                    f"{self._path_str()} — payload corrupto o forjado"
                )

    def _check_dict_subclass_items(self, items: List[Any], class_path: str) -> bool:
        """Valida los pares; True si deben insertarse desde _late."""
        late = False
        for pair in items:
            if type(pair) is _Pending:
                late = True  # par-tupla en construcción: lo parchea su fix-up
                continue
            if type(pair) not in (tuple, list) or len(pair) != 2:
                raise MSCDecodeError(
                    f"Par inválido en subclase dict {class_path} en {self._path_str()}"
                )
            k, v = pair
            # El encoder emite pares-tupla: un sentinela dentro de un par ya
            # materializado solo sale de un par-lista forjado.
            if type(v) is _Pending:
                raise MSCDecodeError(
                    f"valor de subclase dict {class_path} referencia un contenedor "
                    f"en construcción en {self._path_str()} — payload corrupto o forjado"
                )
            self._reject_if_pending(k, "clave de dict")
            if self._dirty and not late and self._must_put_late(k):
                late = True
        return late

    def _populate_dict_subclass(
        self,
        obj: Any,
        is_ordered: bool,
        items: List[Any],
        class_path: str,
    ) -> None:
        base_put: Any = OrderedDict.__setitem__ if is_ordered else dict.__setitem__

        def put(k: Any, v: Any) -> None:
            base_put(obj, k, v)

        if not self._check_dict_subclass_items(items, class_path):
            for k, v in items:
                self._check_hash_work(k)
                put(k, v)
            return

        for pair in items:
            if type(pair) is _Pending:
                box: List[Any] = [None, None]

                def _fill(val: Any, target: List[Any] = box) -> None:
                    if type(val) not in (tuple, list) or len(val) != 2:
                        raise MSCDecodeError(f"Par inválido en subclase dict {class_path}")
                    target[:] = val

                self._defer(pair, _fill)
                self._put_late(obj, put, box)
            else:
                self._put_late(obj, put, list(pair))

    def _decode_mutable_subclass(
        self, ref_id: int, cls: Type[Any], class_path: str
    ) -> Any:
        obj: Any
        if issubclass(cls, OrderedDict):
            obj = OrderedDict.__new__(cls)
        elif issubclass(cls, defaultdict):
            obj = defaultdict.__new__(cls)
        elif issubclass(cls, dict):
            obj = dict.__new__(cls)
        elif issubclass(cls, list):
            obj = list.__new__(cls)
        elif issubclass(cls, set):
            obj = set.__new__(cls)
        elif issubclass(cls, deque):
            obj = deque.__new__(cls)
        elif issubclass(cls, bytearray):
            obj = bytearray.__new__(cls)
        else:
            raise MSCDecodeError(f"Subclase mutable no soportada: {class_path}")

        self._resolve_ref(ref_id, obj)
        self._open.append(id(obj))
        self._open_objs += 1
        self.path.append(class_path.rsplit('.', 1)[-1])
        state = self.decode()
        self.path.pop()
        if type(state) is _Pending:
            raise MSCDecodeError(
                f"El estado de {class_path} referencia un contenedor "
                f"en construcción en {self._path_str()} — irresoluble"
            )
        if type(state) is not dict:
            raise MSCDecodeError(
                f"Estado de objeto inválido en {class_path} en {self._path_str()}"
            )

        if issubclass(cls, dict):
            if issubclass(cls, defaultdict):
                if set(state.keys()) != {'__items__', '__default_factory__', '__state__'}:
                    raise MSCDecodeError(
                        f"Estado de defaultdict inválido en {class_path} en {self._path_str()}"
                    )
                df_key = state['__default_factory__']
                if df_key is None:
                    obj.default_factory = None
                elif type(df_key) is str:
                    df_fn = _SAFE_DEFAULT_FACTORIES.get(df_key)
                    if df_fn is None:
                        df_cls = (
                            self.registry.resolve(df_key)
                            if self.strict
                            else self.registry.get(df_key)
                        )
                        if df_cls is None or not isinstance(df_cls, type):
                            raise MSCSecurityError(
                                f"default_factory no registrada: {df_key!r}"
                            )
                        df_fn = df_cls
                    obj.default_factory = df_fn
                else:
                    raise MSCDecodeError(
                        f"__default_factory__ inválido en {class_path} en {self._path_str()}"
                    )
            else:
                if set(state.keys()) != {'__items__', '__state__'}:
                    raise MSCDecodeError(
                        f"Estado de subclase dict inválido en {class_path} en {self._path_str()}"
                    )
            items = state['__items__']
            extra = state['__state__']
            if type(items) is not list or len(items) > MAX_COLLECTION:
                raise MSCDecodeError(
                    f"Items de subclase dict inválidos en {class_path} en {self._path_str()}"
                )
            self._validate_obj_extra(extra, class_path)
            is_ordered = issubclass(cls, OrderedDict)
            self._populate_dict_subclass(obj, is_ordered, items, class_path)
            self._apply_obj_extra(obj, cls, extra, class_path)
            return obj

        if issubclass(cls, list):
            if set(state.keys()) != {'__items__', '__state__'}:
                raise MSCDecodeError(
                    f"Estado de subclase list inválido en {class_path} en {self._path_str()}"
                )
            items = state['__items__']
            extra = state['__state__']
            if type(items) is not list or len(items) > MAX_COLLECTION:
                raise MSCDecodeError(
                    f"Items de subclase list inválidos en {class_path} en {self._path_str()}"
                )
            self._validate_obj_extra(extra, class_path)
            list.extend(obj, items)
            if self._open_windows:
                for i, item in enumerate(items):
                    if type(item) is _Pending:
                        self._defer_seq_slot(item, list.__setitem__, obj, i)
            self._apply_obj_extra(obj, cls, extra, class_path)
            return obj

        if issubclass(cls, deque):
            if set(state.keys()) != {'__items__', '__maxlen__', '__state__'}:
                raise MSCDecodeError(
                    f"Estado de subclase deque inválido en {class_path} en {self._path_str()}"
                )
            items = state['__items__']
            maxlen = state['__maxlen__']
            extra = state['__state__']
            if type(items) is not list or len(items) > MAX_COLLECTION:
                raise MSCDecodeError(
                    f"Items de subclase deque inválidos en {class_path} en {self._path_str()}"
                )
            if maxlen is not None and (type(maxlen) is not int or maxlen < 0):
                raise MSCDecodeError(
                    f"maxlen inválido en {class_path} en {self._path_str()}"
                )
            if maxlen is not None and len(items) > maxlen:
                raise MSCDecodeError(
                    f"Deque count ({len(items):,}) excede maxlen ({maxlen:,}) en {self._path_str()}"
                )
            self._validate_obj_extra(extra, class_path)
            deque.__init__(obj, (), maxlen)
            deque.extend(obj, items)
            if self._open_windows:
                for i, item in enumerate(items):
                    if type(item) is _Pending:
                        self._defer_seq_slot(item, deque.__setitem__, obj, i)
            self._apply_obj_extra(obj, cls, extra, class_path)
            return obj

        if issubclass(cls, set):
            if set(state.keys()) != {'__items__', '__state__'}:
                raise MSCDecodeError(
                    f"Estado de subclase set inválido en {class_path} en {self._path_str()}"
                )
            items = state['__items__']
            extra = state['__state__']
            if type(items) is not list or len(items) > MAX_COLLECTION:
                raise MSCDecodeError(
                    f"Items de subclase set inválidos en {class_path} en {self._path_str()}"
                )
            self._validate_obj_extra(extra, class_path)
            for item in items:
                self._reject_if_pending(item, "set")
            set_late = self._dirty and any(self._must_put_late(item) for item in items)
            for item in items:
                if set_late:
                    self._put_late(obj, lambda k, _v: set.add(obj, k), [item, None])
                else:
                    self._check_hash_work(item)
                    set.add(obj, item)
            self._apply_obj_extra(obj, cls, extra, class_path)
            return obj

        if set(state.keys()) != {'__bytes__', '__state__'}:
            raise MSCDecodeError(
                f"Estado de subclase bytearray inválido en {class_path} en {self._path_str()}"
            )
        raw_bytes = state['__bytes__']
        extra = state['__state__']
        if type(raw_bytes) is not bytes or len(raw_bytes) > MAX_STRING:
            raise MSCDecodeError(
                f"Bytes de subclase bytearray inválidos en {class_path} en {self._path_str()}"
            )
        self._validate_obj_extra(extra, class_path)
        bytearray.extend(obj, raw_bytes)
        self._apply_obj_extra(obj, cls, extra, class_path)
        return obj

    def _decode_obj(self) -> Any:
        # Reserva el slot ANTES de decodificar hijos (mismo orden que
        # el encoder).
        ref_id = self._reserve_ref()

        class_path = self._decode_str(MAX_CLASS_PATH)

        cls = self.registry.resolve(class_path) if self.strict else self.registry.get(class_path)

        if cls is None:
            # strict=False + clase no registrada: dict fallback. Se
            # publica ANTES de decodificar el estado para que los
            # ciclos hacia el objeto resuelvan contra el fallback.
            fallback: Dict[str, Any] = {'__class__': class_path, '__state__': None}
            self._resolve_ref(ref_id, fallback)
            self._open.append(id(fallback))
            self.path.append(class_path.rsplit('.', 1)[-1])
            state = self.decode()
            self.path.pop()
            self._assign_obj_attr(
                fallback, '__state__', state,
                lambda o, attr, val: o.__setitem__(attr, val),
                inert=True,
            )
            return fallback

        # Gemelo del control de _ENUM: un Enum con mixin (IntEnum, str+Enum, Flag)
        # reconstruido con int.__new__/str.__new__ sería un miembro inexistente
        # con el nombre y valor que elija el payload. El encoder usa _ENUM siempre.
        if issubclass(cls, Enum):
            raise MSCSecurityError(
                f"Tag OBJ referencia clase Enum: {class_path!r}. "
                f"Posible confusión de tipos."
            )

        generated_state = _generated_dataclass_state(cls)
        has_custom_setstate = not generated_state and _has_state_hook(cls, '__setstate__')

        if not has_custom_setstate and not dataclasses.is_dataclass(cls):
            if issubclass(cls, (tuple, frozenset, int, float, complex, str, bytes)):
                return self._decode_immutable_subclass(ref_id, cls, class_path)
            if issubclass(cls, (dict, list, set, deque, bytearray)):
                return self._decode_mutable_subclass(ref_id, cls, class_path)

        # La instancia se crea y publica ANTES de decodificar el
        # estado: los _REF del estado hacia el objeto reciben la
        # instancia real (identidad primero, estado después — misma
        # semántica que pickle en grafos cíclicos).
        obj = cast(Any, cls).__new__(cls)
        self._resolve_ref(ref_id, obj)
        self._open.append(id(obj))
        self._open_objs += 1
        self.path.append(class_path.rsplit('.', 1)[-1])
        state = self.decode()
        self.path.pop()

        if type(state) is _Pending:
            raise MSCDecodeError(
                f"El estado de {class_path} referencia un contenedor "
                f"en construcción en {self._path_str()} — irresoluble"
            )
        if has_custom_setstate:
            verdict = self._scan(state)
            if verdict == _SCAN_PENDING:
                raise MSCDecodeError(
                    f"El estado de {class_path} contiene referencias a "
                    f"una tupla en construcción y la clase define "
                    f"__setstate__: los huecos no pueden parchearse a "
                    f"través de él. Rompe el ciclo por un contenedor "
                    f"mutable o elimina __setstate__."
                )
            if verdict == _SCAN_LATE:
                self._queue_late(obj, lambda: obj.__setstate__(state))
            else:
                obj.__setstate__(state)
        elif dataclasses.is_dataclass(cls):
            fields = [f.name for f in dataclasses.fields(cls)]
            if generated_state and type(state) in (list, tuple):
                if len(state) != len(fields):
                    raise MSCDecodeError('Estado legacy de dataclass tiene longitud inválida')
                state = dict(zip(fields, state))
            if type(state) is not dict:
                raise MSCDecodeError(
                    f"Estado de dataclass inválido en {class_path} en {self._path_str()}"
                )
            if id(state) in self._late_objs:
                raise MSCDecodeError(
                    f"Estado de dataclass inválido en {class_path} en {self._path_str()}"
                )
            field_names = set(fields).union(_collect_slot_names(cls))
            hooked = self._dirty and any(
                not self._write_is_inert(cls, k, object.__setattr__) for k in state
            )
            for k, v in state.items():
                if type(k) is not str or k not in field_names:
                    raise MSCDecodeError(
                        f"Clave de estado no es un field ni slot de la dataclass "
                        f"{class_path} en {self._path_str()} — payload "
                        f"manipulado"
                    )
                self._assign_obj_attr(obj, k, v, object.__setattr__, hooked=hooked)
        else:
            self._apply_obj_extra(obj, cls, state, class_path)
        return obj

    def _decode(self) -> Any:
        tag = self._read(1)

        if tag == _NONE:
            return None

        if tag == _BOOL:
            return self._read(1) == b'\x01'

        if tag == _INT:
            n = int(struct.unpack('<H', self._read(2))[0])
            if n > MAX_INT_BYTES:
                raise MSCDecodeError(
                    f"Entero demasiado grande: {n:,} bytes "
                    f"(límite: {MAX_INT_BYTES:,}) en {self._path_str()}"
                )
            return int.from_bytes(self._read(n), 'little', signed=True)

        if tag == _FLOAT:
            return struct.unpack('<d', self._read(8))[0]

        if tag == _COMPLEX:
            r, i = struct.unpack('<dd', self._read(16))
            return complex(r, i)

        if tag == _REF:
            ref_id = int(struct.unpack('<I', self._read(4))[0])
            if ref_id not in self.refs:
                raise MSCDecodeError(
                    f"Referencia inválida: {ref_id} en {self._path_str()}"
                )
            val = self.refs[ref_id]
            if val is _PENDING_SLOT:
                self._saw_pending = True
                self._dirty = True
                return _Pending(ref_id)
            return val

        if tag == _STR:
            n = self._read_length(MAX_STRING)
            s = self._read(n).decode('utf-8')
            return self._store_ref(s)

        if tag == _BYTES:
            n = self._read_length(MAX_STRING)
            b = self._read(n)
            return self._store_ref(b)

        if tag == _BYTEARRAY:
            n = self._read_length(MAX_STRING)
            ba = bytearray(self._read(n))
            return self._store_ref(ba)

        if tag == _UUID:
            raw = self._read(16)
            return UUID(bytes=raw)

        if tag == _PATH:
            n = self._read_length(MAX_STRING)
            s = self._read(n).decode('utf-8')
            if '\x00' in s:
                raise MSCSecurityError(
                    "Path contiene null bytes — posible ataque de inyección"
                )
            return Path(s)

        if tag == _DATETIME:
            n = int(struct.unpack('<H', self._read(2))[0])
            s = self._read(n).decode('utf-8')
            iso_str, fold_val, tz_key = _parse_temporal_meta(s)
            dt = datetime.fromisoformat(iso_str)
            if tz_key is not None:
                try:
                    zi: Optional[ZoneInfo] = ZoneInfo(tz_key)
                except ZoneInfoNotFoundError:
                    zi = None
                if zi is not None:
                    dt = dt.replace(tzinfo=zi)
            if fold_val is not None:
                dt = dt.replace(fold=fold_val)
            return dt

        if tag == _DATE:
            y, m, d = struct.unpack('<HBB', self._read(4))
            return date(y, m, d)

        if tag == _TIME:
            n = int(struct.unpack('<H', self._read(2))[0])
            s = self._read(n).decode('utf-8')
            iso_str, fold_val, tz_key = _parse_temporal_meta(s)
            t_val = time.fromisoformat(iso_str)
            if tz_key is not None:
                try:
                    zi_t: Optional[ZoneInfo] = ZoneInfo(tz_key)
                except ZoneInfoNotFoundError:
                    zi_t = None
                if zi_t is not None:
                    t_val = t_val.replace(tzinfo=zi_t)
            if fold_val is not None:
                t_val = t_val.replace(fold=fold_val)
            return t_val

        if tag == _TIMEDELTA2:
            days, secs, us = struct.unpack('<iiI', self._read(12))
            return timedelta(days=days, seconds=secs, microseconds=us)

        if tag == _TIMEDELTA:
            raw12 = self._read(12)
            days_21, secs_21, us_21 = struct.unpack('<iiI', raw12)
            if 0 <= secs_21 < 86400 and us_21 < 1_000_000:
                return timedelta(days=days_21, seconds=secs_21, microseconds=us_21)
            _days_20, total_20 = struct.unpack('<id', raw12)
            return timedelta(seconds=total_20)

        if tag == _DECIMAL:
            n = int(struct.unpack('<H', self._read(2))[0])
            s = self._read(n).decode('utf-8')
            return Decimal(s)

        if tag == _ENUM:
            class_path = self._decode_str(MAX_CLASS_PATH)
            self.path.append(f'Enum({class_path})')
            value = self.decode()
            self.path.pop()
            if type(value) is _Pending or self._scan(value, hashes=True) >= _SCAN_LATE:
                raise MSCDecodeError(
                    f"Enum value referencia un contenedor en construcción "
                    f"en {self._path_str()} — payload corrupto o forjado"
                )
            cls = self.registry.resolve(class_path) if self.strict else self.registry.get(class_path)
            if cls is not None:
                if not (isinstance(cls, type) and issubclass(cls, Enum)):
                    raise MSCSecurityError(
                        f"Tag ENUM referencia clase no-Enum: {class_path!r}. "
                        f"Posible confusión de tipos."
                    )
                return self._resolve_enum(cls, value)
            return {'__enum__': class_path, '__value__': value}

        if tag == _LIST:
            n = self._read_length()
            res_list: List[Any] = []
            self._store_ref(res_list)
            self._open.append(id(res_list))
            for i in range(n):
                self.path.append(f'[{i}]')
                item = self.decode()
                self.path.pop()
                res_list.append(item)
                if type(item) is _Pending:
                    self._defer_seq_slot(item, list.__setitem__, res_list, i)
            self._open.pop()
            return res_list

        if tag == _TUPLE:
            n = self._read_length()
            ref_id = self._reserve_ref()
            items: List[Any] = []
            has_pending = False
            for i in range(n):
                self.path.append(f'({i})')
                item = self.decode()
                self.path.pop()
                items.append(item)
                if type(item) is _Pending:
                    has_pending = True
            if not has_pending:
                tup_val = tuple(items)
                self._resolve_ref(ref_id, tup_val)
                return tup_val
            pending_slots = [i for i, item in enumerate(items)
                             if type(item) is _Pending]
            remaining = [len(pending_slots)]

            def _fill_slot(idx: int) -> Callable[[Any], None]:
                def _fixup(value: Any) -> None:
                    items[idx] = value
                    remaining[0] -= 1
                    if remaining[0] == 0:
                        self._resolve_ref(ref_id, tuple(items))
                return _fixup

            for idx in pending_slots:
                self._defer(items[idx], _fill_slot(idx))
            return _Pending(ref_id)

        if tag == _FROZENSET:
            n = self._read_length()
            ref_id = self._reserve_ref()
            fs_items = [self.decode() for _ in range(n)]
            self._check_frozenset_items(fs_items)
            res_fset = frozenset(fs_items)
            self._resolve_ref(ref_id, res_fset)
            return res_fset

        if tag == _SET:
            n = self._read_length()
            res_set: Set[Any] = set()
            self._store_ref(res_set)
            self._open.append(id(res_set))
            set_ok: Optional[bool] = None
            for _ in range(n):
                item = self.decode()
                self._reject_if_pending(item, "set")
                if self._dirty:
                    if set_ok is None:
                        set_ok = self._keys_allow_insert(res_set)
                    if (not set_ok or id(res_set) in self._late_objs
                            or self._must_put_late(item)):
                        self._put_late(res_set, lambda k, _v: res_set.add(k), [item, None])
                        continue
                self._check_hash_work(item)
                res_set.add(item)
            self._open.pop()
            return res_set

        if tag == _DICT:
            n = self._read_length()
            res_dict: Dict[Any, Any] = {}
            self._store_ref(res_dict)
            self._open.append(id(res_dict))
            dict_ok: Optional[bool] = None
            for i in range(n):
                k = self.decode()
                self._reject_if_pending(k, "clave de dict")
                self.path.append(f'[item {i}]')
                v = self.decode()
                self.path.pop()
                if self._dirty:
                    if dict_ok is None:
                        dict_ok = self._keys_allow_insert(res_dict)
                    # Pospuesto un par, los siguientes van detrás: orden del dict.
                    if (not dict_ok or id(res_dict) in self._late_objs
                            or self._must_put_late(k)):
                        pair = [k, v]
                        if type(v) is _Pending:
                            self._defer_seq_slot(v, list.__setitem__, pair, 1)
                        self._put_late(res_dict, res_dict.__setitem__, pair)
                        continue
                self._set_dict_item(res_dict, k, v)
                if type(v) is _Pending:
                    self._defer_dict_slot(v, res_dict, k)
            self._open.pop()
            return res_dict

        if tag == _NDARRAY:
            # Los metadatos se validan sin numpy: los mismos rechazos con o sin él.
            meta = self._decode_str(MAX_STRING)
            if meta.count('|') != 1:
                raise MSCDecodeError(f"Metadata de ndarray inválida en {self._path_str()}")
            dtype_str, shape_str = meta.split('|')
            if not _is_safe_dtype(dtype_str):
                raise MSCSecurityError(
                    f"numpy dtype no permitido en deserialización: {dtype_str!r}"
                )
            shape = self._parse_shape(shape_str)
            if _np is None:
                raise MSCDecodeError("numpy requerido para deserializar arrays")
            n = self._read_length(MAX_SIZE)
            raw = self._read(n)
            arr = _np.frombuffer(raw, dtype=_np.dtype(dtype_str)).copy().reshape(shape)
            return self._store_ref(arr)

        if tag == _TENSOR:
            meta = self._decode_str(MAX_STRING)
            n_pipes = meta.count('|')
            if n_pipes not in (1, 2):
                raise MSCDecodeError(f"Metadata de tensor inválida en {self._path_str()}")
            parts = meta.split('|')
            dtype_str, shape_str = parts[0], parts[1]
            if len(parts) == 3:
                if parts[2] not in ('0', '1'):
                    raise MSCDecodeError(f"Flag requires_grad inválido en tensor en {self._path_str()}")
                requires_grad = parts[2] == '1'
            else:
                requires_grad = False
            if dtype_str != 'bfloat16' and not _is_safe_dtype(dtype_str):
                raise MSCSecurityError(
                    f"tensor dtype no permitido: {dtype_str!r}"
                )
            shape = self._parse_shape(shape_str)
            if _torch is None or _np is None:
                raise MSCDecodeError("torch y numpy requeridos para deserializar tensores")
            n = self._read_length(MAX_SIZE)
            raw = self._read(n)
            tensor_val: Any
            if dtype_str == 'bfloat16':
                arr = _np.frombuffer(raw, dtype=_np.dtype('<i2')).astype(_np.int16, copy=True).reshape(shape)
                tensor_val = _torch.from_numpy(arr).view(_torch.bfloat16)
            else:
                arr = _np.frombuffer(raw, dtype=_np.dtype(dtype_str)).copy().reshape(shape)
                tensor_val = _torch.from_numpy(arr)
            if requires_grad:
                tensor_val = tensor_val.requires_grad_(True)
            return self._store_ref(tensor_val)

        if tag == _DEQUE:
            maxlen_raw = int(struct.unpack('<i', self._read(4))[0])
            if maxlen_raw < -1:
                raise MSCDecodeError(
                    f"maxlen inválido para deque: {maxlen_raw} en {self._path_str()}"
                )
            maxlen = None if maxlen_raw == -1 else maxlen_raw
            n = self._read_length()
            if maxlen is not None and n > maxlen:
                raise MSCDecodeError(
                    f"Deque count ({n:,}) excede maxlen ({maxlen:,}) "
                    f"en {self._path_str()} — posible payload adversarial"
                )
            res_deque: deque[Any] = deque(maxlen=maxlen)
            self._store_ref(res_deque)
            self._open.append(id(res_deque))
            for i in range(n):
                self.path.append(f'[{i}]')
                item = self.decode()
                self.path.pop()
                res_deque.append(item)
                if type(item) is _Pending:
                    self._defer_seq_slot(item, deque.__setitem__, res_deque, i)
            self._open.pop()
            return res_deque

        if tag == _OBJ:
            outer, outer_objs = len(self._open), self._open_objs
            res_obj = self._decode_obj()
            del self._open[outer:]
            if self._open_objs != outer_objs:
                self._open_objs = outer_objs
                self._settle()
            return res_obj

        raise MSCDecodeError(
            f"Tag desconocido: {tag!r} en {self._path_str()}"
        )

    def _decode_str(self, max_len: int = MAX_STRING) -> str:
        """Decode string sin afectar ref counter (para metadata interna)."""
        tag = self._read(1)
        if tag != _STR:
            raise MSCDecodeError(
                f"Esperaba STR tag, obtuvo {tag!r} en {self._path_str()}"
            )
        n = self._read_length(max_len)
        return self._read(n).decode('utf-8')


# ──────────────────────── PUBLIC API ──────────────────────────────

_STREAM_CHUNK_SIZE = 65536


def _encode_flags(with_crc: bool, hmac_key: Optional[bytes]) -> int:
    if with_crc and hmac_key is not None:
        raise MSCEncodeError(
            "with_crc y hmac_key son mutuamente exclusivos. "
            "HMAC ya incluye protección de integridad."
        )
    flags = 0x00
    if with_crc:
        flags |= 0x01
    if hmac_key is not None:
        flags |= 0x02
    return flags


class _StreamingEncodeWriter:
    """Escritor incremental con buffer acotado y cálculo al vuelo de CRC32/HMAC."""

    __slots__ = ('_sink', '_with_crc', '_crc', '_mac', '_buf')

    def __init__(
        self,
        sink: _BinaryWriter,
        *,
        with_crc: bool = False,
        hmac_key: Optional[bytes] = None,
    ) -> None:
        self._sink = sink
        self._with_crc = with_crc
        self._crc = 0
        self._mac: Optional[hmac.HMAC] = (
            hmac.new(hmac_key, None, hashlib.sha256)
            if hmac_key is not None
            else None
        )
        self._buf = bytearray()

    def _emit_bytes(self, data: bytes) -> None:
        if type(data) is not bytes:
            data = bytes(data)
        if self._with_crc:
            self._crc = zlib.crc32(data, self._crc) & 0xFFFFFFFF
        elif self._mac is not None:
            self._mac.update(data)
        self._sink.write(data)

    def write(self, data: bytes, /) -> int:
        n = len(data)
        if n >= _STREAM_CHUNK_SIZE:
            if self._buf:
                self._emit_bytes(bytes(self._buf))
                self._buf.clear()
            self._emit_bytes(data)
            return n
        self._buf.extend(data)
        if len(self._buf) >= _STREAM_CHUNK_SIZE:
            self._emit_bytes(bytes(self._buf))
            self._buf.clear()
        return n

    def finalize(self) -> None:
        if self._buf:
            self._emit_bytes(bytes(self._buf))
            self._buf.clear()
        if self._with_crc:
            self._sink.write(struct.pack('<I', self._crc))
        elif self._mac is not None:
            self._sink.write(self._mac.digest())


def dumps(obj: Any, *, with_crc: bool = False,
          hmac_key: Optional[bytes] = None,
          max_depth: Optional[int] = None,
          registry: Optional[Registry] = None) -> bytes:
    """
    Serializa obj a bytes.

    with_crc: añade CRC32 para detectar corrupción accidental.
    hmac_key: si se proporciona, añade HMAC-SHA256 para autenticación
              criptográfica. Verificado en loads() con la misma clave.
              Mutuamente exclusivo con with_crc (HMAC es estrictamente
              superior).
    max_depth: profundidad máxima de anidamiento (default MAX_DEPTH). Este
               parámetro es el knob soportado; reasignar mscs.MAX_DEPTH no
               tiene efecto.
    registry: registro aislado opcional (default registro global).
    """
    reg = _validate_registry(registry)
    hmac_key = _validate_hmac_key(hmac_key)
    _validate_limit(max_depth, MAX_DEPTH, 'max_depth')
    flags = _encode_flags(with_crc, hmac_key)
    buf = io.BytesIO()
    buf.write(MAGIC + VERSION)
    buf.write(struct.pack('B', flags))
    enc = _Encoder(buf, max_depth=max_depth, registry=reg)
    enc.encode(obj)
    trailer: Optional[bytes] = None
    if with_crc or hmac_key is not None:
        with buf.getbuffer() as view:
            if with_crc:
                crc = zlib.crc32(view) & 0xFFFFFFFF
                trailer = struct.pack('<I', crc)
            elif hmac_key is not None:
                trailer = hmac.new(hmac_key, view, hashlib.sha256).digest()
    if trailer is not None:
        buf.write(trailer)
    return buf.getvalue()


def loads(data: bytes, *, strict: bool = True,
          hmac_key: Optional[bytes] = None,
          max_size: Optional[int] = None,
          max_depth: Optional[int] = None,
          max_hash_work: Optional[int] = None,
          registry: Optional[Registry] = None) -> Any:
    """
    Deserializa bytes a objeto.

    strict=True: solo reconstruye clases registradas (lanza MSCSecurityError).
    strict=False: clases no registradas retornan dict fallback.
    hmac_key: si se proporciona, verifica HMAC-SHA256 antes de deserializar.
              Lanza MSCSecurityError si la firma no coincide.
    max_size: tope del blob TOTAL (default MAX_SIZE). Acota la suma de todos
              los campos, no solo cada campo individual; el blob se rechaza
              antes de decodificar si lo excede. Ajústalo bajo para entrada
              no confiable (el pico de memoria es un múltiplo por el overhead
              de objetos Python).
    max_depth: profundidad máxima de anidamiento (default MAX_DEPTH).
    max_hash_work: presupuesto acumulado de hash (default MAX_HASH_WORK).
                   Cuenta nodos expandidos de tuples/frozensets y un nodo
                   por clave/item escalar. También acota el rastreo de
                   referencias en grafos con ciclos por tupla. No limita
                   métodos de clases registradas ni el coste de colisiones
                   de hash.
    registry: registro aislado opcional (default registro global).

    max_size y max_depth son los knobs soportados; reasignar mscs.MAX_SIZE /
    mscs.MAX_DEPTH no tiene efecto (son nombres re-exportados, no los globals
    que lee _core).
    """
    reg = _validate_registry(registry)
    hmac_key = _validate_hmac_key(hmac_key)
    size_limit = _validate_limit(max_size, MAX_SIZE, 'max_size')
    _validate_limit(max_depth, MAX_DEPTH, 'max_depth')
    _validate_limit(max_hash_work, MAX_HASH_WORK, 'max_hash_work')
    if len(data) < 6:
        raise MSCDecodeError("Datos demasiado cortos para ser MSC Serial")
    # Tope total ANTES del dispatch de versión: acota v1 y v2 por igual y
    # rechaza el payload entero (muchos campos individualmente válidos cuya
    # suma excede el límite) sin construir estructuras encima.
    if len(data) > size_limit:
        raise MSCDecodeError(
            f"Payload excede el tamaño máximo: {len(data):,} > {size_limit:,} bytes. "
            f"Sube max_size si el dato es confiable."
        )
    if data[:4] != MAGIC:
        raise MSCDecodeError(f"Magic bytes inválidos: {data[:4]!r}")
    ver = data[4:5]

    if ver == b'\x01':
        # Retrocompatibilidad con v1.0 (sin flags, sin integridad in-band).
        # El formato v1 no puede transportar HMAC: si el llamante exige
        # autenticación, un payload v1 nunca la satisface. Rechazarlo
        # (fail-closed) cierra el downgrade de un v2 firmado a un v1 sin
        # firma, que de otro modo evade por completo la verificación HMAC.
        if hmac_key is not None:
            raise MSCSecurityError(
                "Se proporcionó hmac_key pero el payload es v1 (sin soporte HMAC). "
                "Posible ataque de downgrade."
            )
        buf = io.BytesIO(data)
        buf.seek(5)
        # Respeta el strict del llamante: forzar strict=False sería otro
        # downgrade silencioso de la política de seguridad solicitada.
        dec = _Decoder(
            buf,
            strict=strict,
            max_depth=max_depth,
            max_hash_work=max_hash_work,
            registry=reg,
        )
        result = dec.assert_fully_resolved(dec.decode())
        # Trailing bytes: mismo control que la rama v2 (paridad de versión).
        # v1 no tiene CRC/HMAC in-band, así que el payload real acaba en
        # len(data); cualquier byte de más es corrupción o smuggling.
        if buf.tell() != len(data):
            raise MSCDecodeError(
                f"Trailing bytes: se consumieron {buf.tell()} de "
                f"{len(data)} bytes. Payload posiblemente corrupto o "
                f"manipulado."
            )
        return result

    if ver != VERSION:
        raise MSCDecodeError(f"Versión no soportada: {ver!r}")

    flags = data[5]
    if flags & ~0x03:
        raise MSCDecodeError(f"Flags v2 reservados no soportados: {flags:#04x}")
    if (flags & 0x03) == 0x03:
        raise MSCDecodeError("Combinación de flags CRC y HMAC (0x03) no permitida")
    has_crc = bool(flags & 0x01)
    has_hmac = bool(flags & 0x02)

    # ── Determinar dónde termina el payload real ──
    decode_data = data
    if has_hmac:
        if len(data) < 6 + _HMAC_DIGEST_SIZE:
            raise MSCDecodeError("Datos truncados: falta HMAC")
        stored_mac = data[-_HMAC_DIGEST_SIZE:]
        payload_for_mac = data[:-_HMAC_DIGEST_SIZE]
        if hmac_key is None:
            raise MSCSecurityError(
                "Payload firmado con HMAC pero no se proporcionó hmac_key"
            )
        computed_mac = hmac.new(hmac_key, payload_for_mac, hashlib.sha256).digest()
        if not hmac.compare_digest(stored_mac, computed_mac):
            raise MSCSecurityError("HMAC-SHA256 no coincide: payload manipulado o clave incorrecta")
        decode_data = payload_for_mac
    elif hmac_key is not None:
        raise MSCSecurityError(
            "Se proporcionó hmac_key pero el payload no tiene flag HMAC. "
            "Posible ataque de downgrade."
        )

    if has_crc:
        if len(decode_data) < 10:  # 6 header + 4 crc minimum
            raise MSCDecodeError("Datos truncados: falta CRC")
        crc_payload = decode_data[:-4]
        stored_crc = struct.unpack('<I', decode_data[-4:])[0]
        computed_crc = zlib.crc32(crc_payload) & 0xFFFFFFFF
        if stored_crc != computed_crc:
            raise MSCDecodeError(
                f"CRC32 no coincide: almacenado={stored_crc:#010x}, "
                f"calculado={computed_crc:#010x}"
            )
        # El decoder no debe leer los 4 bytes del CRC
        end_pos = len(decode_data) - 4
    else:
        end_pos = len(decode_data)

    buf = io.BytesIO(decode_data)
    buf.seek(6)  # skip header
    dec = _Decoder(
        buf,
        strict=strict,
        max_depth=max_depth,
        max_hash_work=max_hash_work,
        registry=reg,
    )
    result = dec.assert_fully_resolved(dec.decode())

    # ── Validar que no hay trailing bytes ──
    consumed = buf.tell()
    if consumed != end_pos:
        raise MSCDecodeError(
            f"Trailing bytes: se consumieron {consumed} de {end_pos} bytes. "
            f"Payload posiblemente corrupto o manipulado."
        )

    return result


def dump(obj: Any, file: _BinaryWriter, *, with_crc: bool = False,
         hmac_key: Optional[bytes] = None,
         max_depth: Optional[int] = None,
         registry: Optional[Registry] = None) -> None:
    """Serializa obj al archivo (modo binario) en streaming incremental."""
    reg = _validate_registry(registry)
    hmac_key = _validate_hmac_key(hmac_key)
    _validate_limit(max_depth, MAX_DEPTH, 'max_depth')
    if not callable(getattr(file, 'write', None)):
        raise TypeError("file debe tener un método write() invocable")
    flags = _encode_flags(with_crc, hmac_key)
    writer = _StreamingEncodeWriter(file, with_crc=with_crc, hmac_key=hmac_key)
    writer.write(MAGIC + VERSION)
    writer.write(struct.pack('B', flags))
    enc = _Encoder(writer, max_depth=max_depth, registry=reg)
    enc.encode(obj)
    writer.finalize()


def load(file: _BinaryReader, *, strict: bool = True,
         hmac_key: Optional[bytes] = None,
         max_size: Optional[int] = None,
         max_depth: Optional[int] = None,
         max_hash_work: Optional[int] = None,
         registry: Optional[Registry] = None) -> Any:
    """Deserializa desde archivo (modo binario).

    Lee como máximo max_size+1 bytes: un archivo mayor se rechaza sin
    materializarlo entero, en vez de asignar gigabytes antes del chequeo.
    """
    reg = _validate_registry(registry)
    hmac_key = _validate_hmac_key(hmac_key)
    size_limit = _validate_limit(max_size, MAX_SIZE, 'max_size')
    _validate_limit(max_depth, MAX_DEPTH, 'max_depth')
    _validate_limit(max_hash_work, MAX_HASH_WORK, 'max_hash_work')
    if not callable(getattr(file, 'read', None)):
        raise TypeError("file debe tener un método read() invocable")
    data = file.read(size_limit + 1)
    if len(data) > size_limit:
        raise MSCDecodeError(
            f"Archivo excede el tamaño máximo: >{size_limit:,} bytes. "
            f"Sube max_size si el dato es confiable."
        )
    return loads(data, strict=strict, hmac_key=hmac_key,
                 max_size=size_limit, max_depth=max_depth,
                 max_hash_work=max_hash_work, registry=reg)


def dump_compressed(obj: Any, file: _BinaryWriter, level: int = 6, *,
                    with_crc: bool = False,
                    hmac_key: Optional[bytes] = None,
                    max_depth: Optional[int] = None,
                    registry: Optional[Registry] = None) -> None:
    """Serializa con compresión zlib."""
    reg = _validate_registry(registry)
    hmac_key = _validate_hmac_key(hmac_key)
    _validate_limit(max_depth, MAX_DEPTH, 'max_depth')
    if not callable(getattr(file, 'write', None)):
        raise TypeError("file debe tener un método write() invocable")
    if type(level) is not int or not (-1 <= level <= 9):
        raise ValueError("level debe ser un int entre -1 y 9")
    raw = dumps(
        obj,
        with_crc=with_crc,
        hmac_key=hmac_key,
        max_depth=max_depth,
        registry=reg,
    )
    compressed = zlib.compress(raw, level)
    file.write(struct.pack('<I', len(raw)))
    file.write(compressed)


def _zlib_compress_bound(n: int) -> int:
    """Cota superior del tamaño comprimido de n bytes — la misma fórmula
    que `compressBound()` de zlib. Los datos incompresibles crecen al
    comprimirse (cabecera + ADLER32 + overhead por bloque), así que esta
    cota es el máximo legítimo que un stream que descomprime a n bytes
    puede ocupar comprimido."""
    return n + (n >> 12) + (n >> 14) + (n >> 25) + 13


def load_compressed(file: _BinaryReader, *, strict: bool = True,
                    hmac_key: Optional[bytes] = None,
                    max_size: Optional[int] = None,
                    max_depth: Optional[int] = None,
                    max_hash_work: Optional[int] = None,
                    registry: Optional[Registry] = None) -> Any:
    """Deserializa desde archivo comprimido.

    max_size acota la lectura comprimida (además de MAX_COMPRESSED), la salida
    descomprimida y el blob que se pasa a loads(); una zip-bomb se aborta
    durante la descompresión (pico ~max_size, no el tamaño real de la bomba).

    Integridad del contenedor (tan estricta como loads() con el payload):
    rechaza encabezado truncado, stream zlib corrupto o incompleto (checksum
    ADLER32 no verificado), bytes tras el stream, y un orig_size que no
    coincida con el tamaño real descomprimido. Todo error crudo de zlib se
    envuelve en MSCDecodeError.
    """
    reg = _validate_registry(registry)
    size_limit = _validate_limit(max_size, MAX_SIZE, 'max_size')
    hmac_key = _validate_hmac_key(hmac_key)
    _validate_limit(max_depth, MAX_DEPTH, 'max_depth')
    _validate_limit(max_hash_work, MAX_HASH_WORK, 'max_hash_work')
    if not callable(getattr(file, 'read', None)):
        raise TypeError("file debe tener un método read() invocable")
    header = file.read(4)
    if len(header) < 4:
        raise MSCDecodeError(
            f"Encabezado comprimido truncado: se esperaban 4 bytes, "
            f"se obtuvieron {len(header)}"
        )
    orig_size = struct.unpack('<I', header)[0]
    if orig_size > size_limit:
        raise MSCDecodeError(f"Tamaño original excede límite: {orig_size:,}")
    # La lectura del blob comprimido se acota por el MENOR de MAX_COMPRESSED
    # (techo absoluto) y la cota superior de zlib para size_limit bytes: bajar
    # max_size reduce así el pico de memoria del lado comprimido. Se usa
    # compressBound (no size_limit a secas) porque los datos incompresibles
    # (aleatorios, cifrados, ya comprimidos) crecen ~0.03% + overhead de
    # bloques al comprimirse — acotar al tamaño crudo rechazaría un
    # dump_compressed legítimo cuyo max_size se ajusta al tamaño real.
    comp_limit = min(MAX_COMPRESSED, _zlib_compress_bound(size_limit))
    compressed = file.read(comp_limit + 1)
    if len(compressed) > comp_limit:
        raise MSCDecodeError(
            f"Datos comprimidos exceden límite: {len(compressed):,} > {comp_limit:,}"
        )
    # Descompresión incremental con tope duro. zlib.decompress() materializa
    # TODA la salida antes de que se pueda medir (bufsize es una pista, no un
    # límite), así que una zip-bomb agota memoria pese al chequeo posterior.
    # Descomprimir acotando la salida y abortar al cruzar size_limit mantiene
    # el pico de memoria en ~size_limit en vez del tamaño real de la bomba.
    # zlib.error (magic inválido, deflate corrupto, ADLER32 que no cuadra) se
    # envuelve en MSCDecodeError: fail-closed, sin filtrar el error crudo.
    decompressor = zlib.decompressobj()
    out = bytearray()
    buf = compressed
    try:
        while buf:
            out += decompressor.decompress(buf, size_limit + 1 - len(out))
            if len(out) > size_limit:
                raise MSCDecodeError(
                    f"Datos descomprimidos exceden límite: >{size_limit:,}"
                )
            buf = decompressor.unconsumed_tail
        out += decompressor.flush()
    except zlib.error as e:
        raise MSCDecodeError(f"Stream zlib inválido o corrupto: {e}") from e
    if len(out) > size_limit:
        raise MSCDecodeError(
            f"Datos descomprimidos exceden límite: >{size_limit:,}"
        )
    # ── Integridad del stream zlib (fail-closed, como el trailing-bytes de
    # loads()) ──
    # eof: el marcador de fin de stream se alcanzó y el ADLER32 se verificó.
    # Un stream truncado (p. ej. sin el checksum) deja eof=False con datos
    # parciales que de otro modo pasarían como válidos.
    if not decompressor.eof:
        raise MSCDecodeError(
            "Stream zlib incompleto o truncado (checksum no verificado). "
            "Contenedor comprimido corrupto."
        )
    # unused_data: bytes tras el final del stream — basura o contenedores
    # concatenados. Rechazar es coherente con la validación de trailing bytes
    # que loads() aplica al payload descomprimido.
    if decompressor.unused_data:
        raise MSCDecodeError(
            f"Bytes tras el stream comprimido: {len(decompressor.unused_data):,}. "
            f"Contenedor corrupto o manipulado."
        )
    # orig_size es el tamaño declarado por dump_compressed; debe coincidir con
    # el real. Una discrepancia señala corrupción o un encabezado forjado.
    if len(out) != orig_size:
        raise MSCDecodeError(
            f"orig_size no coincide: declarado {orig_size:,}, "
            f"real {len(out):,}. Contenedor corrupto o manipulado."
        )
    return loads(
        bytes(out),
        strict=strict,
        hmac_key=hmac_key,
        max_size=size_limit,
        max_depth=max_depth,
        max_hash_work=max_hash_work,
        registry=reg,
    )


def copy(obj: Any, *, max_depth: Optional[int] = None,
         registry: Optional[Registry] = None) -> Any:
    """Deep copy vía serialización round-trip. Más seguro que copy.deepcopy."""
    reg = _validate_registry(registry)
    _validate_limit(max_depth, MAX_DEPTH, 'max_depth')
    data = dumps(obj, max_depth=max_depth, registry=reg)
    # El tope de tamaño protege contra ENTRADA no confiable; copiar un objeto
    # propio no lo es. Se acota a los bytes recién producidos para no romper
    # copias grandes: MAX_SIZE limita el blob TOTAL, y un único campo cercano
    # a MAX_SIZE (p. ej. un ndarray) suma el framing y cruzaría el default.
    return loads(
        data,
        strict=False,
        max_size=len(data),
        max_depth=max_depth,
        max_hash_work=sys.maxsize,
        registry=reg,
    )


# ────────────────────── UTILIDADES ────────────────────────────────

def inspect(data: Union[bytes, bytearray, memoryview]) -> Dict[str, Any]:
    """Retorna metadata del payload sin deserializar el objeto."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError(
            f"inspect() espera bytes, bytearray o memoryview, "
            f"se obtuvo {type(data).__name__}"
        )
    mv = memoryview(data)
    if len(mv) < 5 or bytes(mv[:4]) != MAGIC:
        return {'valid': False, 'error': 'Magic bytes inválidos'}

    ver = int(mv[4])
    info: Dict[str, Any] = {
        'valid': True,
        'version': ver,
        'size_bytes': len(mv),
    }

    if ver == 1:
        if len(mv) < 6:
            info['valid'] = False
            info['error'] = 'Payload v1 truncado'
            return info
        root_tag = int(mv[5])
        if root_tag not in _TAG_NAMES or root_tag == _REF[0]:
            info['valid'] = False
            info['error'] = f'Root tag inválido: {hex(root_tag)}'
            return info
        info['has_crc'] = False
        info['has_hmac'] = False
    elif ver == 2:
        if len(mv) < 7:
            info['valid'] = False
            info['error'] = 'Header v2 truncado'
            return info
        flags = int(mv[5])
        if flags & ~0x03 or (flags & 0x03) == 0x03:
            info['valid'] = False
            info['error'] = f'Flags v2 inválidos: {flags:#04x}'
            return info
        has_crc = bool(flags & 0x01)
        has_hmac = bool(flags & 0x02)
        info['has_crc'] = has_crc
        info['has_hmac'] = has_hmac
        min_len = 7 + (4 if has_crc else 0) + (_HMAC_DIGEST_SIZE if has_hmac else 0)
        if len(mv) < min_len:
            info['valid'] = False
            info['error'] = 'Payload v2 truncado'
            return info
        root_tag = int(mv[6])
        if root_tag not in _TAG_NAMES or root_tag == _REF[0]:
            info['valid'] = False
            info['error'] = f'Root tag inválido: {hex(root_tag)}'
            return info
    else:
        info['valid'] = False
        info['error'] = f'Versión desconocida: {ver}'
        return info

    info['root_tag'] = hex(root_tag)
    info['root_type'] = _TAG_NAMES[root_tag]
    return info


def benchmark(obj: Any, rounds: int = 100) -> Dict[str, Any]:
    """Mide rendimiento de serialización/deserialización."""
    import time as _time

    if type(rounds) is not int or rounds < 1:
        raise ValueError("rounds debe ser un entero positivo (>= 1)")

    data = b''
    # Encode
    t0 = _time.perf_counter()
    for _ in range(rounds):
        data = dumps(obj)
    encode_time = (_time.perf_counter() - t0) / rounds

    # Decode
    t0 = _time.perf_counter()
    for _ in range(rounds):
        loads(data, strict=False)
    decode_time = (_time.perf_counter() - t0) / rounds

    # Compressed
    raw_size = len(data)
    buf = io.BytesIO()
    dump_compressed(obj, buf)
    comp_size = len(buf.getvalue())

    return {
        'encode_ms': round(encode_time * 1000, 3),
        'decode_ms': round(decode_time * 1000, 3),
        'raw_bytes': raw_size,
        'compressed_bytes': comp_size,
        'compression_ratio': round(raw_size / comp_size, 2) if comp_size else float('inf'),
        'rounds': rounds,
    }


