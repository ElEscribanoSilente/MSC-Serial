# Prerregistro Fase 2 — Fidelidad de Tipos, `Registry` Instanciable, Endurecimiento de Protocolo y Tipado Estático PEP 561

- **Ciclo:** `fase-2-fidelidad-tipos` (`R2` en `forja` / `T2` en `maestranza`)
- **Alcance:** `src/mscs/_core.py`, `src/mscs/__init__.py`, `tests/test_fase2_*.py`, más higiene mecánica y endurecimiento en `tests/benchmark.py`, `tests/security_audit.py`, `tests/test_audit_repairs.py`, `tests/test_mscs.py` y `tests/test_fuzz.py`.
- **Invariantes:** Compatibilidad wire `v1`/`v2` intacta; `__version__ == "2.6.1"`; preservación estricta de finales de línea (`CRLF` en `src/mscs/_core.py` y `tests/test_mscs.py`, `LF` en el resto); cero `# type: ignore` ni `# noqa` en `src/`.

## Oráculos prometidos y criterios ejecutables

### 1. `F2_01_registry_aislado_y_unregister`
- **Criterio:** `mscs.Registry` instanciable y thread-safe (`threading.RLock`), con `register`, `register_alias`, `register_module`, `unregister`, `clear`, `get`, `resolve`, `is_registered_class`, `list_registered` (copia aislada), `copy`, `__contains__` y `__len__`; opción `Registry(copy_default=True)`; funciones globales `unregister`, `clear_registry` y `list_registered`; parámetro `registry: Optional[Registry] = None` aceptado y validado con `TypeError` temprano en `dumps`, `dump`, `dump_compressed`, `loads`, `load`, `load_compressed` y `copy`. Aislamiento estricto entre registros bajo acceso concurrente.
- **Prueba negativa `G3.5`:** `pytest tests/test_fase2_juez.py -k test_f2_01 -q` debe discriminar al retirar `src/mscs/_core.py` y `src/mscs/__init__.py`.

### 2. `F2_02_subclases_registradas_preservadas`
- **Criterio:** Despacho por coincidencia exacta `type(obj) in _EXACT_WIRE_TYPES` antes de caer en ramas `isinstance` genéricas: toda subclase **registrada** de tipos/contenedores base (`NamedTuple`, `OrderedDict`, `defaultdict` con `default_factory` seguro o registrado, y subclases custom de `list`, `dict`, `set`, `frozenset`, `deque`, `int`, `float`, `complex`, `str`, `bytes`, `bytearray`) se serializa vía `_OBJ` preservando su identidad de tipo exacta, sus elementos/orden/`maxlen`/`default_factory`, sus atributos extra (`__dict__`/`__slots__`) y ciclos en mutables e inmutables (`NamedTuple`); las subclases **no registradas** conservan su serialización base retrocompatible.
- **Prueba negativa `G3.5`:** `pytest tests/test_fase2_juez.py -k test_f2_02 -q` debe discriminar al retirar `src/mscs/_core.py` y `src/mscs/__init__.py`.

### 3. `F2_03_datetime_time_fold_y_zoneinfo`
- **Criterio:** `datetime` y `time` preservan `fold=1` y claves `ZoneInfo` mediante sufijos metadato validados (`|fold=1`, `|tz=<key>`) sin alterar byte a byte el wire de instancias con `fold=0` y sin `ZoneInfo`. En decode, todo metadato malformado, repetido, desconocido o con `tz` inválido fuera de `[A-Za-z0-9_+-]+(?:\.[A-Za-z0-9_+-]+)*(?:/[A-Za-z0-9_+-]+(?:\.[A-Za-z0-9_+-]+)*)*` falla cerrado con `MSCDecodeError`.
- **Prueba negativa `G3.5`:** `pytest tests/test_fase2_juez.py -k test_f2_03 -q` debe discriminar al retirar `src/mscs/_core.py` y `src/mscs/__init__.py`.

### 4. `F2_04_copy_presupuesto_hash_y_registry`
- **Criterio:** `mscs.copy(obj, *, max_depth=None, registry=None)` realiza el round-trip de grafos propios sin quedar limitado por `MAX_HASH_WORK` (`max_hash_work=sys.maxsize`), respetando `max_depth` y propagando `registry` a encode y decode.
- **Prueba negativa `G3.5`:** `pytest tests/test_fase2_juez.py -k test_f2_04 -q` debe discriminar al retirar `src/mscs/_core.py` y `src/mscs/__init__.py`.

### 5. `F2_05_flags_v2_inspect_y_benchmark`
- **Criterio:** `loads()` rechaza flags de cabecera `v2` reservados (`flags & ~0x03`) y la combinación prohibida `0x03` (`CRC | HMAC`) con `MSCDecodeError`. `inspect()` acepta `bytes`/`bytearray`/`memoryview`, reporta `has_crc` y `has_hmac`, valida longitud mínima real y rechazo de flags reservados/`0x03` o `root_tag` inválido (`0xFF`, `0x15` `_REF`). `benchmark()` exige `type(rounds) is int and rounds >= 1` (`ValueError`).
- **Prueba negativa `G3.5`:** `pytest tests/test_fase2_juez.py -k test_f2_05 -q` debe discriminar al retirar `src/mscs/_core.py` y `src/mscs/__init__.py`.

### 6. `F2_06_exports_publicos_completos`
- **Criterio:** `mscs.__all__` y `mscs._core.__all__` exportan `Registry`, `unregister`, `clear_registry`, `list_registered` y las 12 constantes (`MAGIC`, `VERSION`, `MAX_DEPTH`, `MAX_SIZE`, `MAX_COMPRESSED`, `MAX_COLLECTION`, `MAX_STRING`, `MAX_INT_BYTES`, `MAX_HASH_WORK`, `MAX_NDARRAY_DIMS`, `MAX_DIM_DIGITS`, `MAX_CLASS_PATH`). Además, `mypy --strict --ignore-missing-imports --no-site-packages src` = 0 errores y `ruff check --isolated --no-cache src tests scripts` = 0 errores.
- **Prueba negativa `G3.5`:** `pytest tests/test_fase2_juez.py -k test_f2_06 -q` debe discriminar al retirar `src/mscs/_core.py` y `src/mscs/__init__.py`.
