# Prerregistro R3 — Fase 1: Blindaje de Seguridad e Integridad (`mscs._core`, v2.6.1)

## Alcance
- **Permitido:** `src/mscs/_core.py`, `tests/test_fase1_*.py`
- **Prohibido:** tests existentes (`tests/test_mscs.py`, `tests/test_fuzz.py`, `tests/test_audit_repairs.py`, `tests/test_enum_diagnostics.py`, `tests/test_security_invariants.py`, `tests/security_audit.py`, `tests/benchmark.py`), `src/mscs/__init__.py`, `pyproject.toml`.

## Oráculos Prometidos y Criterios Verificables

1. **`H01_pending_no_escapa`** (`test_h01` en `tests/test_fase1_juez.py`):
   - Ningún método de usuario (`__setattr__`, `@property.setter`, `__setstate__`, `Enum._missing_`) observa el sentinela interno `_Pending` ni recibe objetos que lo retengan.
   - Clases con copias defensivas en `__setattr__`/`@property`, clases con `__setstate__` que reciben objetos con atributos pendientes en ciclo vía tupla, y `Enum._missing_` con valor contenedor que referencia una tupla en ventana deben resolverse sin fuga o fallar cerrado con `MSCDecodeError`.
   - Prueba negativa: retirar `src/mscs/_core.py` → `pytest tests/test_fase1_juez.py -k test_h01 -q` falla (`failed`).

2. **`H02_hash_inmutable_en_ventana`** (`test_h02` en `tests/test_fase1_juez.py`):
   - Objetos mutables durante la resolución de fix-ups pendientes (p. ej. `@dataclass(frozen=True)` con atributo diferido hacia tupla ancestro) son rechazados con `MSCDecodeError` al intentar usarse como miembros de `_FROZENSET`/`_SET` o claves de `_DICT`, impidiendo corromper la tabla hash (`elem in fs == False`).
   - Prueba negativa: retirar `src/mscs/_core.py` → `pytest tests/test_fase1_juez.py -k test_h02 -q` falla (`failed`).

3. **`H03_encoder_id_y_set_sin_repr`** (`test_h03` en `tests/test_fase1_juez.py`):
   - `_Encoder` retiene referencias fuertes a los objetos registrados en `refs` evitando falsos `_REF` por reutilización de `id()` en secuencias generadas dinámicamente.
   - `_SET` y `_FROZENSET` no invocan `repr()` ni `sorted(..., key=repr)`: soportan enteros >4300 dígitos, evitan amplificación exponencial `O(2^d)` en tuplas compartidas, no invocan `__repr__` de clases registradas y conservan determinismo byte a byte en sets de escalares simples ordenando sus fragmentos binarios codificados sin referencias.
   - `Decimal`/`datetime`/`time` >65.535 bytes lanzan `MSCEncodeError` en vez de `struct.error`.
   - Prueba negativa: retirar `src/mscs/_core.py` → `pytest tests/test_fase1_juez.py -k test_h03 -q` falla (`failed`).

4. **`H04_meta_split_y_shape_estricto`** (`test_h04` en `tests/test_fase1_juez.py`):
   - `_NDARRAY` y `_TENSOR` validan `meta.count('|')` antes de `split('|')` evitando amplificación de memoria con millones de `'|'`.
   - `_TENSOR` rechaza metadatos con más de 2 `'|'` y flags `requires_grad` distintos de `'0'`/`'1'`.
   - `_parse_shape` exige dígitos ASCII no negativos (`isascii() and isdigit()`), rechazando `"-1"`, `"+1"`, espacios y dígitos no ASCII.
   - Prueba negativa: retirar `src/mscs/_core.py` → `pytest tests/test_fase1_juez.py -k test_h04 -q` falla (`failed`).

5. **`H05_cascada_iterativa_sin_recursion_error`** (`test_h05` en `tests/test_fase1_juez.py`):
   - `_resolve_ref` y `_contains_pending`/`_collect_pending_refs` son iterativos: cascadas de >1.200 tuplas pendientes y recorridos sobre cadenas profundas de `_REF` no disparan `RecursionError`.
   - Prueba negativa: retirar `src/mscs/_core.py` → `pytest tests/test_fase1_juez.py -k test_h05 -q` falla (`failed`).

6. **`H06_validacion_parametros_api`** (`test_h06` en `tests/test_fase1_juez.py`):
   - `max_size`, `max_depth` y `max_hash_work` exigen `type(x) is int and x >= 0` (`ValueError` en caso contrario, incluyendo `bool`, negativos, `float`, `str`), validando `load()`/`load_compressed()` antes de leer del stream.
   - `hmac_key` distinto de `None` exige `bytes | bytearray | memoryview` (`TypeError` en caso contrario) antes de inspeccionar versión o payload.
   - Prueba negativa: retirar `src/mscs/_core.py` → `pytest tests/test_fase1_juez.py -k test_h06 -q` falla (`failed`).

7. **`H07_dict_clobber_y_obj_claves_str`** (`test_h07` en `tests/test_fase1_juez.py`):
   - Claves duplicadas en `_DICT` donde una entrada anterior quedó con fix-up pendiente no sobrescriben entradas posteriores (`c.get(key) is p`).
   - Las ramas sin `__setstate__` de `_OBJ` (`__dict__`, `__slots__`, híbridas y `dataclass`) exigen `type(state) is dict` y claves `type(k) is str` con `MSCDecodeError`.
   - Prueba negativa: retirar `src/mscs/_core.py` → `pytest tests/test_fase1_juez.py -k test_h07 -q` falla (`failed`).
