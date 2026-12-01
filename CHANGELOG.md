# Changelog

All notable changes to MSCS are documented here.

## [2.7.0] — 2026-11-30

### Security
- **Keep internal placeholders away from user code** — a reference to a tuple still under construction decodes to a placeholder that is patched later. While one exists, the decoder checks what the payload graph lets a user setter, property, `__setstate__`, key `__hash__` / `__eq__` or `Enum` hook see before running it. If nothing unfinished is reachable it runs in place; setters, key insertions and `__setstate__` calls that reach waiting work wait until every open tuple and object is complete. A `__setstate__` state, `Enum` value or `frozenset` member that reaches a placeholder fails closed with `MSCDecodeError`. Two limits: links that a hook itself adds between objects are not tracked, and an object whose own attribute is still waiting can be seen without that attribute.
- **Avoid provisional key hashes** — inside such graphs a `dict` key or `set` item with a user-defined hash that reaches something unfinished is inserted once it is complete, keeping insertion order; a key that itself still has waiting work at that point is rejected. Keys hashed by identity are not rejected. A hash that depends on other objects under construction remains the application's responsibility, as in earlier versions.
- **Bound `_NDARRAY` / `_TENSOR` metadata splitting and class-path length** — inspect pipe counts with C-level `meta.count('|')` before calling `.split('|')` (stopping multi-megabyte pipe-bomb amplification), enforce strict ASCII digits in `_parse_shape()` and `requires_grad in ('0', '1')`, and cap `_ENUM` / `_OBJ` class paths at `MAX_CLASS_PATH` (4,096 UTF-8 bytes).
- **Iterative reference resolution** — deep reference cascades (1,500+ nodes) respect `max_depth` cleanly instead of raising `RecursionError`.
- **Enforce fail-fast API validation and strict wire-header / state checks** — validate numeric resource limits (`bool` rejected, non-negative `int` required), `hmac_key` (`bytes`, `bytearray`, or `memoryview`), and `registry` (`Registry` or `None`) upfront before reading streams or dispatching `v1` payloads; prevent stale deferred dict fix-ups from clobbering later duplicate keys; require `type(state) is dict` with `str` keys on `_OBJ` payloads; reject reserved `v2` header flags (`flags & ~0x03`) and `0x03` (`CRC | HMAC`); validate `ZoneInfo` keys against `_RE_TZ_KEY` (max 128 chars); and promote null-byte `_PATH` checks in `tests/security_audit.py` from informational note to hard rejection.
- **Reject `_OBJ` payloads naming a registered `Enum`** — an `Enum` with a primitive mixin (`IntEnum`, `IntFlag`, `str` + `Enum`) reached `int.__new__` / `str.__new__` through the new builtin-subclass path, letting a forged payload build a non-existent member with an arbitrary `_name_` and bypass `_ENUM` member validation. Now `MSCSecurityError` for both `v1` and `v2`, `strict` or not.
- **Bound placeholder scans** — finished subgraphs are remembered and the remaining scans share a cumulative budget derived from `max_hash_work`; exceeding it fails closed with `MSCDecodeError` instead of scanning without limit. Scanning never calls user `__iter__`, `__class__` or descriptors.
- **Validate array/tensor metadata without the optional backend** — `dtype` and shape limits for `_NDARRAY` / `_TENSOR` are enforced before checking whether NumPy/PyTorch is installed.

### Added
- **Isolated, thread-safe `mscs.Registry`** — add instantiable `Registry(copy_default=False)` backed by `threading.RLock` (`register`, `register_alias`, `register_module`, `unregister`, `clear`, `get`, `resolve`, `is_registered_class`, `list_registered`, `copy`, `__contains__`, `__len__`), module-level helpers (`unregister`, `clear_registry`, `list_registered`), and keyword-only `registry=` support across `dumps`, `loads`, `dump`, `load`, `dump_compressed`, `load_compressed`, and `copy`.
- **Exact-type preservation for registered builtin and collection subclasses** — dispatch core wire tags by exact runtime type (`_EXACT_WIRE_TYPES`) so registered `NamedTuple`, `OrderedDict`, `defaultdict` (with registered or builtin `default_factory`), and custom subclasses of `list`, `dict`, `set`, `frozenset`, `deque`, `int`, `float`, `complex`, `str`, `bytes`, and `bytearray` round-trip via `_OBJ` with exact class identity, element/key ordering, `maxlen`, attributes/slots, and cycle support.
- **Full `datetime` / `time` `fold` and `ZoneInfo` round-trip fidelity** — encode `fold=1` and `ZoneInfo` keys via validated additive metadata (`|fold=1`, `|tz=<key>`), with graceful fixed-offset fallback on hosts lacking IANA `tzdata`.
- **Richer `inspect()` diagnostics and complete PEP 561 typing** — accept `bytes`, `bytearray`, and `memoryview` zero-copy in `inspect()`, report `has_hmac`, validate framing minimum lengths and `root_tag` (`!= 0x15` `_REF` and known tag), synchronize all 33 public symbols in `__all__` (`MAX_NDARRAY_DIMS`, `MAX_DIM_DIGITS`, `MAX_CLASS_PATH`, `Registry`, `unregister`, `clear_registry`, `list_registered`), and achieve zero errors under `mypy --strict` and `ruff`.

### Changed
- **Streaming incremental `dump()` and zero-copy `dumps()` trailer hashing** — `dump()` now writes through `_StreamingEncodeWriter` in 64 KiB chunks with on-the-fly `CRC32`/`HMAC-SHA256` computation (keeping peak memory bounded instead of buffering the entire encoded payload), `dumps()` hashes via `buf.getbuffer()` without copying, and `dump`/`load`/`dump_compressed`/`load_compressed` validate callable `.write`/`.read` and compression `level` (`-1..9`, `bool` rejected) fail-fast before emitting or reading bytes.

### Fixed
- **Prevent encoder `id()` reuse aliasing and `repr()` set sorting** — retain strong references (`_pinned`) for transient objects yielded during encoding so CPython cannot reuse `id(obj)` mid-pass; sort already-encoded ref-free binary fragments for simple scalar `set`/`frozenset` instances (`_SIMPLE_SET_SCALARS`, including `Path` scalars) for deterministic output without ever invoking `repr()`.
- **Clean `MSCEncodeError` on oversized `u16`-framed scalars** — raise `MSCEncodeError` instead of leaking `struct.error` when `Decimal`, `datetime`, or `time` encodings exceed 65,535 UTF-8 bytes.
- **Decouple `copy()` from untrusted `MAX_HASH_WORK` ceiling and validate `benchmark()`** — pass `max_hash_work=sys.maxsize` inside `copy()` (while forwarding `max_depth` and `registry` with `strict=False`) so large trusted hashed graphs copy cleanly; validate `rounds` as `int >= 1` in `benchmark()`.
- **Eliminate Hypothesis large-integer warning and expand fuzz tag coverage** — replace the 19,728-digit decimal bound in `tests/test_fuzz.py` with binary `int.from_bytes` generation up to `MAX_INT_BYTES` (zero warnings under `pytest -W error`) and add `_DEQUE` (`0x1A`) to tag-suffix fuzzing.

### Compatibility
- `v1` and `v2` payloads written by 2.6.x load with the same result, except for some graphs that cycle through a tuple. These now raise `MSCDecodeError`: a `__setstate__` state that reaches the unfinished tuple, a `frozenset` member or `Enum` value that reaches it or work waiting for it, a key with a user-defined hash that contains the container it belongs to and still has waiting work, and graphs whose scans exceed the budget (raise `max_hash_work`). Setters that reach the unfinished tuple run once the graph is complete, later than in 2.6.x; hooks with side effects on other objects may notice, and a setter may see its own object without an attribute that is still waiting. `datetime` and `time` values with `fold=0` and without `ZoneInfo` produce identical wire bytes to 2.6.x; payloads carrying `|fold=1` or `|tz=<key>` require 2.7.0+ readers.
- Unregistered subclasses of builtin types continue to serialize as their base wire types (`int`, `str`, `list`, `dict`, `tuple`, etc.); registering a subclass opts into exact `_OBJ` round-tripping.
- **Upgrade readers before writers.** 2.6.x readers do not understand the new `_OBJ` form of registered builtin subclasses. They reject a registered `NamedTuple` and load the rest **as empty containers or as zero / empty scalars, without raising** (a registered `int` subclass reads as `0`).
- Registered subclasses of value types (`Decimal`, `datetime`, `date`, `time`, `timedelta`, `UUID`, `Path`, `numpy.ndarray`, `torch.Tensor`), and registered builtin subclasses that are dataclasses or define `__getstate__` / `__setstate__`, keep serializing as their base wire type with the same bytes as 2.6.x: the value or the items are preserved; the subtype, dataclass fields and instance attributes are not.
- Forged `v2` headers setting reserved flag bits or simultaneous `CRC | HMAC` (`0x03`), `_OBJ` states with non-`str` keys, and `_PATH` payloads with embedded NUL bytes now fail closed with `MSCDecodeError`.

### Release tooling
- **Root-anchored `sdist` manifest and `.gitignore` hygiene** — anchor `[tool.hatch.build.targets.sdist]` `include` entries at repository root and explicitly exclude `/.forja/`, `/_criba/`, `/.claude/`, `/.codex/`, `/.agents/`, `/.benchmarks/`, `/.cache/`, and `RELEASING.md`; ignore `/.forja/` and `/.benchmarks/` in `.gitignore`.
- **Self-contained sdist test suite** — ship `.github/workflows/`, which several tests read, and make `tests` a regular package so a `tests` package in site-packages cannot shadow it.
- **Hardened CI/CD and installed-package smoke checks** — add a `quality` job in `.github/workflows/ci.yml` running `ruff check src tests scripts` and `mypy --strict --ignore-missing-imports src`, enforce `pytest -W error -q` in `tests` and `optional`, install editable package with `--no-deps` and verify pinned `numpy==1.20.0`/`torch==2.8.0` versions at runtime, enable `attestations: true` and `gh release upload --clobber` in `.github/workflows/release.yml`, and exercise isolated `Registry` + streaming `dump()`/`inspect()` in `scripts/smoke_installed.py`.

### Tests
- Suite grows from 408 to 794 regression, adversarial, and property cases (386 added across `test_fase1_juez.py`, `test_fase1_probador.py`, `test_fase2_juez.py`, `test_fase2_probador.py`, `test_fase3_juez.py`, `test_fase3_probador.py`, `test_hotfix_ci_py39.py`, `test_hotfix_py3913_str_digits.py`, `test_release270_regresiones.py`, and `test_release270_spyfuzz.py`), passing with zero warnings under `pytest -W error` alongside 80 OK, 2 informational notes, 0 failures in `tests/security_audit.py`.

## [2.6.1] - 2026-09-13

### Packaging
- Remove the maintainer release guide from source distributions and remove its
  link from the README. Ignore local copies and explicitly exclude the file
  from the sdist build.
- Make archive validation reject any RELEASING.md file in wheels or source
  distributions, so future releases cannot reintroduce it silently.
- Runtime behavior, public API and wire format are unchanged from 2.6.0.

## [2.6.0] — 2026-09-13

### Fixed
- Prevent invalid Enum values from expanding shared graphs into large builtin
  error messages. Resolve registered members and `_missing_` directly, preserving
  value aliases and Flag behavior across supported Python versions.
- Bound recursive builtin hashing during decoding with a cumulative
  `max_hash_work` budget (default 1,000,000), including shared-reference graphs,
  collection items, Enum values and deferred dict insertions. Dict error paths
  no longer call `repr()` on keys. Deep hash reference chains also obey `max_depth`.
- Preserve primitive-backed Enum types and registered Enum identity in
  `strict=False` and `copy()`, retaining the non-Enum registry guard.
- Preserve inherited, private and unset dataclass slots, including cycles and
  frozen slotted dataclasses. Retain custom state hooks and declared-key checks.
- Preserve bfloat16 tensor bits with explicit little-endian 16-bit storage,
  and resolve conjugate/negative views before NumPy conversion.
- Require PyTorch >=2.8 in the `torch` and `all` extras to exclude the audited
  torch 2.0 / NumPy 2 ABI incompatibility. NumPy >=1.20 remains supported.

### Compatibility
- `loads`, `load` and `load_compressed` accept `max_hash_work`. Large legitimate
  hashed structures may exceed the new default and need an explicit budget.
- Existing field-only list states for frozen slotted dataclasses still load
  and remain the writer's format when there is no populated non-field slot.
  New field-and-slot dict states require updated readers. New bfloat16
  metadata is additive within wire v2 and is rejected by older readers.
- Primitive enums previously encoded as plain scalars cannot regain their
  original class when loading those old files.
- Custom Enum metaclass `__call__` is no longer invoked by decoding. Registered
  `_missing_` hooks remain a trusted extension point and may execute user code.

### Release tooling
- Document authentication, registry trust, resource limits and migration behavior.
- Add Python 3.14 coverage, public security regression tests, clean wheel/sdist
  validation, installed-package smoke checks and GitHub Actions workflows.
- Exclude local audit/agent state, caches and credentials from new Git additions.
  Source distributions include tests, changelog, security policy and release guide.

### Tests
- 408 collected regression and property cases (104 added since 2.5.1), with
  feature-dependent skips on older interpreters or without optional packages.
- Local Windows validation covers Python 3.9–3.14, including NumPy 1.20.0 /
  PyTorch 2.8.0 minimum dependencies and installed wheel/sdist smoke checks.

## [2.5.1] — 2026-07-24

Patch release: three decoder branch-parity security findings from the 2026-07-23 audit (criba → peritaje), plus audit-harness hardening and dead-code removal. Wire format unchanged; no API changes. Forged payloads that previously decoded into corrupted or clobbered objects now fail closed with `MSCDecodeError`; legitimate payloads are unaffected.

### Security
- **Dataclass reconstruction now filters state keys against declared fields (High / data integrity, untrusted input)** — the dataclass branch of the decoder assigned every `state` key via `object.__setattr__(obj, k, v)` without checking it against the class's fields, while the sibling slots branch already routes keys defensively. A forged payload for any registered dataclass could therefore (A) supply a `'__dict__'` key whose dict value *replaces the instance `__dict__` entirely* — clobbering fields, injecting undeclared attributes readable by name, and aliasing identity across objects via a shared ref — and (B) supply a key matching a `@property` name (never a real field), invoking its setter with attacker data, since `object.__setattr__` honors class data descriptors — outside the documented "only `__setstate__` runs on a registered class" model. The branch now precomputes `{f.name for f in dataclasses.fields(cls)}` and fails closed (`MSCDecodeError`) on any key that is not a declared field, matching the slots branch. Non-dict `'__dict__'` values already failed closed. Confirmed with PoC. Anchors: `TestDataclassKeyFiltering` (5 tests), `TestControlParity::test_spurious_dict_key_rejected_in_dataclass_and_slots`.
- **Bounded ndarray/tensor shape parsing (High / memory + CPU DoS)** — the NDARRAY/TENSOR shape parse `tuple(int(x) for x in shape_str.split('x'))` was the only collection in the format with no size cap. Two amplification vectors: (1) *dimension count* — `split('x')` materialized one substring per dimension, so a `shape_str` of tens of millions of `'x'` (within `MAX_STRING`) forced ~10× memory amplification (measured: 22 MB input → 234 MB peak) before numpy rejected the shape by its own `NPY_MAXDIMS`; (2) *single-token length* — a lone gigantic token with no `'x'` (dimension count 1, passing any count cap) fed `int()` an arbitrarily long string, an O(n²) conversion (CPU DoS) mitigated today only by CPython's mutable, `>=3.11`-only `sys.int_max_str_digits`. Both are now bounded in a shared `_parse_shape()` helper (parity across the NDARRAY and TENSOR branches): the dimension count against `MAX_NDARRAY_DIMS` (64, numpy's limit) via `count('x')` before the split, and each token's length against `MAX_DIM_DIGITS` (20) before `int()` — the same size-bound philosophy `_INT` already applies via `MAX_INT_BYTES`, not relying on interpreter settings. Vector (2) found by independent blind review of the vector-(1) fix. Anchors: `TestNdarrayShapeLimit` (5 tests), `TestTensorShapeLimit` (2 tests).
- **v1 branch now validates trailing bytes (Medium / parser differential)** — the v1 (legacy) branch of `loads()` returned right after decoding without comparing `buf.tell()` to `len(data)`, while the v2 branch rejects trailing bytes. A v1 payload with appended garbage decoded successfully, silently ignoring the extra bytes, and two concatenated v1 messages decoded only the first (smuggling) — parser-differential fodder for any pipeline that hashes the whole blob but decodes only the object. The v1 branch now applies the same `consumed != len(data)` check as v2 (version parity). v1 has no in-band CRC/HMAC, so the payload ends exactly at `len(data)`. Confirmed with PoC. Anchors: `TestTrailingBytesV1` (3 tests), `TestControlParity::test_trailing_bytes_rejected_in_v1_and_v2`.
- **Security-audit harness no longer masks unexpected failures (test tooling)** — in `tests/security_audit.py`, `test_note()` caught a bare `except Exception` and recorded *every* failure as an informational NOTE, while `main()` only exits nonzero on BUG/FAIL. A genuine regression in a note-covered check (Path/CRC decode) would therefore pass the audit green (exit 0), hiding the failure. `test_note()` now records only mscs exceptions (the documented, expected behavior for those cases) as notes and escalates any other exception to BUG. Anchors: `TestSecurityAuditHarness` (3 tests).

### Changed
- Removed dead code: the unused `_is_registered()` helper (no call sites anywhere in the repo).

### Backward Compatibility
- Wire format unchanged; the encoder is untouched. All valid 2.x / 1.0 payloads still load. The only behavior change is that forged payloads exploiting the three findings above — a spurious dataclass state key, an oversized ndarray/tensor shape, trailing bytes after a v1 payload — now raise `MSCDecodeError` instead of decoding into corrupted/clobbered objects. Legitimate payloads are unaffected.

### Tests
- Suite grows from 284 to 304: 20 new regression anchors (dataclass key filtering, ndarray/tensor shape bounds, v1 trailing bytes, cross-branch control-parity, and the audit-harness escalation); zero regressions.

---

## [2.5.0] — 2026-07-14

Minor release: a batch of high/medium data-integrity, DoS, and container-integrity fixes, plus new backward-compatible public API (per-call `max_size` / `max_depth` limits). Wire format unchanged.

### Fixed
- **Silent loss of `__slots__` attributes (High / data integrity)** — the encoder's slot extraction missed three shapes, all round-tripping without error but returning incomplete instances: (1) `__slots__ = "name"` declared as a plain string was iterated character by character, serializing an empty state; (2) hybrid classes (a `__slots__` base with a `__dict__` subclass) took the `__dict__` branch and dropped every inherited slot — and the decoder wrote slot values into `obj.__dict__`, where the slot descriptor shadows them; (3) private slots (`__name`) were looked up unmangled, missing the real `_Class__name` attribute. Slot names are now collected once per class via `_collect_slot_names()`: full MRO walk using each class's own `__slots__` (str/iterable/dict forms), CPython name-mangling applied, `__dict__`/`__weakref__` entries excluded; the encoder merges slots with instance `__dict__` for hybrids (effective values win over shadowed dict keys), and the decoder routes each state key to its store — slot names through their descriptor (`setattr`), everything else directly into the instance `__dict__`. Routing per store matters: blanket `setattr` would let a spurious-but-legal `"__dict__"` key inside an instance dict *replace the object's entire `__dict__`* (silent attribute clobbering and cross-object identity aliasing — caught by independent blind review of this fix). On slots-only classes a non-slot key fails closed (`AttributeError` → `MSCDecodeError`). Unset slots stay unset after round-trip. Anchors: `TestSlotsRoundtrip` (13 tests).
- **Silent corruption of circular references through tuples and registered objects (High / data integrity)** — the decoder reserved a `None` placeholder for tuples, frozensets, and objects before decoding their children, and `_REF` returned that placeholder as-is. Any cycle passing through a tuple, any self- or mutually-referencing registered object, and any cycle through a `strict=False` fallback dict decoded silently into structures with `None` holes — no exception, semantically wrong data. Objects are now created and published to the ref table **before** their state is decoded (identity first, state second — pickle semantics), and refs into a tuple still under construction resolve through deferred fix-ups that patch the insertion site when the tuple materializes, cascading through nested pending tuples. Anchors: `test_tuple_cycle`, `test_nested_tuple_cycle`, `test_tuple_cycle_multiple_pending_slots`, `test_registered_object_self_reference`, `test_registered_objects_mutual_reference`, `test_object_in_tuple_cycle`, `test_slots_object_in_tuple_cycle`, `test_frozen_dataclass_in_tuple_cycle`, `test_unregistered_fallback_self_reference`, `test_unregistered_fallback_tuple_cycle`, `test_deque_tuple_cycle`, `test_dict_value_tuple_cycle`.

### Security
- **`load_compressed` now validates container integrity as strictly as `loads()` validates the payload (Medium / integrity, untrusted files)** — the compression layer was lenient: it never verified the zlib stream ended cleanly (`decompressor.eof`), never rejected bytes after the stream (`decompressor.unused_data`), never checked the decompressed length against the declared `orig_size`, a truncated 4-byte header leaked a raw `struct.error`, and a corrupt (non-truncated) stream leaked a raw `zlib.error`. So a truncated stream (missing part of the ADLER32 checksum), a forged `orig_size`, trailing garbage, and two concatenated containers were all accepted as valid — parser-differential fodder — while bit-rot raised the wrong exception type. It now fails closed on each with `MSCDecodeError`: incomplete/truncated header, `eof=False`, non-empty `unused_data`, `len(out) != orig_size`, and any `zlib.error` are all wrapped. Blind review also caught a false-reject the earlier compressed-read bound introduced: incompressible data (random/encrypted/already-compressed) compresses to slightly *more* than its raw size, so the compressed read is now bounded by `zlib.compressBound(max_size)` rather than `max_size`, and a legitimate `dump_compressed`→`load_compressed` with a tightly-tuned `max_size` no longer fails. Anchors: `TestCompressedIntegrity` (16 tests).
- **`MAX_SIZE` now bounds the total payload, not just individual fields (High / memory DoS)** — `loads()` never checked the total input length: per-field caps (`MAX_STRING` 100 MB, `MAX_COLLECTION` 10 M, `MAX_SIZE` per array) all held while their *sum* was unbounded, so a payload of many individually-valid 100 MB byte strings could force allocation far beyond `MAX_SIZE`, and `load()` materialized the whole file via `file.read()` before any check. `loads()` now rejects `len(data) > max_size` up front (before version dispatch, so v1 and v2 alike) — since every decoded string/collection lives inside the input, bounding the input bounds the cumulative total. `load()` reads at most `max_size + 1` bytes and rejects a larger file without materializing it. `load_compressed()` bounds **both** the decompressed output and the compressed read to `max_size` (the latter capped by `MAX_COMPRESSED`), so lowering `max_size` actually lowers peak memory on the compressed side too (caught by blind review — the compressed read was still fixed at `MAX_COMPRESSED`). The limit applies to the whole encoded blob (data + framing): a single field whose raw size reaches `MAX_SIZE` crosses the default by the framing overhead, so `copy()` bounds its own trusted round-trip by the exact blob length rather than the default. Peak memory is still a *multiple* of `max_size` (Python object overhead is ~6× for tiny primitives), so `max_size` should be set conservatively for untrusted input — see below. Anchors: `TestTotalSizeLimit` (14 tests).
- **Resource limits are now genuinely configurable — per call, not by attribute rebinding** — `dumps`/`dump` accept `max_depth`; `loads`/`load`/`load_compressed` accept `max_size` and `max_depth`, each defaulting to the module constant. Previously the only "knobs" were the module constants, and rebinding the re-exported `mscs.MAX_DEPTH` / `mscs.MAX_SIZE` silently did nothing (the encoder/decoder read `_core`'s own globals, not the package-level name), so `mscs.MAX_DEPTH = 1` was a no-op. The per-call parameters are the supported, thread-safe mechanism; the module constants remain read-only defaults. Anchors: `test_max_depth_configurable_per_call_decode`, `test_max_depth_configurable_per_call_encode`, `test_module_constant_rebind_has_no_effect`.

- **Forged forward-ref payloads now fail closed** — hand-crafted payloads placing a `_REF` to a slot still under construction in unpatchable positions (dict key, set/frozenset member, self-referential root tuple, Enum value) previously decoded into silently corrupted structures containing `None`. They now raise `MSCDecodeError`, and `loads()` additionally verifies — in both the v1 and v2 branches — that no unresolved placeholder survives decoding. None of these shapes can be produced by the encoder (they would require hashing a cycle). Anchors: `TestForgedPendingRefs` (7 tests).

- **User code never observes the internal sentinel** — Python's attribute protocol (`__setattr__` overrides, data descriptors/properties, custom `__setstate__`) executes user code at assignment time. A pending value is therefore *never assigned*: the deferred fix-up performs the first and only assignment with the real value. `__setstate__` code that *reads* a not-yet-patched attribute of a sibling object gets a plain `AttributeError` (wrapped in `MSCDecodeError`) instead of a sentinel. Found by independent blind review of this fix. Anchors: `test_custom_setattr_never_sees_pending`, `test_property_setter_never_sees_pending`, `test_setstate_copying_nested_pending_attr_fails_closed`, `test_setstate_holding_nested_object_resolves_after_load`.

### Changed
- One legitimate-but-unresolvable shape now fails closed instead of corrupting: a class with a custom `__setstate__` whose state contains a reference to a tuple still under construction (a cycle through a tuple into an opaque `__setstate__`) raises `MSCDecodeError` with guidance, where it previously received `None` silently. Break the cycle through a mutable container, or drop `__setstate__`. Anchor: `test_setstate_object_in_tuple_cycle_fails_closed`.

### Performance
- The per-item pending checks cost ~11% on a container-dense synthetic microbenchmark (2000-key dict of small lists/tuples). On buffer-dominated payloads (tensors, arrays, long strings) the overhead is proportional to container count, not data size, and is noise.

### Backward Compatibility
- Wire format unchanged; the encoder is untouched. All valid v2.x/v1.0 payloads still load. Graphs with cycles through tuples/objects that previously decoded **corrupted** now decode **correctly** from the same bytes.
- New keyword-only parameters (`max_size`, `max_depth`) are additive with backward-compatible defaults. One behavior change: `loads()`/`load()` now reject a blob larger than `max_size` (default 512 MB). A payload that legitimately serializes above 512 MB — rare — must be loaded with an explicit higher `max_size`.

### Tests
- Suite grows from 215 to 284 (66 new regression anchors + 2 behavior controls); zero regressions.

---

## [2.4.1] — 2026-07-06

### Security
- **HMAC authentication bypass via v1 downgrade (Critical)** — `loads()` dispatched v1 payloads (`MSCS\x01`) before any HMAC verification, silently ignoring `hmac_key` and forcing `strict=False`. An attacker could forge an unauthenticated v1 payload and bypass HMAC authentication entirely, and trigger `__setstate__` of registered classes with attacker data. `loads()` now rejects a v1 payload when `hmac_key` is provided (fail-closed), closing the downgrade from a signed v2 payload to an unsigned v1 one. Anchors: `test_hmac_v1_downgrade_rejected`, `test_hmac_v1_object_downgrade_rejected`.
- **Zip-bomb memory-exhaustion DoS in `load_compressed` (Medium)** — `zlib.decompress()` materialized the entire decompressed output before the `MAX_SIZE` check (`bufsize` is a hint, not a cap), so a small crafted payload could exhaust memory despite the guard. Decompression is now incremental and bounded to `MAX_SIZE + 1`, aborting as soon as the limit is crossed; peak memory stays near `MAX_SIZE` regardless of the bomb's true size. Anchor: `test_zip_bomb_bounded_memory`.
- **ENUM tag type confusion (Medium)** — the decoder called `cls(value)` for any registered class referenced by an `ENUM` tag without checking it was an `Enum`, invoking arbitrary constructors with attacker-controlled arguments (beyond the documented `__setstate__` boundary). It now requires `issubclass(cls, Enum)` before instantiating. Anchor: `test_enum_tag_rejects_non_enum_class`.

### Fixed
- **Frozen dataclass round-trip** — a `@dataclass(frozen=True)` encoded correctly but failed to decode: the decoder assigned fields with `setattr()`, which frozen instances forbid (`FrozenInstanceError` → `MSCDecodeError`). The dataclass branch now uses `object.__setattr__()`, matching how dataclass-generated `__init__` populates frozen instances. Anchor: `test_frozen_dataclass_roundtrip`.

### Changed
- v1 payloads now honor the caller's `strict` argument instead of forcing `strict=False`. Under the default `strict=True`, a v1 payload referencing an unregistered class now raises `MSCSecurityError` instead of returning a fallback dict.

### Backward Compatibility
- Wire format unchanged; all valid v2.4/v2.3/v2.2/v2.1/v2.0/v1.0 payloads still round-trip.
- Two behavior changes affect **v1** payloads only: loading a v1 payload with `hmac_key` set is now rejected (it could never be authenticated), and unregistered objects in a v1 payload under the default `strict=True` now raise instead of returning a fallback dict. Load such legacy payloads without `hmac_key` (and with `strict=False` if the fallback dict is required).

### Tests
- Suite grows from 207 to 215 (8 new regression anchors and controls); zero regressions.

---

## [2.4.0] — 2026-04-12

### Added
- **Native `collections.deque` support** — tag `0x1A`. Preserves `maxlen` and supports circular references. Format: `<i>` maxlen (-1 if None) + `<I>` item count + items.

### Fixed
- **`__getstate__`/`__setstate__` ignored on dataclasses** — dataclasses that defined `__getstate__` were serialized by walking their fields directly (via `dataclasses.fields()`), which caused `MSCEncodeError` if any field contained unsupported types (e.g., `deque`). The encoder and decoder now check for `__getstate__`/`__setstate__` **before** checking `is_dataclass`. Priority order: `__getstate__`/`__setstate__` > dataclass fields > `__slots__` > `__dict__`.

### Backward Compatibility
- Wire format is fully backward compatible. Payloads from v2.3, v2.2, v2.1, v2.0, and v1.0 load without changes.
- The `deque` tag (`0x1A`) is new — payloads containing `deque` cannot be read by v2.3 or earlier (forward compatibility is not guaranteed).

---

## [2.3.0] — 2026-04-06

### Added
- **HMAC-SHA256 authentication** — `hmac_key=` parameter in `dumps()`/`loads()`/`dump()`/`load()` for cryptographic payload signing. Uses `hmac.compare_digest()` for timing-safe verification.
- **Anti-downgrade protection** — providing `hmac_key` for an unsigned payload raises `MSCSecurityError`, preventing silent HMAC stripping attacks.
- **Trailing bytes validation** — `loads()` now rejects payloads with unexpected bytes after the serialized object.
- **`MAX_INT_BYTES = 8192`** — integers larger than 8192 bytes (~19,700 decimal digits) are rejected on encode and decode, preventing CPU exhaustion via crafted payloads.
- **Path null byte rejection** — deserialized `Path` objects containing null bytes raise `MSCSecurityError`.
- **Thread-safe registry** — `register()`, `register_alias()`, and `register_module()` now use `threading.Lock`.
- **pytest test suite** — 151 unit tests covering roundtrip, security, edge cases, backward compat, threading, file I/O, HMAC, trailing bytes, and int limits.
- **Hypothesis fuzzing** — 18 property-based tests (3,500+ examples) covering roundtrip, adversarial binary payloads, HMAC tampering, and resource limits.
- **`test` optional dependency** — `pip install mscs[test]` installs `pytest` and `hypothesis`.

### Fixed
- **Tuple/frozenset ref desync** — decoder now reserves ref slots before decoding children, matching encoder order. Previously `('', '')` and similar tuples with shared refs would fail roundtrip.
- **OBJ ref desync** — decoder now reserves ref slot for objects before decoding their state, fixing failures with nested registered classes (e.g., dataclass containing another dataclass).
- **`id()` reuse in OBJ encoder** — temporary state dicts extracted from dataclasses/`__slots__` objects are now pinned to prevent CPython from reusing their `id()`, which caused false ref hits and silent data corruption in nested objects.
- **Top-level optional imports** — `numpy` and `torch` are now imported once at module load, not inside every `_encode()`/`_decode()` call.
- **`load_compressed` bounded read** — now reads at most `MAX_COMPRESSED + 1` bytes instead of unbounded `file.read()`.

### Changed
- `dumps()` signature: added `hmac_key` parameter (backward compatible, defaults to `None`).
- `loads()` signature: added `hmac_key` parameter (backward compatible, defaults to `None`).
- `dump()` and `load()` now use explicit keyword arguments instead of `**kwargs`.
- Flags byte (offset 5): bit 1 now indicates HMAC-SHA256 (32 bytes appended after payload). CRC (bit 0) and HMAC (bit 1) are mutually exclusive.
- `register()` and `register_module()` docstrings now warn that `__setstate__` of registered classes **will execute** during deserialization.

### Backward Compatibility
- Wire format is fully backward compatible. Payloads from v2.2, v2.1, v2.0, and v1.0 load without changes.
- Existing code calling `dumps()`/`loads()` without `hmac_key` works identically.
- `MAX_INT_BYTES` may reject integers that v2.2 accepted (> 8192 bytes / ~19,700 digits). This is intentional for security.

---

## [2.2.1] — 2025-xx-xx

### Fixed
- PyPI project URLs now point to the correct GitHub repository.

---

## [2.2.0] — 2025-xx-xx

### Added
- Native `torch.Tensor` support (tag `0x18`) — serializes dtype, shape, and `requires_grad` without manual numpy conversion.
- `register_alias(old_path, cls)` for backward compatibility with renamed/moved classes.

### Fixed
- `timedelta` now uses dedicated tag `_TIMEDELTA2` (`0x19`), eliminating the ambiguous heuristic between v2.0 and v2.1 formats.
- `_encode_str` validates length against `MAX_STRING`.
- `load_compressed` protected against zip bombs (validates both compressed and decompressed sizes).

### Backward Compatibility
- Retrocompatible with v2.1, v2.0, and v1.0 payloads.

---

## [2.1.0]

### Added
- Native `UUID` support.
- Native `pathlib.Path` support.
- `register_module()` for bulk class registration.
- `copy()` — deep copy via serialization round-trip.
- `inspect()` now shows root tag name.
- Decode error breadcrumbs (path context).

### Fixed
- `timedelta` now encodes days/seconds/microseconds separately (v2.0 lost precision via `total_seconds()` float).
- NumPy dtype validation against whitelist of safe types.

---

## [2.0.0]

### Added
- Class registry (replaces dynamic `importlib`).
- Types: `complex`, `frozenset`, `datetime`/`date`/`time`/`timedelta`, `Decimal`, `Enum`, `bytearray`.
- Circular reference detection and handling.
- Depth and size limits.
- Typed exceptions (`MSCEncodeError`, `MSCDecodeError`, `MSCSecurityError`).
- `benchmark()` utility.
- Optional CRC32 integrity check.

---

## [1.0.0]

- Initial release. Basic serialization of primitives, collections, numpy arrays, and registered objects.
