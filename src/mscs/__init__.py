"""
MSCS — Safe serialization for Python. A secure, fast replacement for pickle.

Usage:
    import mscs

    data = mscs.dumps(obj)
    obj = mscs.loads(data)

    mscs.register(MyClass)  # allow deserialization of custom classes
"""
from mscs._core import (
    # Version
    __version__,
    # Public API
    dump,
    load,
    dumps,
    loads,
    dump_compressed,
    load_compressed,
    copy,
    Registry,
    register,
    register_alias,
    register_module,
    unregister,
    clear_registry,
    list_registered,
    inspect,
    benchmark,
    # Exceptions
    MSCError,
    MSCEncodeError,
    MSCDecodeError,
    MSCSecurityError,
    # Constants (for advanced users)
    MAGIC,
    VERSION,
    MAX_DEPTH,
    MAX_SIZE,
    MAX_COMPRESSED,
    MAX_COLLECTION,
    MAX_STRING,
    MAX_INT_BYTES,
    MAX_HASH_WORK,
    MAX_NDARRAY_DIMS,
    MAX_DIM_DIGITS,
    MAX_CLASS_PATH,
)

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
