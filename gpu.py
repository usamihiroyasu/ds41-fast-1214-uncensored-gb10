"""Optional ARM64 CUDA 13 adapter for the pinned ds41-fast release."""

import ctypes as ct
from contextlib import ExitStack
import os
import platform
import struct

from projection import BLOCK, K, N, ROWS, check_digest

# Internal C++ ABI from include/ds41_prefill_wob_canon4.cuh, v0.22.1 only.
LAUNCH = (
    "_ZN4ds4118prefill_wob_canon435launch_prefill_wob_contig_for_world"
    "EiPKhS2_S2_S2_P13__nv_bfloat16iiPfP11CUstream_stNS0_11TileVariantEb"
)
M = len(ROWS)
OUTPUT = M * N * 2
PADDING = b"\xff" * ((128 - M) * N * 2)


def validate_output(data):
    if len(data) != OUTPUT + len(PADDING) or data[OUTPUT:] != PADDING:
        raise ValueError("Unexpected length or writes beyond the last row")
    active = data[:OUTPUT]
    if any(word & 0x7F80 == 0x7F80 for word, in struct.iter_unpack("<H", active)):
        raise ValueError("Non-finite BF16 output")
    return active


def project(path, a, asc, w, ws):
    """Run one dispatch on device 0 and return the active BF16 bytes."""
    path = path.resolve(strict=True)
    if path.stat().st_size != 40_562_112:
        raise ValueError("Unexpected library size")
    check_digest("lib", path.read_bytes())
    inputs = (a, asc, w, ws)
    sizes = (M * K, M * K // BLOCK, N * K, N * K // BLOCK**2)
    for key, data, size in zip(("A", "AS", "W", "WS"), inputs, sizes):
        if len(data) != size or not isinstance(data, bytes):
            raise ValueError(f"Unexpected buffer for {key}")
        check_digest(key, data)
    if platform.system() != "Linux" or platform.machine() != "aarch64":
        raise RuntimeError("Requires Linux on ARM64")

    runtime = ct.CDLL("libcudart.so.13")
    ptr, integer, size_t = ct.c_void_p, ct.c_int, ct.c_size_t
    ip = ct.POINTER(integer)
    copy = [ptr, ptr, size_t, integer]

    def cuda(name, signature, *args):
        function = getattr(runtime, "cuda" + name)
        function.argtypes = signature
        function.restype = integer
        status = function(*args)
        if status:
            raise RuntimeError(f"cuda{name} failed with status {status}")

    count, version = integer(), integer()
    cuda("GetDeviceCount", [ip], ct.byref(count))
    cuda("RuntimeGetVersion", [ip], ct.byref(version))
    if count.value != 1 or version.value != 13000:
        raise RuntimeError("Expose exactly one device and use CUDA 13.0")
    cuda("SetDevice", [integer], 0)
    for attribute, required in ((75, 12), (76, 1)):
        value = integer()
        cuda("DeviceGetAttribute", [ip, integer, integer], ct.byref(value), attribute, 0)
        if value.value != required:
            raise RuntimeError("Expected compute capability 12.1")

    library = ct.CDLL(str(path), mode=os.RTLD_NOW | os.RTLD_LOCAL)
    launch = getattr(library, LAUNCH)
    launch.argtypes = [integer, ptr, ptr, ptr, ptr, ptr, integer, integer,
                       ptr, ptr, integer, ct.c_bool]
    launch.restype = None
    sentinel = b"\xff" * OUTPUT + PADDING
    result = ct.create_string_buffer(len(sentinel))
    with ExitStack() as cleanup:
        buffers = []
        for data in (*inputs, sentinel):
            device = ptr()
            cuda("Malloc", [ct.POINTER(ptr), size_t], ct.byref(device), len(data))
            cleanup.callback(cuda, "Free", [ptr], device)
            buffers.append(device)
            cuda("Memcpy", copy, device, ct.c_char_p(data), len(data), 1)
        cuda("DeviceSynchronize", [])
        # Four logical partial sums, T128x128_Smem2S, no TMA.
        launch(4, *buffers, M, N, None, None, 2, False)
        cuda("GetLastError", [])
        cuda("DeviceSynchronize", [])
        cuda("Memcpy", copy, result, buffers[-1], len(result), 2)
    return validate_output(result.raw)
