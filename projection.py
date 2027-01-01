"""Reproduce one layer-12 projection with a sparse, scalar CPU reference."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
from urllib.request import Request, urlopen

PINS = json.loads(Path(__file__).with_name("pins.json").read_text(encoding="utf-8"))
SHARD = "model-00015-of-00048.safetensors"
TOTAL_BYTES = 7_415_464_752
URL = f"https://huggingface.co/{PINS['source']}/resolve/{PINS['source_revision']}/{SHARD}"
K, N = 8192, 5120
QUARTER, BLOCK = 2048, 32
# (zero-based column, signed coefficient). All other input entries are zero.
ROWS = (
    (),
    ((0, 1),),
    ((2079, -1),),
    ((4128, 1),),
    ((8191, 1),),
    ((2047, -2), (2048, 0.5), (4096, -1), (6144, 2)),
    ((31, 0.5), (3320, -1), (4976, 2), (7132, 0.5)),
    ((188, -1), (3999, -2), (6016, 0.5), (8001, 1)),
    ((77, 2), (2204, 0.5), (5333, -1), (6194, -2)),
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def check_digest(name, data):
    if sha(data) != PINS["sha256"][name]:
        raise ValueError(f"Digest mismatch for {name}")


def byte_range(start, stop):
    """Request an exact half-open interval. Reject full-shard responses."""
    if not 0 <= start < stop <= TOTAL_BYTES or stop - start > N * K:
        raise ValueError("Invalid interval")
    interval = f"{start}-{stop - 1}"
    headers = {"Range": f"bytes={interval}", "Accept-Encoding": "identity"}
    with urlopen(Request(URL, headers=headers), timeout=90) as response:
        valid = (
            response.status == 206
            and response.url.startswith("https://")
            and response.getheader("Content-Range") == f"bytes {interval}/{TOTAL_BYTES}"
        )
        if not valid:
            raise ValueError("The server did not honor the requested range")
        data = response.read(stop - start + 1)
    if len(data) != stop - start:
        raise ValueError("Unexpected response length")
    return data


def fetch_weights():
    length = int.from_bytes(byte_range(0, 8), "little")
    if not 0 < length < 2**20:
        raise ValueError("Unexpected safetensors header length")
    header = json.loads(byte_range(8, 8 + length))
    parts = []
    for name, key, dtype, shape in (
        ("weight", "W", "F8_E4M3", [N, K]),
        ("scale", "WS", "F8_E8M0", [N // BLOCK, K // BLOCK]),
    ):
        field = header[f"layers.12.attn.wo_b.{name}"]
        start, end = field["data_offsets"]
        if (field["dtype"], field["shape"], end - start) != (dtype, shape, math.prod(shape)):
            raise ValueError(f"Unexpected tensor layout for {name}")
        raw = byte_range(8 + length + start, 8 + length + end)
        check_digest(key, raw)
        parts.append(raw)
    if 255 in parts[1]:
        raise ValueError("Invalid E8M0 scale")
    return tuple(parts)


def activations():
    data = bytearray(len(ROWS) * K)
    scales = bytearray([127]) * (len(ROWS) * K // BLOCK)
    for row, entries in enumerate(ROWS):
        if len({column // QUARTER for column, _ in entries}) != len(entries):
            raise ValueError("Overlapping active quarters")
        for column, value in entries:
            data[row * K + column] = 0x38 if value > 0 else 0xB8
            scales[(row * K + column) // BLOCK] = 127 + {0.5: -1, 1: 0, 2: 1}[abs(value)]
    check_digest("A", data)
    check_digest("AS", scales)
    return bytes(data), bytes(scales)


def e4m3(byte):
    """Decode E4M3 finite values, including subnormals."""
    if not 0 <= byte <= 255 or byte & 127 == 127:
        raise ValueError("Invalid E4M3 value")
    exponent, fraction = divmod(byte & 127, 8)
    value = math.ldexp(8 + fraction, exponent - 10) if exponent else fraction / 512
    return -value if byte >= 128 else value


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def bf16(x):
    """Convert an FP32 value to BF16 bits, rounding ties to even."""
    bits = struct.unpack("<I", struct.pack("<f", x))[0]
    return (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16


def reference(weights, scales):
    # The CPU works directly from signed coefficients, independently of GPU packing.
    out = bytearray()
    for row in ROWS:
        for n in range(N):
            partial = [0.0] * 4
            for k, coefficient in row:
                scale = scales[(n // BLOCK) * (K // BLOCK) + k // BLOCK] - 127
                partial[k // QUARTER] = math.ldexp(coefficient * e4m3(weights[n * K + k]), scale)
            a, b, c, d = partial
            total = f32(f32(a + b) + f32(c + d))
            out.extend(struct.pack("<H", bf16(total if total else 0.0)))
    return bytes(out)


def compare(expected, received):
    if len(expected) != len(received) or len(expected) != 2 * N * len(ROWS):
        raise ValueError("Output shape mismatch")
    return sum(expected[k:k + 2] != received[k:k + 2] for k in range(0, len(expected), 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", required=True,
                        help="Read two public tensor ranges and the shard header into memory")
    parser.add_argument("--gpu-library", type=Path,
                        help="Also run one GPU check with the pinned ARM64 library")
    args = parser.parse_args()
    a, asc = activations()
    w, ws = fetch_weights()
    expected = reference(w, ws)
    if sha(expected) != PINS["CPU_BF16_digest"]:
        raise ValueError("CPU result differs from the published digest")
    print(f"CPU reference matched  {sha(expected)}", flush=True)
    if args.gpu_library:
        from gpu import project
        got = project(args.gpu_library, a, asc, w, ws)
        n = compare(expected, got)
        print(f"GPU mismatches  {n} / {N * len(ROWS)}")
        if n or sha(got) != PINS["GPU_BF16_digest"]:
            raise ValueError("GPU result differs from the reference")


if __name__ == "__main__":
    main()
