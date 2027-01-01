"""Read-only ds41-fast 1214 TP4 delta check. No downloads and no CUDA calls."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct

HEADER = struct.Struct("<8sIIIIQQQQ32s24s")
ENTRY = struct.Struct("<128sIIII4QQQQ32s")
REVISION = "2d1d634fd464e987ab41fbe4ce073468192d064b"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def align(n, step):
    return (n + step - 1) // step * step


def checksum(data):
    return hashlib.sha256(data).hexdigest()


def layout(header, table, rank, actual, expected):
    """Compute header + index for a separate pack. No output pack is written."""
    head = list(HEADER.unpack(header))
    magic, version, r, world, flags, count, pos, start, total, index, pad = head
    check((magic, version, r, world, flags) == (b'DS41PACK', 1, rank, 4, 15), 'rank or format')
    check(0 <= rank < 4 and count == expected['entries'] and index.hex() == expected['index'], 'index')
    check(pad == bytes(24) and actual == total and pos == HEADER.size and
          len(table) == count * ENTRY.size and start == align(pos + len(table), 65536), 'header')
    new = bytearray()
    changes = expected['changes']
    # Only the standard dense writer layout is supported. Reject gaps and overlaps.
    seen = set()
    old = cursor = start
    wrong = []
    larger = []
    moved = 0
    entries = {}
    for item in ENTRY.iter_unpack(table):
        row = list(item)
        raw = row[0].rstrip(b'\0')
        check(raw and b'\0' not in raw and len(raw) < 128 and raw not in seen, 'duplicate or invalid name')
        seen.add(raw)
        name = raw.decode()
        off, size, logical = row[9:12]
        check(off == align(old, 256) and 0 < size <= actual - off and logical > 0, 'extent')
        old = off + size
        row[9] = align(cursor, 256)
        moved += int(row[9] != off)
        if name in changes:
            ref = changes[name]
            check(row[1:9] == ref['meta'] and logical == ref['bytes'], 'shape or type')
            if row[-1].hex() != ref['logical'] or size != ref['size']:
                wrong.append(name)
            if ref['size'] > align(size, 256):
                larger.append(name)
            row[10], row[-1] = ref['size'], bytes.fromhex(ref['logical'])
            entries[name] = (off, size)
        cursor = row[9] + row[10]
        new.extend(ENTRY.pack(*row))
    check(entries.keys() == changes.keys() and align(old, 65536) == actual, 'missing tensor or padding')
    head[8] = align(cursor, 65536)
    return dict(rank=rank, table_sha256=checksum(header+table), mismatches=len(wrong),
                crossings=larger, entries_relocated=moved, planned_bytes=head[8],
                planned_sha256=checksum(HEADER.pack(*head)+new)), entries


def inspect_pack(path, rank, manifest):
    check(manifest['revision'] == REVISION and 0 <= rank < 4, 'revision or rank')
    expected = manifest['ranks'][rank]
    check(expected['entries'] == 96081 and len(expected['changes']) == 124, 'manifest')
    return verify_file(path, rank, expected)


def verify_file(path, rank, expected):
    with Path(path).open('rb') as f:
        before = os.fstat(f.fileno())
        header = f.read(HEADER.size)
        table = f.read(ENTRY.size * expected['entries'])
        result, entries = layout(header, table, rank, before.st_size, expected)
        check(result['table_sha256'] in [expected['base'], expected['target']], 'unknown table')
        result['checked_payloads'] = 0
        if not result['mismatches']:
            check(result['table_sha256'] == expected['target'], 'wrong target')
            for name, (offset, size) in entries.items():
                f.seek(offset)
                check(0 < size <= 48_000_000 and checksum(f.read(size)) ==
                      expected['changes'][name]['stored'], 'payload mismatch: '+name)
                result['checked_payloads'] += 1
        after = os.fstat(f.fileno())
        fields = ('st_dev', 'st_ino', 'st_mtime_ns', 'st_ctime_ns', 'st_size')
        final = Path(path).stat()
        check(all(getattr(before,k)==getattr(after,k)==getattr(final,k)
                  for k in fields), 'file changed')
        result['delta_verified'] = result['checked_payloads'] == len(expected['changes']) > 0
        return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('rank', type=int, choices=range(4))
    p.add_argument('pack', type=Path)
    args = p.parse_args()
    manifest = json.loads(Path(__file__).with_name('tp4.json').read_bytes())
    result = inspect_pack(args.pack, args.rank, manifest)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result['delta_verified'] else 1)


if __name__ == '__main__':
    main()
