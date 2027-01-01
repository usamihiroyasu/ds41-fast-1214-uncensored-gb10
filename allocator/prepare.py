"""Create a new file from the pinned upstream source. Never overwrite an input."""
import hashlib
import sys
from pathlib import Path

def patch(s):
    if hashlib.sha256(s.encode()).hexdigest() != 'd87aa0afcd2b3cc96269f77b0ee5916fb6e909521f52d66c8221714ed5970c07':
        raise ValueError('source revision or line endings differ')
    s2 = s.replace('#include <cuda_runtime_api.h>', '#include <cuda_runtime_api.h>\n#include "bounded.hpp"')
    old = 'return cudaMalloc(&p, bytes) == cudaSuccess && p != nullptr;'
    insert = '''if (bytes >= 64ULL * 1024 * 1024 * 1024) {
            if (from.alloc || from.release) return false;
            p = bounded170::take(bytes,rank);
            if (p) give_back = bounded170::release;
            return p != nullptr;
        }
        '''
    out = s2.replace(old, insert + old)
    if hashlib.sha256(out.encode()).hexdigest() != '33fca1d1926ac5dcf241f721fbf2c8370c2a00984998dc5e594b0bdf67e107fb':
        raise ValueError('output mismatch')
    return out

if __name__ == '__main__':
    _, source, dest = sys.argv
    value = patch(Path(source).read_bytes().decode())
    with Path(dest).open('xb') as out:
        out.write(value.encode())
