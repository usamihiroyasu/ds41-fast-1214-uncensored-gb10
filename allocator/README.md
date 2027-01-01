# Staged device memory allocation

The candidate build changes the large-slab path in one pinned checkout. It reserves a virtual address range and creates physical mappings in steps of at most 256 MiB. Each step checks both the initial memory budget minus committed bytes and the current host MemAvailable. The code keeps 12 GiB plus 1 GiB in reserve, pauses for 5 ms after each successful step, and rejects unsupported allocation sizes. These settings reflect the measured hardware. They do not establish portable safety margins.

## Try nine offline cases

From the repository root, using a C++17 compiler on Linux or macOS, keep assertions enabled.

```sh
c++ -std=c++17 -Wall -Wextra -Werror -Iallocator allocator/policy_test.cpp -o policy-check
./policy-check
```

The test stubs model the driver. They cover a normal run, insufficient initial headroom, failed physical creation, mapping and access setup, a mid-load drop, a stale monitor, unsupported granularity and a flat memory reading. A passing test ends with `PASS 9 allocation cases`. It cannot validate an actual GPU driver.

## Inspect the exact change

Use the pinned engine revision from [the build guide](../RING.md). From this repository, with that checkout in `engine`, generate a new source file to inspect.

```sh
python3 -B allocator/prepare.py engine/src/pack_vmm_loader.cpp candidate_loader.cpp
diff -u engine/src/pack_vmm_loader.cpp candidate_loader.cpp
```

The script checks the input and output digests and refuses to replace an existing file. The expected diff adds the header and the bounded allocator branch. In a clean experimental checkout, the generated source takes the place of `src/pack_vmm_loader.cpp` and `bounded.hpp` belongs in `include/`. The original engine remains a separate project with its own license.

The [build receipt](../ring-build.json) describes the reference library. The [trial ledger](../data/experiment.json) pins the bounded library used for both completed TP4 measurements. Library digests depend on the compiler environment.

The live allocator expects an external supervisor. The absolute file named by `DS41_TRIAL_LEASE` holds the oldest recent sensor start time in local CLOCK_MONOTONIC nanoseconds. The lease must be fresh within 1.8 seconds. During the trial the supervisor monitored memory, temperature, GPU power, link counters, kernel events and controller health independently and stopped on faults. The lease check in this header applies during allocation. The header alone does not monitor a running service or recover a failed machine. No deployment or lease-writing tools are distributed here.
