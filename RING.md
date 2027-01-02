# Reproducing the four-rank checks

The two checkpoint revisions share the same 7,470,294-byte tensor index. Both map 96,085 names to shards. An index digest can confirm the name map while missing every changed value. This guide separates four questions.

| Question | Evidence you need |
|---|---|
| Did I select the intended weights? | Download digests and per-rank logical and stored tensor digests |
| Did I build the right transport? | Exact sources, Sparknet flag, linked symbols and a successful machine-code check |
| Are four physical devices communicating? | Four distinct devices, process and startup identities, peer topology and completed collectives with counter deltas |
| Does the change help my workload? | Paired independent grades, latency, throughput, energy and uninterrupted operation |

## 1. Check the pack before allocating GPUs

Use an isolated copy of the pinned upstream packer and the checkpoint specified in [pins.json](pins.json). Use its standard TP4 layout, lossless scale coding, original expert order and the matching auxiliary files. Follow the [upstream pack documentation](https://github.com/knapcio/ds41-fast/blob/v0.22.1/docs/running.md). Keep the previous model intact. The reader opens one local file read-only and contacts no services.

```sh
python3 -B packcheck.py 0 /path/to/rank0.ds41
```

Repeat on each host with its rank and local path. Exit 1 with 124 mismatches identifies the reference layout when the table hash also matches the pinned base. An unrecognized table, corrupted payload or invalid format raises an error. A recognized candidate must have exactly 124 checked payloads and `delta_verified` set to true. Check all four results. A match covers the changed region only. Verify the unchanged weights, tokenizer, auxiliary tables and full-file checksums independently.

| Zero-based layer | Pair | TP4 placement | Pairs per rank |
|---|---|---|---:|
| 0–31 | Attention output projection, weight and scale | Replicated | 32 |
| 10–39 | Shared expert output projection, weight and scale | Split by columns | 30 |

Our change set contains 124 logical tensors spanning 40 checkpoint shards. We evaluated all four rank projections and checked 248 scale slices against the upstream encoder and decoder. Four scale entries at layers 2, 3, 7 and 28 each extend beyond their original aligned space. Recomputing 256-byte alignment moves 91,354 of 96,081 offsets per rank. The final data offset shifts by 1,280 bytes. Padding to 64 KiB leaves the total file size unchanged. Overwriting a weight region in place can therefore corrupt its neighbor. Rebuild into a separate destination.

The target table digests in [tp4.json](tp4.json) are predictions computed from the reference tables and verified replacement bytes. On one host we also wrote the replacement regions at their calculated offsets in four anonymous sparse files, synchronized them, requested page-cache eviction and read them back. All 496 stored and decoded fingerprints matched the independent calculation. The [5,723,430,826 bytes read back](readback.json) cover only the replacements. Cache eviction is advisory. This test cannot establish durable storage or validate the untouched regions. The later TP4 runs used complete packs. This early extent check alone cannot verify them. Different packing orders and versions require their own manifest. Each layout row in the companion dataset describes a calculation, with `materialized=false`.

### Compare predicted and observed tables

[Four rank checks](data/pack-verification.json) records the header and table digests from the complete packs used for the experiment. The predictions are in [tp4.json](tp4.json). Run the following from the repository root to compare the published records offline.

```python
import json
from pathlib import Path

plan = json.loads(Path("tp4.json").read_text())
observed = json.loads(Path("data/pack-verification.json").read_text())
assert observed["revision"] == plan["revision"]
assert [r["rank"] for r in observed["ranks"]] == list(range(4))
for row in observed["ranks"]:
    spec = plan["ranks"][row["rank"]]
    assert row["header_table_sha256"] == spec["target"] != spec["base"]
    assert row["checked_payloads"] == len(spec["changes"]) == 124
    assert row["delta_verified"] and row["mismatches"] == 0
    assert row["entries_relocated_on_target_recheck"] == 0
print("4 matching tables, 496 changed payloads checked at pack time")
```

The 91,354 shifts describe conversion from the base layout. Zero shifts on recheck mean the completed target already has the predicted offsets. This snippet compares records. Use the checker above to read actual pack bytes.

### Cable plan

Each endpoint in `ring_links` is a pair of rank and physical port. With the rear panel facing you, port 0 is nearer the ordinary Ethernet jack and port 1 is farther out. These are bidirectional links. The order below describes walking the ring.

| Rank | Port | Adjacent rank | Port |
|---:|---:|---:|---:|
| 0 | 0 | 1 | 1 |
| 1 | 0 | 2 | 1 |
| 2 | 0 | 3 | 1 |
| 3 | 0 | 0 | 1 |

See [NVIDIA’s physical port guide](https://build.nvidia.com/playbooks/connect-multiple-sparks/cable-devices) and the [pinned transport map instructions](https://github.com/knapcio/ds41-fast/blob/v0.22.1/docs/switchless-ring.md#cable-and-address-plan). Each physical cable exposes two device pairs. Counting the devices as separate cables would double the physical link count.

## 2. Rebuild the native ring library

This section describes the unmodified reference build. The paired and interval trials used a different build. See the [allocator notes](allocator/README.md) and [experiment ledger](data/experiment.json) for the changes.

Use a new working directory on an isolated ARM64 Linux builder with CUDA 13.0, make, a C++17 compiler, verbs development headers and Python 3. These steps follow the [upstream four-device cable-ring guide](https://github.com/knapcio/ds41-fast/blob/v0.22.1/docs/switchless-ring.md). The library used in the single-GPU projection check has a different digest and lacks the ring backend.

```bash
set -euo pipefail
git clone https://github.com/knapcio/ds41-fast.git engine
git -C engine checkout --detach 9812e0dacb17baf688a02325749a48e6a8707e03
git clone https://github.com/christopherowen/dgx-spark-networking.git transport
git -C transport checkout --detach af9b91502e7208d1e9d18947d6cac061193f450e
export CUDA_HOME=/usr/local/cuda-13.0
export PATH="$CUDA_HOME/bin:$PATH"
export SPARKNET_DIR="$PWD/transport"
cd engine
make CUDA_HOME="$CUDA_HOME" SPARKNET_DIR="$SPARKNET_DIR" cuda-toolchain-check
make -j2 CUDA_HOME="$CUDA_HOME" SPARKNET_DIR="$SPARKNET_DIR" lib-cuda
readelf -d build/libds41_fast.so
sha256sum build/libds41_fast.so
cuobjdump -sass build/libds41_fast.so | python3 -B tests/check_early_reads.py --all 13.0
```

Verify the compiler, supported architecture and library versions on all four target hosts. Never substitute a prebuilt switched-network library. Use the same library build on every rank. Check the non-interactive locked-memory limit and review the current host prerequisites before reserving hardware. Preserve a known-good boot and rollback path. The upstream machine-code check covers a defined list of kernel buffers.

[Build receipt](ring-build.json) · ARM64, CUDA 13.0.88, GCC 14.2.0, sm_121a. The digest identifies this individual build. Another compiler environment can emit a different binary. The upstream check passed for the listed buffers.

### Host-side controls

```bash
for t in sparknet_config ring4_ag ring4_paired_rs ring4_opt ring4_hardening startup_agree startup_sockets
do
    make CXX=g++ CXXFLAGS='-std=c++17 -O2 -Wall -Wextra -Iinclude' "build/test_${t}_host"
    "build/test_${t}_host"
done
```

These seven host suites passed in an isolated ARM64 environment with GCC 14.2.0. The socket tests use loopback and the transport tests use stand-ins or host threads. Examples include a missing rank, a failed post and inconsistent startup settings. A real cable fault, GPU kernel completion and host power loss remain outside their scope.

## 3. Challenge the numerical check

The single-call result has a blind spot. A deliberately incorrect accumulator that keeps only the first active term per partition passes all nine sparse rows. This optional CPU check downloads two small weight regions from each pinned checkpoint and validates the output digests and fault counts in [controls.json](controls.json). It requires NumPy and never calls a GPU.

```sh
python3 -B controls.py --fetch
```

| CPU input | BF16 words compared | Wrong if only first term kept | Wrong if lane 1 dropped |
|---|---:|---:|---:|
| Nine sparse vectors | 46,080 | 0 | 5,097 |
| Two endpoints per block in each partition | 327,680 | 326,074 | 0 |
| Three dense vectors, sampled output channels | 240 | 240 | 239 |

The paired inputs hit the endpoints of all 256 scale blocks. They miss the second lane. The dense case uses all 8,192 columns and samples the first and last output channels of each 128-channel tile. These counts measure sensitivity to injected mistakes. They provide no estimate of model accuracy.

## 4. Compare complete runs

Before starting, freeze the exact tokenizer, prompts, task order, seeds, stop criteria, cache conditions, independent evaluator and limits. Preserve all interrupted trials in a separate ledger. Record load, warm-up and service interruption separately. Compare matched conditions within each workload class and change the execution order across repetitions. Require all four healthy ranks and an independent recovery path.

Use [test_metrics.py](test_metrics.py) and [test_power.py](test_power.py) for the JSON schema. Generate a synthetic example locally from the repository root.

```sh
python3 -B -c 'import json,test_power; print(json.dumps(test_power.example()))' > example.json
python3 -B power.py example.json
python3 -B metrics.py example.json
```

The example is deliberately synthetic. The paired summary counts tasks solved by both engines, each engine alone and neither engine. The paired latency ratio uses only tasks both got right. The full workload ratio retains unsuccessful attempts. Both ratios divide TensorFold time by ds41-fast time. The reporter checks topology, matching model and settings, request order and grading evidence. Independently authenticate each receipt. A missing event invalidates a pair. A timeout counts in elapsed time and in the denominator. The first content timestamp starts decode timing. Use token timestamps only when measured. Report p95 only at 20 or more observations per condition. Include wrong accepts, unresolved work and correct tasks per hour alongside throughput.

The energy estimate integrates device readings in watts over the same elapsed window in milliseconds, clips the endpoints by linear interpolation and sums joules across ranks. All four traces must bracket the run, with at least two intervals, no gaps over 2 seconds and clock alignment error at most 100 ms. These are recommendations for a future replication. The recorded trial lacks an independent skew bound, so its energy estimates do not meet that stricter timing criterion. Report sensor scope, polling cadence and uncertainty. Use a separately synchronized meter for wall energy.

[observer.py](observer.py) replays JSON lines of four-rank frames using the format in [test_observer.py](test_observer.py). A frame must contain four entries tagged with their rank, two neighbors per rank and fresh timestamps. The example flags two consecutive readings at or above 84 °C or one at or above 85 °C. These conservative study triggers are specific to this setup. A replay cannot enforce a live deadline, interrupt work or restore a failed host. Keep an independent watchdog outside the tested process.

For a useful comparison, publish the attempted case count, paired differences, unsuccessful runs, elapsed observation window, uncertainty, and recovery evidence. Supply the exact revision, hardware and software versions, along with anonymized raw measurements. Never infer a four-device speedup from one GPU or a host-only test.
