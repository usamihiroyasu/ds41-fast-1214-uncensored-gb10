# ds41-fast-1214 Uncensored on GB10

[日本語](使い方.md) · [Download the measurements](https://huggingface.co/datasets/hiroyasuusami/ds41-fast-1214-uncensored-gb10) · [Method](RING.md) · [Allocator and tests](allocator/README.md)

[![Four GB10 systems in a direct ring. Same file size, 91,354 offsets moved per rank.](https://usamilab.org/research-media/gb10-en.png)](https://usamilab.org/en/activity/ds41-fast-1214-gb10/)

**A pack can have the expected byte count and still point to the wrong weights.** We ran [OpenUncensored’s DeepSeek V4.1 Flash 1214](https://huggingface.co/OpenUncensored/DeepSeek-V4.1-Flash-1214-Uncensored/tree/2d1d634fd464e987ab41fbe4ce073468192d064b) without requantization on a physical, four-node DGX Spark ring using ds41-fast 0.22.1 with bounded allocation and Sparknet 0.8.0. The engineering question was how to verify the derivative before trusting a successful launch.

## Same file size, 91,354 shifted offsets per rank

The upstream and derivative shard indexes were byte-identical. Repacking changed 124 logical tensors per rank. Four scale entries at layers 2, 3, 7 and 28 exceeded their previous 256-byte-aligned spans. Recomputing the dense layout moved 91,354 of 96,081 offsets per rank. The final data boundary advanced 1,280 bytes, all absorbed by the 64 KiB file alignment.

| Check | How to reproduce it | What it establishes |
|---|---|---|
| One-byte counterexample | `python3 -B -m unittest test_packcheck.Pack.test_relocate -v` | Growing a 256-byte entry to 257 moves the next entry by 256 bytes. Both layouts still occupy 131,072 bytes. |
| Your own pack | `python3 -B packcheck.py 0 /path/to/rank0.ds41` | Read-only check against the pinned manifest. Use the matching rank and file for each of 0–3. |
| Replacement regions | [Readback record](readback.json) | On one host, 496 replacement regions in four sparse files matched independent stored and decoded digests across 5,723,430,826 bytes read. |
| Complete packs before inference | [Four rank checks](data/pack-verification.json) | All four header and table digests matched the predictions. Each rank passed all 124 changed-payload checks with zero further relocations. |
| Physical TP4 | [Run ledger](data/experiment.json) and [telemetry](data/tp4-telemetry.jsonl) | Separate four-device runs with complete packs, including records of two earlier aborted starts. |

**Reading the checker.** For a recognized base pack, expect `mismatches=124` and exit 1. For a matching derivative, require the pinned target table, `checked_payloads=124` and `delta_verified=true` on every rank. The moved-offset count describes the base-to-target calculation. A pack already in the target layout can report zero relocations. Verify full-file digests, the tokenizer and auxiliary data separately. [Layout and build guide](RING.md) · [Allocation changes](allocator/README.md) · [Interactive layout example](https://usamilab.org/en/activity/ds41-fast-1214-gb10/)

## Same derivative, two engines

On 1 January 2027 (JST), we timed each prompt once per engine. All nine answer strings matched across engines, including one error. We report agreement and correctness separately, following the measurement question behind [Dark Current](https://arxiv.org/abs/2606.15610v2). The separate interval trial followed on 2 January.

**One paired run on four NVIDIA GB10 systems.** Both engines got 8 of 9 questions right. Across those nine requests, ds41-fast reduced the sum of response times by 21.97%. With the pauses between requests included, elapsed time fell by 4.93%.

| Same nine prompts, one at a time | TensorFold 1.0.2 | ds41-fast 0.22.1 with bounded allocation |
|---|---:|---:|
| Correct | 8 / 9 | 8 / 9 |
| Sum of response times | 2.582 s | 2.015 s |
| Median response time | 297.6 ms | 241.9 ms |
| First send to final response | 11.876 s | 11.291 s |
| Estimated GPU energy across four devices | 824.6 J | 748.5 J |

The two engines made the same mistake. Asked in Japanese to extract unique even numbers in descending order, both dropped 4 and −8 and wrapped their JSON in a code fence. Leaving out the failed request changes the timing comparison.

**A separate 30-minute observation** used ds41-fast alone. It answered 121 short synthetic requests correctly, with a median of 122.6 ms and a 95th percentile of 176.7 ms. Only 15.96 s of the 1,800.21 s window fell inside request intervals. The first and last requests were scheduled 30 minutes apart. This test covers intermittent operation with one slot. Sustained load, concurrency, long contexts, agent tools and broad accuracy remain open questions.

## Recalculate the numbers offline

Python 3.11, standard library only. The bundled data match the three TP4 tables on the dataset page.

```sh
python3 -B replay.py
python3 -B -m unittest discover -v
```

The replay verifies ordinal continuity, prompt pairing, strict JSON grades, timing, all four ranks and sampling gaps. It checks the one recorded code answer against the exact expression that passed the original AST and example checks. It never runs text supplied by the dataset. NumPy enables extra numerical tests.

| Artifact | What you can check |
|---|---|
| [Requests](data/tp4-requests.jsonl) | Every prompt, answer, reference and duration across the paired and interval experiments |
| [Telemetry](data/tp4-telemetry.jsonl) | Recompute energy and inspect the active time windows |
| [Return](data/tp4-recovery.jsonl) | Compare thermal, power and memory behavior across phases |
| [Experiment ledger](data/experiment.json) | Earlier stops, tested build digest, model revision and settings |

## What happened at startup and on return

Two earlier starts stopped before the candidate accepted any benchmark requests. The first crossed an 8 GiB available-memory threshold. The second lost fresh sensor data. Both are recorded in the experiment ledger. The completed runs used the same revised candidate with 256 MiB allocation steps and separate sensor loops. These trials cannot isolate the effect of either change.

During the interval run, peak GPU temperature reached 59 °C, the hottest monitored thermal zone reached 73.1 °C and the lowest observed available system memory was 17,254 MiB. One device accumulated 4.000459 s of software power capping between baseline stop confirmation and candidate readiness. The counter held steady through measurement and return. No increase in thermal slowdown or hardware power braking was observed. [Counter definitions](https://docs.nvidia.com/deploy/nvidia-smi/index.html#clock-event-reasons-counters) explain why we report these separately.

The previous engine answered a fresh check after restoration. A driver allocation error seen on two prior returns did not recur in the last return. A compatibility warning remained on all four baseline containers. On the coordinator, the [Linux memory pressure](https://www.kernel.org/doc/html/latest/accounting/psi.html) full 10-second average peaked at 15.89% during restoration and subsequently returned to zero. A previous connectivity loss under a different, heavier workload is unresolved. No production-readiness or unattended recovery claim is made.

## How to read the estimates

* The paired run used a fixed order, TensorFold first, on the same four devices. It has one observation per prompt and engine. Cache state, warm-up and order effects may matter. No confidence interval or ranking of general performance follows from it.
* All prompts were synthetic. Requests used temperature 0, thinking disabled, no streaming and at most 72 generated tokens. Response time covers local HTTP submission to receipt. The paired timing sum includes mistakes. Each elapsed window includes pauses. Neither measure includes engine startup.
* Power integration clips each rank's device readings to the shared first-send and last-receive boundaries and sums trapezoids. Device background activity is included. Host clocks reported synchronization, but clock skew was not independently bounded. Treat joules as estimates. Facility and wall-socket energy were not measured.
* Rank IDs are local to the experiment. Times are relative to the first request of each arm. Slightly negative times bracket the first integration boundary. Temperature, power and memory are sampled, so shorter excursions can be missed.
* Weights, compiled binaries, request identifiers, personal prompts, internal addresses and operations logs are excluded. The original checkpoint and its derivative remain subject to their own terms.

## Checking the checkpoint and its arithmetic

Two checkpoints can have the same tensor index and different weights. The following checks cover both checkpoint selection and numerical blind spots.

| Start here | What to expect |
|---|---|
| `python3 -B -m unittest discover -v` | Offline checks using synthetic examples. NumPy enables one additional test. |
| `python3 -B packcheck.py 0 /path/to/rank0.ds41` | Identify the pinned reference pack or verify the changed region of a matching candidate. |
| `python3 -B controls.py --fetch` | Reproduce the CPU negative controls from the two public checkpoints. |

## Single-device observation

In a single call on one NVIDIA GB10, the attention output projection at layer index 12 matched the CPU reference in all **46,080 BF16 values**. The experiment used nine sparse input rows in one batch. The four partial sums were computed on the same GPU.

[Probe data on Hugging Face](https://huggingface.co/datasets/hiroyasuusami/ds41-fast-1214-uncensored-gb10) · [Reproduction script](projection.py) · [Pinned inputs](pins.json)

The single-device projection below is an earlier, separate experiment. It uses a different library from the bounded four-device build.

## Which checkpoint ran?

| Role | Source | Revision |
|---|---|---|
| Base model | [deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522) | `1589ebaad349c28fa53ee02584ff0b48c1728522` |
| Weights under test | [OpenUncensored/DeepSeek-V4.1-Flash-1214-Uncensored](https://huggingface.co/OpenUncensored/DeepSeek-V4.1-Flash-1214-Uncensored/tree/2d1d634fd464e987ab41fbe4ce073468192d064b) | `2d1d634fd464e987ab41fbe4ce073468192d064b` |
| Projection kernel | [knapcio/ds41-fast v0.22.1](https://github.com/knapcio/ds41-fast/releases/tag/v0.22.1) | `9812e0dacb17baf688a02325749a48e6a8707e03` |

The [derivative model card](https://huggingface.co/OpenUncensored/DeepSeek-V4.1-Flash-1214-Uncensored) identifies the original DeepSeek checkpoint as its base. The first revision above pins our comparison copy. The second pins the weights used for the GPU check. We applied no additional quantization. The word *Uncensored* identifies the distribution. This test makes no claim about model behavior.

## What the check can miss

The nine rows activate only 20 of 8,192 input columns. Each 2,048-column partition contains at most one active entry per row. A faulty implementation that keeps just the first nonzero product in each partition would also pass. The CPU negative controls in [RING.md](RING.md) show how different input families catch different faults.

## Reproduce the single-device check

Use Python 3.11 with the standard library. The offline tests check the packed inputs, rounding, malformed downloads, a one-bit difference and an overwritten output boundary.

```sh
python3 -m unittest -v
python3 projection.py --fetch
```

The second command fetches the safetensors header and two byte ranges from the pinned public checkpoint. It checks the tensor layout and SHA-256 hashes, then builds the reference in memory. The expected SHA-256 of the 92,160 output bytes is

```text
49b3a4d3e403473179bdd01f5a46e409299c0b659767b0f8dfdea319ee5ee968
```

### Optional GPU comparison

On an isolated ARM64 Linux system, expose a single GB10 with CUDA 13.0. Obtain the exact [release library](https://github.com/knapcio/ds41-fast/releases/tag/v0.22.1) separately and verify the upstream checksums. The adapter depends on an internal [C++ entry point](https://github.com/knapcio/ds41-fast/blob/v0.22.1/include/ds41_prefill_wob_canon4.cuh). Use only the pinned build in a trusted directory.

```sh
python3 projection.py --fetch --gpu-library ./libds41_fast-v0.22.1-sm121a-cuda130.so
```

The script rejects a different library, mismatched input bytes, non-finite values, writes beyond row nine or any output mismatch. The packaged GPU adapter was prepared after the original isolated run. An independent run of the adapter is pending.

## Arithmetic and controls

- The weight matrix has 5,120 output rows and 8,192 input columns. The scale table has 160 × 256 entries. E4M3 values use E8M0 scales.
- One row is zero, four isolate single input columns and four combine columns from all four partitions. For partial sums a, b, c and d, the reference rounds a+b and c+d to FP32, rounds their sum to FP32, and converts to BF16 with ties to even.
- The CPU digest was recorded before the GPU call. The device synchronized before comparison. Sentinel bytes beyond the active output stayed unchanged.
- An actual four-device ring requires a [Sparknet-enabled build](https://github.com/knapcio/ds41-fast/blob/v0.22.1/docs/switchless-ring.md). The stock CUDA library used here lacks that transport.

## Replicate on another ring

A useful independent check would reverse the engine order on the pinned derivative, keep the same prompt bytes and compare per-request latency and grades. For long generations, report prefill, time to first token and steady decode separately. [Share a reproduction](https://github.com/usamihiroyasu/ds41-fast-1214-uncensored-gb10/issues) with the packer revision, transport, build options and sanitized aggregate counts. Please omit host identifiers, prompts from real users and private logs.

## Reuse

Original code is available under the [MIT License](LICENSE). The original documentation and probe data are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Cite *ds41-fast-1214 Uncensored on GB10*, the repository URL and the version used. Credit the source and indicate changes when redistributing the data. No model weights or third-party binaries are included.

## Preparation

AI assistance was used to prepare the test harness and synthetic inputs, run the experiments, analyze the measurements, and draft the documentation. No independent replication is claimed.
