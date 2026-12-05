# Residual multipliers branch review

Reviewed `aflah02:residual_multipliers` at `e949a77` against `upstream/main` at `1a84247` on 2026-12-05. The review found three issues. Hugging Face export can lose CompleteP depth scaling, checkpoint resume can silently accept different residual multipliers, and non-finite multipliers pass YAML validation. The silent CompleteP export also reproduces on `main`. [Findings, source lines, and measured impact](FINDINGS.md)

## Verification

| Check | Result | Evidence |
| --- | --- | --- |
| Repository tests | **69 passed**, including all 16 new tests. The run covered native sequential and GPT-J blocks, bias settings, Granite decoder parity, CompleteP, config loading, and pipeline checkpoint export. | [Pytest output](repository-tests.log) |
| Two-rank BF16 tensor parallelism | **4 passed** on two H100 PCIe GPUs. Both residual layouts matched exact forward values and gradients for the input and both output biases, with bias/dropout fusion enabled and disabled. The test used zero dropout and constant branch outputs to make the expected values exact. | [GPU output](tensor-parallel.log) · [Test](tensor_parallel.py) |
| Checkpoint and config reproductions | One native AdamW step, DeepSpeed save and resume, HF CLI export and reload, and YAML validation on a two-layer FP32 model. | [Branch output](probes.log) · [Reproduction](probe.py) |
| Base revision | The same depth-scaled model reproduced the HF logit mismatch on `1a84247`. The unit-scale control matched on both revisions. | [Main output](main-export.log) |

## Reproduce

Run the following commands from the GPT-NeoX checkout. The runner uses the local `gpt-neox:te` image. The recorded environment had Python 3.10.12, PyTorch `2.3.0a0+ebedce2`, DeepSpeed `0.16.5+91d1c55b`, and Transformers `4.51.3`. On this host, the following package directory supplies the repository-pinned Transformers version. An image containing those packages can run with `HF_DEPS` unset. [Runner](run.sh)

```bash
export HF_DEPS=/tmp/neox-output-bias-hf-4HE5iM/packages
bash logs/residual_multipliers_testing/run.sh unit
bash logs/residual_multipliers_testing/run.sh probe
bash logs/residual_multipliers_testing/run.sh main-export
bash logs/residual_multipliers_testing/run.sh tp
```

The first three commands run on CPU. The last uses GPUs 0 and 1. The reproduction script asserts the behavior of the reviewed revision, including the mismatches. Its `OBS` lines give the measurements. The base comparison extracts the pinned commit inside the container and leaves the working branch checked out.
