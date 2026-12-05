# GPT-NeoX residual multiplier verification

All **69 selected GPT-NeoX tests passed** on `aflah02:residual_multipliers` at `2f64a3a` on 2026-12-05. This repository records the three review findings from `e949a77`, the behavior chosen for each, and the results on the updated branch. [Reviewed fixes](https://github.com/aflah02/gpt-neox/commit/2f64a3abff3cd3daa6c642c9d92059560d14c348) · [Detailed findings](FINDINGS.md) · [Pytest output](runs/2f64a3a/repository-tests.log)

| Operation | Verified behavior at `2f64a3a` |
| --- | --- |
| Load training YAML | Both multipliers must be finite and positive. Each field rejected NaN, both infinities, zero, and a negative value. A value of `0.5` produced 4,096 finite logits for each control. |
| Export to Hugging Face | NeoX, Llama, and Mistral each rejected four configurations, including implicit CompleteP depth scaling and an explicit non-default multiplier that cancels that scaling. A GPT-NeoX export with explicit unit multipliers and unit depth scaling matched native logits within `1.20e-7`. |
| Resume a native checkpoint | Sequential and one-stage pipeline checkpoints saved both multipliers. Matching settings reproduced identical logits. Omitting either setting raised an error. Checkpoints with the two metadata fields removed still loaded. |
| Export with different YAML | For both checkpoint layouts, the exported logits matched a native model using the multiplier values implied by the supplied YAML. HF export treats that YAML as authoritative. |

The FP32 probes use a two-layer model, eight input tokens, and a local character tokenizer. The sequential resume check includes one AdamW step. The log records the field, configuration, or checkpoint layout for each observation. [Probe output](runs/2f64a3a/probes.log) · [Probe implementation](probe.py)

The original review also ran four BF16 forward and backward checks on two tensor-parallel H100 PCIe GPUs. All four passed on `e949a77` across sequential and GPT-J residual layouts, with bias/dropout fusion enabled and disabled. The transformer and parameterization implementations are identical at the two tested revisions. [GPU output at e949a77](runs/e949a77/tensor-parallel.log) · [GPU check](tensor_parallel.py) · [Original review snapshot](https://github.com/aflah02/ResidualMultipliersTesting-NeoX/tree/b2092dc711436d5395ea777e0d7f54f2ba25f265)

## Reproduce

Clone the testing repository under `logs/` in a GPT-NeoX checkout. The following commands select the exact NeoX revision used for the current results.

```bash
git clone --branch residual_multipliers https://github.com/aflah02/gpt-neox.git
cd gpt-neox
git switch --detach 2f64a3abff3cd3daa6c642c9d92059560d14c348
git clone https://github.com/aflah02/ResidualMultipliersTesting-NeoX.git logs/residual_multipliers_testing
```

The runner expects a local NeoX Docker image and defaults to `gpt-neox:te`. Set `GPT_NEOX_IMAGE` to use another image. The recorded environment used Python 3.10.12, PyTorch `2.3.0a0+ebedce2`, DeepSpeed `0.16.5+91d1c55b`, and Transformers `4.51.3`. For a Python 3.10 image that needs the pinned Hugging Face packages, the runner can mount this optional package directory. [Runner](run.sh) · [Recorded versions](runs/2f64a3a/probes.log)

```bash
export HF_DEPS="$(mktemp -d)"
uv pip install --no-deps --python-version 3.10 --target "$HF_DEPS" \
  transformers==4.51.3 tokenizers==0.21.1 huggingface-hub==0.30.2
```

From the GPT-NeoX checkout, run any of these commands. Each writes its results to the terminal and returns a nonzero status if a check fails.

```bash
bash logs/residual_multipliers_testing/run.sh unit
bash logs/residual_multipliers_testing/run.sh probe
bash logs/residual_multipliers_testing/run.sh main-export
bash logs/residual_multipliers_testing/run.sh tp
```

`unit` runs the selected repository tests. `probe` verifies the current fixes. `main-export` checks out the original `main` commit (`1a84247`) inside the container and reproduces its CompleteP export discrepancy. Those three commands use CPU. `tp` uses GPUs 0 and 1. [Baseline export output](runs/1a84247/main-export.log)
