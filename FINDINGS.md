# Residual multiplier review findings

The original review compared `e949a77` with EleutherAI `main` at `1a84247`. The follow-up checked `2f64a3a`. Logit differences below are maximum absolute differences over 4,096 FP32 logits on the same eight input tokens. [Current results and reproduction](README.md) · [Original probes](runs/e949a77/probes.log)

## 1. Hugging Face export and CompleteP depth scaling

On `e949a77`, a two-layer CompleteP model with base depth one and default exponent one scaled each branch by **0.5**. The supplied YAML omitted both new multipliers. The CLI exported a GPT-NeoX model with unit scaling, producing a **0.169641** logit difference. A base-depth-two control with identical weights matched within **1.20e-7**. The probe matched the attention, embedding, and readout scales to isolate the residual calculation. The same discrepancy reproduced on the original `main`. [Original export guard](https://github.com/aflah02/gpt-neox/blob/e949a77477ff9e50af2897ca9aa90484bc14ba68/tools/ckpts/convert_neox_to_hf.py#L539-L546) · [Original measurements](runs/e949a77/probes.log) · [Main comparison](runs/1a84247/main-export.log)

At `2f64a3a`, all three supported targets reject a non-default configured stream or branch multiplier. They also reject CompleteP configurations with unequal model and base depths. The explicit-value rule applies even when a configured multiplier of `2.0` cancels a depth factor of `0.5`. The probe verified all twelve rejections and reloaded a compatible GPT-NeoX export with explicit `1.0` multipliers. Its largest logit difference was **1.19e-7**. [Current export guard](https://github.com/aflah02/gpt-neox/blob/2f64a3abff3cd3daa6c642c9d92059560d14c348/tools/ckpts/convert_neox_to_hf.py#L289-L307) · [Current CLI results](runs/2f64a3a/probes.log)

## 2. Native checkpoint resume with different multipliers

On `e949a77`, a sequential checkpoint saved after one AdamW step with stream `0.75` and branch `0.25` could resume at iteration one with either setting omitted. At `2f64a3a`, native checkpoints store both configured scalars as fixed model arguments. The loader compares the saved fields with the current configuration. [Checkpoint writer](https://github.com/aflah02/gpt-neox/blob/2f64a3abff3cd3daa6c642c9d92059560d14c348/megatron/checkpointing.py#L180-L196) · [Load-time comparison](https://github.com/aflah02/gpt-neox/blob/2f64a3abff3cd3daa6c642c9d92059560d14c348/megatron/checkpointing.py#L52-L62)

| Resume configuration | Original sequential checkpoint | Current sequential and pipeline checkpoints |
| --- | --- | --- |
| Both settings match | Identical logits | Identical logits |
| Stream multiplier omitted | Accepted, logit difference **0.152372** | Rejected with the stream field name |
| Branch multiplier omitted | Accepted, logit difference **0.386766** | Rejected with the branch field name |
| Both fields absent from saved metadata | Original checkpoint format | Older-format checkpoint loaded at iteration one |

HF export uses the supplied training YAML to select the computation. The probes exported each current checkpoint with both values omitted from the YAML while the checkpoint still recorded them. The HF logits matched a native model evaluated at the defaults. They differed from the scaled source by **0.173269** for the sequential checkpoint and **0.180817** for the pipeline checkpoint. The sequential run included an optimizer step. [Export config](https://github.com/aflah02/gpt-neox/blob/2f64a3abff3cd3daa6c642c9d92059560d14c348/tools/ckpts/convert_neox_to_hf.py#L284-L307) · [Original resume results](runs/e949a77/probes.log) · [Current resume and export results](runs/2f64a3a/probes.log)

## 3. Non-finite multipliers in YAML

On `e949a77`, setting either multiplier to YAML `.nan` or `.inf` passed configuration validation and produced **0 finite logits out of 4,096** on the first forward pass. At `2f64a3a`, each field rejects `.nan`, `.inf`, `-.inf`, zero, and a negative value during YAML loading. Setting either field to `0.5` produced **4,096 finite logits**. [Current validator](https://github.com/aflah02/gpt-neox/blob/2f64a3abff3cd3daa6c642c9d92059560d14c348/megatron/neox_arguments/arguments.py#L1587-L1595) · [Original measurements](runs/e949a77/probes.log) · [Current validation results](runs/2f64a3a/probes.log)
