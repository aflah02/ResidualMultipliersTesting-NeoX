# Residual multiplier review findings

Reviewed `aflah02:residual_multipliers` at `e949a77` against `upstream/main` at `1a84247`. All logit differences below are maximum absolute differences on the same eight input tokens, measured in FP32 after loading the saved weights. [Test environment and reproduction](README.md)

## 1. High · Hugging Face export checks the configured branch multiplier and misses CompleteP depth scaling

With two layers, `mup_base_num_layers=1`, and the default `completep_alpha=1`, NeoX multiplies each attention and MLP branch by **0.5**, even when both new YAML fields are omitted. The exporter reads each field with a default of `1.0` and proceeds. After the CLI saved the model and Transformers reloaded it, its logits differed from NeoX by **0.169641**. A control with base depth two, identical weights, and unit branch scaling matched within **1.20e-7**. The probe sets the attention temperature, embedding scale, and output scale to match the HF architecture in both cases. [Export check](https://github.com/aflah02/gpt-neox/blob/e949a77477ff9e50af2897ca9aa90484bc14ba68/tools/ckpts/convert_neox_to_hf.py#L539-L546) · [Runtime calculation](https://github.com/aflah02/gpt-neox/blob/e949a77477ff9e50af2897ca9aa90484bc14ba68/megatron/model/parameterization.py#L36-L53) · [Branch measurements](probes.log)

The silent export with the two fields omitted produces the same errors on `main`. The new guard leaves that existing failure in place. The branch also introduces the converse case. With the same depth factor of `0.5`, setting `residual_branch_multiplier=2.0` gives unit scaling. The guard rejects that value even though the saved HF model for the same weights matches the native computation within **1.20e-7**. Use the effective branch multiplier when deciding whether the target can reproduce residual scaling, alongside the stream multiplier check. [Main measurements](main-export.log) · [Reproduction and controls](probe.py)

## 2. Medium · Checkpoint resume silently accepts different multipliers

After one AdamW step with `residual_stream_multiplier=0.75` and `residual_branch_multiplier=0.25`, NeoX saved a DeepSpeed checkpoint. Resuming with the same settings reproduced the logits exactly. Omitting either setting restored its default of `1.0`. Both resumes passed NeoX's fixed-argument validation and returned iteration 1 with different logits. [Layer initialization](https://github.com/aflah02/gpt-neox/blob/e949a77477ff9e50af2897ca9aa90484bc14ba68/megatron/model/transformer.py#L1281-L1285) · [Checkpoint measurements](probes.log)

| Setting omitted when resuming | Maximum absolute logit difference |
| --- | ---: |
| Neither | 0 |
| `residual_stream_multiplier` | 0.152372 |
| `residual_branch_multiplier` | 0.386766 |

Both values are Python scalars on the transformer layer. The checkpoint's fixed model arguments omit them, and the loader checks only the entries present. Saving both configured values in the fixed arguments would let the existing comparison catch a mismatch on resume while keeping older checkpoints readable. [Saved arguments](https://github.com/aflah02/gpt-neox/blob/e949a77477ff9e50af2897ca9aa90484bc14ba68/megatron/checkpointing.py#L180-L194) · [Load-time comparison](https://github.com/aflah02/gpt-neox/blob/e949a77477ff9e50af2897ca9aa90484bc14ba68/megatron/checkpointing.py#L52-L62)

The same checkpoint also exported successfully when the supplied YAML omitted both settings. The reloaded HF model matched a native model using default multipliers and differed from the trained model by **0.173269**. The export guard relies on the supplied YAML, so checking it against saved multiplier metadata would catch this case too. [Export input](https://github.com/aflah02/gpt-neox/blob/e949a77477ff9e50af2897ca9aa90484bc14ba68/tools/ckpts/convert_neox_to_hf.py#L900-L903) · [Checkpoint export measurement](probes.log)

## 3. Low · Non-finite YAML multipliers pass validation and invalidate every logit

Set either multiplier to the YAML float `.nan` or `.inf`. All four configurations passed `NeoXArgs.from_ymls`, built a model, and produced **0 finite logits out of 4,096** on the first forward pass. The `0.5` control for each field produced **4,096 finite logits**. The validator rejects values that compare less than or equal to zero. Requiring a finite, positive value for each field catches both cases before model construction. [Validation](https://github.com/aflah02/gpt-neox/blob/e949a77477ff9e50af2897ca9aa90484bc14ba68/megatron/neox_arguments/arguments.py#L1586-L1592) · [YAML reproduction](probe.py) · [Observed outputs](probes.log)
