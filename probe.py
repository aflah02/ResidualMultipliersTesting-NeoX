"""Verify residual multiplier behavior using tiny FP32 models and local checkpoints."""

import argparse
import math
import sys
import tempfile
from pathlib import Path

import deepspeed
import torch
import transformers
import yaml
from deepspeed.runtime.activation_checkpointing import checkpointing
from deepspeed.runtime.pipe.topology import PipeModelDataParallelTopology
from transformers import GPTNeoXForCausalLM

from megatron import mpu
from megatron.checkpointing import load_checkpoint, save_ds_checkpoint
from megatron.model import GPT2ModelPipe
from megatron.neox_arguments import NeoXArgs
from tools.ckpts import convert_neox_to_hf


CONFIG = dict(
    global_num_gpus=1,
    train_micro_batch_size_per_gpu=1,
    model_parallel_size=1,
    pipe_parallel_size=0,
    use_cpu_initialization=True,
    tokenizer_type="CharLevelTokenizer",
    num_layers=2,
    hidden_size=32,
    num_attention_heads=4,
    seq_length=8,
    max_position_embeddings=8,
    pos_emb="rotary",
    rotary_pct=1.0,
    hidden_dropout=0.0,
    attention_dropout=0.0,
    init_method="normal",
    output_layer_init_method="normal",
    no_save_rng=True,
    no_load_rng=True,
)
NAMES = ("residual_stream_multiplier", "residual_branch_multiplier")


def native(topology, args):
    args.build_tokenizer()
    torch.manual_seed(37)
    return GPT2ModelPipe(args, topology=topology).to_sequential().eval()


def inputs():
    tokens = torch.tensor([[11, 45, 38, 97, 55, 8, 24, 12]])
    pos = torch.arange(tokens.size(1)).reshape_as(tokens)
    mask = torch.ones(1, 1, tokens.size(1), tokens.size(1), dtype=torch.bool).triu(1)
    return tokens, pos, mask


def error(lhs, rhs):
    return (lhs - rhs).abs().max().item()


def export_model(source, config, target, architecture="neox"):
    config_file = target.with_suffix(".yml")
    config_file.write_text(yaml.safe_dump(config))
    convert_neox_to_hf.main(
        [
            "--config_file",
            str(config_file),
            "--input_dir",
            str(source),
            "--output_dir",
            str(target),
            "--architecture",
            architecture,
            "--no_save_tokenizer",
        ]
    )


def check_export_rejections(source, root, config):
    settings = [
        (
            {"parameterization": "sp", "residual-stream-multiplier": 0.75},
            "residual_stream_multiplier",
        ),
        (
            {"parameterization": "sp", "residual_branch_multiplier": 0.25},
            "residual_branch_multiplier",
        ),
        ({}, "CompleteP residual branch scaling"),
        ({"residual_branch_multiplier": 2.0}, "residual_branch_multiplier"),
    ]
    for architecture in ("neox", "llama", "mistral"):
        for updates, expected_error in settings:
            source_config = dict(config, **updates)
            source_config["norm"] = "layernorm" if architecture == "neox" else "rmsnorm"
            source_config["use_bias_in_attn_linear"] = "none"
            target = root / f"rejected-{architecture}"
            try:
                export_model(source, source_config, target, architecture)
            except NotImplementedError as exc:
                assert expected_error in str(exc), str(exc)
            else:
                raise AssertionError(f"{architecture} accepted {source_config}")
            assert not target.exists()
            print(
                f"PASS export {architecture} rejected {updates or 'implicit depth scaling'}"
            )


@torch.no_grad()
def check_export(topology, root, baseline=False):
    # Match HF's attention temperature and embedding/readout scales so only the
    # CompleteP depth multiplier differs between the two forward passes.
    for base_depth in (2, 1):
        config = dict(
            CONFIG,
            parameterization="completep",
            mup_base_num_layers=base_depth,
            mup_base_hidden_size=CONFIG["hidden_size"],
            mup_attn_temp=(CONFIG["hidden_size"] / CONFIG["num_attention_heads"])
            ** -0.5,
        )
        if base_depth == 2 and not baseline:
            config.update(
                residual_stream_multiplier=1.0, residual_branch_multiplier=1.0
            )
        args = NeoXArgs(**config)
        model = native(topology, args)
        batch = inputs()
        native_logits = model(batch)
        source = root / f"source-{base_depth}"
        source.mkdir()
        torch.save(
            {"module": model.state_dict()}, source / "mp_rank_00_model_states.pt"
        )
        if base_depth == 1 and not baseline:
            check_export_rejections(source, root, config)
            return
        target = root / f"hf-{base_depth}"
        export_model(source, config, target)
        exported = GPTNeoXForCausalLM.from_pretrained(target).eval()
        exported_logits = exported(batch[0]).logits
        diff = error(native_logits, exported_logits)
        print(
            f"OBS export base_depth={base_depth} effective_branch={base_depth / 2:g} "
            f"max_abs_logit_diff={diff:.9g}",
            flush=True,
        )
        if base_depth == 2:
            torch.testing.assert_close(
                native_logits, exported_logits, atol=2e-6, rtol=2e-5
            )
            unit_native = native_logits
        else:
            torch.testing.assert_close(
                unit_native, exported_logits, atol=2e-6, rtol=2e-5
            )
            assert diff > 1e-3


def engine(topology, args):
    if args.pipe_parallel_size:
        args.build_tokenizer()
        torch.manual_seed(37)
        model = GPT2ModelPipe(args, topology=topology)
    else:
        model = native(topology, args)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    return deepspeed.initialize(
        model=model,
        optimizer=optimizer,
        dist_init_required=False,
        config={"train_batch_size": 1, "steps_per_print": 10000},
    )[0]


def check_resume(topology, root, pipeline=False):
    config = dict(CONFIG, pipe_parallel_size=int(pipeline))
    scales = dict(residual_stream_multiplier=0.75, residual_branch_multiplier=0.25)
    args = NeoXArgs(**config, **scales)
    args.save = str(root / "saved")
    trained = engine(topology, args)
    batch = inputs()
    if not pipeline:
        trained.train()
        logits = trained(batch)
        loss = torch.nn.functional.cross_entropy(
            logits[:, :-1].reshape(-1, logits.size(-1)), batch[0][:, 1:].flatten()
        )
        trained.backward(loss)
        trained.step()
    trained.eval()
    with torch.no_grad():
        expected = trained.module(batch)
    save_ds_checkpoint(1, trained, args)
    source = root / "saved/global_step1"
    rank_file = source / "mp_rank_00_model_states.pt"
    payload = torch.load(rank_file, map_location="cpu", weights_only=False)
    assert {name: payload["args"][name] for name in NAMES} == scales
    print(f"PASS {root.name} checkpoint stores {scales}")
    for omitted in (None, *NAMES):
        multipliers = {k: v for k, v in scales.items() if k != omitted}
        restored_args = NeoXArgs(**config, **multipliers)
        restored_args.load = args.save
        restored = engine(topology, restored_args)
        try:
            iteration = load_checkpoint(restored_args, restored, None, None)
        except AssertionError as exc:
            assert omitted is not None and omitted in str(exc), str(exc)
            print(f"PASS {root.name} resume rejected omitted {omitted}")
            continue
        assert omitted is None, f"Resume accepted missing {omitted}"
        assert iteration == 1
        restored.eval()
        with torch.no_grad():
            torch.testing.assert_close(expected, restored.module(batch), rtol=0, atol=0)
        print(f"PASS {root.name} matching resume reproduced identical logits")

    # Export while the checkpoint still records both non-default values.
    target = root / "hf-from-resume"
    export_model(source, config, target)
    # Older NeoX checkpoints omitted both fields. Load the same weights with
    # default multipliers to verify the computation selected by the export YAML.
    for name in NAMES:
        del payload["args"][name]
    torch.save(payload, rank_file)
    defaults_args = NeoXArgs(**config)
    defaults_args.load = args.save
    defaults = engine(topology, defaults_args)
    assert load_checkpoint(defaults_args, defaults, None, None) == 1
    defaults.eval()
    with torch.no_grad():
        exported = GPTNeoXForCausalLM.from_pretrained(target).eval()(batch[0]).logits
        torch.testing.assert_close(
            exported, defaults.module(batch), atol=2e-6, rtol=2e-5
        )
        diff = error(expected, exported)
    print(
        f"PASS {root.name} legacy checkpoint loaded, HF export followed YAML, "
        f"max_abs_logit_diff_from_scaled_model={diff:.9g}",
        flush=True,
    )
    assert diff > 1e-3


@torch.no_grad()
def check_validation(topology, root):
    config_file = root / "invalid.yml"
    for field in NAMES:
        for value in (0.5, math.nan, math.inf, -math.inf, 0.0, -0.5):
            config_file.write_text(yaml.safe_dump({**CONFIG, field: value}))
            try:
                args = NeoXArgs.from_ymls([str(config_file)])
            except ValueError as exc:
                assert (not math.isfinite(value) or value <= 0) and field in str(
                    exc
                ), str(exc)
                print(f"PASS validation {field}={value:g} rejected at config load")
                continue
            assert math.isfinite(value) and value > 0, f"Accepted {field}={value}"
            logits = native(topology, args)(inputs())
            finite = torch.isfinite(logits).sum().item()
            print(
                f"OBS validation field={field} value={value:g} accepted=True finite_logits={finite}/{logits.numel()}",
                flush=True,
            )
            assert finite == logits.numel()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "cases", nargs="+", choices=["export", "base-export", "resume", "validation"]
    )
    cases = parser.parse_args().cases
    print(
        f"Python {sys.version.split()[0]} | torch {torch.__version__} | "
        f"deepspeed {deepspeed.__version__} | transformers {transformers.__version__}",
        flush=True,
    )
    with tempfile.TemporaryDirectory() as path:
        root = Path(path)
        deepspeed.init_distributed(
            dist_backend="gloo",
            auto_mpi_discovery=False,
            init_method=(root / "store").as_uri(),
            rank=0,
            world_size=1,
        )
        topology = PipeModelDataParallelTopology(num_pp=1, num_mp=1, num_dp=1)
        mpu.initialize_model_parallel(1, topology=topology)
        checkpointing.mpu = mpu
        mpu.model_parallel_cuda_manual_seed(1234)
        try:
            for case in cases:
                if case == "resume":
                    for layout in ("sequential", "pipeline"):
                        path = root / layout
                        path.mkdir()
                        check_resume(topology, path, pipeline=layout == "pipeline")
                elif case == "validation":
                    check_validation(topology, root)
                else:
                    check_export(topology, root, baseline=case == "base-export")
        finally:
            mpu.destroy_model_parallel()
            torch.distributed.destroy_process_group()
