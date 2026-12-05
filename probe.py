"""Reproduce the review observations using tiny FP32 models and local checkpoints."""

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


def export_model(source, config, target):
    config_file = source / "model.yml"
    config_file.write_text(yaml.safe_dump(config))
    convert_neox_to_hf.main(
        [
            "--config_file",
            str(config_file),
            "--input_dir",
            str(source),
            "--output_dir",
            str(target),
            "--no_save_tokenizer",
        ]
    )


@torch.no_grad()
def check_export(topology, root):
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
        args = NeoXArgs(**config)
        model = native(topology, args)
        batch = inputs()
        native_logits = model(batch)
        source = root / f"source-{base_depth}"
        source.mkdir()
        torch.save(
            {"module": model.state_dict()}, source / "mp_rank_00_model_states.pt"
        )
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
            if "residual_branch_multiplier" in NeoXArgs.__dataclass_fields__:
                config["residual_branch_multiplier"] = 2.0
                cancelled = native(topology, NeoXArgs(**config))
                cancelled.load_state_dict(model.state_dict())
                cancelled_logits = cancelled(batch)
                torch.testing.assert_close(
                    cancelled_logits, exported_logits, atol=2e-6, rtol=2e-5
                )
                try:
                    export_model(source, config, root / "hf-cancelled")
                except NotImplementedError as exc:
                    assert "residual_branch_multiplier" in str(exc)
                    print(
                        f"OBS export configured_branch=2 depth_factor=0.5 effective_branch=1 "
                        f"rejected=True unit_hf_logit_diff={error(cancelled_logits, exported_logits):.9g}",
                        flush=True,
                    )
                else:
                    raise AssertionError(
                        "Expected this revision to reject the explicit multiplier"
                    )


def engine(model):
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    return deepspeed.initialize(
        model=model,
        optimizer=optimizer,
        dist_init_required=False,
        config={"train_batch_size": 1, "steps_per_print": 10000},
    )[0]


def check_resume(topology, root):
    args = NeoXArgs(
        **CONFIG, residual_stream_multiplier=0.75, residual_branch_multiplier=0.25
    )
    args.save = str(root / "saved")
    trained = engine(native(topology, args))
    trained.train()
    batch = inputs()
    logits = trained(batch)
    loss = torch.nn.functional.cross_entropy(
        logits[:, :-1].reshape(-1, logits.size(-1)), batch[0][:, 1:].flatten()
    )
    trained.backward(loss)
    trained.step()
    trained.eval()
    with torch.no_grad():
        expected = trained(batch)
    save_ds_checkpoint(1, trained, args)
    payload = torch.load(
        root / "saved/global_step1/mp_rank_00_model_states.pt",
        map_location="cpu",
        weights_only=False,
    )
    print(f"OBS checkpoint fixed_args={sorted(payload['args'])}", flush=True)
    assert set(NAMES).isdisjoint(payload["args"])
    for omitted in (None, *NAMES):
        multipliers = {k: getattr(args, k) for k in NAMES if k != omitted}
        restored_args = NeoXArgs(**CONFIG, **multipliers)
        restored_args.load = args.save
        restored = engine(native(topology, restored_args))
        iteration = load_checkpoint(
            restored_args, restored, optimizer=None, lr_scheduler=None
        )
        assert iteration == 1
        restored.eval()
        with torch.no_grad():
            diff = error(expected, restored(batch))
        print(
            f"OBS resume omitted={omitted} iteration={iteration} max_abs_logit_diff={diff:.9g}",
            flush=True,
        )
        assert diff == 0 if omitted is None else diff > 1e-3
    # The export CLI also accepts an external YAML. The saved weights alone
    # have the same keys and shapes as a model trained at the defaults.
    target = root / "hf-from-resume"
    export_model(root / "saved/global_step1", CONFIG, target)
    with torch.no_grad():
        exported = GPTNeoXForCausalLM.from_pretrained(target).eval()(batch[0]).logits
        defaults = native(topology, NeoXArgs(**CONFIG))
        defaults.load_state_dict(trained.module.state_dict())
        torch.testing.assert_close(exported, defaults(batch), atol=2e-6, rtol=2e-5)
        diff = error(expected, exported)
    print(
        f"OBS checkpoint export_yaml_omits_both=True max_abs_logit_diff={diff:.9g}",
        flush=True,
    )
    assert diff > 1e-3


@torch.no_grad()
def check_validation(topology, root):
    config_file = root / "invalid.yml"
    for field in NAMES:
        for value in (0.5, math.nan, math.inf):
            config_file.write_text(yaml.safe_dump({**CONFIG, field: value}))
            args = NeoXArgs.from_ymls([str(config_file)])
            logits = native(topology, args)(inputs())
            finite = torch.isfinite(logits).sum().item()
            print(
                f"OBS validation field={field} value={value:g} accepted=True finite_logits={finite}/{logits.numel()}",
                flush=True,
            )
            assert finite == (logits.numel() if math.isfinite(value) else 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="+", choices=["export", "resume", "validation"])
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
                {
                    "export": check_export,
                    "resume": check_resume,
                    "validation": check_validation,
                }[case](topology, root)
        finally:
            mpu.destroy_model_parallel()
            torch.distributed.destroy_process_group()
