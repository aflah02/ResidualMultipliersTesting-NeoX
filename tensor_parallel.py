"""Check both residual layouts and their gradients on two tensor-parallel ranks."""

import os

import deepspeed
import torch
from deepspeed.runtime.activation_checkpointing import checkpointing
from deepspeed.runtime.pipe.topology import PipeModelDataParallelTopology

from megatron import mpu
from megatron.model.gpt2_model import gpt2_attention_mask_func
from megatron.model.transformer import ParallelTransformerLayer
from megatron.neox_arguments import NeoXArgs


def check_layer(rank, parallel_residual, fused):
    args = NeoXArgs(
        global_num_gpus=2,
        model_parallel_size=2,
        train_micro_batch_size_per_gpu=1,
        use_cpu_initialization=True,
        num_layers=1,
        hidden_size=32,
        num_attention_heads=4,
        seq_length=8,
        max_position_embeddings=8,
        bf16={"enabled": True},
        hidden_dropout=0.0,
        attention_dropout=0.0,
        bias_dropout_fusion=fused,
        gpt_j_residual=parallel_residual,
        residual_stream_multiplier=0.5,
        residual_branch_multiplier=0.25,
    )
    torch.manual_seed(11)
    layer = (
        ParallelTransformerLayer(
            args,
            gpt2_attention_mask_func,
            torch.nn.init.normal_,
            torch.nn.init.normal_,
            layer_number=0,
        )
        .cuda()
        .bfloat16()
        .train()
    )
    attention, mlp = layer.attention.dense, layer.mlp.linear2
    with torch.no_grad():
        attention.weight.zero_()
        mlp.weight.zero_()
        # GPT-J sums per-rank shares, sequential row projections return the full bias.
        attention.bias.fill_(rank + 1 if parallel_residual else 3)
        mlp.bias.fill_(2 * (rank + 1) if parallel_residual else 6)
    x = torch.ones(8, 1, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    mask = torch.ones(1, 1, 8, 8, dtype=torch.bool, device="cuda").triu(1)
    out = layer(x, mask)
    out.sum().backward()
    # With constant branches A=3 and M=6, each layout has a closed-form output
    # and gradient. All reference values are exactly representable in BF16.
    if parallel_residual:
        expected, dx, da = 0.5 + 0.25 * (3 + 6), 0.5, 8 * 0.25
    else:
        expected, dx, da = 0.5 * (0.5 + 0.25 * 3) + 0.25 * 6, 0.25, 8 * 0.25 * 0.5
    for actual, value in (
        (out, expected),
        (x.grad, dx),
        (attention.bias.grad, da),
        (mlp.bias.grad, 2.0),
    ):
        torch.testing.assert_close(
            actual, torch.full_like(actual, value), rtol=0, atol=0
        )
    torch.distributed.barrier()
    if rank == 0:
        print(
            f"PASS gpt_j_residual={parallel_residual} bias_dropout_fusion={fused} "
            f"output={expected} input_grad={dx} attn_bias_grad={da} mlp_bias_grad=2",
            flush=True,
        )


if __name__ == "__main__":
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    deepspeed.init_distributed(dist_backend="nccl", auto_mpi_discovery=False)
    assert torch.distributed.get_world_size() == 2
    mpu.initialize_model_parallel(
        2, topology=PipeModelDataParallelTopology(num_pp=1, num_mp=2, num_dp=1)
    )
    checkpointing.mpu = mpu
    mpu.model_parallel_cuda_manual_seed(1234)
    if rank == 0:
        print(
            f"Device {torch.cuda.get_device_name()} | two TP ranks | torch {torch.__version__}",
            flush=True,
        )
    try:
        for parallel_residual in (False, True):
            for fused in (False, True):
                check_layer(rank, parallel_residual, fused)
    finally:
        mpu.destroy_model_parallel()
        torch.distributed.destroy_process_group()
