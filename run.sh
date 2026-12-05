#!/usr/bin/env bash
set -euo pipefail

suite_dir=$(cd -- "$(dirname -- "$0")" && pwd)
repo=$(git -C "$suite_dir/../.." rev-parse --show-toplevel)
suite=/checkout/logs/residual_multipliers_testing
image=${GPT_NEOX_IMAGE:-gpt-neox:te}
printf 'GPT-NeoX checkout %s\n' "$(git -C "$repo" rev-parse HEAD)"
options=(--rm --network none --volume "$repo:/checkout:ro" --workdir /checkout
    --env HOME=/tmp --env PYTHONDONTWRITEBYTECODE=1 --env PYTHONPATH=/checkout:/deps
    --env OMP_NUM_THREADS=1 --env GLOO_SOCKET_IFNAME=lo
    --env GIT_CONFIG_COUNT=1 --env GIT_CONFIG_KEY_0=safe.directory --env GIT_CONFIG_VALUE_0=/checkout)
if [[ -n ${HF_DEPS:-} ]]; then
    options+=(--volume "$HF_DEPS:/deps:ro")
fi
if [[ ${1:-} == tp ]]; then
    exec docker run "${options[@]}" --shm-size=1g --gpus '"device=0,1"' \
        --env NCCL_SOCKET_IFNAME=lo --env NCCL_IB_DISABLE=1 --env NCCL_P2P_DISABLE=1 \
        --env NCCL_SHM_DISABLE=1 --env NCCL_CUMEM_ENABLE=0 --entrypoint torchrun "$image" \
        --master-addr=127.0.0.1 --master-port=29500 --nproc-per-node=2 "$suite/tensor_parallel.py"
fi
options+=(--env NVIDIA_VISIBLE_DEVICES=void --env CUDA_VISIBLE_DEVICES= --env LOCAL_RANK=0)
case ${1:-} in
    unit)
        exec docker run "${options[@]}" --entrypoint bash "$image" -ec '
            cd /tmp
            ln -s /checkout/{tests,configs,train.py} .
            exec python -m pytest -c /checkout/tests/pytest.ini --rootdir=/checkout -p no:cacheprovider --tb=short -v \
                /checkout/tests/unit/test_residual_multipliers.py /checkout/tests/unit/test_gpt_j_residual.py \
                /checkout/tests/unit/test_parameterization.py /checkout/tests/unit/test_convert_neox_to_hf_pipeline.py \
                /checkout/tests/neox_args'
        ;;
    probe)
        exec docker run "${options[@]}" --entrypoint python "$image" "$suite/probe.py" validation export resume
        ;;
    main-export)
        exec docker run "${options[@]}" --entrypoint bash "$image" -ec '
            set -o pipefail
            mkdir /tmp/base
            git -C /checkout archive 1a8424785c9163deafdec6c83f0b79a3eb74c007 | tar -x -C /tmp/base
            cd /tmp/base
            PYTHONPATH=/tmp/base:/deps exec python "$1" base-export' bash "$suite/probe.py"
        ;;
    *)
        echo 'Usage: bash run.sh {unit|probe|main-export|tp}' >&2
        exit 2
        ;;
esac
