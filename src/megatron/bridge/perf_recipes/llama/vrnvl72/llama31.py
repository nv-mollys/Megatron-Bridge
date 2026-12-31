# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""VRNVL72 performance recipes for Llama 3.1."""

from megatron.bridge.perf_recipes.environment import COMMON_PERF_ENV_VARS
from megatron.bridge.perf_recipes.llama.common import (
    ConfigContainer,
)
from megatron.bridge.perf_recipes.llama.gb300.llama31 import (
    llama31_8b_pretrain_8gpu_gb300_nvfp4_config,
    llama31_8b_pretrain_72gpu_gb300_nvfp4_config,
    llama31_405b_pretrain_256gpu_gb300_bf16_config,
    llama31_405b_pretrain_256gpu_gb300_fp8mx_config,
    llama31_405b_pretrain_256gpu_gb300_nvfp4_config,
)


def llama31_8b_pretrain_8gpu_vrnvl72_nvfp4_config() -> ConfigContainer:
    """Llama3.1 8B pretrain: 8x VRNVL72, NVFP4 (alias of GB300)."""
    cfg = llama31_8b_pretrain_8gpu_gb300_nvfp4_config()
    # MLPerf rank order.
    cfg.dist.use_tp_pp_dp_mapping = True
    # Allocate the DDP parameter and gradient buffers in an NCCL memory pool registered on the DP group.
    cfg.ddp.nccl_ub = True
    # cudnn-frontend has no Rubin kernel for the fused dense MLP grouped GEMM; keep it off on VR.
    cfg.model.use_grouped_gemm_for_dense_mlp = False
    # Keep process settings next to the recipe so users can see the exact benchmark environment.
    cfg.env_vars = {
        **COMMON_PERF_ENV_VARS,
        # CUDA stream scheduling for this model and parallel layout.
        "CUDA_DEVICE_MAX_CONNECTIONS": 1,
        # Process-group setup and stream behavior for this recipe.
        "TORCH_DIST_USE_NCCL2": 0,
        "TORCH_NCCL_AVOID_RECORD_STREAMS": 1,
        # NCCL launch settings.
        "NCCL_MIN_NCHANNELS": 4,
        "NCCL_MIN_CTAS": 16,
        "NCCL_MAX_CTAS": 32,
        "NCCL_P2P_NET_CHUNKSIZE": 2097152,
        "NCCL_SHARP_GROUP_SIZE_THRESH": 2,
        "NCCL_WORK_FIFO_DEPTH": 1048576,
        # Transformer Engine overlap settings for this model.
        "NVTE_BWD_LAYERNORM_SM_MARGIN": 16,
        "NVTE_FWD_LAYERNORM_SM_MARGIN": 16,
        # NVFP4 fast-math path.
        "NVTE_USE_FAST_MATH": 0,
        # FP8 attention amax reduction.
        "NVTE_DPA_FP8DS_REDUCE_AMAX": 0,
        # FP8 current-scaling recipe TE uses for the DPA enabled under the FP4 recipe.
        "NVTE_DPA_FP8CS_O_in_F16": 1,
        "NVTE_DPA_FP8DS_AMAX_ALGO": "most_recent",
        "NVTE_DPA_FP8DS_AMAX_HISTLEN": 1,
        "NVTE_DPA_FP8_FORMAT": "HYBRID",
        "NVTE_DPA_FP8_RECIPE": "Float8CurrentScaling",
        # The fused dense MLP has no Rubin kernel (cudnn-frontend); keep it off.
        "NVTE_CUTEDSL_FUSED_GROUPED_MLP": 0,
        "NVTE_CUTEDSL_FUSED_GROUPED_MLP_FC1_GLU_RHT_AMAX_TMEM": 0,
    }
    return cfg


def llama31_8b_pretrain_72gpu_vrnvl72_nvfp4_config() -> ConfigContainer:
    """Llama3.1 8B pretrain: 72x VRNVL72, NVFP4 (alias of GB300)."""
    cfg = llama31_8b_pretrain_72gpu_gb300_nvfp4_config()
    # MLPerf rank order.
    cfg.dist.use_tp_pp_dp_mapping = True
    # cudnn-frontend has no Rubin kernel for the fused dense MLP grouped GEMM; keep it off on VR.
    cfg.model.use_grouped_gemm_for_dense_mlp = False
    # Keep process settings next to the recipe so users can see the exact benchmark environment.
    cfg.env_vars = {
        **COMMON_PERF_ENV_VARS,
        # CUDA stream scheduling for this model and parallel layout.
        "CUDA_DEVICE_MAX_CONNECTIONS": 1,
        # Process-group setup and stream behavior for this recipe.
        "TORCH_DIST_USE_NCCL2": 0,
        "TORCH_NCCL_AVOID_RECORD_STREAMS": 1,
        # NCCL launch settings.
        "NCCL_MIN_NCHANNELS": 4,
        "NCCL_MIN_CTAS": 16,
        "NCCL_MAX_CTAS": 32,
        "NCCL_P2P_NET_CHUNKSIZE": 2097152,
        "NCCL_SHARP_GROUP_SIZE_THRESH": 2,
        "NCCL_WORK_FIFO_DEPTH": 1048576,
        # Transformer Engine overlap settings for this model.
        "NVTE_BWD_LAYERNORM_SM_MARGIN": 16,
        "NVTE_FWD_LAYERNORM_SM_MARGIN": 16,
        # NVFP4 fast-math path.
        "NVTE_USE_FAST_MATH": 0,
        # FP8 attention amax reduction.
        "NVTE_DPA_FP8DS_REDUCE_AMAX": 0,
        # FP8 current-scaling recipe TE uses for the DPA enabled under the FP4 recipe.
        "NVTE_DPA_FP8CS_O_in_F16": 1,
        "NVTE_DPA_FP8DS_AMAX_ALGO": "most_recent",
        "NVTE_DPA_FP8DS_AMAX_HISTLEN": 1,
        "NVTE_DPA_FP8_FORMAT": "HYBRID",
        "NVTE_DPA_FP8_RECIPE": "Float8CurrentScaling",
        # The fused dense MLP has no Rubin kernel (cudnn-frontend); keep it off.
        "NVTE_CUTEDSL_FUSED_GROUPED_MLP": 0,
        "NVTE_CUTEDSL_FUSED_GROUPED_MLP_FC1_GLU_RHT_AMAX_TMEM": 0,
    }
    return cfg


def llama31_405b_pretrain_256gpu_vrnvl72_bf16_config() -> ConfigContainer:
    """Llama3.1 405B pretrain: 256x VRNVL72, BF16 (alias of GB300)."""
    cfg = llama31_405b_pretrain_256gpu_gb300_bf16_config()
    # Keep process settings next to the recipe so users can see the exact benchmark environment.
    cfg.env_vars = {
        **COMMON_PERF_ENV_VARS,
        # CUDA stream scheduling for this model and parallel layout.
        "CUDA_DEVICE_MAX_CONNECTIONS": 32,
        # CUDA graph and allocator behavior for this recipe.
        "TORCH_NCCL_AVOID_RECORD_STREAMS": 1,
        # NCCL user-buffer and launch settings.
        "NCCL_NVLS_ENABLE": 0,
        # Transformer Engine overlap settings for this model.
        "NVTE_BWD_LAYERNORM_SM_MARGIN": 20,
        "NVTE_FWD_LAYERNORM_SM_MARGIN": 20,
    }
    return cfg


def llama31_405b_pretrain_256gpu_vrnvl72_fp8mx_config() -> ConfigContainer:
    """Llama3.1 405B pretrain: 256x VRNVL72, FP8-MX (alias of GB300)."""
    cfg = llama31_405b_pretrain_256gpu_gb300_fp8mx_config()
    # Keep process settings next to the recipe so users can see the exact benchmark environment.
    cfg.env_vars = {
        **COMMON_PERF_ENV_VARS,
        # CUDA stream scheduling for this model and parallel layout.
        "CUDA_DEVICE_MAX_CONNECTIONS": 32,
        # CUDA graph and allocator behavior for this recipe.
        "NCCL_GRAPH_REGISTER": 0,
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "TORCH_NCCL_AVOID_RECORD_STREAMS": 1,
        # NCCL user-buffer and launch settings.
        "NCCL_NVLS_ENABLE": 0,
        # Transformer Engine overlap settings for this model.
        "NVTE_BWD_LAYERNORM_SM_MARGIN": 20,
        "NVTE_FWD_LAYERNORM_SM_MARGIN": 20,
        # Pipeline communication tuning for this layout.
        "NCCL_P2P_NET_CHUNKSIZE": 2097152,
    }
    return cfg


def llama31_405b_pretrain_256gpu_vrnvl72_nvfp4_config() -> ConfigContainer:
    """Llama3.1 405B pretrain: 256x VRNVL72, NVFP4 (alias of GB300)."""
    cfg = llama31_405b_pretrain_256gpu_gb300_nvfp4_config()
    # Keep process settings next to the recipe so users can see the exact benchmark environment.
    cfg.env_vars = {
        **COMMON_PERF_ENV_VARS,
        # CUDA stream scheduling for this model and parallel layout.
        "CUDA_DEVICE_MAX_CONNECTIONS": 32,
        # CUDA graph and allocator behavior for this recipe.
        "NCCL_GRAPH_REGISTER": 0,
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "TORCH_NCCL_AVOID_RECORD_STREAMS": 1,
        # NCCL user-buffer and launch settings.
        "NCCL_NVLS_ENABLE": 0,
        # Transformer Engine overlap settings for this model.
        "NVTE_BWD_LAYERNORM_SM_MARGIN": 20,
        "NVTE_FWD_LAYERNORM_SM_MARGIN": 20,
        # Pipeline communication tuning for this layout.
        "NCCL_P2P_NET_CHUNKSIZE": 2097152,
        # NVFP4 fast-math path.
        "NVTE_USE_FAST_MATH": 1,
    }
    return cfg
