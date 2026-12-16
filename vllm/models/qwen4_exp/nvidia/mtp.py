# SPDX-License-Identifier: Apache-2.0
# Base file: vLLM v0.30.0 vllm/models/qwen4_exp/nvidia/mtp.py (originally overlaid on nightly 8a728663), Apache-2.0, Copyright contributors to the vLLM project.
# Addition (Kai / 2Wild, 2026-09-05): reduced-vocabulary drafting for the MTP head. The draft's lm_head matmul is
# memory-bound (vocab x hidden x 2 bytes per draft step); computing it only for the QWEN4EXP_DRAFT_VOCAB most
# frequent token ids and masking the rest to -inf cuts that read by (1 - K/V). Token ids are used as the frequency
# proxy (BPE merge order) so no corpus is needed; the target model still verifies every draft over the full vocab,
# so outputs stay exact, only the draft acceptance can change. Idea: FR-Spec (frequency-ranked speculative sampling,
# Zhao et al. 2025); MiaAI-Lab demonstrated a corpus-built 65,536-token draft vocabulary on this model (AGPL code,
# not used here). This is an independent implementation.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inference-only Qwen4Exp MTP (Multi-Token Predictor) model.

The MTP draft model reuses the Qwen4Exp backbone (PLE/HC/MoE) but:
  - drops all multi-modal handling (text-only),
  - forces PLE off while keeping the main model's HC stream count,
  - fuses the backbone hidden and the new-token embedding via
    `residual_linear_shared` (fc_embedding + shared fc_hidden) instead of
    the `Linear(2H, H)` + repeat used by other MTP variants,
  - emits TWO hidden streams per step (scheme A): a single stream [T, H]
    (final-mixer collapsed, fed to the LM head) and a pre-final-mixer
    multi stream [T, hc_count*H] (fed to the next draft step).
"""

from collections.abc import Iterable

import regex as re
import torch
from torch import nn
from transformers import Qwen4ExpTextConfig

from vllm import envs
from vllm.config import VllmConfig, replace, set_current_vllm_config
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.kernels.triton.fused_pre_fc_norms import fused_pre_fc_norms_split
from vllm.model_executor.layers.draft_vocab import DraftVocab
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.linear import ColumnParallelLinear
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.utils import configure_quant_config
from vllm.model_executor.models.interfaces import (
    SupportsHCSP,
    SupportsPP,
    SupportsReplaySSM,
)
from vllm.model_executor.models.qwen3_5 import Qwen3_5Model
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    WeightsMapper,
    get_draft_quant_config,
    get_fused_shared_expert_layers,
    make_empty_intermediate_tensors_factory,
    maybe_fuse_shared_experts,
    maybe_prefix,
)
from vllm.models.common.ops.sequence_parallel import (
    sp_all_gather,
    sp_padding_mask,
    sp_shard,
)
from vllm.sequence import IntermediateTensors

from ..common.hyperconnection import is_hc_sequence_parallel_enabled
from .hyperconnection import GatedResidual, HyperConnectionConfig
from .low_latency_gemm import enable_qwen4_exp_low_latency_gemm
from .model import (
    _EXTRA_WEIGHTS_MAPPER,
    _QWEN4_EXP_IGNORED_MISSING_SUFFIXES,
    Qwen4ExpDecoderLayer,
    Qwen4ExpMixtureOfExperts,
    Qwen4ExpSparseMoeBlock,
    get_qsa_topk_buffer_width,
)


def _remap_ignored_layers(
    ignored_layers: list[str],
    mtp_start_layer_idx: int,
) -> list[str]:
    remapped: list[str] = []
    for name in ignored_layers:
        if name.startswith("mtp."):
            new_name = re.sub(
                r"(?<=\.layers\.)\d+",
                lambda m: str(mtp_start_layer_idx + int(m.group(0))),
                name,
            )
            remapped.append(new_name)
        else:
            remapped.append(name)
    return remapped


def _remap_quantized_layers(
    quantized_layers: dict[str, dict],
    mtp_start_layer_idx: int,
) -> dict[str, dict]:
    """Map checkpoint MTP layer indices to standalone draft indices."""
    return {
        _remap_ignored_layers([name], mtp_start_layer_idx)[0]: layer_info
        for name, layer_info in quantized_layers.items()
    }


def _remap_mtp_weight_name(name: str) -> str | None:
    """Map Qwen4Exp checkpoint paths into the standalone draft model."""
    for checkpoint_prefix in (
        "model.language_model.",
        "language_model.",
    ):
        if name.startswith(checkpoint_prefix):
            name = name.removeprefix(checkpoint_prefix)
            break

    if name.startswith("embed_tokens."):
        name = f"model.{name}"
    if name.startswith("model.mtp."):
        name = name.removeprefix("model.")
    if name.startswith("mtp.shared_head.head."):
        return name.replace("mtp.shared_head.head.", "lm_head.", 1)
    if name.startswith("model.shared_head.head."):
        return name.replace("model.shared_head.head.", "lm_head.", 1)
    if name.startswith("shared_head.head."):
        return name.replace("shared_head.head.", "lm_head.", 1)
    if name.startswith("model.lm_head."):
        return name.removeprefix("model.")
    if name.startswith("mtp."):
        return name.replace("mtp.", "model.", 1)
    if name.startswith("model.embed_tokens.") or name.startswith("lm_head."):
        return name
    return None


def _make_draft_vllm_config(
    vllm_config: VllmConfig,
    mtp_start_layer_idx: int,
    num_mtp_layers: int,
) -> VllmConfig:
    """Ensure that the draft model config is set in the vLLM config."""
    speculative_config = vllm_config.speculative_config
    if speculative_config is None or speculative_config.draft_model_config is None:
        raise ValueError("speculative_config.draft_model_config must be set")

    draft_quant_config = get_draft_quant_config(vllm_config)

    # inject packed and ignored modules to the quantization config of draft model
    if draft_quant_config is not None:
        configure_quant_config(draft_quant_config, Qwen4ExpMTP)
        ignored_layers = getattr(draft_quant_config, "ignored_layers", None)
        if ignored_layers:
            setattr(  # noqa: B010
                draft_quant_config,
                "ignored_layers",
                _remap_ignored_layers(ignored_layers, mtp_start_layer_idx),
            )
        exclude_modules = getattr(draft_quant_config, "exclude_modules", None)
        if exclude_modules:
            setattr(  # noqa: B010
                draft_quant_config,
                "exclude_modules",
                _remap_ignored_layers(exclude_modules, mtp_start_layer_idx),
            )
        quantized_layers = getattr(draft_quant_config, "quantized_layers", None)
        if quantized_layers:
            setattr(  # noqa: B010
                draft_quant_config,
                "quantized_layers",
                _remap_quantized_layers(quantized_layers, mtp_start_layer_idx),
            )
        if draft_quant_config.get_name() in ("quark", "compressed-tensors"):
            draft_quant_config.apply_vllm_mapper(
                WeightsMapper(
                    orig_to_new_prefix={
                        f"mtp.layers.{i}.": f"mtp.layers.{mtp_start_layer_idx + i}."
                        for i in range(num_mtp_layers)
                    }
                )
            )

    draft_vllm_config = replace(
        vllm_config,
        model_config=speculative_config.draft_model_config,
    )
    # VllmConfig post-init derives the target quant config, so restore the
    # independently resolved draft quant config after replacement.
    draft_vllm_config.quant_config = draft_quant_config
    return draft_vllm_config


class Qwen4ExpMultiTokenPredictor(nn.Module):
    hf_to_vllm_mapper = Qwen3_5Model.hf_to_vllm_mapper | _EXTRA_WEIGHTS_MAPPER

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()

        model_config = vllm_config.model_config
        config: Qwen4ExpTextConfig = model_config.hf_text_config

        self.config = config
        # MoE SP also enables HC SP, while HC SP can be enabled independently.
        self.use_hc_sequence_parallel = is_hc_sequence_parallel_enabled(vllm_config)
        self.use_sequence_parallel = (
            vllm_config.parallel_config.use_sequence_parallel_moe
        )
        self.vocab_size = config.vocab_size

        self.mtp_start_layer_idx = config.num_hidden_layers
        self.num_mtp_layers = getattr(config, "mtp_num_hidden_layers", 1)

        self.hidden_size = config.hidden_size
        self.hc_count = config.hc_count

        # Installed from the target by `load_eagle_model`.
        self.embed_tokens: VocabParallelEmbedding | None = None
        draft_vllm_config = _make_draft_vllm_config(
            vllm_config,
            self.mtp_start_layer_idx,
            self.num_mtp_layers,
        )
        # Shared by the draft QSA layers; the proposer replaces the top-k buffer
        # (here and in every draft module) with the target model's.
        topk_indices_buffer = None
        topk_positions_buffer = None
        if getattr(config, "indexer_n_heads", None) is not None:
            max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
            topk_indices_buffer = torch.empty(
                max_tokens, get_qsa_topk_buffer_width(config), dtype=torch.int32
            )
            # Draft-only: the position each top-k row was selected at, kept
            # with the rows across index-sharing steps.
            spec_cfg = vllm_config.speculative_config
            draft_hf_config = (
                spec_cfg.draft_model_config.hf_config
                if spec_cfg is not None and spec_cfg.draft_model_config is not None
                else draft_vllm_config.model_config.hf_config
            )
            if getattr(draft_hf_config, "index_share_for_mtp_iteration", False):
                topk_positions_buffer = torch.empty(max_tokens, dtype=torch.int64)
        self.topk_indices_buffer = topk_indices_buffer
        self.topk_positions_buffer = topk_positions_buffer
        with set_current_vllm_config(draft_vllm_config, prefix=prefix):
            # residual_linear_shared fusion: fc_embedding projects the token
            # embedding, fc_hidden (shared across HC branches) projects the
            # backbone hidden; the embedding is added as a residual to every
            # branch (see mtp_residual_linear_shared.md).
            self.fc_embedding = ColumnParallelLinear(
                self.hidden_size,
                self.hidden_size,
                gather_output=True,
                bias=False,
                return_bias=False,
                quant_config=draft_vllm_config.quant_config,
                prefix=f"{prefix}.fc_embedding",
            )
            self.fc_hidden = ColumnParallelLinear(
                self.hidden_size,
                self.hidden_size,
                gather_output=True,
                bias=False,
                return_bias=False,
                quant_config=draft_vllm_config.quant_config,
                prefix=f"{prefix}.fc_hidden",
            )
            self.layers = nn.ModuleList(
                Qwen4ExpDecoderLayer(
                    draft_vllm_config,
                    layer_type="indexed_attention",
                    prefix=f"{prefix}.layers.{self.mtp_start_layer_idx + idx}",
                    topk_indices_buffer=topk_indices_buffer,
                )
                for idx in range(self.num_mtp_layers)
            )
        for attention in self._iter_qsa_attentions():
            attention.topk_positions_buffer = topk_positions_buffer
        self.fused_shared_expert_layers = get_fused_shared_expert_layers(
            self,
            Qwen4ExpSparseMoeBlock,
            enable_eplb=vllm_config.parallel_config.enable_eplb,
        )

        self.pre_fc_norm_embedding = GemmaRMSNorm(
            self.hidden_size, eps=config.rms_norm_eps
        )
        self.pre_fc_norm_hidden = GemmaRMSNorm(
            self.hidden_size * self.hc_count, eps=config.rms_norm_eps
        )
        # HC final mixer collapses the multi stream into [T, H] for the LM head.
        hc_config = HyperConnectionConfig(
            hc_count=config.hc_count,
            hidden_size=config.hidden_size,
            params_dtype=torch.bfloat16,
            hc_lowrank=config.hc_lowrank,
            rms_norm_eps=config.rms_norm_eps,
            hc_per_branch_norm=True,
        )
        self.hyper_connection_mixer = GatedResidual(
            hc_config,
            use_combine=False,
            prefix=maybe_prefix(prefix, "hyper_connection_mixer"),
        )
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states"], self.hidden_size * self.hc_count
        )

    def _iter_qsa_attentions(self):
        """Yield MTP attention modules that own a QSA indexer."""
        for layer in self.layers:
            attention = getattr(layer, "self_attn", None)
            if (
                attention is not None
                and getattr(attention, "indexer", None) is not None
            ):
                yield attention

    def set_skip_topk(self, skip: bool) -> None:
        """Select on MTP step 0 and reuse its QSA indices on later steps."""
        for attention in self._iter_qsa_attentions():
            attention.indexer.skip_topk = skip

    def compact_topk_indices(self, row_indices: torch.Tensor) -> None:
        """Keep each request's target-aligned step-0 top-k row and its position."""
        num_rows = row_indices.numel()
        for buffer in (self.topk_indices_buffer, self.topk_positions_buffer):
            assert buffer is not None
            buffer[:num_rows].copy_(buffer.index_select(0, row_indices))

    def process_weights_after_loading(self) -> None:
        buffers = (self.topk_indices_buffer, self.topk_positions_buffer)
        if all(buffer is None or not buffer.is_meta for buffer in buffers):
            return
        device = next((p.device for p in self.parameters() if p.is_cuda), None)
        if device is None:
            return
        for buffer in buffers:
            if buffer is not None and buffer.is_meta:
                torch.utils.swap_tensors(
                    buffer, torch.empty_like(buffer, device=device)
                )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        assert self.embed_tokens is not None, (
            "embed_tokens must be shared from the target model before inference"
        )
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        hidden_states: torch.Tensor | None = None,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        spec_step_idx: int = 0,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | IntermediateTensors:
        hc_count = self.hc_count
        hidden_size = self.hidden_size

        assert hidden_states is not None
        if inputs_embeds is None:
            assert input_ids is not None
            inputs_embeds = self.embed_input_ids(input_ids)
        # Both pre-FC norms in one launch; the hidden norm is independent of
        # fc_embedding, so it can be hoisted above it.
        num_tokens = hidden_states.shape[0]
        inputs_embeds, hidden_states = fused_pre_fc_norms_split(
            inputs_embeds,
            hidden_states.view(num_tokens, hc_count * hidden_size),
            self.pre_fc_norm_embedding.weight,
            self.pre_fc_norm_hidden.weight,
            self.pre_fc_norm_embedding.variance_epsilon,
        )
        # Embedding branch: pre-norm -> fc_embedding -> [T, H].
        inputs_embeds = self.fc_embedding(inputs_embeds)

        # Backbone hidden is multi-stream [T, hc_count*H] (scheme A:
        # the main model truly emits the pre-final-mixer multi stream
        # on the first step; subsequent steps reuse the prior draft
        # step's multi stream).
        hidden_states = hidden_states.view(num_tokens, hc_count, hidden_size)
        hidden_states = self.fc_hidden(hidden_states)
        hidden_states = hidden_states.flatten(-2)
        prev_block_output = inputs_embeds

        current_step_idx = spec_step_idx % self.num_mtp_layers
        full_num_tokens = positions.shape[-1]
        if self.use_hc_sequence_parallel:
            if (
                self.use_sequence_parallel
                and envs.VLLM_MOE_SKIP_PADDING
                and is_forward_context_available()
            ):
                forward_context = get_forward_context()
                forward_context.is_padding = sp_padding_mask(
                    forward_context.is_padding, hidden_states
                )
            hidden_states = sp_shard(hidden_states)
            # The FC output is already complete and needs only a slice.
            prev_block_output = sp_shard(prev_block_output)
        layer = self.layers[current_step_idx]
        hidden_states, block_output, injection = layer(
            hidden_states=hidden_states,
            prev_block_output=prev_block_output,
            prev_injection=None,
            positions=positions,
            input_ids=None,
            query_start_loc=None,
            ngram_context=None,
        )

        # Finalize. Keep both:
        #   (A) sample_hidden_states [T, H]  -> single stream for the LM head
        #   (B) multi_hidden [T, hc_count*H] -> pre-final-mixer multi stream
        #       for the next draft step (zero extra compute, just kept).
        multi_hidden, sample_hidden_states, _ = (
            self.hyper_connection_mixer.combine_and_mix(
                hidden_states, block_output, injection
            )
        )
        if self.use_hc_sequence_parallel:
            # Gather both outputs together, then restore their contiguous layouts.
            packed_hidden_states = torch.cat(
                [sample_hidden_states, multi_hidden], dim=-1
            )
            packed_hidden_states = sp_all_gather(packed_hidden_states)[:full_num_tokens]
            sample_hidden_states, multi_hidden = packed_hidden_states.split(
                [hidden_size, hc_count * hidden_size], dim=-1
            )
            sample_hidden_states = sample_hidden_states.contiguous()
            multi_hidden = multi_hidden.contiguous()
        return sample_hidden_states, multi_hidden

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        weights = maybe_fuse_shared_experts(
            weights,
            fused_shared_expert_layers=self.fused_shared_expert_layers,
            n_routed_experts=getattr(self.config, "num_experts", 0) or 0,
            n_shared_experts=1,
            ckpt_prefix="mlp.shared_expert",
        )
        mapper = self.hf_to_vllm_mapper | WeightsMapper(
            orig_to_new_substr={"hyper_connection_mixer.block_inject_weight": None}
        )
        loader = AutoWeightsLoader(
            self,
            ignore_unexpected_suffixes=_QWEN4_EXP_IGNORED_MISSING_SUFFIXES.copy(),
        )
        return loader.load_weights(weights, mapper=mapper)


def _draft_vocab_size() -> int:
    import os as _os
    try:
        return int(_os.environ.get("QWEN4EXP_DRAFT_VOCAB", "0"))
    except ValueError:
        return 0


class Qwen4ExpMTP(
    nn.Module,
    SupportsHCSP,
    SupportsPP,
    SupportsReplaySSM,
    Qwen4ExpMixtureOfExperts,
):
    # The MTP layer has no recurrent state; ReplaySSM applies to the target
    # model, whose config the draft config re-validates.

    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
        "in_proj_qkvz": ["in_proj_qkv", "in_proj_z"],
        "in_proj_ba": ["in_proj_b", "in_proj_a"],
        "input_mix_weight_down_block_inject": [
            "input_mix_weight_down",
            "block_inject_weight",
            "_input_mix_padding",
        ],
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        config: Qwen4ExpTextConfig = vllm_config.model_config.hf_text_config
        self.vllm_config = vllm_config
        self.quant_config = vllm_config.quant_config

        super().__init__()
        self.config = config
        self.model = Qwen4ExpMultiTokenPredictor(
            vllm_config=vllm_config,
            prefix=maybe_prefix(prefix, "mtp"),
        )

        # Installed from the target by `load_eagle_model`.
        self.lm_head: ParallelLMHead | None = None

        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.draft_vocab = DraftVocab(self.logits_processor, config.vocab_size)
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )
        self.set_moe_parameters(self.model.layers)
        enable_qwen4_exp_low_latency_gemm(self, vllm_config.model_config.dtype)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        hidden_states: torch.Tensor | None = None,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        spec_step_idx: int = 0,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | IntermediateTensors:
        return self.model(
            input_ids,
            positions,
            hidden_states,
            intermediate_tensors,
            inputs_embeds,
            spec_step_idx=spec_step_idx,
        )

    def compute_logits(
        self, hidden_states: torch.Tensor, spec_step_idx: int = 0
    ) -> torch.Tensor | None:
        assert self.lm_head is not None, (
            "lm_head must be shared from the target model before inference"
        )
        # Vllm#59740: a draft_token_map replaces the reduced vocabulary,
        # Up to draft_token_map_max_rows rows per step when that is set.
        if self.draft_vocab.token_ids is not None and self._use_token_map(
            hidden_states.shape[0]
        ):
            return self.draft_vocab.compute_logits(self.lm_head, hidden_states)
        # A full-vocabulary draft head this drafter quantized itself
        # runs through the reduced-vocabulary path with k = the whole vocabulary.
        k = getattr(self, "_draft_rows_k", None) or _draft_vocab_size()
        if k <= 0 or not hasattr(self.lm_head, "weight"):
            return self.logits_processor(self.lm_head, hidden_states)
        return self._reduced_vocab_logits(hidden_states, k)

    # --- Kai/2Wild: reduced-vocabulary drafting ---------------------------
    def _draft_rows(self, k: int):
        """(k, start, lo, hi, w): this rank's draft rows [lo, hi) as BF16."""
        head = self.lm_head
        cache = getattr(self, "_draft_vocab_cache", None)
        if cache is None or cache[0] != k:
            start = int(head.shard_indices.org_vocab_start_index)
            end = int(head.shard_indices.org_vocab_end_index)
            lo, hi = max(start, 0), min(end, k)
            w = head.weight[lo - start : hi - start].contiguous() if hi > lo else None
            # QWEN38_FP8_DENSE=...,lm_head: the speculator
            # shares the target's head, which is then block FP8 and cannot be
            # sliced into F.linear. Rebuild the draft rows as BF16 once, through
            # the head's own FP8 apply on one-hot inputs, so the rows equal the
            # dequantized FP8 weight to BF16 rounding whatever layout the kernel
            # keeps its scales in. Draft-only: the target verifies every token.
            if w is not None and w.dtype == torch.float8_e4m3fn:
                cols = int(self.config.hidden_size)  # weight may be stored transposed
                eye = torch.eye(cols, dtype=torch.bfloat16, device=w.device)
                wt = torch.empty((cols, hi - lo), dtype=torch.bfloat16, device=w.device)
                for c in range(0, cols, 256):
                    out = head.quant_method.apply(head, eye[c : c + 256])
                    wt[c : c + 256] = out[:, lo - start : hi - start]
                w = wt.t().contiguous()
                del eye, wt
            cache = (k, start, lo, hi, w)
            self._draft_vocab_cache = cache
        return cache

    # --- draft_lm_head_quantization with a reduced vocabulary
    def wants_own_draft_rows(self, target_lm_head=None) -> bool:
        """vllm#59973 quantizes a copy of the whole shared head; with a reduced
        draft vocabulary only the draft rows are ever read, so quantize those.
        With the full vocabulary, do the same when the shared head is not plain
        BF16 (QWEN38_FP8_DENSE=...,lm_head), which the PR's copy refuses."""
        if _draft_vocab_size() > 0:
            return True
        from vllm.model_executor.layers.vocab_parallel_embedding import (
            UnquantizedEmbeddingMethod,
        )

        return target_lm_head is not None and not isinstance(
            target_lm_head.quant_method, UnquantizedEmbeddingMethod
        )

    def quantize_draft_rows(self, quantization: str) -> None:
        from vllm.logger import init_logger
        from vllm.model_executor.layers.quantization.online import lm_head as olh
        from vllm.model_executor.layers.quantization.online.lm_head import (
            quantized_lm_head_copy,
        )
        from vllm.model_executor.utils import replace_parameter

        k = _draft_vocab_size()
        if k <= 0:
            k = int(self.config.vocab_size)
            self._draft_rows_k = k
        _, start, lo, hi, w = self._draft_rows(k)
        if w is None:
            return
        rows = ParallelLMHead(
            hi - lo,
            int(self.config.hidden_size),
            params_dtype=w.dtype,
            prefix="mtp.draft_rows",
            disable_tp=True,
        )
        replace_parameter(rows, "weight", w)
        self._draft_rows_q = quantized_lm_head_copy(rows, quantization)
        # vllm#59973 (e037067e) registers every copy against its source for
        # re-derivation on reload; that strong reference would keep these BF16
        # rows resident. The draft rows are not reloadable here, so unregister.
        olh._SOURCES.pop(self._draft_rows_q, None)
        # The BF16 rows are no longer read; keep only their coordinates.
        self._draft_vocab_cache = (k, start, lo, hi, None)
        del rows, w
        init_logger(__name__).info(
            "QWEN38 draft head: %d reduced-vocabulary rows quantized to %s",
            hi - lo,
            quantization,
        )

    # --- the draft head per batch size
    def _use_token_map(self, rows: int) -> bool:
        """Whether a draft step of `rows` rows uses the draft_token_map head.

        Above draft_token_map_max_rows the step falls through to the reduced
        vocabulary head (QWEN4EXP_DRAFT_VOCAB rows, quantized by
        draft_lm_head_quantization). `rows` is the padded batch inside a CUDA
        graph, so each captured size takes one branch for good.
        """
        spec = getattr(self.vllm_config, "speculative_config", None)
        limit = getattr(spec, "draft_token_map_max_rows", None)
        use = limit is None or rows <= limit
        seen = self.__dict__.setdefault("_token_map_rows_logged", set())
        if limit is not None and rows not in seen:
            seen.add(rows)
            from vllm.logger import init_logger

            init_logger(__name__).info(
                "QWEN38 draft head for %d rows: %s",
                rows,
                "draft_token_map" if use else f"reduced vocabulary ({_draft_vocab_size()})",
            )
        return use

    # --- vllm#59740 draft_token_map on a block-FP8 shared head
    def draft_token_map_head(self):
        """The head vllm#59740's DraftVocab copies its rows from.

        The PR needs a plain unquantized head. With QWEN38_FP8_DENSE=...,lm_head
        the shared head is block FP8, so return a temporary BF16 copy rebuilt
        through the head's own FP8 apply (as `_draft_rows` does). DraftVocab
        keeps only the rows it needs, quantized when draft_token_map_quantization
        is set; the copy is dropped once loading returns. Tensor parallel size 1
        only, as the PR's dynamic rows are.
        """
        from vllm.model_executor.layers.vocab_parallel_embedding import (
            UnquantizedEmbeddingMethod,
        )
        from vllm.model_executor.utils import replace_parameter

        head = self.lm_head
        if isinstance(head.quant_method, UnquantizedEmbeddingMethod):
            return head
        vocab = int(self.config.vocab_size)
        # Keep the reduced head's cache (with draft_token_map_max_rows
        # both heads serve); quantize_draft_rows left it without BF16 rows.
        kept = getattr(self, "_draft_vocab_cache", None)
        _, _, lo, hi, w = self._draft_rows(vocab)
        self._draft_vocab_cache = kept  # do not keep a full BF16 copy resident
        if w is None or lo != 0 or hi != vocab:
            raise ValueError(
                "draft_token_map on a quantized shared lm_head needs tensor "
                "parallel size 1."
            )
        rows = ParallelLMHead(
            vocab,
            int(self.config.hidden_size),
            params_dtype=w.dtype,
            prefix="mtp.draft_token_map_rows",
            disable_tp=True,
        )
        replace_parameter(rows, "weight", w)
        return rows

    def _reduced_vocab_logits(self, hidden_states: torch.Tensor, k: int) -> torch.Tensor:
        """Logits for token ids [0, k) only; every other id is -inf.

        Each TP rank holds a vocab slice of lm_head; it multiplies the rows of
        its slice that fall inside [0, k), writes them into a [n, k] buffer,
        and the ranks sum (each column is owned by exactly one rank). The
        result is scattered into a full-width [n, vocab] tensor so the
        speculator's argmax yields global ids unchanged.
        """
        import torch.nn.functional as F
        from vllm.distributed import (
            get_tensor_model_parallel_world_size,
            tensor_model_parallel_all_reduce,
        )

        _, start, lo, hi, w = self._draft_rows(k)
        n = hidden_states.shape[0]
        small = torch.zeros((n, k), dtype=hidden_states.dtype, device=hidden_states.device)
        q = getattr(self, "_draft_rows_q", None)
        if q is not None:
            out = q.quant_method.apply(q, hidden_states.to(q.orig_dtype))
            small[:, lo:hi] = out[:, : hi - lo].to(small.dtype)
        elif w is not None:
            small[:, lo:hi] = F.linear(hidden_states.to(w.dtype), w).to(small.dtype)
        if get_tensor_model_parallel_world_size() > 1:
            small = tensor_model_parallel_all_reduce(small)
        vocab = int(self.config.vocab_size)
        full = torch.full((n, vocab), float("-inf"), dtype=small.dtype, device=small.device)
        full[:, :k] = small
        scale = getattr(self.logits_processor, "scale", 1.0)
        if scale != 1.0:
            full.mul_(scale)
        return full

    def is_unused_checkpoint_weight(self, name: str) -> bool:
        # The drafter loads only MTP, embedding and head tensors. Without this the
        # default loader walks every shard of the target checkpoint (about 300K
        # tensors for about 3K used); with it, shards holding none are skipped.
        return _remap_mtp_weight_name(name) is None

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        def remap_weight_names():
            for name, weight in weights:
                remapped_name = _remap_mtp_weight_name(name)
                if remapped_name is not None and not remapped_name.startswith(
                    ("lm_head.", "model.embed_tokens.")
                ):
                    yield remapped_name, weight

        mapper = WeightsMapper(
            orig_to_new_substr={"hyper_connection_mixer.block_inject_weight": None}
        )
        loader = AutoWeightsLoader(
            self,
            ignore_unexpected_suffixes=_QWEN4_EXP_IGNORED_MISSING_SUFFIXES.copy(),
        )
        return loader.load_weights(remap_weight_names(), mapper=mapper)


__all__ = ["Qwen4ExpMTP", "Qwen4ExpMultiTokenPredictor"]
