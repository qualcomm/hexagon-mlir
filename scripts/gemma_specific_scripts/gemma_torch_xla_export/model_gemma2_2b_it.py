"""Gemma-2 2B IT (gemma-2-2b-it) loader and fixed-shape prefill forward pass."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


# Chat turn format for gemma-2-*-it. The literal "<bos>" is parsed to the BOS
# special token, so encode the result with add_special_tokens=False to avoid a
# duplicate BOS (the tokenizer has add_bos_token=True).
CHAT_PROMPT_TEMPLATE = (
    "<bos><start_of_turn>user\n{text}<end_of_turn>\n<start_of_turn>model\n"
)


def format_chat_prompt(text: str) -> str:
    """Wrap a single user message in the Gemma-2 chat format (generation prompt)."""
    return CHAT_PROMPT_TEMPLATE.format(text=text)


class Gemma2PrefillForward(torch.nn.Module):
    """Uncached prefill: (input_ids, attention_mask) -> logits.

    Additive causal / sliding-window masks are built explicitly so that the
    whole path is traceable by torch.export without transformers' mask helpers.
    """

    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model

    def _attention_masks(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        batch_size, sequence_length = input_ids.shape
        dtype = next(self.model.parameters()).dtype
        device = input_ids.device
        minimum = torch.finfo(dtype).min
        valid_keys = attention_mask.to(device=device, dtype=torch.bool)[
            :, None, None, :
        ]
        positions = torch.arange(sequence_length, device=device)
        distance = positions[:, None] - positions[None, :]
        causal = distance >= 0
        mask_shape = (batch_size, 1, sequence_length, sequence_length)
        full_mask = torch.zeros(mask_shape, dtype=dtype, device=device)
        full_mask = full_mask.masked_fill(~valid_keys, minimum)
        full_mask = full_mask.masked_fill(~causal[None, None, :, :], minimum)
        in_window = distance < self.model.config.sliding_window
        sliding_mask = full_mask.masked_fill(~in_window[None, None, :, :], minimum)
        return {
            "full_attention": full_mask,
            "sliding_attention": sliding_mask,
        }

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        position_ids = torch.arange(
            input_ids.shape[1],
            dtype=torch.int64,
            device=input_ids.device,
        ).expand(input_ids.shape[0], -1)
        output = self.model(
            input_ids=input_ids,
            attention_mask=self._attention_masks(input_ids, attention_mask),
            position_ids=position_ids,
            use_cache=False,
            return_dict=False,
        )
        return output[0]


class Model:
    def __init__(
        self,
        checkpoint_path: str,
        max_prefix_len: int | None = None,
        **kwargs: Any,
    ):
        self.checkpoint_path = Path(checkpoint_path)
        self.max_prefix_len = max_prefix_len
        kwargs.setdefault("low_cpu_mem_usage", False)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.checkpoint_path, **kwargs
        ).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.checkpoint_path,
            use_fast=True,
            local_files_only=True,
        )
        self.text_model = Gemma2PrefillForward(self.model).eval()

    def preprocess_text_prompt(
        self,
        text: str | Sequence[str],
        padding: bool | str = False,
        truncation: bool | None = None,
        max_length: int | None = None,
        return_tensors: str | None = None,
    ) -> Any:
        if max_length is None:
            max_length = self.max_prefix_len
        if truncation is None:
            truncation = max_length is not None
        prompts = [text] if isinstance(text, str) else list(text)
        return self.tokenizer(
            prompts,
            padding=padding,
            truncation=truncation,
            max_length=max_length,
            return_tensors=return_tensors,
        )
