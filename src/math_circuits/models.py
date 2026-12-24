"""Load Hugging Face text-generation models and their tokenisers."""

from __future__ import annotations

import math
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from typing import cast

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from .batching import EncodedExample


def load_model(
    model_id: str,
    revision: str | None = None,
    device: str = "cpu",
    *,
    attention_backend: str | None = None,
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """Load a causal language model and tokeniser from the same revision.

    Authentication uses the Hub's usual credentials, including ``HF_TOKEN``.
    """
    model_id = model_id.strip()
    if not model_id:
        raise ValueError("Supply a Hugging Face model ID.")

    tokeniser = AutoTokenizer.from_pretrained(
        model_id, revision=revision, trust_remote_code=False
    )
    options = {}
    if attention_backend is not None:
        options["attn_implementation"] = attention_backend
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype="auto", revision=revision, trust_remote_code=False, **options
    )
    if not isinstance(model, PreTrainedModel):
        raise TypeError("Expected a PyTorch model from AutoModelForCausalLM")
    cast(torch.nn.Module, model).to(device)
    return model.eval(), tokeniser


@dataclass(frozen=True)
class CaptureConfig:
    positions: str = "all"
    mlp_activations: bool = False
    token_nll: bool = False

    def __post_init__(self):
        if self.positions not in ("all", "prompt", "boundary"):
            raise ValueError("positions must be all, prompt or boundary")


@dataclass(frozen=True)
class Observation:
    """Native CPU activations [block, captured position, feature] and proof scores."""

    residuals: torch.Tensor
    attention_outputs: torch.Tensor
    mlp_outputs: torch.Tensor
    token_ids: torch.Tensor  # full sequence, including the final label
    offsets: torch.Tensor  # character spans in prompt + target
    positions: torch.Tensor  # indices into token_ids for the activation axis
    boundary: int  # last prompt token in token_ids
    nll: float  # summed over target only, in nats
    target_bytes: int
    mlp_activations: torch.Tensor | None = None
    token_nll: torch.Tensor | None = None

    @property
    def tokens(self) -> int:
        return len(self.token_ids) - self.boundary - 1

    @property
    def bits_per_byte(self) -> float:
        return self.nll / (self.target_bytes * math.log(2))


class DenseAdapter:
    """Capture post-block, pre-final-norm states for dense decoders."""

    def __init__(self, model, tokeniser):
        if model.config.model_type not in {"qwen3", "olmo3"}:
            raise ValueError("Only Qwen3 and OLMo 3 dense decoders are supported")
        self.model = model.eval()
        self.tokeniser = tokeniser
        self.blocks = model.model.layers

    @contextmanager
    def _hooks(self, recorder, config, zero_mlp, zero):
        with ExitStack() as stack:
            if zero_mlp is not None:
                if not 0 <= zero_mlp < len(self.blocks):
                    raise ValueError("MLP index outside decoder")
                # Intervene before registering the recorder so it sees the change.
                stack.callback(
                    self.blocks[zero_mlp].mlp.register_forward_hook(zero).remove
                )
            for layer, block in enumerate(self.blocks):
                # OLMo normalises both branches before the residual additions.
                if self.model.config.model_type == "olmo3":
                    attention = block.post_attention_layernorm
                    mlp = block.post_feedforward_layernorm
                else:
                    attention, mlp = block.self_attn, block.mlp
                for name, module in (
                    ("residuals", block),
                    ("attention_outputs", attention),
                    ("mlp_outputs", mlp),
                ):
                    stack.callback(
                        module.register_forward_hook(recorder(name, layer)).remove
                    )
                if config.mlp_activations:
                    # The input to down_proj is the gated, expanded activation.
                    hook = block.mlp.down_proj.register_forward_pre_hook(
                        recorder("mlp_activations", layer)
                    )
                    stack.callback(hook.remove)
            yield

    @torch.inference_mode()
    def observe(
        self,
        prompt: str,
        target: str,
        *,
        zero_mlp: int | None = None,
        max_tokens: int = 2048,
        config: CaptureConfig = CaptureConfig(),
    ) -> Observation:
        """Score a proof or suffix. Optionally zero one MLP at the prompt boundary."""

        def encode(text):
            return self.tokeniser(
                text, add_special_tokens=False, return_offsets_mapping=True
            )

        source, proof = encode(prompt), encode(target)
        prefix, labels = source["input_ids"], proof["input_ids"]
        if not prefix or not labels or len(prefix) + len(labels) > max_tokens:
            raise ValueError(
                "Empty prompt/target or token limit exceeded; never truncate silently"
            )
        boundary = len(prefix) - 1
        token_ids = torch.tensor(prefix + labels)
        ids = token_ids.unsqueeze(0).to(self.model.device)
        offsets = torch.cat(
            (
                torch.tensor(source["offset_mapping"]),
                torch.tensor(proof["offset_mapping"]) + len(prompt),
            )
        )
        start = boundary if config.positions == "boundary" else 0
        stop = len(token_ids) - 1 if config.positions == "all" else len(prefix)
        captured = {}
        counts = defaultdict(int)

        # Record hook factory for hook re-use
        def recorder(name, layer):
            # Observation hook
            def record(module, inputs, output=None):
                if output is None:  # Forward pre-hook on down_proj
                    output = inputs[0]
                hidden = output[0] if isinstance(output, tuple) else output
                values = hidden[0, start:stop]
                # Tracks recording hook execution count per component
                # TODO: Change for inkling-2-mini along with recording strategy
                if counts[name] != layer:
                    raise RuntimeError(f"Unexpected execution order for {name}")
                if layer == 0:
                    captured[name] = torch.empty(
                        (len(self.blocks), *values.shape),
                        device="cpu",
                        dtype=values.dtype,
                    )
                captured[name][layer].copy_(values)
                counts[name] += 1

            return record

        # Intervention hook for ablation
        def zero(module, inputs, output):
            changed = output.clone()
            changed[:, boundary] = 0
            return changed

        with self._hooks(recorder, config, zero_mlp, zero):
            logits = self.model(
                input_ids=ids[:, :-1], use_cache=False, logits_to_keep=len(labels)
            ).logits
        if len(counts) != 3 + config.mlp_activations or any(
            n != len(self.blocks) for n in counts.values()
        ):
            raise RuntimeError("Unexpected decoder execution count")
        losses = torch.nn.functional.cross_entropy(
            logits[0].float(), ids[0, boundary + 1 :], reduction="none"
        )
        return Observation(
            **captured,
            token_ids=token_ids,
            offsets=offsets,
            positions=torch.arange(start, stop),
            boundary=boundary,
            nll=losses.sum().item(),
            target_bytes=len(target.encode()),
            token_nll=losses.cpu() if config.token_nll else None,
        )

    @torch.inference_mode()
    def observe_batch(
        self,
        examples: list[EncodedExample],
        *,
        config: CaptureConfig = CaptureConfig(),
        zero_mlp: int | None = None,
    ) -> list[Observation]:
        """Score a right-padded batch in one pass, preserving input order."""
        if zero_mlp is not None and not 0 <= zero_mlp < len(self.blocks):
            raise ValueError("MLP index outside decoder")
        if not examples:
            return []

        device = self.model.device
        ids = torch.nn.utils.rnn.pad_sequence(
            [example.token_ids[:-1] for example in examples], batch_first=True
        )
        lengths = torch.tensor([example.length for example in examples])
        boundaries = torch.tensor([example.boundary for example in examples])
        columns = torch.arange(ids.size(1))
        valid = columns < lengths[:, None]
        if config.positions == "all":
            capture = valid
        elif config.positions == "prompt":
            capture = columns <= boundaries[:, None]
        else:
            capture = columns == boundaries[:, None]

        # Compute packed indices once on CPU, avoiding device synchronisation in hooks.
        rows, positions = capture.nonzero(as_tuple=True)
        capture_rows = rows.to(device)
        capture_cols = positions.to(device)
        batch_rows = torch.arange(len(examples), device=device)
        boundary_cols = boundaries.to(device)
        buffers = {}
        counts = defaultdict(int)

        def recorder(name, layer):
            def record(module, inputs, output=None):
                if counts[name] != layer:
                    raise RuntimeError(f"Unexpected execution order for {name}")
                if output is None:
                    output = inputs[0]
                hidden = output[0] if isinstance(output, tuple) else output
                if layer == 0:
                    buffers[name] = hidden.new_empty(
                        (len(self.blocks), len(positions), hidden.size(-1))
                    )
                buffers[name][layer].copy_(hidden[capture_rows, capture_cols])
                counts[name] += 1

            return record

        def zero(module, inputs, output):
            changed = output.clone()
            changed[batch_rows, boundary_cols] = 0
            return changed

        first = int(boundaries.min())
        with self._hooks(recorder, config, zero_mlp, zero):
            logits = self.model(
                input_ids=ids.to(device),
                attention_mask=valid.to(device),
                use_cache=False,
                logits_to_keep=ids.size(1) - first,
            ).logits
        if len(counts) != 3 + config.mlp_activations or any(
            n != len(self.blocks) for n in counts.values()
        ):
            raise RuntimeError("Unexpected decoder execution count")

        # The boundary predicts the first target. Exclude prompt and padding
        # before promoting logits to FP32, including when token ID zero is real.
        target_rows, target_cols = (valid & (columns >= boundaries[:, None])).nonzero(
            as_tuple=True
        )
        labels = torch.cat([e.token_ids[e.boundary + 1 :] for e in examples])
        losses = torch.nn.functional.cross_entropy(
            logits[target_rows.to(device), (target_cols - first).to(device)].float(),
            labels.to(device),
            reduction="none",
        ).cpu()
        del logits
        for name, buffer in buffers.items():
            buffers[name] = buffer.cpu()

        observations = []
        start = offset = 0
        for example, count in zip(examples, capture.sum(1).tolist(), strict=True):
            stop = start + count
            end = offset + example.length - example.boundary
            scores = losses[offset:end]
            observations.append(
                Observation(
                    **{
                        name: values[:, start:stop].clone(
                            memory_format=torch.contiguous_format
                        )
                        for name, values in buffers.items()
                    },
                    token_ids=example.token_ids,
                    offsets=example.offsets,
                    positions=positions[start:stop].clone(),
                    boundary=example.boundary,
                    nll=scores.sum().item(),
                    target_bytes=example.target_bytes,
                    token_nll=scores.clone() if config.token_nll else None,
                )
            )
            start, offset = stop, end
        return observations
