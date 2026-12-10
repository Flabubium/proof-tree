"""Load Hugging Face text-generation models and their tokenisers."""

from __future__ import annotations

import os
from dataclasses import dataclass

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)


@dataclass(slots=True)
class HuggingFaceModel:
    """Load a causal language model and its matching tokeniser.

    If no model ID is supplied, read it from the ``MODEL`` environment
    variable. Authentication uses the Hub's usual credentials, including
    ``HF_TOKEN``. This helper does not read dotenv files directly.
    """

    model_id: str | None = None
    revision: str | None = None

    def load(self) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
        """Load a PyTorch model and tokeniser from the same revision."""
        model_id = self.model_id if self.model_id is not None else os.getenv("MODEL")
        if not model_id or not model_id.strip():
            raise ValueError("Supply a Hugging Face model ID or set MODEL.")
        model_id = model_id.strip()

        tokeniser = AutoTokenizer.from_pretrained(
            model_id, revision=self.revision, trust_remote_code=False
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_id, revision=self.revision, trust_remote_code=False
        )
        return model, tokeniser
