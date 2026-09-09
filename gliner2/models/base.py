"""Architecture-neutral query metadata, encoded-batch container, and base model.

``QuerySpec``/``QueryLayout`` describe the extractive/classification queries of
a sample independent of architecture. ``EncodedBatch`` is the vectorized
encoder output both architectures can consume. ``BaseExtractorModel`` provides
shared encoder loading and architecture-stamping save; the span model keeps its
own encode path until parity is proven (per the blueprint).
"""

from __future__ import annotations

import importlib.util
import logging
import os
from dataclasses import dataclass

import torch
import torch.nn as nn
from transformers import (
    AutoConfig,
    AutoModel,
    AutoTokenizer,
    PretrainedConfig,
    PreTrainedModel,
)

from gliner2.configuration import ExtractorConfig

logger = logging.getLogger(__name__)


def load_extractor_tokenizer(repo_or_dir: str, hub_kwargs: dict | None = None):
    """Load checkpoint tokenizers across Transformers metadata versions.

    Older GLiNER2 checkpoints serialized ``extra_special_tokens`` as a list.
    Newer Transformers releases reserve that field for a name-to-token mapping
    and fail before ``SchemaTransformer`` can register GLiNER2's special tokens.
    Retry only that known incompatibility while leaving all other load failures
    untouched.

    ``hub_kwargs`` (``cache_dir``, ``local_files_only``, ``token``,
    ``revision``) are forwarded so cached/offline loads never re-hit the
    network just to re-resolve tokenizer files.
    """
    options = dict(hub_kwargs or {})
    # AutoTokenizer does not accept `proxies`/`subfolder`-as-None the same way;
    # only forward the options it understands.
    tokenizer_kwargs = {
        key: options[key]
        for key in ("cache_dir", "local_files_only", "token", "revision", "subfolder")
        if key in options and options[key] is not None
    }
    # Local directories must not receive Hub-only flags.
    if os.path.isdir(str(repo_or_dir)):
        tokenizer_kwargs.pop("local_files_only", None)
    try:
        return AutoTokenizer.from_pretrained(repo_or_dir, **tokenizer_kwargs)
    except AttributeError as exc:
        if "'list' object has no attribute 'keys'" not in str(exc):
            raise
        # Legacy checkpoints serialize ``extra_special_tokens`` as a list.
        # This is a known incompatibility, not a user error: normalize
        # silently and keep the load warning-free (debug log only).
        logger.debug(
            "Normalizing legacy list-valued extra_special_tokens metadata"
        )
        return AutoTokenizer.from_pretrained(
            repo_or_dir, extra_special_tokens={}, **tokenizer_kwargs
        )


# =============================================================================
# Query metadata
# =============================================================================

@dataclass(frozen=True)
class QuerySpec:
    """Metadata for one query (an extractive field/entity or a classification)."""
    query_id: int
    task_index: int
    task_type: str
    task_name: str
    role_index: int = 0
    role_name: str = ""
    field_path: tuple[str, ...] = ()
    extractive: bool = True


@dataclass(frozen=True)
class QueryLayout:
    """Ordered queries for a single sample, with fast id lookup."""
    queries: tuple[QuerySpec, ...]
    classification_query_ids: tuple[int, ...] = ()
    extractive_query_ids: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        # Derive id groupings if not provided.
        if not self.classification_query_ids and not self.extractive_query_ids and self.queries:
            cls_ids = tuple(q.query_id for q in self.queries if not q.extractive)
            ext_ids = tuple(q.query_id for q in self.queries if q.extractive)
            object.__setattr__(self, "classification_query_ids", cls_ids)
            object.__setattr__(self, "extractive_query_ids", ext_ids)

    def __len__(self) -> int:
        return len(self.queries)

    def query(self, query_id: int) -> QuerySpec:
        for q in self.queries:
            if q.query_id == query_id:
                return q
        raise KeyError(f"no query with id {query_id}")

    def extractive_count(self) -> int:
        return len(self.extractive_query_ids)

    def classification_count(self) -> int:
        return len(self.classification_query_ids)


# =============================================================================
# Encoded batch
# =============================================================================

@dataclass
class EncodedBatch:
    """Vectorized encoder output shared by both architectures."""
    text_states: torch.Tensor            # [B, L, H]
    text_mask: torch.BoolTensor          # [B, L]
    text_lengths: torch.LongTensor       # [B]
    query_states: torch.Tensor           # [B, Q, H]
    query_mask: torch.BoolTensor         # [B, Q]
    query_layouts: tuple[QueryLayout, ...]
    classification_states: torch.Tensor | None = None

    def to(self, device) -> EncodedBatch:
        return EncodedBatch(
            text_states=self.text_states.to(device),
            text_mask=self.text_mask.to(device),
            text_lengths=self.text_lengths.to(device),
            query_states=self.query_states.to(device),
            query_mask=self.query_mask.to(device),
            query_layouts=self.query_layouts,
            classification_states=(
                self.classification_states.to(device)
                if self.classification_states is not None else None
            ),
        )


# =============================================================================
# Base model
# =============================================================================

class BaseExtractorModel(PreTrainedModel):
    """Shared base for extractor architectures.

    Provides encoder construction and architecture-aware serialization. It does
    not impose an ``encode()`` contract on the span model; the boundary model
    uses ``encode()`` while the span model retains its legacy path.
    """
    config_class = ExtractorConfig

    @staticmethod
    def _load_encoder(
        model_name: str,
        encoder_config: PretrainedConfig | None = None,
        attn_implementation: str | None = "sdpa",
        use_flashdeberta: bool | None = None,
    ) -> nn.Module:
        """Load a shared optimized encoder with a safe eager fallback."""
        config = encoder_config
        if config is None:
            config = AutoConfig.from_pretrained(
                model_name, trust_remote_code=True
            )

        if use_flashdeberta is None:
            use_flashdeberta = bool(os.environ.get("USE_FLASHDEBERTA"))
        flashdeberta_available = (
            importlib.util.find_spec("flashdeberta") is not None
        )
        if (
            config.__class__.__name__ == "DebertaV2Config"
            and use_flashdeberta
            and flashdeberta_available
        ):
            try:
                from flashdeberta import FlashDebertaV2Model

                logger.info("Using FlashDeBERTa backend")
                if encoder_config is not None:
                    return FlashDebertaV2Model(config).float()
                return FlashDebertaV2Model.from_pretrained(model_name).float()
            except Exception as error:  # noqa: BLE001 - optional backend boundary
                logger.debug(
                    "FlashDeBERTa could not initialize; falling back to the "
                    "standard Transformers encoder (%s)",
                    error,
                )

        # DeBERTaV2 has no SDPA kernel in this Transformers release; trying
        # it always fails and only costs a wasted init attempt plus a noisy
        # warning. Normalize to eager up front (silently).
        if (
            config.__class__.__name__ == "DebertaV2Config"
            and attn_implementation == "sdpa"
        ):
            logger.debug("DebertaV2 does not support sdpa; using eager")
            attn_implementation = "eager"

        def load(implementation: str | None) -> nn.Module:
            kwargs = {"trust_remote_code": True}
            if implementation:
                kwargs["attn_implementation"] = implementation
            if encoder_config is not None:
                # Fast path: weights are overwritten immediately by the
                # checkpoint's state_dict, so skip the expensive random
                # init (~7s for DeBERTa-v3-base) via meta-device construction.
                try:
                    with torch.device("meta"):
                        encoder = AutoModel.from_config(config, **kwargs)
                    return encoder.float().to_empty(device="cpu")
                except Exception:
                    logger.debug(
                        "Meta-device encoder init failed; using standard init",
                        exc_info=True,
                    )
                encoder = AutoModel.from_config(config, **kwargs)
            else:
                encoder = AutoModel.from_pretrained(model_name, **kwargs)
            # Transformers 5 honors a serialized encoder dtype during
            # ``from_config``. GLiNER2 task heads are initialized in FP32, so a
            # half-precision encoder would emit activations that cannot enter
            # those heads. Build the complete model consistently in FP32;
            # callers can still cast it atomically with ``model.half()`` or
            # ``model.to(dtype=...)`` afterwards.
            return encoder.float()

        try:
            return load(attn_implementation)
        except (TypeError, ValueError, ImportError) as error:
            if not attn_implementation or attn_implementation == "eager":
                raise
            logger.debug(
                "Encoder rejected attn_implementation=%r; falling back to "
                "'eager' (%s)",
                attn_implementation,
                error,
            )
            return load("eager")

    def task_module_names(self) -> tuple[str, ...]:
        raise NotImplementedError

    def save_pretrained(self, *args, **kwargs):
        self.config.architecture = getattr(self, "architecture", self.config.architecture)
        self.config.architectures = [type(self).__name__]
        return super().save_pretrained(*args, **kwargs)

    def set_word_splitter(self, word_splitter):
        """Replace the word splitter used at inference and training collation.

        ``word_splitter`` may be a built-in name (``"whitespace"`` or
        ``"char"``) or a callable yielding ``(token, start, end)`` with
        exclusive-end offsets into the original text. The default
        ``"whitespace"`` strategy is the one used to train public checkpoints.

        ``"char"`` is suitable for languages without whitespace-delimited
        words, such as Chinese. Changing a pretrained model's word boundaries
        can affect quality unless training used the same splitter.
        """
        from gliner2.processing.word_splitter import resolve_word_splitter

        processor = getattr(self, "processor", None)
        if processor is None:
            raise AttributeError(
                f"{type(self).__name__} has no processor to attach a word splitter to"
            )
        processor.word_splitter = resolve_word_splitter(word_splitter)
        return self
