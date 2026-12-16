"""Reference Vision Transformer (ViT) implementation.

A faithful reproduction of the HuggingFace ViTModel architecture.
Written for easy modification for multiview and other custom extensions.
"""

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


# ════════════════════════════════════════════════════════════════════════════
# Config
# ════════════════════════════════════════════════════════════════════════════

_SIZE_CONFIGS: dict[str, dict[str, Any]] = {
    "tiny": {"hidden_size": 192, "num_hidden_layers": 12, "num_attention_heads": 3},
    "small": {"hidden_size": 384, "num_hidden_layers": 12, "num_attention_heads": 6},
    "base": {"hidden_size": 768, "num_hidden_layers": 12, "num_attention_heads": 12},
    "large": {"hidden_size": 1024, "num_hidden_layers": 24, "num_attention_heads": 16},
    "huge": {"hidden_size": 1280, "num_hidden_layers": 32, "num_attention_heads": 16},
}


class VisionTransformerConfig:
    """Lightweight config matching the HF ViTConfig interface."""

    def __init__(
        self,
        hidden_size: int = 768,
        num_hidden_layers: int = 12,
        num_attention_heads: int = 12,
        intermediate_size: int = 3072,
        hidden_act: str = "gelu",
        hidden_dropout_prob: float = 0.0,
        attention_probs_dropout_prob: float = 0.0,
        layer_norm_eps: float = 1e-12,
        image_size: int = 224,
        patch_size: int = 14,
        num_channels: int = 3,
        qkv_bias: bool = True,
        initializer_range: float = 0.02,
        interpolate_pos_encoding: bool = False,
    ):
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.intermediate_size = intermediate_size
        self.hidden_act = hidden_act
        self.hidden_dropout_prob = hidden_dropout_prob
        self.attention_probs_dropout_prob = attention_probs_dropout_prob
        self.layer_norm_eps = layer_norm_eps
        self.image_size = image_size
        self.patch_size = patch_size
        self.num_channels = num_channels
        self.qkv_bias = qkv_bias
        self.initializer_range = initializer_range
        self.interpolate_pos_encoding = interpolate_pos_encoding

    @classmethod
    def from_size(
        cls, size: str, *, patch_size: int = 14, image_size: int = 224, **overrides: Any
    ) -> "VisionTransformerConfig":
        """Create config from a named size preset.

        Args:
            size: One of 'tiny', 'small', 'base', 'large', 'huge'.
            patch_size: Patch size.
            image_size: Input image size.
            **overrides: Any additional config overrides.
        """
        if size not in _SIZE_CONFIGS:
            raise ValueError(
                f"Invalid size '{size}'. Choose from {list(_SIZE_CONFIGS.keys())}"
            )
        params = dict(_SIZE_CONFIGS[size])
        params["intermediate_size"] = params["hidden_size"] * 4
        params["patch_size"] = patch_size
        params["image_size"] = image_size
        params.update(overrides)
        return cls(**params)


# ════════════════════════════════════════════════════════════════════════════
# Output types
# ════════════════════════════════════════════════════════════════════════════


@dataclass
class BaseModelOutput:
    last_hidden_state: torch.Tensor


@dataclass
class BaseModelOutputWithPooling:
    last_hidden_state: torch.Tensor
    pooler_output: torch.Tensor | None = None


# ════════════════════════════════════════════════════════════════════════════
# Activation helpers
# ════════════════════════════════════════════════════════════════════════════

_ACTIVATIONS: dict[str, type[nn.Module]] = {
    "gelu": nn.GELU,
    "relu": nn.ReLU,
    "silu": nn.SiLU,
    "tanh": nn.Tanh,
}


def _get_act_fn(act_name: str) -> nn.Module:
    if act_name not in _ACTIVATIONS:
        raise ValueError(
            f"Unknown activation: {act_name}. Available: {list(_ACTIVATIONS.keys())}"
        )
    return _ACTIVATIONS[act_name]()


# ════════════════════════════════════════════════════════════════════════════
# ViT Components
# ════════════════════════════════════════════════════════════════════════════


class ViTPatchEmbedding(nn.Module):
    """Split image into patches and embed via Conv2d.

    (B, C, H, W) -> (B, num_patches, hidden_size)
    """

    def __init__(self, config: VisionTransformerConfig):
        super().__init__()
        image_size = config.image_size
        patch_size = config.patch_size
        if isinstance(image_size, int):
            image_size = (image_size, image_size)
        if isinstance(patch_size, int):
            patch_size = (patch_size, patch_size)

        self.image_size = image_size
        self.patch_size = patch_size
        self.num_channels = config.num_channels
        self.num_patches = (image_size[0] // patch_size[0]) * (
            image_size[1] // patch_size[1]
        )

        self.projection = nn.Conv2d(
            config.num_channels,
            config.hidden_size,
            kernel_size=patch_size,
            stride=patch_size,
        )

    def forward(
        self, pixel_values: torch.Tensor, interpolate_pos_encoding: bool = False
    ) -> torch.Tensor:
        batch_size, num_channels, height, width = pixel_values.shape
        if num_channels != self.num_channels:
            raise ValueError(
                f"Expected {self.num_channels} channels, got {num_channels}."
            )
        if not interpolate_pos_encoding:
            if height != self.image_size[0] or width != self.image_size[1]:
                raise ValueError(
                    f"Input image size ({height}*{width}) doesn't match model "
                    f"({self.image_size[0]}*{self.image_size[1]})."
                )
        embeddings = self.projection(pixel_values).flatten(2).transpose(1, 2)
        return embeddings


class ViTEmbeddings(nn.Module):
    """CLS token + patch embeddings + position embeddings."""

    def __init__(self, config: VisionTransformerConfig):
        super().__init__()
        self.cls_token = nn.Parameter(torch.randn(1, 1, config.hidden_size))
        self.patch_embeddings = ViTPatchEmbedding(config)
        num_patches = self.patch_embeddings.num_patches
        self.position_embeddings = nn.Parameter(
            torch.randn(1, num_patches + 1, config.hidden_size)
        )
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.patch_size = config.patch_size
        self.config = config

    def interpolate_pos_encoding(
        self, embeddings: torch.Tensor, height: int, width: int
    ) -> torch.Tensor:
        num_patches = embeddings.shape[1] - 1
        num_positions = self.position_embeddings.shape[1] - 1

        if num_patches == num_positions and height == width:
            return self.position_embeddings

        class_pos_embed = self.position_embeddings[:, :1]
        patch_pos_embed = self.position_embeddings[:, 1:]

        dim = embeddings.shape[-1]

        new_height = height // self.patch_size
        new_width = width // self.patch_size

        sqrt_num_positions = int(num_positions**0.5)
        patch_pos_embed = patch_pos_embed.reshape(
            1, sqrt_num_positions, sqrt_num_positions, dim
        )
        patch_pos_embed = patch_pos_embed.permute(0, 3, 1, 2)

        patch_pos_embed = nn.functional.interpolate(
            patch_pos_embed,
            size=(new_height, new_width),
            mode="bicubic",
            align_corners=False,
        )

        patch_pos_embed = patch_pos_embed.permute(0, 2, 3, 1).view(1, -1, dim)

        return torch.cat((class_pos_embed, patch_pos_embed), dim=1)

    def forward(
        self,
        pixel_values: torch.Tensor,
        interpolate_pos_encoding: bool = False,
    ) -> torch.Tensor:
        batch_size, _, height, width = pixel_values.shape
        embeddings = self.patch_embeddings(
            pixel_values, interpolate_pos_encoding=interpolate_pos_encoding
        )

        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        embeddings = torch.cat((cls_tokens, embeddings), dim=1)

        if interpolate_pos_encoding:
            embeddings = embeddings + self.interpolate_pos_encoding(
                embeddings, height, width
            )
        else:
            embeddings = embeddings + self.position_embeddings

        embeddings = self.dropout(embeddings)
        return embeddings


class ViTSelfAttention(nn.Module):
    """Multi-head self-attention with Q/K/V projections."""

    def __init__(self, config: VisionTransformerConfig):
        super().__init__()
        if config.hidden_size % config.num_attention_heads != 0:
            raise ValueError(
                f"The hidden size {config.hidden_size} is not a multiple of "
                f"the number of attention heads {config.num_attention_heads}."
            )

        self.num_attention_heads = config.num_attention_heads
        self.attention_head_size = config.hidden_size // config.num_attention_heads
        self.all_head_size = self.num_attention_heads * self.attention_head_size
        self.scaling = self.attention_head_size**-0.5
        self.dropout_prob = config.attention_probs_dropout_prob

        self.query = nn.Linear(
            config.hidden_size, self.all_head_size, bias=config.qkv_bias
        )
        self.key = nn.Linear(
            config.hidden_size, self.all_head_size, bias=config.qkv_bias
        )
        self.value = nn.Linear(
            config.hidden_size, self.all_head_size, bias=config.qkv_bias
        )

    def forward(
        self, hidden_states: torch.Tensor, attn_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        batch_size = hidden_states.shape[0]
        new_shape = batch_size, -1, self.num_attention_heads, self.attention_head_size

        query = self.query(hidden_states).view(*new_shape).transpose(1, 2)
        key = self.key(hidden_states).view(*new_shape).transpose(1, 2)
        value = self.value(hidden_states).view(*new_shape).transpose(1, 2)

        attn_output = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attn_mask,
            dropout_p=self.dropout_prob if self.training else 0.0,
            is_causal=False,
        )

        attn_output = attn_output.transpose(1, 2).contiguous()

        new_shape = attn_output.size()[:-2] + (self.all_head_size,)
        attn_output = attn_output.view(new_shape)

        return attn_output


class ViTSelfOutput(nn.Module):
    """Output projection for self-attention. Residual added in ViTLayer."""

    def __init__(self, config: VisionTransformerConfig):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.dense(hidden_states)
        hidden_states = self.dropout(hidden_states)
        return hidden_states


class ViTAttention(nn.Module):
    """Self-attention block: attention + output projection."""

    def __init__(self, config: VisionTransformerConfig):
        super().__init__()
        self.attention = ViTSelfAttention(config)
        self.output = ViTSelfOutput(config)

    def forward(
        self, hidden_states: torch.Tensor, attn_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        self_attn_output = self.attention(hidden_states, attn_mask=attn_mask)
        output = self.output(self_attn_output)
        return output


class ViTIntermediate(nn.Module):
    """FFN intermediate (expand) layer."""

    def __init__(self, config: VisionTransformerConfig):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.intermediate_size)
        self.intermediate_act_fn = _get_act_fn(config.hidden_act)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.dense(hidden_states)
        hidden_states = self.intermediate_act_fn(hidden_states)
        return hidden_states


class ViTOutput(nn.Module):
    """FFN output (contract) layer with residual."""

    def __init__(self, config: VisionTransformerConfig):
        super().__init__()
        self.dense = nn.Linear(config.intermediate_size, config.hidden_size)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(
        self, hidden_states: torch.Tensor, input_tensor: torch.Tensor
    ) -> torch.Tensor:
        hidden_states = self.dense(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = hidden_states + input_tensor
        return hidden_states


class ViTLayer(nn.Module):
    """Single ViT transformer block (pre-norm).

    Layernorm -> Attention -> residual -> Layernorm -> FFN -> residual
    """

    def __init__(self, config: VisionTransformerConfig):
        super().__init__()
        self.attention = ViTAttention(config)
        self.intermediate = ViTIntermediate(config)
        self.output = ViTOutput(config)
        self.layernorm_before = nn.LayerNorm(
            config.hidden_size, eps=config.layer_norm_eps
        )
        self.layernorm_after = nn.LayerNorm(
            config.hidden_size, eps=config.layer_norm_eps
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        normed = self.layernorm_before(hidden_states)
        attention_output = self.attention(normed)
        hidden_states = attention_output + hidden_states

        normed = self.layernorm_after(hidden_states)
        layer_output = self.intermediate(normed)
        layer_output = self.output(layer_output, hidden_states)

        return layer_output


class ViTEncoder(nn.Module):
    """Stack of ViTLayer blocks."""

    def __init__(self, config: VisionTransformerConfig):
        super().__init__()
        self.layer = nn.ModuleList(
            [ViTLayer(config) for _ in range(config.num_hidden_layers)]
        )

    def forward(self, hidden_states: torch.Tensor) -> BaseModelOutput:
        for layer_module in self.layer:
            hidden_states = layer_module(hidden_states)
        return BaseModelOutput(last_hidden_state=hidden_states)


# ════════════════════════════════════════════════════════════════════════════
# Full ViT Model
# ════════════════════════════════════════════════════════════════════════════


class ViTModel(nn.Module):
    """Vision Transformer model matching the HuggingFace ViTModel interface.

    Args:
        config: Model configuration.
        add_pooling_layer: Whether to add a pooling layer (unused, kept for API compat).

    Forward:
        pixel_values: (B, C, H, W) input images.
        interpolate_pos_encoding: Interpolate position embeddings for dynamic sizes.

    Returns:
        BaseModelOutputWithPooling with `last_hidden_state` (B, N+1, hidden_size)
        and `pooler_output` (always None).
    """

    def __init__(
        self, config: VisionTransformerConfig, add_pooling_layer: bool = False
    ):
        super().__init__()
        self.config = config

        self.embeddings = ViTEmbeddings(config)
        self.encoder = ViTEncoder(config)
        self.layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module):
        if isinstance(module, nn.Linear | nn.Conv2d):
            nn.init.trunc_normal_(
                module.weight, mean=0.0, std=self.config.initializer_range
            )
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.zeros_(module.bias)
            nn.init.ones_(module.weight)
        elif isinstance(module, ViTEmbeddings):
            nn.init.trunc_normal_(
                module.position_embeddings, mean=0.0, std=self.config.initializer_range
            )
            nn.init.trunc_normal_(
                module.cls_token, mean=0.0, std=self.config.initializer_range
            )

    def forward(
        self,
        pixel_values: torch.Tensor,
        interpolate_pos_encoding: bool | None = None,
    ) -> BaseModelOutputWithPooling:
        if pixel_values is None:
            raise ValueError("pixel_values must be provided")

        if interpolate_pos_encoding is None:
            interpolate_pos_encoding = self.config.interpolate_pos_encoding

        expected_dtype = self.embeddings.patch_embeddings.projection.weight.dtype
        if pixel_values.dtype != expected_dtype:
            pixel_values = pixel_values.to(expected_dtype)

        embedding_output = self.embeddings(
            pixel_values, interpolate_pos_encoding=interpolate_pos_encoding
        )

        encoder_outputs = self.encoder(embedding_output)
        sequence_output = encoder_outputs.last_hidden_state
        sequence_output = self.layernorm(sequence_output)

        return BaseModelOutputWithPooling(
            last_hidden_state=sequence_output, pooler_output=None
        )
