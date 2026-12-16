"""VGGT-inspired cross-view attention ViT for multiview encoding.

Alternates between frame-wise self-attention (tokens within each view
attend only to their own view) and global self-attention (tokens across
all views attend to each other), as described in:

    VGGT: Visual Geometry Grounded Transformer (Wang et al., CVPR 2025)
    https://arxiv.org/abs/2503.11651

Input:  (B, V, C, H, W) — batch, views, channels, height, width
Output: (B, V, hidden_size) — one camera-token embedding per view
"""

import torch
from torch import nn

from src.vision_transformer import (
    VisionTransformerConfig,
    ViTPatchEmbedding,
    ViTAttention,
    ViTIntermediate,
    ViTOutput,
)


class CrossViewAttentionBlock(nn.Module):
    """One block of alternating frame-wise and global self-attention.

    ┌─ Frame attention: (B, V, P, C) → (B*V, P, C) → LN → Attn → + → LN → FFN → +
    └─ Global attention: (B, V, P, C) → (B, V*P, C) → LN → Attn → + → LN → FFN → +
    """

    def __init__(self, config: VisionTransformerConfig):
        super().__init__()

        self.frame_attention = ViTAttention(config)
        self.frame_intermediate = ViTIntermediate(config)
        self.frame_output = ViTOutput(config)
        self.frame_ln_before = nn.LayerNorm(
            config.hidden_size, eps=config.layer_norm_eps
        )
        self.frame_ln_after = nn.LayerNorm(
            config.hidden_size, eps=config.layer_norm_eps
        )

        self.global_attention = ViTAttention(config)
        self.global_intermediate = ViTIntermediate(config)
        self.global_output = ViTOutput(config)
        self.global_ln_before = nn.LayerNorm(
            config.hidden_size, eps=config.layer_norm_eps
        )
        self.global_ln_after = nn.LayerNorm(
            config.hidden_size, eps=config.layer_norm_eps
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        B, V, P, C = hidden_states.shape

        tokens = hidden_states.view(B * V, P, C)
        normed = self.frame_ln_before(tokens)
        attn_output = self.frame_attention(normed)
        tokens = attn_output + tokens

        normed = self.frame_ln_after(tokens)
        layer_output = self.frame_intermediate(normed)
        tokens = self.frame_output(layer_output, tokens)

        tokens = tokens.view(B, V, P, C).reshape(B, V * P, C)
        normed = self.global_ln_before(tokens)
        attn_output = self.global_attention(normed)
        tokens = attn_output + tokens

        normed = self.global_ln_after(tokens)
        layer_output = self.global_intermediate(normed)
        tokens = self.global_output(layer_output, tokens)

        return tokens.view(B, V, P, C)


class CrossViewViT(nn.Module):
    """Vision Transformer with alternating frame-wise and global self-attention.

    Token layout per view: [CAM] [patch_0] [patch_1] ... [patch_{N-1}]

    Embeddings:
      - Position embeddings (1, 1, P, C): shared across views
      - View embeddings (1, V, 1, C): one per view, disambiguates views in global attention
      - Camera token (1, 1, 1, C): shared across views

    Args:
        config: ViT size preset.
        num_views: Number of input views (V).
    """

    def __init__(self, config: VisionTransformerConfig, num_views: int):
        super().__init__()
        self.config = config
        self.num_views = num_views

        self.patch_embeddings = ViTPatchEmbedding(config)

        num_patches = self.patch_embeddings.num_patches

        self.cam_token = nn.Parameter(torch.randn(1, 1, 1, config.hidden_size))
        self.position_embeddings = nn.Parameter(
            torch.randn(1, 1, num_patches + 1, config.hidden_size)
        )
        self.view_embeddings = nn.Parameter(
            torch.randn(1, num_views, 1, config.hidden_size)
        )

        self.dropout = nn.Dropout(config.hidden_dropout_prob)

        self.layers = nn.ModuleList(
            [CrossViewAttentionBlock(config) for _ in range(config.num_hidden_layers)]
        )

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
        elif isinstance(module, CrossViewViT):
            nn.init.trunc_normal_(
                module.position_embeddings, mean=0.0, std=self.config.initializer_range
            )
            nn.init.trunc_normal_(
                module.cam_token, mean=0.0, std=self.config.initializer_range
            )
            nn.init.trunc_normal_(
                module.view_embeddings, mean=0.0, std=self.config.initializer_range
            )

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        B, V, C, H, W = pixel_values.shape

        if V != self.num_views:
            raise ValueError(f"Expected {self.num_views} views, got {V}.")

        # pixels = pixel_values.view(B * V, C, H, W)
        pixels = pixel_values.reshape(B * V, C, H, W)
        patch_tokens = self.patch_embeddings(pixels)
        patch_tokens = patch_tokens.view(B, V, -1, self.config.hidden_size)

        cam_tokens = self.cam_token.expand(B, V, -1, -1)
        tokens = torch.cat([cam_tokens, patch_tokens], dim=2)

        tokens = tokens + self.position_embeddings
        tokens = tokens + self.view_embeddings

        tokens = self.dropout(tokens)

        for layer in self.layers:
            tokens = layer(tokens)

        tokens = self.layernorm(tokens)

        cam_tokens = tokens[:, :, 0, :]
        return cam_tokens


def _build_cls_bottleneck_mask(
    num_cls: int, num_views: int, num_patches: int
) -> torch.Tensor:
    """Construct the (N, N) boolean attention mask for CLSBottleneckViT.

    Token order: [CLS_0 ... CLS_{k-1} | view0_patches | ... | view{V-1}_patches]
    with N = k + V * P.

    Rules (True = allowed):
      - CLS tokens attend to every token (full row).
      - Every token attends to every CLS token (full CLS columns).
      - Patch tokens attend to other patches of the same view only
        (block-diagonal across views).
      - Patch tokens never attend to patches of other views.

    Shape: (N, N), dtype bool.
    """
    n = num_cls + num_views * num_patches
    mask = torch.zeros(n, n, dtype=torch.bool)

    # CLS rows and columns: full connectivity.
    mask[:num_cls, :] = True
    mask[:, :num_cls] = True

    # Per-view patch block-diagonal.
    for v in range(num_views):
        start = num_cls + v * num_patches
        end = start + num_patches
        mask[start:end, start:end] = True

    return mask


class CLSBottleneckBlock(nn.Module):
    """Single pre-norm transformer block with an explicit attention mask.

    (B, N, C) -> LN -> Attn(mask) -> + -> LN -> FFN -> +
    """

    def __init__(self, config: VisionTransformerConfig):
        super().__init__()
        self.attention = ViTAttention(config)
        self.intermediate = ViTIntermediate(config)
        self.output = ViTOutput(config)
        self.ln_before = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.ln_after = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

    def forward(
        self, hidden_states: torch.Tensor, attn_mask: torch.Tensor
    ) -> torch.Tensor:
        normed = self.ln_before(hidden_states)
        attn_output = self.attention(normed, attn_mask=attn_mask)
        hidden_states = attn_output + hidden_states

        normed = self.ln_after(hidden_states)
        layer_output = self.intermediate(normed)
        hidden_states = self.output(layer_output, hidden_states)

        return hidden_states


class CLSBottleneckViT(nn.Module):
    """Vision Transformer with a shared CLS-token bottleneck across views.

    Token layout (flat sequence per batch element):
        [CLS_0 ... CLS_{k-1} | view0_patches | view1_patches | ... | view{V-1}_patches]

    A static boolean attention mask enforces:
      - CLS tokens attend to every token (and every token attends to CLS).
      - Patch tokens attend to other patches of the same view only.
      - Patch tokens from different views never attend to each other.

    Cross-view information is therefore aggregated exclusively through the
    shared CLS bottleneck. The CLS token(s) are returned as the final
    embedding: (B, k, hidden_size).

    Args:
        config: ViT size preset.
        num_views: Number of input views (V).
        num_cls_tokens: Number of shared CLS tokens (k). Default 1.
    """

    def __init__(
        self,
        config: VisionTransformerConfig,
        num_views: int,
        num_cls_tokens: int = 1,
    ):
        super().__init__()
        self.config = config
        self.num_views = num_views
        self.num_cls_tokens = num_cls_tokens

        self.patch_embeddings = ViTPatchEmbedding(config)

        num_patches = self.patch_embeddings.num_patches

        self.cls_token = nn.Parameter(
            torch.randn(1, num_cls_tokens, config.hidden_size)
        )
        self.position_embeddings = nn.Parameter(
            torch.randn(1, 1, num_patches, config.hidden_size)
        )
        self.view_embeddings = nn.Parameter(
            torch.randn(1, num_views, 1, config.hidden_size)
        )

        self.dropout = nn.Dropout(config.hidden_dropout_prob)

        self.layers = nn.ModuleList(
            [CLSBottleneckBlock(config) for _ in range(config.num_hidden_layers)]
        )

        self.layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

        # Static mask is deterministic given (k, V, P); rebuild from config.
        # Non-persistent: it is derived from architecture, not learned state.
        mask = _build_cls_bottleneck_mask(num_cls_tokens, num_views, num_patches)
        self.register_buffer("attn_mask", mask, persistent=False)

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
        elif isinstance(module, CLSBottleneckViT):
            nn.init.trunc_normal_(
                module.position_embeddings, mean=0.0, std=self.config.initializer_range
            )
            nn.init.trunc_normal_(
                module.cls_token, mean=0.0, std=self.config.initializer_range
            )
            nn.init.trunc_normal_(
                module.view_embeddings, mean=0.0, std=self.config.initializer_range
            )

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        B, V, C, H, W = pixel_values.shape

        if V != self.num_views:
            raise ValueError(f"Expected {self.num_views} views, got {V}.")

        pixels = pixel_values.reshape(B * V, C, H, W)
        patch_tokens = self.patch_embeddings(pixels)
        patch_tokens = patch_tokens.view(B, V, -1, self.config.hidden_size)

        # Add shared position embeddings (1,1,P,D) and per-view embeddings (1,V,1,D).
        patch_tokens = patch_tokens + self.position_embeddings
        patch_tokens = patch_tokens + self.view_embeddings

        # (B, V, P, D) -> (B, V*P, D)
        patch_tokens = patch_tokens.reshape(B, -1, self.config.hidden_size)

        # Prepend k shared CLS tokens.
        cls_tokens = self.cls_token.expand(B, -1, -1)
        tokens = torch.cat([cls_tokens, patch_tokens], dim=1)

        tokens = self.dropout(tokens)

        for layer in self.layers:
            tokens = layer(tokens, attn_mask=self.attn_mask)

        tokens = self.layernorm(tokens)

        cls_tokens = tokens[:, : self.num_cls_tokens, :]
        return cls_tokens


class CrossViewCameraBlock(nn.Module):
    """Alternating frame-wise and camera-only global self-attention.

    Same parameter structure as ``CrossViewAttentionBlock`` (identical submodule
    names and sizes), but the global stage is restricted to the per-view camera
    tokens: only the V camera tokens run attention + FFN in the global stage,
    while patch tokens pass through untouched. Cross-view information is
    exchanged exclusively through the camera tokens.

    Input/output: (B, V, T, C) where T = 1 + num_patches (cam + patches).
    """

    def __init__(self, config: VisionTransformerConfig):
        super().__init__()

        self.frame_attention = ViTAttention(config)
        self.frame_intermediate = ViTIntermediate(config)
        self.frame_output = ViTOutput(config)
        self.frame_ln_before = nn.LayerNorm(
            config.hidden_size, eps=config.layer_norm_eps
        )
        self.frame_ln_after = nn.LayerNorm(
            config.hidden_size, eps=config.layer_norm_eps
        )

        self.global_attention = ViTAttention(config)
        self.global_intermediate = ViTIntermediate(config)
        self.global_output = ViTOutput(config)
        self.global_ln_before = nn.LayerNorm(
            config.hidden_size, eps=config.layer_norm_eps
        )
        self.global_ln_after = nn.LayerNorm(
            config.hidden_size, eps=config.layer_norm_eps
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        B, V, T, C = hidden_states.shape

        # --- Frame stage: within-view self-attention over all T tokens. ---
        tokens = hidden_states.view(B * V, T, C)
        normed = self.frame_ln_before(tokens)
        attn_output = self.frame_attention(normed)
        tokens = attn_output + tokens

        normed = self.frame_ln_after(tokens)
        layer_output = self.frame_intermediate(normed)
        tokens = self.frame_output(layer_output, tokens)

        # --- Global stage: camera-token-only cross-view exchange. ---
        tokens = tokens.view(B, V, T, C)
        cam = tokens[:, :, 0, :]  # (B, V, C)
        patches = tokens[:, :, 1:, :]  # (B, V, T-1, C) — untouched in global stage

        normed = self.global_ln_before(cam)
        attn_output = self.global_attention(normed)  # attention over V cam tokens
        cam = attn_output + cam

        normed = self.global_ln_after(cam)
        layer_output = self.global_intermediate(normed)
        cam = self.global_output(layer_output, cam)

        # Reassemble: updated cam token + untouched patches.
        tokens = torch.cat([cam.unsqueeze(2), patches], dim=2)
        return tokens


class CrossViewCameraViT(nn.Module):
    """Alternating frame/global ViT with camera-token-only global attention.

    A drop-in variant of ``CrossViewViT``: identical embeddings, token layout
    [CAM][patch_0]...[patch_{N-1}] per view, and output (B, V, hidden_size).
    The only difference is that the global attention stage of every block
    operates on the V camera tokens alone (cam<->cam cross-view exchange);
    patch tokens never attend across views. Cross-view information flows
    through the camera tokens, which mix back into patches during the next
    frame-wise stage.

    Global-stage cost is O(V^2) on V tokens instead of O((V*(1+P))^2) on
    V*(1+P) tokens, with no attention mask required (plain SDPA).

    Embeddings:
      - Position embeddings (1, 1, P+1, C): shared across views, covers cam+patches
      - View embeddings (1, V, 1, C): one per view, disambiguates camera tokens
      - Camera token (1, 1, 1, C): shared across views

    Args:
        config: ViT size preset.
        num_views: Number of input views (V).
    """

    def __init__(self, config: VisionTransformerConfig, num_views: int):
        super().__init__()
        self.config = config
        self.num_views = num_views

        self.patch_embeddings = ViTPatchEmbedding(config)

        num_patches = self.patch_embeddings.num_patches

        self.cam_token = nn.Parameter(torch.randn(1, 1, 1, config.hidden_size))
        self.position_embeddings = nn.Parameter(
            torch.randn(1, 1, num_patches + 1, config.hidden_size)
        )
        self.view_embeddings = nn.Parameter(
            torch.randn(1, num_views, 1, config.hidden_size)
        )

        self.dropout = nn.Dropout(config.hidden_dropout_prob)

        self.layers = nn.ModuleList(
            [CrossViewCameraBlock(config) for _ in range(config.num_hidden_layers)]
        )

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
        elif isinstance(module, CrossViewCameraViT):
            nn.init.trunc_normal_(
                module.position_embeddings, mean=0.0, std=self.config.initializer_range
            )
            nn.init.trunc_normal_(
                module.cam_token, mean=0.0, std=self.config.initializer_range
            )
            nn.init.trunc_normal_(
                module.view_embeddings, mean=0.0, std=self.config.initializer_range
            )

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        B, V, C, H, W = pixel_values.shape

        if V != self.num_views:
            raise ValueError(f"Expected {self.num_views} views, got {V}.")

        pixels = pixel_values.reshape(B * V, C, H, W)
        patch_tokens = self.patch_embeddings(pixels)
        patch_tokens = patch_tokens.view(B, V, -1, self.config.hidden_size)

        cam_tokens = self.cam_token.expand(B, V, -1, -1)
        tokens = torch.cat([cam_tokens, patch_tokens], dim=2)

        tokens = tokens + self.position_embeddings
        tokens = tokens + self.view_embeddings

        tokens = self.dropout(tokens)

        for layer in self.layers:
            tokens = layer(tokens)

        tokens = self.layernorm(tokens)

        cam_tokens = tokens[:, :, 0, :]
        return cam_tokens
