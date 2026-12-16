from typing import Any, cast

import torch
from torch import nn
import torch.nn.functional as F
from einops import rearrange


def modulate(x, shift, scale):
    """AdaLN-zero modulation"""
    return x * (1 + scale) + shift


class SIGReg(torch.nn.Module):
    """Sketch Isotropic Gaussian Regularizer (single-GPU!)"""

    def __init__(self, knots=17, num_proj=1024):
        super().__init__()
        self.num_proj = num_proj
        t = torch.linspace(0, 3, knots, dtype=torch.float32)
        dt = 3 / (knots - 1)
        weights = torch.full((knots,), 2 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt
        window = torch.exp(-t.square() / 2.0)
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", weights * window)

    def forward(self, proj: torch.Tensor, return_stats: bool = False):
        """
        proj: (T, B, D)
        """
        # sample random projections
        A = torch.randn(proj.size(-1), self.num_proj, device=proj.device)
        A = A.div_(A.norm(p=2, dim=0))
        # compute the epps-pulley statistic
        x_t = (proj @ A).unsqueeze(-1) * self.t
        cos_mean = x_t.cos().mean(-3)  # (T, num_proj, knots)
        sin_mean = x_t.sin().mean(-3)  # (T, num_proj, knots)
        err = (cos_mean - self.phi).square() + sin_mean.square()
        statistic = (err @ self.weights) * proj.size(-2)
        loss = statistic.mean()

        if return_stats:
            with torch.no_grad():
                per_knot_err = err.detach().mean(dim=(0, 1))  # (knots,)
                stats = {
                    "cf_error_max": per_knot_err.max(),
                    "cf_error_mean": per_knot_err.mean(),
                    "sin_error": sin_mean.detach().abs().mean(),
                }
            return loss, stats
        return loss


class FeedForward(nn.Module):
    """FeedForward network used in Transformers"""

    def __init__(self, dim, hidden_dim, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Attention(nn.Module):
    """Scaled dot-product attention with causal masking"""

    def __init__(self, dim, heads=8, dim_head=64, dropout=0.0):
        super().__init__()
        inner_dim = dim_head * heads
        project_out = not (heads == 1 and dim_head == dim)
        self.heads = heads
        self.scale = dim_head**-0.5
        self.dropout = dropout
        self.norm = nn.LayerNorm(dim)
        self.attend = nn.Softmax(dim=-1)
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = (
            nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout))
            if project_out
            else nn.Identity()
        )

    def forward(self, x, causal=True):
        """
        x : (B, T, D)
        """
        x = self.norm(x)
        drop = self.dropout if self.training else 0.0
        qkv = self.to_qkv(x).chunk(3, dim=-1)  # q, k, v: (B, heads, T, dim_head)
        q, k, v = (rearrange(t, "b t (h d) -> b h t d", h=self.heads) for t in qkv)
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=drop, is_causal=causal)
        out = rearrange(out, "b h t d -> b t (h d)")
        return self.to_out(out)


class ConditionalBlock(nn.Module):
    """Transformer block with AdaLN-zero conditioning"""

    def __init__(self, dim, heads, dim_head, mlp_dim, dropout=0.0):
        super().__init__()

        self.attn = Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout)
        self.mlp = FeedForward(dim, mlp_dim, dropout=dropout)
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(dim, 6 * dim, bias=True)
        )

        last_linear = cast(nn.Linear, self.adaLN_modulation[-1])
        nn.init.constant_(last_linear.weight, 0)
        nn.init.constant_(last_linear.bias, 0)

    def forward(self, x, c):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(c).chunk(6, dim=-1)
        )
        x = x + gate_msa * self.attn(modulate(self.norm1(x), shift_msa, scale_msa))
        x = x + gate_mlp * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


class Block(nn.Module):
    """Standard Transformer block"""

    def __init__(self, dim, heads, dim_head, mlp_dim, dropout=0.0):
        super().__init__()

        self.attn = Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout)
        self.mlp = FeedForward(dim, mlp_dim, dropout=dropout)
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class Transformer(nn.Module):
    """Standard Transformer with support for AdaLN-zero blocks"""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        depth: int,
        heads: int,
        dim_head: int,
        mlp_dim: int,
        dropout: float = 0.0,
        block_class: type[Block] | type[ConditionalBlock] = Block,
    ):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.layers = nn.ModuleList([])

        self.input_proj = (
            nn.Linear(input_dim, hidden_dim)
            if input_dim != hidden_dim
            else nn.Identity()
        )

        self.cond_proj = (
            nn.Linear(input_dim, hidden_dim)
            if input_dim != hidden_dim
            else nn.Identity()
        )

        self.output_proj = (
            nn.Linear(hidden_dim, output_dim)
            if hidden_dim != output_dim
            else nn.Identity()
        )

        for _ in range(depth):
            self.layers.append(
                block_class(hidden_dim, heads, dim_head, mlp_dim, dropout)
            )

    def forward(self, x, c=None):

        if hasattr(self, "input_proj"):
            x = self.input_proj(x)

        if c is not None and hasattr(self, "cond_proj"):
            c = self.cond_proj(c)

        for block in self.layers:
            x = block(x) if isinstance(block, Block) else block(x, c)
        x = self.norm(x)

        if hasattr(self, "output_proj"):
            x = self.output_proj(x)
        return x


class Embedder(nn.Module):
    def __init__(
        self,
        input_dim=10,
        smoothed_dim=10,
        emb_dim=10,
        mlp_scale=4,
    ):
        super().__init__()
        self.patch_embed = nn.Conv1d(input_dim, smoothed_dim, kernel_size=1, stride=1)
        self.embed = nn.Sequential(
            nn.Linear(smoothed_dim, mlp_scale * emb_dim),
            nn.SiLU(),
            nn.Linear(mlp_scale * emb_dim, emb_dim),
        )

    def forward(self, x):
        """
        x: (*B, T, D)
        """
        x = x.float()
        shape = x.shape
        x = x.view(-1, shape[-2], shape[-1])
        x = x.permute(0, 2, 1)
        x = self.patch_embed(x)
        x = x.permute(0, 2, 1)
        x = self.embed(x)
        return x.view(*shape[:-1], -1)


class MLP(nn.Module):
    """Simple MLP with optional normalization and activation"""

    def __init__(
        self,
        input_dim,
        hidden_dim,
        output_dim=None,
        norm_fn=nn.LayerNorm,
        act_fn=nn.GELU,
    ):
        super().__init__()
        norm_fn = norm_fn(hidden_dim) if norm_fn is not None else nn.Identity()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            norm_fn,
            act_fn(),
            nn.Linear(hidden_dim, output_dim or input_dim),
        )

    def forward(self, x):
        """
        x: (B*T, D)
        """
        return self.net(x)


from src.vision_transformer import VisionTransformerConfig
from src.multiview_encoder import (
    CrossViewViT,
    CLSBottleneckViT,
    CrossViewCameraViT,
)


class Encoder(nn.Module):
    """Multiview encoder (..., V, C, H, W) -> (..., D)
    V - Number of views
    C - Number of channels (3)
    H - Image height
    W - Image width
    D - embedding dim

    Encoder type is selected by `cfg.wm.encoder.type`:
      - `cross_view` (default): VGGT-inspired alternating frame-wise / global
        self-attention. Camera tokens from all V views are concatenated and
        projected to embed_dim.
      - `cls_bottleneck`: shared CLS-token bottleneck. A single (or k) CLS
        token(s) aggregate information across views through a masked attention
        pattern. The CLS token(s) are projected to embed_dim.
      - `cross_view_camera`: alternating frame-wise / global self-attention
        where the global stage is restricted to the V per-view camera tokens
        (cam<->cam cross-view exchange); patch tokens never attend across
        views. Output is (B, V, hidden_size), projected to embed_dim.
    """

    def __init__(self, cfg, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)

        num_views: int = cfg.wm.num_views

        overrides: dict[str, Any] = {}
        if cfg.wm.encoder.get("num_layers") is not None:
            overrides["num_hidden_layers"] = cfg.wm.encoder.num_layers

        vit_config = VisionTransformerConfig.from_size(
            cfg.encoder_scale,
            patch_size=cfg.patch_size,
            image_size=cfg.img_size,
            **overrides,
        )

        encoder_type = cfg.wm.encoder.get("type", "cross_view")
        if encoder_type == "cross_view":
            self.vit = CrossViewViT(vit_config, num_views)
            num_output_tokens = num_views
        elif encoder_type == "cls_bottleneck":
            num_cls_tokens: int = cfg.wm.encoder.get("num_cls_tokens", 1)
            self.vit = CLSBottleneckViT(
                vit_config, num_views, num_cls_tokens=num_cls_tokens
            )
            num_output_tokens = num_cls_tokens
        elif encoder_type == "cross_view_camera":
            self.vit = CrossViewCameraViT(vit_config, num_views)
            num_output_tokens = num_views
        else:
            raise ValueError(
                f"Unknown wm.encoder.type '{encoder_type}'. "
                "Expected 'cross_view', 'cls_bottleneck', or 'cross_view_camera'."
            )

        self.projector = MLP(
            input_dim=num_output_tokens * self.vit.config.hidden_size,
            output_dim=cfg.wm.embed_dim,
            hidden_dim=cfg.wm.encoder.hidden_projector_dim,
            norm_fn=torch.nn.LayerNorm,
        )

    def forward(self, x: torch.Tensor, interpolate_pos_encoding=True):
        cam_tokens = self.vit(x)

        B, V, C = cam_tokens.shape
        cam_concat = cam_tokens.reshape(B, V * C)
        emb = self.projector(cam_concat)

        return emb


class ARPredictor(nn.Module):
    """Autoregressive predictor for next-step embedding prediction."""

    def __init__(
        self,
        *,
        num_frames,
        depth,
        heads,
        mlp_dim,
        input_dim,
        hidden_dim,
        output_dim=None,
        dim_head=64,
        dropout=0.0,
        emb_dropout=0.0,
    ):
        super().__init__()
        self.pos_embedding = nn.Parameter(torch.randn(1, num_frames, input_dim))
        self.dropout = nn.Dropout(emb_dropout)
        self.transformer = Transformer(
            input_dim,
            hidden_dim,
            output_dim or input_dim,
            depth,
            heads,
            dim_head,
            mlp_dim,
            dropout,
            block_class=ConditionalBlock,
        )

    def forward(self, x, c):
        """
        x: (B, T, d)
        c: (B, T, act_dim)
        """
        T = x.size(1)
        x = x + self.pos_embedding[:, :T]
        x = self.dropout(x)
        x = self.transformer(x, c)
        return x


class LeWMDecoder(nn.Module):
    def __init__(
        self,
        embed_dim=192,
        hidden_dim=192,
        img_size=224,
        patch_size=16,
        out_chans=3,
        num_layers=4,
        num_heads=6,
    ):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        self.grid_size = img_size // patch_size

        # 1. Learnable query tokens for each patch (196 tokens)
        self.query_tokens = nn.Parameter(torch.zeros(1, self.num_patches, hidden_dim))
        # Initialized with a small variance (standard for learnable embeddings)
        nn.init.normal_(self.query_tokens, std=0.02)

        # 2. Projection for the [CLS] embedding
        self.embed_proj = nn.Linear(embed_dim, hidden_dim)

        # 3. Cross-attention Transformer Decoder layers
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)

        # 4. Output projection to patch pixels (16 x 16 x 3 = 768)
        self.head = nn.Linear(hidden_dim, patch_size * patch_size * out_chans)

    def forward(self, x):
        """
        x: [CLS] embedding from the encoder, shape (B, embed_dim)
        """
        B = x.shape[0]

        # Project [CLS] token and add a sequence dimension
        # Resulting shape: (B, 1, hidden_dim) - Used as Key and Value
        memory = self.embed_proj(x).unsqueeze(1)

        # Expand the learnable query tokens for the batch
        # Resulting shape: (B, 196, hidden_dim) - Used as Queries
        tgt = self.query_tokens.expand(B, -1, -1)

        # Pass through the Transformer Decoder (queries attend to the [CLS] token)
        out = self.decoder(tgt, memory)

        # Project embeddings to raw pixel patches
        # Resulting shape: (B, 196, 768)
        out = self.head(out)

        # Rearrange the flat patches back into a 2D image using einops
        # Resulting shape: (B, 3, 224, 224)
        img = rearrange(
            out,
            "b (h w) (p1 p2 c) -> b c (h p1) (w p2)",
            h=self.grid_size,
            w=self.grid_size,
            p1=self.patch_size,
            p2=self.patch_size,
            c=3,
        )
        return img
