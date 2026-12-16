import torch
from omegaconf import OmegaConf

from src.module import (
    ARPredictor,
    Embedder,
    MLP,
    LeWMDecoder,
    Encoder,
    Block,
    ConditionalBlock,
    Transformer,
)
from src.multiview_encoder import (
    CLSBottleneckBlock,
    CLSBottleneckViT,
    CrossViewCameraBlock,
    CrossViewCameraViT,
    CrossViewViT,
    _build_cls_bottleneck_mask,
)
from src.vision_transformer import VisionTransformerConfig


def test_mlp():
    batch_size = 4
    input_dim = 16
    hidden_dim = 32
    output_dim = 8
    mlp = MLP(input_dim, hidden_dim, output_dim)

    x = torch.randn(batch_size, input_dim)
    out = mlp(x)
    assert out.shape == (batch_size, output_dim)


def test_embedder():
    batch_size = 2
    seq_len = 5
    input_dim = 10
    emb_dim = 16
    embedder = Embedder(input_dim=input_dim, emb_dim=emb_dim)

    x = torch.randn(batch_size, seq_len, input_dim)
    out = embedder(x)
    assert out.shape == (batch_size, seq_len, emb_dim)


def test_block():
    batch_size = 2
    seq_len = 4
    dim = 64
    block = Block(dim, heads=4, dim_head=16, mlp_dim=128)

    x = torch.randn(batch_size, seq_len, dim)
    out = block(x)
    assert out.shape == (batch_size, seq_len, dim)


def test_conditional_block():
    batch_size = 2
    seq_len = 4
    dim = 64
    block = ConditionalBlock(dim, heads=4, dim_head=16, mlp_dim=128)

    x = torch.randn(batch_size, seq_len, dim)
    c = torch.randn(batch_size, seq_len, dim)
    out = block(x, c)
    assert out.shape == (batch_size, seq_len, dim)


def test_transformer(mock_cfg):
    batch_size = 2
    seq_len = 4
    dim = 192
    # Test standard Transformer
    transformer = Transformer(
        input_dim=dim,
        hidden_dim=dim,
        output_dim=dim,
        depth=1,
        heads=4,
        dim_head=48,
        mlp_dim=256,
        block_class=Block,
    )
    x = torch.randn(batch_size, seq_len, dim)
    out = transformer(x)
    assert out.shape == (batch_size, seq_len, dim)


def test_ar_predictor(mock_cfg):
    batch_size = 2
    seq_len = mock_cfg.wm.history_size
    dim = mock_cfg.wm.embed_dim
    act_dim = dim  # c is projected to dim

    predictor = ARPredictor(
        num_frames=seq_len,
        depth=1,
        heads=4,
        mlp_dim=128,
        input_dim=dim,
        hidden_dim=dim,
        dim_head=32,
    )

    x = torch.randn(batch_size, seq_len, dim)
    c = torch.randn(batch_size, seq_len, act_dim)
    out = predictor(x, c)
    assert out.shape == (batch_size, seq_len, dim)


def test_encoder_single_view(mock_cfg):
    batch_size = 2
    x = torch.randn(batch_size, 1, 3, mock_cfg.img_size, mock_cfg.img_size)
    encoder = Encoder(mock_cfg)

    out = encoder(x)
    assert out.shape == (batch_size, mock_cfg.wm.embed_dim)


def test_encoder_multi_view(mock_cfg_multi_view):
    batch_size = 2
    V = mock_cfg_multi_view.wm.num_views
    x = torch.randn(
        batch_size, V, 3, mock_cfg_multi_view.img_size, mock_cfg_multi_view.img_size
    )
    encoder = Encoder(mock_cfg_multi_view)

    out = encoder(x)
    assert out.shape == (batch_size, mock_cfg_multi_view.wm.embed_dim)


def test_decoder(mock_cfg):
    batch_size = 2
    dim = mock_cfg.wm.embed_dim
    decoder = LeWMDecoder(
        embed_dim=dim,
        hidden_dim=dim,
        img_size=mock_cfg.img_size,
        patch_size=mock_cfg.patch_size,
    )

    x = torch.randn(batch_size, dim)
    out = decoder(x)
    assert out.shape == (batch_size, 3, mock_cfg.img_size, mock_cfg.img_size)


def test_cls_bottleneck_mask_structure():
    k, V, P = 2, 3, 4
    mask = _build_cls_bottleneck_mask(k, V, P)
    n = k + V * P
    assert mask.shape == (n, n)
    assert mask.dtype == torch.bool

    # CLS rows and columns are fully connected.
    assert mask[:k, :].all()
    assert mask[:, :k].all()

    # Within each view, patches attend to each other (block-diagonal).
    for v in range(V):
        start = k + v * P
        end = start + P
        assert mask[start:end, start:end].all()

    # Cross-view patch blocks are entirely masked out.
    for v1 in range(V):
        for v2 in range(V):
            if v1 == v2:
                continue
            s1 = k + v1 * P
            e1 = s1 + P
            s2 = k + v2 * P
            e2 = s2 + P
            assert not mask[s1:e1, s2:e2].any()


def test_cls_bottleneck_block_cross_view_independence():
    """A patch in view 0 must not change when view 1 patches are perturbed."""
    cfg = VisionTransformerConfig.from_size(
        "tiny", patch_size=16, image_size=32, num_hidden_layers=1
    )
    k, V, P = 1, 2, 4
    block = CLSBottleneckBlock(cfg)
    block.eval()
    mask = _build_cls_bottleneck_mask(k, V, P)

    B, C = 1, cfg.hidden_size
    x1 = torch.randn(B, k + V * P, C)
    x2 = x1.clone()
    # Perturb only view-1 patches (offset k + P .. k + 2P).
    x2[:, k + P : k + 2 * P] = torch.randn(B, P, C)

    with torch.no_grad():
        out1 = block(x1, attn_mask=mask)
        out2 = block(x2, attn_mask=mask)

    # View-0 patch outputs (offset k .. k + P) must be identical.
    assert torch.allclose(out1[:, k : k + P, :], out2[:, k : k + P, :], atol=1e-6)
    # Sanity: view-1 patch outputs must differ.
    assert not torch.allclose(
        out1[:, k + P : k + 2 * P, :], out2[:, k + P : k + 2 * P, :], atol=1e-6
    )


def _make_cls_bottleneck_cfg(num_views: int, num_cls_tokens: int):
    cfg_dict = {
        "img_size": 64,
        "patch_size": 16,
        "encoder_scale": "tiny",
        "wm": {
            "history_size": 3,
            "num_preds": 1,
            "embed_dim": 192,
            "action_dim": 4,
            "num_views": num_views,
            "encoder": {
                "type": "cls_bottleneck",
                "hidden_projector_dim": 256,
                "num_layers": 1,
                "num_cls_tokens": num_cls_tokens,
            },
        },
        "predictor": {
            "depth": 2,
            "heads": 4,
            "mlp_dim": 512,
            "dim_head": 32,
            "dropout": 0.0,
            "emb_dropout": 0.0,
        },
        "data": {"dataset": {"frameskip": 1}},
        "loss": {"sigreg": {"kwargs": {"knots": 17, "num_proj": 128}}},
    }
    return OmegaConf.create(cfg_dict)


def test_encoder_cls_bottleneck_multi_view():
    cfg = _make_cls_bottleneck_cfg(num_views=4, num_cls_tokens=1)
    B, V = 2, 4
    x = torch.randn(B, V, 3, cfg.img_size, cfg.img_size)
    encoder = Encoder(cfg)
    out = encoder(x)
    assert out.shape == (B, cfg.wm.embed_dim)
    assert isinstance(encoder.vit, CLSBottleneckViT)
    assert encoder.vit.num_cls_tokens == 1


def test_encoder_cls_bottleneck_multi_cls_tokens():
    cfg = _make_cls_bottleneck_cfg(num_views=4, num_cls_tokens=3)
    B, V = 2, 4
    x = torch.randn(B, V, 3, cfg.img_size, cfg.img_size)
    encoder = Encoder(cfg)
    out = encoder(x)
    assert out.shape == (B, cfg.wm.embed_dim)
    assert encoder.vit.num_cls_tokens == 3


def test_cls_bottleneck_vit_forward_shapes():
    cfg = VisionTransformerConfig.from_size(
        "tiny", patch_size=16, image_size=32, num_hidden_layers=1
    )
    k, V = 2, 3
    vit = CLSBottleneckViT(cfg, num_views=V, num_cls_tokens=k)
    vit.eval()
    B = 2
    x = torch.randn(B, V, 3, 32, 32)
    out = vit(x)
    assert out.shape == (B, k, cfg.hidden_size)


def test_encoder_default_is_cross_view(mock_cfg_multi_view):
    """Default config (no explicit type) must still select CrossViewViT."""
    encoder = Encoder(mock_cfg_multi_view)

    assert isinstance(encoder.vit, CrossViewViT)


def _make_cross_view_camera_cfg(num_views: int):
    cfg_dict = {
        "img_size": 64,
        "patch_size": 16,
        "encoder_scale": "tiny",
        "wm": {
            "history_size": 3,
            "num_preds": 1,
            "embed_dim": 192,
            "action_dim": 4,
            "num_views": num_views,
            "encoder": {
                "type": "cross_view_camera",
                "hidden_projector_dim": 256,
                "num_layers": 1,
            },
        },
        "predictor": {
            "depth": 2,
            "heads": 4,
            "mlp_dim": 500,
            "dim_head": 32,
            "dropout": 0.0,
            "emb_dropout": 0.0,
        },
        "data": {"dataset": {"frameskip": 1}},
        "loss": {"sigreg": {"kwargs": {"knots": 17, "num_proj": 128}}},
    }
    return OmegaConf.create(cfg_dict)


def test_cross_view_camera_vit_forward_shapes():
    cfg = VisionTransformerConfig.from_size(
        "tiny", patch_size=16, image_size=32, num_hidden_layers=1
    )
    V = 3
    vit = CrossViewCameraViT(cfg, num_views=V)
    vit.eval()
    B = 2
    x = torch.randn(B, V, 3, 32, 32)
    out = vit(x)
    assert out.shape == (B, V, cfg.hidden_size)


def test_encoder_cross_view_camera_multi_view():
    cfg = _make_cross_view_camera_cfg(num_views=4)
    B, V = 2, 4
    x = torch.randn(B, V, 3, cfg.img_size, cfg.img_size)
    encoder = Encoder(cfg)
    out = encoder(x)
    assert out.shape == (B, cfg.wm.embed_dim)
    assert isinstance(encoder.vit, CrossViewCameraViT)


def test_cross_view_camera_block_global_stage_cam_only():
    """Patches must not leak across views in the global stage; cam tokens must.

    With one CrossViewCameraBlock (V=2): the frame stage is per-view, and the
    global stage touches only camera tokens. Perturbing view-1 patches must
    leave view-0 patch outputs identical, while view-0's camera token must
    differ (cross-view exchange through cam tokens still works).
    """
    cfg = VisionTransformerConfig.from_size(
        "tiny", patch_size=16, image_size=32, num_hidden_layers=1
    )
    V, num_patches = 2, 4
    T = 1 + num_patches
    block = CrossViewCameraBlock(cfg)
    block.eval()

    B, C = 1, cfg.hidden_size
    x1 = torch.randn(B, V, T, C)
    x2 = x1.clone()
    # Perturb only view-1 patches (indices 1..T of view 1).
    x2[:, 1, 1:] = torch.randn(B, num_patches, C)

    with torch.no_grad():
        out1 = block(x1)
        out2 = block(x2)

    # View-0 patch outputs (indices 1..T of view 0) must be identical.
    assert torch.allclose(out1[:, 0, 1:], out2[:, 0, 1:], atol=1e-6)
    # Sanity: view-0 camera token must differ (cam tokens mix across views).
    assert not torch.allclose(out1[:, 0, 0], out2[:, 0, 0], atol=1e-6)
    # Sanity: view-1 patch outputs must differ.
    assert not torch.allclose(out1[:, 1, 1:], out2[:, 1, 1:], atol=1e-6)


def test_cross_view_camera_param_count_matches_cross_view():
    """CrossViewCameraViT is a compute-only optimization: same params as CrossViewViT."""
    cfg = VisionTransformerConfig.from_size(
        "tiny", patch_size=16, image_size=32, num_hidden_layers=2
    )
    V = 4
    cam_vit = CrossViewCameraViT(cfg, num_views=V)
    cross_vit = CrossViewViT(cfg, num_views=V)
    n_cam = sum(p.numel() for p in cam_vit.parameters())
    n_cross = sum(p.numel() for p in cross_vit.parameters())
    assert n_cam == n_cross
