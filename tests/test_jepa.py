import torch
import pytest
from src.jepa import JEPA
from src.module import ARPredictor, Embedder, MLP, Encoder


def test_jepa_init(mock_cfg):
    encoder = Encoder(mock_cfg)
    hidden_dim = encoder.vit.config.hidden_size
    embed_dim = mock_cfg.wm.embed_dim

    predictor = ARPredictor(
        num_frames=mock_cfg.wm.history_size,
        input_dim=embed_dim,
        hidden_dim=hidden_dim,
        output_dim=hidden_dim,
        **mock_cfg.predictor,
    )

    action_encoder = Embedder(input_dim=mock_cfg.wm.action_dim, emb_dim=embed_dim)

    predictor_proj = MLP(
        input_dim=hidden_dim,
        output_dim=embed_dim,
        hidden_dim=256,
        norm_fn=torch.nn.LayerNorm,
    )

    model = JEPA(
        encoder=encoder,
        predictor=predictor,
        action_encoder=action_encoder,
        pred_proj=predictor_proj,
    )

    assert isinstance(model, JEPA)


def test_jepa_encode_predict(mock_cfg, dummy_batch):
    # Setup model (smaller version for speed)
    encoder = Encoder(mock_cfg)
    hidden_dim = encoder.vit.config.hidden_size
    embed_dim = mock_cfg.wm.embed_dim

    predictor = ARPredictor(
        num_frames=mock_cfg.wm.history_size,
        input_dim=embed_dim,
        hidden_dim=hidden_dim,
        output_dim=hidden_dim,
        **mock_cfg.predictor,
    )

    action_encoder = Embedder(input_dim=mock_cfg.wm.action_dim, emb_dim=embed_dim)
    predictor_proj = MLP(input_dim=hidden_dim, output_dim=embed_dim, hidden_dim=256)

    model = JEPA(
        encoder=encoder,
        predictor=predictor,
        action_encoder=action_encoder,
        pred_proj=predictor_proj,
    )

    # 1. Test encode
    info = model.encode(dummy_batch)
    assert "emb" in info
    assert "act_emb" in info
    # dummy_batch pixels: (B, T, 1, 3, H, W)
    # emb should be (B, T, embed_dim)
    assert info["emb"].shape == (2, 5, embed_dim)
    assert info["act_emb"].shape == (2, 5, embed_dim)

    # 2. Test predict
    ctx_len = mock_cfg.wm.history_size
    emb = info["emb"][:, :ctx_len]
    act_emb = info["act_emb"][:, :ctx_len]

    preds = model.predict(emb, act_emb)
    # preds should be (B, ctx_len, embed_dim)
    assert preds.shape == (2, ctx_len, embed_dim)


def test_jepa_rollout(mock_cfg, dummy_batch):
    encoder = Encoder(mock_cfg)
    hidden_dim = encoder.vit.config.hidden_size
    embed_dim = mock_cfg.wm.embed_dim
    predictor = ARPredictor(
        num_frames=mock_cfg.wm.history_size,
        input_dim=embed_dim,
        hidden_dim=hidden_dim,
        output_dim=hidden_dim,
        **mock_cfg.predictor,
    )
    action_encoder = Embedder(input_dim=mock_cfg.wm.action_dim, emb_dim=embed_dim)
    predictor_proj = MLP(input_dim=hidden_dim, output_dim=embed_dim, hidden_dim=256)

    model = JEPA(
        encoder=encoder,
        predictor=predictor,
        action_encoder=action_encoder,
        pred_proj=predictor_proj,
    )

    # dummy_batch["pixels"] is (B, T, 1, 3, H, W)
    # For rollout, we need action_sequence (B, S, T, A)
    B, S, T, A = 2, 3, 5, mock_cfg.wm.action_dim
    action_sequence = torch.randn(B, S, T, A)

    # Prepare info for rollout
    # dummy_batch["pixels"] is (B, T, V, C, H, W) = (2, 5, 1, 3, 224, 224)
    # We need (B, S, Th, V, C, H, W)
    pixels = dummy_batch["pixels"][:, :1]  # (B, 1, V, C, H, W)
    pixels = pixels.unsqueeze(1)  # (B, 1, 1, V, C, H, W)
    pixels = pixels.expand(-1, S, -1, -1, -1, -1, -1)  # (B, S, 1, V, C, H, W)
    info = {"pixels": pixels}
    # Wait, rollout expects pixels: (B, S, Th, V, C, H, W)
    # Let's check src/jepa.py:63 rollout signature
    # history_size is H. pixels should have size (B, S, H, V, C, H, W)
    H = 1  # history pixels
    info = {"pixels": torch.randn(B, S, H, 1, 3, mock_cfg.img_size, mock_cfg.img_size)}

    out_info = model.rollout(
        info, action_sequence, history_size=mock_cfg.wm.history_size
    )

    assert "predicted_emb" in out_info
    # predicted_emb should be (B, S, T+1, embed_dim)
    # T steps in action sequence, 1 history frame.
    # rollout logic: n_steps = T - H = 5 - 1 = 4.
    # emb starts as (BS, 1, D).
    # loop runs 4 times, cat pred_emb: 1+4 = 5.
    # then one more predict after loop: 5+1 = 6.
    assert out_info["predicted_emb"].shape == (B, S, T + 1, embed_dim)


def test_jepa_get_cost(mock_cfg, dummy_batch):
    encoder = Encoder(mock_cfg)
    hidden_dim = encoder.vit.config.hidden_size
    embed_dim = mock_cfg.wm.embed_dim
    predictor = ARPredictor(
        num_frames=mock_cfg.wm.history_size,
        input_dim=embed_dim,
        hidden_dim=hidden_dim,
        output_dim=hidden_dim,
        **mock_cfg.predictor,
    )
    action_encoder = Embedder(input_dim=mock_cfg.wm.action_dim, emb_dim=embed_dim)
    predictor_proj = MLP(input_dim=hidden_dim, output_dim=embed_dim, hidden_dim=256)

    model = JEPA(
        encoder=encoder,
        predictor=predictor,
        action_encoder=action_encoder,
        pred_proj=predictor_proj,
    )

    B, S, Th, Tp, A = 2, 4, 1, 4, mock_cfg.wm.action_dim
    info_dict = {
        "pixels": torch.randn(B, S, Th, 1, 3, mock_cfg.img_size, mock_cfg.img_size),
        "action": torch.randn(B, S, Th, A),
        "goal": torch.randn(B, S, 1, 1, 3, mock_cfg.img_size, mock_cfg.img_size),
    }
    action_candidates = torch.randn(B, S, Tp, A)

    cost = model.get_cost(info_dict, action_candidates)

    assert cost.shape == (B, S)
    assert not torch.isnan(cost).any()
