"""Tests for the optional structural pair-feature heads (default off = unchanged model)."""

import pytest
import torch

from experiments.dpgnn_model.models import DPGNNConfig, DPGNNModel, TwoHeadTextComparator

BASE = {"text_dim": 16, "text_proj_dim": 8, "pref_dim": 8, "num_layers": 2, "dropout": 0.0}


def build(kind, **extra):
    torch.manual_seed(295)
    cfg = DPGNNConfig(**BASE, **extra)
    return DPGNNModel(3, 3, cfg) if kind == "dpgnn" else TwoHeadTextComparator(cfg)


def reps(n=4):
    torch.manual_seed(7)
    return [torch.randn(n, 16) for _ in range(4)]


def test_disabled_option_leaves_config_serialization_and_old_payloads_unchanged():
    d = DPGNNConfig(**BASE).to_dict()
    assert "pair_feature_dim" not in d and "pair_feature_l2" not in d
    assert DPGNNConfig(**d).pair_feature_dim == 0  # an old checkpoint's config still loads
    on = DPGNNConfig(**BASE, pair_feature_dim=5).to_dict()
    assert on["pair_feature_dim"] == 5 and DPGNNConfig(**on).pair_feature_dim == 5


@pytest.mark.parametrize("kind", ["dpgnn", "text"])
def test_heads_exist_only_when_enabled_and_do_not_disturb_base_parameters(kind):
    off, on = build(kind), build(kind, pair_feature_dim=5)
    base_keys = set(off.state_dict())
    assert not any("pair_head" in k for k in base_keys)
    assert set(on.state_dict()) - base_keys == {"cand_pair_head.weight", "emp_pair_head.weight"}
    for k, v in off.state_dict().items():
        assert torch.equal(v, on.state_dict()[k]), k
    off.load_state_dict(off.state_dict())


@pytest.mark.parametrize("kind", ["dpgnn", "text"])
def test_score_pairs_matches_the_static_scorers_and_zero_heads_change_nothing(kind):
    c_a, c_p, j_a, j_p = reps()
    feats = torch.rand(4, 5)
    for model in (build(kind), build(kind, pair_feature_dim=5)):
        cand, emp, mutual = model.score_pairs(c_a, c_p, j_a, j_p)
        assert torch.equal(cand, DPGNNModel.score_candidate_to_job(c_a, j_p))
        assert torch.equal(emp, DPGNNModel.score_employer_to_candidate(j_a, c_p))
        assert torch.equal(mutual, 0.5 * cand + 0.5 * emp)
    on = build(kind, pair_feature_dim=5)
    assert torch.allclose(
        on.score_pairs(c_a, c_p, j_a, j_p, feats)[0], DPGNNModel.score_candidate_to_job(c_a, j_p)
    )


def test_directional_heads_shift_only_their_own_direction_and_receive_gradients():
    model = build("dpgnn", pair_feature_dim=5, pair_feature_l2=0.5)
    c_a, c_p, j_a, j_p = reps()
    feats = torch.rand(4, 5)
    with torch.no_grad():
        model.cand_pair_head.weight.copy_(torch.tensor([[1.0, 0.0, 0.0, 0.0, -1.0]]))
    cand, emp, _ = model.score_pairs(c_a, c_p, j_a, j_p, feats)
    assert torch.allclose(
        cand - DPGNNModel.score_candidate_to_job(c_a, j_p), feats[:, 0] - feats[:, 4], atol=1e-6
    )
    assert torch.equal(emp, DPGNNModel.score_employer_to_candidate(j_a, c_p))
    assert float(model.pair_feature_l2_penalty()) == pytest.approx(0.5 * 2.0)
    (emp.sum() + model.pair_feature_l2_penalty()).backward()
    assert (
        model.emp_pair_head.weight.grad.abs().sum() > 0
        and model.cand_pair_head.weight.grad.abs().sum() > 0
    )
    assert float(build("dpgnn").pair_feature_l2_penalty()) == 0.0


def test_features_are_never_silently_ignored_or_accepted_malformed():
    c_a, c_p, j_a, j_p = reps()
    with pytest.raises(ValueError):
        build("dpgnn").score_pairs(c_a, c_p, j_a, j_p, torch.zeros(4, 5))
    on = build("dpgnn", pair_feature_dim=5)
    for bad in (torch.zeros(4, 4), torch.zeros(3, 5), torch.full((4, 5), float("nan"))):
        with pytest.raises(ValueError):
            on.score_pairs(c_a, c_p, j_a, j_p, bad)
    with pytest.raises(ValueError):
        build("dpgnn", pair_feature_dim=-1)
