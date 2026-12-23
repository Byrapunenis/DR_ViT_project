"""Config resolution and the shared lesion-overlap metrics."""
import numpy as np
import pytest

from dr.config import EXPERIMENTS, load_config


def test_every_experiment_resolves_and_shares_protocol():
    base = load_config("base")
    for name in EXPERIMENTS:
        cfg = load_config(name)
        assert cfg["name"] == name
        for section in ("split", "train", "eval", "explain", "preprocess"):
            assert cfg[section] == base[section], f"{name} changed shared section {section}"


def test_model_specific_settings():
    e, v, r = load_config("effnet_b3"), load_config("vit_b16"), load_config("resnet50")
    assert (e["data"]["image_size"], v["data"]["image_size"]) == (384, 224)
    assert (e["optim"]["lr_backbone"], e["optim"]["lr_head"]) == (1e-4, 1e-3)
    assert v["optim"]["lr_backbone"] == v["optim"]["lr_head"] == 3e-5
    assert r["optim"] == e["optim"] and r["model"]["arch"].startswith("resnet50")
    assert load_config("effnet_b3_softmax")["model"]["head"] == "softmax"
    assert load_config("effnet_b3_no_graham")["data"]["graham"] is False


def test_overrides_parse_types():
    cfg = load_config("vit_b16", ["train.epochs=1", "train.amp=false", "paths.out_dir=C:/x/runs", "model.drop_path_rate=None"])
    assert cfg["train"]["epochs"] == 1 and cfg["train"]["amp"] is False
    assert cfg["paths"]["out_dir"] == "C:/x/runs" and cfg["model"]["drop_path_rate"] is None


def test_lesion_overlap_metrics():
    torch = pytest.importorskip("torch")  # dr.explain imports torch
    from dr.explain import lesion_overlap
    from dr.preprocess import retina_circle

    n = 512
    retina = retina_circle(n)
    lesion = np.zeros((n, n), bool)
    lesion[240:272, 300:332] = True
    perfect = lesion.astype(float)
    m = lesion_overlap(perfect, lesion, retina, 0.001)
    assert m["top_share_in_lesion"] == 1.0 and m["pointing_hit"] and m["patch_auc"] == 1.0
    assert m["mass_on_lesion"] == pytest.approx(1.0) and m["enrichment"] == pytest.approx(1 / m["chance_share"])
    uniform = lesion_overlap(np.ones((n, n)), lesion, retina, 0.05)
    assert uniform["enrichment"] == pytest.approx(1.0) and uniform["patch_auc"] == 0.5
