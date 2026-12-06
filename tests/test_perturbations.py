import torch

from hcat_cd.perturbations import ShiftSpec, StructuredPairPerturber, activated_regime


def test_pair_shape_range_and_determinism():
    x1 = torch.rand(2, 5, 32, 32)
    x2 = torch.rand(2, 5, 32, 32)
    p = StructuredPairPerturber()
    specs = activated_regime()["calibration_activated"]
    a1, a2 = p.apply_pair(x1, x2, specs, seed=11)
    b1, b2 = p.apply_pair(x1, x2, specs, seed=11)
    assert a1.shape == x1.shape and a2.shape == x2.shape
    assert float(a1.min()) >= 0 and float(a1.max()) <= 1
    assert float(a2.min()) >= 0 and float(a2.max()) <= 1
    assert torch.allclose(a1, b1)
    assert torch.allclose(a2, b2)


def test_all_shift_families_run():
    x = torch.rand(1, 3, 24, 24)
    p = StructuredPairPerturber()
    for name in ("drift", "illumination", "calibration", "blur"):
        y1, y2 = p.apply_pair(x, x, ShiftSpec(name, "mild"), seed=3)
        assert y1.shape == x.shape and y2.shape == x.shape
