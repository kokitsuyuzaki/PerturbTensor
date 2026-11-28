import itertools

import pytest
import torch

from perturbtensor.kernels import esp, esp_dp, esp_newton, esp_order2


def brute_force(z, order):
    n, slots, r = z.shape
    out = torch.zeros((n, r), dtype=z.dtype)
    for combo in itertools.combinations(range(slots), order):
        out += torch.prod(z[:, list(combo), :], dim=1)
    return out


@pytest.fixture
def z():
    gen = torch.Generator().manual_seed(0)
    return torch.randn((7, 5, 3), generator=gen, dtype=torch.float64)


@pytest.mark.parametrize("order", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("method", ["auto", "dp", "newton"])
def test_matches_brute_force(z, order, method):
    torch.testing.assert_close(esp(z, order, method), brute_force(z, order), rtol=1e-10, atol=1e-10)


def test_order2_identity(z):
    torch.testing.assert_close(esp_order2(z), brute_force(z, 2), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("fn", [esp_dp, esp_newton])
def test_order_above_slots_is_zero(z, fn):
    assert torch.equal(fn(z, 6), torch.zeros((7, 3), dtype=torch.float64))


@pytest.mark.parametrize("order", [2, 3, 4])
def test_padding_slots_do_not_contribute(z, order):
    padded = torch.cat([z, torch.zeros((7, 3, 3), dtype=z.dtype)], dim=1)
    torch.testing.assert_close(esp(padded, order), esp(z, order), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("order", [2, 3, 4])
def test_slot_permutation_invariance(z, order):
    perm = torch.tensor([3, 0, 4, 1, 2])
    torch.testing.assert_close(esp(z[:, perm], order), esp(z, order), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("order", [1, 2, 3, 4])
@pytest.mark.parametrize("method", ["auto", "dp", "newton"])
def test_gradcheck(order, method):
    gen = torch.Generator().manual_seed(1)
    z = torch.randn((3, 5, 2), generator=gen, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda t: esp(t, order, method), (z,))


def test_invalid_arguments(z):
    with pytest.raises(ValueError):
        esp(z, 0)
    with pytest.raises(ValueError):
        esp(z, 2, method="nope")
