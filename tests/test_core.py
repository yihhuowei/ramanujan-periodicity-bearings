import numpy as np

from ramanujan.core import (NestedPeriodicDictionary, euler_phi, ramanujan_sum, strongest_periods,
                            subspace_basis)


def test_known_ramanujan_sums():
    assert list(ramanujan_sum(1, range(4))) == [1, 1, 1, 1]
    assert list(ramanujan_sum(2, range(4))) == [1, -1, 1, -1]
    assert list(ramanujan_sum(4, range(4))) == [2, 0, -2, 0]
    assert list(ramanujan_sum(6, range(6))) == [2, 1, -1, -2, -1, 1]
    assert euler_phi(12) == 4


def test_subspace_rank_and_orthogonality_over_full_period():
    L = 2 * 3 * 4 * 5 * 7  # common multiple: subspaces are exactly orthogonal
    for q in [3, 4, 7, 10]:
        B = subspace_basis(q, L)
        assert np.linalg.matrix_rank(B) == euler_phi(q)
    B3, B4 = subspace_basis(3, L), subspace_basis(4, L)
    assert np.allclose(B3.T @ B4, 0)


def test_dictionary_finds_two_hidden_periods():
    rng = np.random.default_rng(0)
    L = 90
    x = np.tile(rng.standard_normal(7), 20)[:L] + np.tile(rng.standard_normal(11), 20)[:L]
    E = NestedPeriodicDictionary(L, 30).period_energy(x - x.mean())
    assert strongest_periods(E, 2) == [7, 11]


def test_filter_bank_responds_to_the_right_period():
    from ramanujan.core import ramanujan_filter_bank

    rng = np.random.default_rng(3)
    c = rng.standard_normal(5)
    x = np.tile(c - c.mean(), 60)
    out = ramanujan_filter_bank(x, 10).mean(axis=1)
    assert np.argmax(out[1:]) + 2 == 5
