r"""Tests for `imtskit.testing.matrix_tests`."""

import pytest
import torch

from imtskit.domains.matrix_tests import (
    MatrixTest,
    is_banded,
    is_block_diagonal,
    is_boolean,
    is_circulant,
    is_column_centered,
    is_column_stochastic,
    is_diagonal,
    is_diagonally_dominant,
    is_doubly_centered,
    is_doubly_stochastic,
    is_hamiltonian,
    is_identity,
    is_low_rank,
    is_low_rank_skew_symmetric,
    is_low_rank_square,
    is_low_rank_symmetric,
    is_negative_definite,
    is_negative_diagonal,
    is_negative_semidefinite,
    is_normal,
    is_one_hot,
    is_ones,
    is_orthogonal,
    is_orthogonal_projection,
    is_permutation,
    is_positive_definite,
    is_positive_diagonal,
    is_positive_scalar_matrix,
    is_positive_semidefinite,
    is_projection,
    is_row_centered,
    is_row_stochastic,
    is_skew_symmetric,
    is_spectrally_normalized,
    is_square,
    is_symmetric,
    is_symplectic,
    is_tall,
    is_toeplitz,
    is_traceless,
    is_triangular,
    is_tridiagonal,
    is_upper_triangular,
    is_wide,
    is_zero,
)


@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float64, torch.complex64, torch.complex128]
)
@pytest.mark.parametrize("dim", [(-2, -1), (0, 2)])
def test_spectrally_normalized_requires_unit_norm(
    dtype: torch.dtype, dim: tuple[int, int]
) -> None:
    scales = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0], dtype=dtype)
    x = scales[:, None, None] * torch.eye(2, 3, dtype=dtype)
    x = x.movedim((-2, -1), dim)

    result = is_spectrally_normalized(x, shape=(2, 3), dim=dim)

    torch.testing.assert_close(
        result, torch.tensor([False, False, True, False, False, False])
    )
    assert not is_spectrally_normalized(x, shape=(3, 2), dim=dim).any()
    assert is_spectrally_normalized(torch.eye(2, 3, dtype=dtype)).item()


@pytest.mark.parametrize(("rtol", "atol"), [(0.02, 0.0), (0.0, 0.02), (0.01, 0.01)])
def test_spectrally_normalized_tolerances_are_symmetric(
    rtol: float, atol: float
) -> None:
    x = torch.tensor([0.975, 0.985, 1.0, 1.015, 1.025], dtype=torch.float64)

    result = is_spectrally_normalized(x[:, None, None], rtol=rtol, atol=atol)

    torch.testing.assert_close(result, torch.tensor([False, True, True, True, False]))


def test_spectrally_normalized_default_tolerances_allow_rounding() -> None:
    x = torch.tensor([1.0 - 1e-7, 1.0 + 1e-7, 1.0 - 1e-4, 1.0 + 1e-4])

    torch.testing.assert_close(
        is_spectrally_normalized(x[:, None, None]),
        torch.tensor([True, True, False, False]),
    )


@pytest.mark.parametrize("check", [is_identity, is_symmetric, is_orthogonal_projection])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_matrix_checks_infer_tolerances(check: MatrixTest, dtype: torch.dtype) -> None:
    r"""Resolve defaults from dtype while preserving explicit exact comparisons."""
    x = torch.eye(2, dtype=dtype)
    x[0, 1] = 5e-6

    assert check(x).item() == (dtype == torch.float32)
    assert not check(x, rtol=0.0, atol=0.0).item()
    assert check(x, rtol=0.0, atol=1e-4).item()
    with pytest.raises(ValueError, match="Both 'rtol' and 'atol'"):
        check(x, atol=1e-4)


@pytest.mark.parametrize("dtype", [torch.bool, torch.uint8, torch.int32, torch.int64])
@pytest.mark.parametrize("dim", [(-2, -1), (0, 2)])
@pytest.mark.parametrize("check", [is_identity, is_permutation])
def test_integral_matrix_checks_are_exact(
    check: MatrixTest, dtype: torch.dtype, dim: tuple[int, int]
) -> None:
    r"""Integral checks ignore tolerances and preserve matrix batch dimensions."""
    x = torch.eye(2, dtype=dtype).repeat(2, 1, 1)
    x[1, 0, 1] = 1
    x = x.movedim((-2, -1), dim)
    expected = torch.tensor([True, False])

    assert torch.equal(check(x, dim=dim), expected)
    assert torch.equal(check(x, dim=dim, atol=10.0, rtol=10.0), expected)


def test_square_matrix_tests_return_false_for_size_mismatch() -> None:
    x = torch.eye(3).expand(2, -1, -1)

    result = is_symmetric(x, size=4)

    assert result.shape == (2,)
    assert not result.any()


@pytest.mark.parametrize("shape", [(2, 1), (1, 2), (3, 2), (2, 3)])
@pytest.mark.parametrize("dim", [(-2, -1), (0, 2)])
@pytest.mark.parametrize(
    "check",
    [
        is_diagonal,
        is_diagonally_dominant,
        is_hamiltonian,
        is_normal,
        is_orthogonal,
        is_orthogonal_projection,
        is_skew_symmetric,
        is_symmetric,
        is_symplectic,
        is_traceless,
        is_tridiagonal,
    ],
)
def test_square_checks_reject_non_square(
    check: MatrixTest, dim: tuple[int, int], shape: tuple[int, int]
) -> None:
    x = torch.stack([torch.zeros(shape), torch.ones(shape), torch.eye(*shape)])

    result = check(x.movedim((-2, -1), dim), dim=dim)

    assert torch.equal(result, torch.zeros(3, dtype=torch.bool))


@pytest.mark.parametrize("check", [is_hamiltonian, is_symplectic])
def test_even_size_checks_reject_odd_size(check: MatrixTest) -> None:
    x = torch.stack([torch.zeros(3, 3), torch.eye(3)])

    assert torch.equal(check(x), torch.zeros(2, dtype=torch.bool))


@pytest.mark.parametrize("dim", [(-2, -1), (0, 1), (0, 2), (-3, -2)])
@pytest.mark.parametrize(
    ("check", "valid", "invalid"),
    [
        (is_diagonal, [[1.0, 0.0], [0.0, 2.0]], [[1.0, 1.0], [0.0, 2.0]]),
        (is_diagonally_dominant, [[2.0, 1.0], [0.0, 1.0]], [[1.0, 2.0], [0.0, 1.0]]),
        (is_hamiltonian, [[1.0, 2.0], [3.0, -1.0]], [[1.0, 2.0], [3.0, 1.0]]),
        (is_normal, [[0.0, 1.0], [-1.0, 0.0]], [[1.0, 1.0], [0.0, 1.0]]),
        (is_orthogonal, [[0.0, 1.0], [-1.0, 0.0]], [[1.0, 1.0], [0.0, 1.0]]),
        (is_skew_symmetric, [[0.0, 1.0], [-1.0, 0.0]], [[0.0, 1.0], [1.0, 0.0]]),
        (is_symmetric, [[1.0, 2.0], [2.0, 3.0]], [[1.0, 2.0], [0.0, 3.0]]),
        (is_symplectic, [[1.0, 1.0], [0.0, 1.0]], [[2.0, 0.0], [0.0, 1.0]]),
        (is_traceless, [[1.0, 2.0], [3.0, -1.0]], [[1.0, 2.0], [3.0, 1.0]]),
        (
            is_tridiagonal,
            [[1.0, 1.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0]],
            [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0]],
        ),
    ],
)
# batch sizes equal to and different from the matrix size
@pytest.mark.parametrize("repeats", [1, 2])
def test_square_checks_support_non_default_dims(
    check: MatrixTest,
    valid: list[list[float]],
    invalid: list[list[float]],
    dim: tuple[int, int],
    repeats: int,
) -> None:
    x = torch.tensor([valid, invalid] * repeats).movedim((-2, -1), dim)

    assert torch.equal(check(x, dim=dim), torch.tensor([True, False] * repeats))


def test_rectangular_matrix_tests_return_false_for_shape_mismatch() -> None:
    x = torch.randn(2, 3, 4)

    result = is_low_rank(x, 1, shape=(4, 3))

    assert result.shape == (2,)
    assert not result.any()


def test_non_batched_shape_checks_return_scalar_false() -> None:
    x = torch.eye(3)

    assert not is_square(x, shape=(4, 4)).item()
    assert not is_tall(x, shape=(4, 4)).item()
    assert not is_wide(x, shape=(4, 4)).item()
    assert not is_banded(x, -1, 1, shape=(4, 4)).item()


def test_matrix_tests_support_non_default_matrix_dims() -> None:
    diagonal = torch.eye(3).expand(2, -1, -1)
    diagonal = diagonal.movedim((-2, -1), (0, 2))

    assert is_diagonal(diagonal, size=3, dim=(0, 2)).all()
    assert is_upper_triangular(diagonal, shape=(3, 3), dim=(0, 2)).all()

    symmetric = torch.eye(4).expand(2, -1, -1).movedim((-2, -1), (0, 2))
    assert is_symmetric(symmetric, size=4, dim=(0, 2)).all()

    skew_symmetric = torch.tensor([
        [[0.0, 1.0], [-1.0, 0.0]],
        [[0.0, 2.0], [-2.0, 0.0]],
    ]).movedim((-2, -1), (0, 2))
    assert is_skew_symmetric(skew_symmetric, size=2, dim=(0, 2)).all()

    tall = torch.randn(2, 4, 3).movedim((-2, -1), (0, 2))
    wide = torch.randn(2, 3, 4).movedim((-2, -1), (0, 2))
    assert is_tall(tall, shape=(4, 3), dim=(0, 2)).all()
    assert is_wide(wide, shape=(3, 4), dim=(0, 2)).all()

    toeplitz = torch.tensor([
        [[1.0, 2.0, 3.0], [4.0, 1.0, 2.0]],
        [[2.0, -1.0, 0.0], [5.0, 2.0, -1.0]],
    ]).movedim((-2, -1), (0, 2))
    circulant = torch.tensor([
        [[1.0, 2.0, 3.0], [3.0, 1.0, 2.0], [2.0, 3.0, 1.0]],
        [[0.0, 1.0, -1.0], [-1.0, 0.0, 1.0], [1.0, -1.0, 0.0]],
    ]).movedim((-2, -1), (0, 2))
    assert is_toeplitz(toeplitz, shape=(2, 3), dim=(0, 2)).all()
    assert is_circulant(circulant, size=3, dim=(0, 2)).all()

    block_diagonal = torch.tensor([
        [[1.0, 2.0, 0.0], [3.0, 4.0, 0.0], [0.0, 0.0, 5.0]],
        [[2.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 6.0]],
    ]).movedim((-2, -1), (0, 2))
    result = is_block_diagonal(block_diagonal, block_sizes=(2, 1), size=3, dim=(0, 2))
    assert result.all()

    centered = torch.tensor([
        [[1.0, -1.0], [-1.0, 1.0]],
        [[2.0, -2.0], [-2.0, 2.0]],
    ]).movedim((-2, -1), (0, 2))
    assert is_row_centered(centered, shape=(2, 2), dim=(0, 2)).all()
    assert is_column_centered(centered, shape=(2, 2), dim=(0, 2)).all()
    assert is_doubly_centered(centered, shape=(2, 2), dim=(0, 2)).all()


def test_tall_and_wide_matrix_tests() -> None:
    tall = torch.randn(2, 4, 3)
    wide = torch.randn(2, 3, 4)
    square = torch.randn(2, 3, 3)

    assert is_tall(tall).all()
    assert not is_wide(tall).any()

    assert is_wide(wide).all()
    assert not is_tall(wide).any()

    assert is_tall(square).all()
    assert is_wide(square).all()


def test_triangular_matrix_test() -> None:
    lower = torch.tensor([[[1.0, 0.0], [2.0, 3.0]]])
    upper = torch.tensor([[[1.0, 2.0], [0.0, 3.0]]])
    non_triangular = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])

    assert is_triangular(lower).all()
    assert is_triangular(upper).all()
    assert not is_triangular(non_triangular).any()


def test_stochastic_matrix_tests() -> None:
    row_stochastic = torch.tensor([[[0.5, 0.5], [0.25, 0.75]]])
    column_stochastic = torch.tensor([[[0.5, 0.25], [0.5, 0.75]]])
    doubly_stochastic = torch.tensor([[[0.5, 0.5], [0.5, 0.5]]])
    non_stochastic = torch.tensor([[[1.2, -0.2], [0.0, 1.0]]])

    assert is_row_stochastic(row_stochastic).all()
    assert not is_column_stochastic(row_stochastic).all()

    assert is_column_stochastic(column_stochastic).all()
    assert not is_row_stochastic(column_stochastic).all()

    assert is_doubly_stochastic(doubly_stochastic).all()
    assert not is_row_stochastic(non_stochastic).any()
    assert not is_column_stochastic(non_stochastic).any()


def test_centered_matrix_tests() -> None:
    row_centered = torch.tensor([[[1.0, -1.0, 0.0], [0.5, 0.5, -1.0]]])
    column_centered = torch.tensor([[[1.0, 0.5], [-1.0, 0.5], [0.0, -1.0]]])
    doubly_centered = torch.tensor([[[1.0, -1.0], [-1.0, 1.0]]])
    non_centered = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])

    assert is_row_centered(row_centered).all()
    assert not is_column_centered(row_centered).all()

    assert is_column_centered(column_centered).all()
    assert not is_row_centered(column_centered).all()

    assert is_doubly_centered(doubly_centered).all()
    assert not is_row_centered(non_centered).any()
    assert not is_column_centered(non_centered).any()


def test_toeplitz_and_circulant_matrix_tests() -> None:
    toeplitz = torch.tensor([[[1.0, 2.0, 3.0], [4.0, 1.0, 2.0], [5.0, 4.0, 1.0]]])
    circulant = torch.tensor([[[1.0, 2.0, 3.0], [3.0, 1.0, 2.0], [2.0, 3.0, 1.0]]])
    non_toeplitz = torch.tensor([[[1.0, 2.0, 3.0], [4.0, 0.0, 2.0], [5.0, 4.0, 1.0]]])
    non_circulant = torch.tensor([[[1.0, 2.0, 3.0], [3.0, 1.0, 2.0], [2.0, 0.0, 1.0]]])
    rectangular = torch.tensor([[[1.0, 2.0, 3.0], [4.0, 1.0, 2.0]]])

    assert is_toeplitz(toeplitz).all()
    assert is_toeplitz(rectangular).all()
    assert not is_toeplitz(non_toeplitz).any()

    assert is_circulant(circulant).all()
    assert not is_circulant(non_circulant).any()
    assert not is_circulant(rectangular).any()


def test_block_diagonal_matrix_test() -> None:
    block_diagonal = torch.tensor([[[1.0, 2.0, 0.0], [3.0, 4.0, 0.0], [0.0, 0.0, 5.0]]])
    other_block_diagonal = torch.tensor([
        [[2.0, 0.0, 0.0], [0.0, 3.0, 4.0], [0.0, 5.0, 6.0]]
    ])
    non_block_diagonal = torch.tensor([
        [[1.0, 2.0, 7.0], [3.0, 4.0, 0.0], [0.0, 0.0, 5.0]]
    ])

    assert is_block_diagonal(block_diagonal, block_sizes=(2, 1)).all()
    assert is_block_diagonal(other_block_diagonal, block_sizes=(1, 2)).all()
    assert not is_block_diagonal(non_block_diagonal, block_sizes=(2, 1)).any()
    assert is_block_diagonal(block_diagonal, size=3).all()


def test_projection_matrix_tests() -> None:
    projection = torch.tensor([[[1.0, 1.0], [0.0, 0.0]]])
    orthogonal_projection = torch.tensor([[[1.0, 0.0], [0.0, 0.0]]])
    non_projection = torch.tensor([[[1.0, 1.0], [0.0, 1.0]]])

    assert is_projection(projection).all()
    assert is_projection(orthogonal_projection).all()
    assert not is_orthogonal_projection(projection).any()
    assert is_orthogonal_projection(orthogonal_projection).all()
    assert not is_projection(non_projection).any()


def test_boolean_zero_ones_identity_permutation_matrix_tests_are_dtype_independent() -> (
    None
):
    boolean_numeric = torch.tensor([[[0.0, 1.0], [1.0, 0.0]]])
    boolean_bool = torch.tensor([[[False, True], [True, False]]])
    zero_numeric = torch.zeros(1, 2, 2)
    zero_bool = torch.zeros(1, 2, 2, dtype=torch.bool)
    ones_numeric = torch.ones(1, 2, 2)
    ones_bool = torch.ones(1, 2, 2, dtype=torch.bool)
    identity_numeric = torch.eye(2).unsqueeze(0)
    identity_bool = torch.eye(2, dtype=torch.bool).unsqueeze(0)
    permutation_numeric = torch.tensor([[[0.0, 1.0], [1.0, 0.0]]])
    permutation_bool = torch.tensor([[[False, True], [True, False]]])
    one_hot_numeric = torch.tensor([[[0.0, 1.0], [0.0, 0.0]]])
    one_hot_bool = torch.tensor([[[False, True], [False, False]]])

    assert is_boolean(boolean_numeric).all()
    assert is_boolean(boolean_bool).all()
    assert is_zero(zero_numeric).all()
    assert is_zero(zero_bool).all()
    assert is_ones(ones_numeric).all()
    assert is_ones(ones_bool).all()
    assert is_one_hot(one_hot_numeric).all()
    assert is_one_hot(one_hot_bool).all()
    assert is_identity(identity_numeric).all()
    assert is_identity(identity_bool).all()
    assert is_permutation(permutation_numeric).all()
    assert is_permutation(permutation_bool).all()


def test_low_rank_symmetric_matrix_test() -> None:
    matrices = torch.tensor([
        [[2.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 0.0]],
        [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]],
        [[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
    ])  # fmt: skip

    expected = torch.tensor([True, False, False])
    assert torch.equal(is_low_rank_symmetric(matrices, 1), expected)


def test_low_rank_square_matrix_test() -> None:
    batched = torch.tensor([
        [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 0.0]],
        [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]],
    ])  # fmt: skip
    rectangular = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]]])

    assert torch.equal(is_low_rank_square(batched, 2), torch.tensor([True, False]))
    assert not is_low_rank_square(rectangular, 2).item()


def test_low_rank_skew_symmetric_matrix_test() -> None:
    low_rank = torch.tensor([[[0.0, 2.0, 0.0], [-2.0, 0.0, 0.0], [0.0, 0.0, 0.0]]])
    high_rank = torch.tensor([
        [
            [0.0, 1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 3.0],
            [0.0, 0.0, -3.0, 0.0],
        ]
    ])
    non_skew = torch.tensor([[[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]])

    assert torch.equal(is_low_rank_skew_symmetric(low_rank, 1), torch.tensor([True]))
    assert torch.equal(is_low_rank_skew_symmetric(high_rank, 1), torch.tensor([False]))
    assert torch.equal(is_low_rank_skew_symmetric(non_skew, 1), torch.tensor([False]))


class TestDefiniteness:
    def test_assumes_symmetry(self) -> None:
        positive = torch.tensor([[1.0, 2.0], [0.0, 1.0]])
        negative = -positive

        assert not is_positive_definite(positive).item()
        assert not is_positive_semidefinite(positive).item()
        assert not is_negative_definite(negative).item()
        assert not is_negative_semidefinite(negative).item()

    def test_definite(self) -> None:
        matrices = torch.tensor([
            [[2.0, 0.0], [0.0, 1.0]],
            [[1.0, 0.0], [0.0, 0.0]],
            [[1.0, 0.0], [0.0, -1.0]],
        ])  # fmt: skip
        expected = torch.tensor([True, False, False])
        assert torch.equal(is_positive_definite(matrices), expected)
        assert torch.equal(is_negative_definite(-matrices), expected)

    def test_semidefinite(self) -> None:
        matrices = torch.tensor([
            [[2.0, 0.0], [0.0, 1.0]],
            [[1.0, 0.0], [0.0, 0.0]],
            [[1.0, 0.0], [0.0, -1.0]],
        ])  # fmt: skip
        expected = torch.tensor([True, True, False])
        assert torch.equal(is_positive_semidefinite(matrices), expected)
        assert torch.equal(is_negative_semidefinite(-matrices), expected)


def test_positive_scalar_matrix_test() -> None:
    matrices = torch.tensor([
        [[ 2.0, 0.0], [0.0,  2.0]],
        [[ 0.5, 0.0], [0.0,  0.5]],
        [[ 2.0, 0.0], [0.0,  1.0]],
        [[-1.0, 0.0], [0.0, -1.0]],
        [[ 1.0, 1.0], [0.0,  1.0]],
    ])  # fmt: skip
    expected = torch.tensor([True, True, False, False, False])
    assert torch.equal(is_positive_scalar_matrix(matrices), expected)


def test_positive_diagonal_test() -> None:
    matrices = torch.tensor([
        [[2.0, 0.0], [0.0, 1.0]],
        [[0.5, 0.0], [0.0, 0.5]],
        [[2.0, 0.0], [0.0, 0.0]],
        [[-1.0, 0.0], [0.0, 2.0]],
        [[1.0, 1.0], [0.0, 1.0]],
    ])
    expected = torch.tensor([True, True, False, False, False])
    assert torch.equal(is_positive_diagonal(matrices), expected)


def test_negative_diagonal_test() -> None:
    matrices = torch.tensor([
        [[-2.0, 0.0], [0.0, -1.0]],
        [[-0.5, 0.0], [0.0, -0.5]],
        [[-2.0, 0.0], [0.0, 0.0]],
        [[1.0, 0.0], [0.0, -2.0]],
        [[-1.0, 1.0], [0.0, -1.0]],
    ])
    expected = torch.tensor([True, True, False, False, False])
    assert torch.equal(is_negative_diagonal(matrices), expected)
