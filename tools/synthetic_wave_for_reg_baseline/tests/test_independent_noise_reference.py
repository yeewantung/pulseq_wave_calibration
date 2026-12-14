"""Tests for the independent-noise test/reference split of R1 sweep sources."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

SCRIPT_ROOT = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPT_ROOT))

from independent_noise_reference import (  # noqa: E402
    air_mask_from_coil_images,
    orthogonal_complement,
    readout_noise_profile_from_air,
    readout_shaped_noise,
    recorrupted_pair,
    split_noise_variance_factors,
)


def _readout_images(kspace: np.ndarray) -> np.ndarray:
    """Return images along the readout with the centered orthonormal FFT.

    Args:
        kspace: RO-first array.

    Returns:
        Hybrid ``(x, ...)`` array.
    """

    return np.fft.fftshift(np.fft.ifft(np.fft.ifftshift(kspace, axes=0), axis=0, norm="ortho"), axes=0)


def _bell_profile(positions: int) -> np.ndarray:
    """Return a smooth receiver-like noise variance profile.

    Args:
        positions: Number of readout positions.

    Returns:
        Positive profile, highest at the centre.
    """

    x = (np.arange(positions) - positions / 2) / positions
    return 2.0 * np.exp(-((x / 0.45) ** 2))


class RecorruptedPairTest(unittest.TestCase):
    """The split must give uncorrelated test and reference noise."""

    def test_noise_terms_are_uncorrelated_with_expected_variances(self) -> None:
        """Cross-covariance vanishes and variances follow ``1 + alpha^2``."""

        rng = np.random.default_rng(2)
        rows = 400_000
        acquisition = (rng.standard_normal((rows, 3)) + 1j * rng.standard_normal((rows, 3))) * np.sqrt(0.5)
        synthetic = (rng.standard_normal((rows, 3)) + 1j * rng.standard_normal((rows, 3))) * np.sqrt(0.5)
        alpha = 0.6
        test, reference = recorrupted_pair(acquisition, synthetic, alpha)
        factors = split_noise_variance_factors(alpha)
        cross = test.astype(np.complex128).conj().T @ reference / rows
        self.assertLess(np.max(np.abs(cross)), 0.02)
        self.assertAlmostEqual(float(np.mean(np.abs(test) ** 2)), factors["test_noise_variance_factor"], delta=0.02)
        self.assertAlmostEqual(
            float(np.mean(np.abs(reference) ** 2)), factors["reference_noise_variance_factor"], delta=0.05
        )
        self.assertEqual(test.dtype, np.complex64)

    def test_independent_reference_recovers_the_true_shrinkage_optimum(self) -> None:
        """Scoring against the split reference is unbiased; the shared one is not.

        For a linear shrinkage estimate ``beta * a`` the oracle MSE optimum is
        ``|s|^2 / (|s|^2 + var_a)``. Scoring against ``b`` reproduces it,
        whereas scoring against the test source itself always prefers
        ``beta = 1`` (no denoising).
        """

        rng = np.random.default_rng(5)
        size = 2_000_000
        signal = (rng.standard_normal(size) + 1j * rng.standard_normal(size)) * np.sqrt(0.5) * 2.0
        noise = (rng.standard_normal(size) + 1j * rng.standard_normal(size)) * np.sqrt(0.5)
        synthetic = (rng.standard_normal(size) + 1j * rng.standard_normal(size)) * np.sqrt(0.5)
        test, reference = recorrupted_pair(signal + noise, synthetic, 1.0)
        betas = np.linspace(0.5, 1.0, 51)
        oracle = [np.mean(np.abs(beta * test - signal) ** 2) for beta in betas]
        independent = [np.mean(np.abs(beta * test - reference) ** 2) for beta in betas]
        shared = [np.mean(np.abs(beta * test - test) ** 2) for beta in betas]
        self.assertAlmostEqual(betas[np.argmin(independent)], betas[np.argmin(oracle)], delta=0.011)
        self.assertEqual(betas[np.argmin(shared)], 1.0)

    def test_rejects_invalid_alpha_and_shapes(self) -> None:
        """Nonpositive alpha and mismatched shapes are refused."""

        with self.assertRaises(ValueError):
            recorrupted_pair(np.zeros(3), np.zeros(3), 0.0)
        with self.assertRaises(ValueError):
            recorrupted_pair(np.zeros(3), np.zeros(4), 1.0)
        with self.assertRaises(ValueError):
            split_noise_variance_factors(-1.0)


class ReadoutShapedNoiseTest(unittest.TestCase):
    """Synthetic noise must reproduce the readout variance profile."""

    def test_image_variance_follows_profile_with_white_coils(self) -> None:
        """Coil images have variance ``P(x)`` and identity coil covariance."""

        profile = _bell_profile(64)
        noise = readout_shaped_noise(np.random.default_rng(1), (64, 80, 60, 3), profile)
        images = _readout_images(noise)
        measured = np.mean(np.abs(images) ** 2, axis=(1, 2, 3))
        np.testing.assert_allclose(measured, profile, rtol=0.05)
        rows = images.reshape(-1, 3)
        covariance = rows.conj().T @ rows / rows.shape[0]
        np.testing.assert_allclose(covariance, np.mean(profile) * np.eye(3), atol=0.02)

    def test_shaping_is_needed_for_positionwise_independence(self) -> None:
        """A flat synthetic noise of equal mean leaves position-wise correlation."""

        profile = _bell_profile(64)
        shape = (64, 100, 80, 1)
        acquisition = readout_shaped_noise(np.random.default_rng(2), shape, profile)
        shaped = readout_shaped_noise(np.random.default_rng(3), shape, profile)
        flat = readout_shaped_noise(np.random.default_rng(4), shape, np.full(64, np.mean(profile)))

        def center_cross(synthetic: np.ndarray) -> float:
            """Return the test/reference cross-covariance at the centre position."""

            test, reference = recorrupted_pair(acquisition, synthetic, 1.0)
            a = _readout_images(test)[32]
            b = _readout_images(reference)[32]
            return float(np.real(np.mean(np.conj(a) * b)) / profile[32])

        self.assertLess(abs(center_cross(shaped)), 0.03)
        self.assertGreater(center_cross(flat), 0.2)


class AirNoiseProfileTest(unittest.TestCase):
    """The air-voxel estimator must recover ``P(x)`` next to an object."""

    def test_profile_recovered_beside_object(self) -> None:
        """A central object is masked out and the profile is recovered."""

        positions = 64
        profile = _bell_profile(positions)
        kspace_noise = readout_shaped_noise(np.random.default_rng(6), (positions, 96, 48, 4), profile)
        images = _readout_images(kspace_noise)
        images[16:48, 30:66, 12:36, :] += 40.0  # object occupying the centre of every axis
        mask = air_mask_from_coil_images(images, dilation_voxels=3)
        self.assertFalse(mask[32, 48, 24])
        self.assertTrue(mask[32, 2, 2])
        estimate, record = readout_noise_profile_from_air(images, mask, smoothing_positions=3)
        np.testing.assert_allclose(estimate[4:-4], profile[4:-4], rtol=0.06)
        self.assertAlmostEqual(record["median_to_quartile_estimate_ratio_median"], 1.0, delta=0.05)

    def test_discarded_channels_ignore_signal_in_air(self) -> None:
        """Ghost signal in air inflates retained channels but not the complement."""

        positions = 48
        profile = _bell_profile(positions)
        rng = np.random.default_rng(7)
        images = _readout_images(readout_shaped_noise(rng, (positions, 64, 32, 8), profile))
        basis = np.linalg.qr(rng.standard_normal((8, 3)) + 1j * rng.standard_normal((8, 3)))[0]
        ghost = rng.standard_normal((positions, 64, 32)) * np.sqrt(profile)[:, None, None]
        images[:, :40, :, :] += 3.0 * ghost[:, :40, :, None] * basis[:, 0].conj()[None, None, None, :]
        mask = np.ones(images.shape[:3], dtype=bool)
        retained, _ = readout_noise_profile_from_air(images @ basis, mask, smoothing_positions=3)
        complement = orthogonal_complement(basis)
        clean, _ = readout_noise_profile_from_air(images @ complement, mask, smoothing_positions=3)
        self.assertGreater(float(np.mean(retained / profile)), 1.15)
        np.testing.assert_allclose(clean[4:-4], profile[4:-4], rtol=0.06)

    def test_rejects_mismatched_mask(self) -> None:
        """A mask of the wrong shape is refused."""

        with self.assertRaises(ValueError):
            readout_noise_profile_from_air(np.zeros((4, 4, 4, 2)), np.ones((4, 4, 3), dtype=bool))


class OrthogonalComplementTest(unittest.TestCase):
    """The discarded-channel basis must be orthonormal and orthogonal to the kept one."""

    def test_complement_is_orthonormal_and_orthogonal(self) -> None:
        """Complete a random orthonormal basis; a square basis has no complement."""

        rng = np.random.default_rng(8)
        basis = np.linalg.qr(rng.standard_normal((8, 3)) + 1j * rng.standard_normal((8, 3)))[0]
        complement = orthogonal_complement(basis)
        self.assertEqual(complement.shape, (8, 5))
        np.testing.assert_allclose(complement.conj().T @ complement, np.eye(5), atol=1e-5)
        np.testing.assert_allclose(basis.conj().T @ complement, 0.0, atol=1e-5)
        self.assertIsNone(orthogonal_complement(np.eye(4)))
        with self.assertRaises(ValueError):
            orthogonal_complement(2.0 * basis)


if __name__ == "__main__":
    unittest.main()
