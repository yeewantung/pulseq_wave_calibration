"""Independent-noise test/reference split for fully sampled R1 sweep sources.

A fully sampled R1 acquisition ``y = s + n`` is split into a test source
``a = y + alpha * z`` and a reference source ``b = y - z / alpha``. The
synthetic noise ``z`` is drawn with the same per-sample covariance as the
acquisition noise ``n``. The cross-covariance of the two noise terms is
``Cov(n) - Cov(z) = 0``; for Gaussian thermal noise they are therefore
independent (recorrupted-to-recorrupted splitting, Pang et al., CVPR 2021).

A reconstruction computed only from ``a`` can then be scored against ``b``:
``E||x(lambda) - b||^2 = E||x(lambda) - s||^2 + E||n_b||^2``. The second term
does not depend on lambda, so the minimizing lambda is unbiased while the
reference remains a fully sampled R1 image. Scoring against the test source
itself, as the earlier sweeps did, rewards keeping the reference's own noise
and biases the selected lambda low.

The split operates on noise-prewhitened, orthonormally compressed k-space, so
the acquisition noise is white across virtual coils. Its absolute level must
be measured in the imaging data, because the noise-adjust scan only fixes the
coil covariance shape. The receiver anti-aliasing filter also shapes the noise
along the readout: on the 2026-08-21 Prisma data the noise power falls
continuously across the readout-oversampling band, so oversampling bins
underestimate the in-FOV noise by roughly 1.5-1.7x, and no k-space corner
reaches a white-noise plateau. The estimator here therefore uses air voxels of
the whitened coil images and resolves the variance as a function of the
readout position, ``P(x)``. The synthetic noise is shaped with the same
``P(x)``, so the test/reference cross-covariance vanishes at every position.
Phase-encoding lines are separate acquisitions and stay white.

``P(x)`` is measured on the whitened channels that PCA compression discards.
Thermal noise has the same variance in every orthonormal channel, but PCA
concentrates object signal, including ghosts in air, in the retained
channels. On the 2026-08-21 GRE source the retained 24 channels overestimate
the air noise by ~29% near the head (median/quartile ratio 1.022), whereas the
20 discarded channels give Rayleigh-consistent statistics (ratio 1.003).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def recorrupted_pair(
    data: np.ndarray, noise: np.ndarray, alpha: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return the independent-noise test and reference sources.

    Args:
        data: Measured fully sampled k-space ``y`` (any shape).
        noise: Synthetic noise ``z`` with the same shape and per-sample
            covariance as the acquisition noise in ``data``.
        alpha: Positive split factor. The test noise variance becomes
            ``(1 + alpha**2)`` and the reference noise variance
            ``(1 + 1 / alpha**2)`` times the acquisition noise variance.

    Returns:
        ``(test, reference) = (y + alpha z, y - z / alpha)`` as complex64.

    Raises:
        ValueError: If shapes differ, ``alpha`` is not finite and positive,
            or the inputs contain non-finite values.
    """

    value = float(alpha)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError("The recorrupted split factor alpha must be finite and positive.")
    measured = np.asarray(data)
    synthetic = np.asarray(noise)
    if measured.shape != synthetic.shape:
        raise ValueError(f"Data shape {measured.shape} differs from noise shape {synthetic.shape}.")
    if not np.isfinite(measured).all() or not np.isfinite(synthetic).all():
        raise ValueError("Recorrupted split inputs must be finite.")
    test = (measured + np.float32(value) * synthetic).astype(np.complex64, copy=False)
    reference = (measured - synthetic / np.float32(value)).astype(np.complex64, copy=False)
    return test, reference


def split_noise_variance_factors(alpha: float) -> dict[str, float]:
    """Return the noise-variance multipliers of the recorrupted split.

    Args:
        alpha: Positive split factor.

    Returns:
        Test and reference variance factors relative to the acquisition noise.

    Raises:
        ValueError: If ``alpha`` is not finite and positive.
    """

    value = float(alpha)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError("The recorrupted split factor alpha must be finite and positive.")
    return {
        "test_noise_variance_factor": 1.0 + value**2,
        "reference_noise_variance_factor": 1.0 + 1.0 / value**2,
    }


def orthogonal_complement(basis: np.ndarray) -> np.ndarray | None:
    """Return an orthonormal basis of the channels discarded by coil compression.

    Args:
        basis: ``(physical, virtual)`` orthonormal compression basis.

    Returns:
        ``(physical, physical - virtual)`` orthonormal complement, or ``None``
        when no channel is discarded.

    Raises:
        ValueError: If ``basis`` is not two-dimensional with orthonormal columns.
    """

    basis = np.asarray(basis, dtype=np.complex128)
    if basis.ndim != 2 or basis.shape[1] > basis.shape[0]:
        raise ValueError("Compression basis must be a (physical, virtual) matrix.")
    if np.max(np.abs(basis.conj().T @ basis - np.eye(basis.shape[1]))) > 1e-4:
        raise ValueError("Compression basis columns must be orthonormal.")
    discarded = basis.shape[0] - basis.shape[1]
    if discarded == 0:
        return None
    projector = np.eye(basis.shape[0]) - basis @ basis.conj().T
    # The projector's unit eigenvalues span the complement.
    vectors = np.linalg.eigh(0.5 * (projector + projector.conj().T))[1][:, -discarded:]
    return vectors.astype(np.complex64)


def air_mask_from_coil_images(
    coil_images: np.ndarray,
    *,
    threshold_fraction: float = 0.1,
    smoothing_voxels: int = 9,
    dilation_voxels: int = 12,
) -> np.ndarray:
    """Return voxels far from the object for noise estimation.

    Args:
        coil_images: Coil-last complex images ``(X, Y, Z, coils)``.
        threshold_fraction: Object threshold relative to the 99th percentile
            of the smoothed root-sum-of-squares image.
        smoothing_voxels: Uniform-filter width applied before thresholding.
        dilation_voxels: Isotropic dilation of the object support, so object
            edges and nearby ringing are excluded.

    Returns:
        Boolean air mask ``(X, Y, Z)``.

    Raises:
        ValueError: If the images are not four-dimensional.
    """

    from scipy import ndimage

    images = np.asarray(coil_images)
    if images.ndim != 4:
        raise ValueError("Coil images must have shape (X, Y, Z, coils).")
    rss = np.sqrt(np.sum(np.abs(images) ** 2, axis=-1, dtype=np.float64))
    smooth = ndimage.uniform_filter(rss, int(smoothing_voxels))
    support = smooth > float(threshold_fraction) * float(np.percentile(smooth, 99))
    support = ndimage.binary_dilation(support, iterations=int(dilation_voxels))
    return ~support


def readout_noise_profile_from_air(
    coil_images: np.ndarray,
    air_mask: np.ndarray,
    *,
    minimum_samples_per_position: int = 2000,
    smoothing_positions: int = 9,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Estimate the whitened per-voxel noise variance versus readout position.

    Air voxels of whitened coil images contain circular complex Gaussian
    noise, so ``|v|^2`` is exponential with mean ``P(x)``. The 25th percentile
    gives ``P = q25 / -ln(0.75)``, which is less sensitive to residual
    phase-encoding ghosts than the mean. The median-based estimate is kept as
    a consistency check; their ratio is 1 for pure noise.

    Args:
        coil_images: Whitened coil-last images ``(X, Y, Z, coils)`` from a
            centered orthonormal FFT, readout on axis 0.
        air_mask: Boolean ``(X, Y, Z)`` noise-only voxels.
        minimum_samples_per_position: Fewest air samples (voxels x coils)
            accepted for one readout position; sparser positions are
            interpolated from their neighbours.
        smoothing_positions: Moving-average width along the readout.

    Returns:
        Smoothed positive ``P(x)`` of length ``X`` and a diagnostics record.

    Raises:
        ValueError: If shapes disagree or too few positions have air samples.
    """

    images = np.asarray(coil_images)
    mask = np.asarray(air_mask, dtype=bool)
    if images.ndim != 4 or mask.shape != images.shape[:3]:
        raise ValueError("Air mask must match the spatial shape of the coil images.")
    positions = images.shape[0]
    quartile_based = np.full(positions, np.nan)
    median_based = np.full(positions, np.nan)
    counts = np.zeros(positions, dtype=np.int64)
    for x in range(positions):
        values = np.abs(images[x][mask[x]]) ** 2
        counts[x] = values.size
        if values.size >= int(minimum_samples_per_position):
            quartile_based[x] = float(np.percentile(values, 25)) / -math.log(0.75)
            median_based[x] = float(np.median(values)) / math.log(2.0)
    valid = np.isfinite(quartile_based)
    if np.count_nonzero(valid) < positions // 2:
        raise ValueError("Too few readout positions contain enough air voxels.")
    index = np.arange(positions)
    filled = np.interp(index, index[valid], quartile_based[valid])
    width = max(1, int(smoothing_positions))
    padded = np.pad(filled, (width // 2, width - 1 - width // 2), mode="edge")
    smooth = np.convolve(padded, np.ones(width) / width, mode="valid")
    if smooth.shape != (positions,) or not np.all(smooth > 0):
        raise ValueError("The estimated readout noise profile is invalid.")
    ratio = median_based[valid] / quartile_based[valid]
    return smooth, {
        "estimator": "per-position 25th percentile of |whitened air voxel|^2 / -ln(0.75)",
        "positions": int(positions),
        "valid_positions": int(np.count_nonzero(valid)),
        "minimum_samples_per_position": int(minimum_samples_per_position),
        "smoothing_positions": width,
        "air_voxel_fraction": float(mask.mean()),
        "air_samples_per_valid_position_min": int(counts[valid].min()),
        "mean_variance": float(np.mean(smooth)),
        "center_variance": float(smooth[positions // 2]),
        "edge_to_center_ratio": float(0.5 * (smooth[0] + smooth[-1]) / smooth[positions // 2]),
        "median_to_quartile_estimate_ratio_median": float(np.median(ratio)),
        "median_to_quartile_estimate_ratio_p95": float(np.percentile(ratio, 95)),
    }


def readout_shaped_noise(
    rng: np.random.Generator,
    shape: tuple[int, int, int, int],
    profile: np.ndarray,
) -> np.ndarray:
    """Draw coil-white k-space noise with a readout-position variance profile.

    White noise is drawn in the hybrid ``(x, ky, kz, coil)`` space, scaled by
    ``sqrt(P(x))``, and transformed to ``kx`` with a centered orthonormal FFT.

    Args:
        rng: NumPy random generator; the draw order is deterministic.
        shape: Output ``(readout, lin, par, coils)`` shape.
        profile: Per-position whitened noise variance ``P(x)``, length
            ``shape[0]``.

    Returns:
        complex64 k-space noise in RO/LIN/PAR/COIL order whose coil images have
        per-voxel variance ``P(x)`` and identity coil covariance.

    Raises:
        ValueError: If the profile does not match the readout dimension or is
            negative.
    """

    variance = np.asarray(profile, dtype=np.float64)
    if len(shape) != 4 or variance.shape != (shape[0],) or np.any(variance < 0):
        raise ValueError("The noise profile must be nonnegative with one value per readout position.")
    white = (
        rng.standard_normal(shape, dtype=np.float32) + 1j * rng.standard_normal(shape, dtype=np.float32)
    ) * np.float32(math.sqrt(0.5))
    hybrid = white * np.sqrt(variance).astype(np.float32)[:, None, None, None]
    kspace = np.fft.fftshift(np.fft.fft(np.fft.ifftshift(hybrid, axes=0), axis=0, norm="ortho"), axes=0)
    return np.asarray(kspace, dtype=np.complex64)
