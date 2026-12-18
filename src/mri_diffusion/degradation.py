"""Synthetic 1.5T-like images.

The LR image of a slice is its 1.5T-like band (fields.py) cut in k-space to
the grid of 1.25 mm pixels, 205 x 205 for 256 x 256, with complex Gaussian
noise. Taking the magnitude of the noisy complex image gives the Rician noise
of a magnitude MR image (Gudbjartsson & Patz 1995).
"""

import cv2
import numpy as np

from mri_diffusion import config
from mri_diffusion.fields import resample


def lr_size(size, target_voxel=config.TARGET_VOXEL_MM, input_voxel=config.INPUT_VOXEL_MM):
    """Pixels of the 1.5T-like grid for `size` pixels of the 1.0 mm grid, 205 for 256."""
    return max(1, round(size * target_voxel / input_voxel))


def degrade(band, rng, noise_sigma=config.NOISE_SIGMA):
    """1.5T-like LR slice with lr_size pixels per side, from a band slice in [0, 1].

    noise_sigma is the standard deviation of the real and of the imaginary
    part of the noise, on the normalized scale. A 2D image without a band of
    its own, such as a Kaggle image, is its own band, and the cut in k-space
    removes its finer detail.
    """
    height, width = band.shape
    shape = (lr_size(height), lr_size(width))
    # one thread, as several data loader workers run this at once
    lr = resample(np.asarray(band, dtype=np.float32), shape, workers=1)
    if noise_sigma > 0:
        noise = rng.standard_normal((2, *shape))
        lr = np.abs(lr + noise_sigma * (noise[0] + 1j * noise[1]))
    else:
        lr = lr.real
    return np.clip(lr, 0.0, 1.0).astype(np.float32)


def upscale(lr, size, method=cv2.INTER_CUBIC):
    """Interpolate an LR image back to size x size."""
    resized = cv2.resize(lr, (size, size), interpolation=method)
    return np.clip(resized, 0.0, 1.0).astype(np.float32)


def make_condition(lr, size):
    # SR3 (Saharia et al. 2023) feeds the network the LR image after bicubic
    # upsampling, so it has the same size as the image being generated
    return upscale(lr, size, cv2.INTER_CUBIC)
