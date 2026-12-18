"""3T-like and 1.5T-like versions of a 9.4T volume, made in k-space.

A scanner samples k-space, and how far from the centre it samples sets its
voxel size. A scanner with bigger voxels is therefore simulated by keeping
only the centre of the k-space of the 9.4T volume, as de Leeuw den Bouter et
al. (2022) do for low-field MRI. The 3T-like target keeps the band of 1.0 mm
voxels and the 1.5T-like input the band of 1.25 mm voxels, the voxel sizes of
the ADNI MP-RAGE at 3T and at 1.5T (Jack et al. 2008). Both bands are cut in
3D, so a slice is also thicker, and both stay on the same 1.0 mm grid with the
same field of view.
"""

import numpy as np
from scipy import fft

from mri_diffusion import config


def crop_or_pad(spectrum, shape):
    """The central part of a centred spectrum, with zeros where `shape` is larger.

    The zero frequency of a centred spectrum of length n is at n // 2, and it
    stays at that place for the new length.
    """
    out = np.zeros(shape, dtype=spectrum.dtype)
    src, dst = [], []
    for n_in, n_out in zip(spectrum.shape, shape):
        if n_out <= n_in:
            start = n_in // 2 - n_out // 2
            src.append(slice(start, start + n_out))
            dst.append(slice(0, n_out))
        else:
            start = n_out // 2 - n_in // 2
            src.append(slice(0, n_in))
            dst.append(slice(start, start + n_in))
    out[tuple(dst)] = spectrum[tuple(src)]
    return out


def resample(array, shape, workers=-1):
    """Resample a 2D or 3D array to `shape` through k-space, keeping its mean intensity.

    The result is complex, as the inverse transform of a cropped spectrum is
    not exactly real. workers is the number of threads of the transforms, -1
    for all.
    """
    spectrum = fft.fftshift(fft.fftn(array, workers=workers))
    out = fft.ifftn(fft.ifftshift(crop_or_pad(spectrum, shape)), workers=workers)
    return out * float(np.prod(shape) / np.prod(array.shape))


def lowpass(array, factor):
    """Keep the k-space band of voxels `factor` times bigger, on the same grid."""
    small = tuple(max(1, round(n / factor)) for n in array.shape)
    spectrum = fft.fftshift(fft.fftn(array, workers=-1))
    band = crop_or_pad(crop_or_pad(spectrum, small), array.shape)
    return fft.ifftn(fft.ifftshift(band), workers=-1)


def grid_shape(shape, zooms, voxel):
    """Voxels along each axis when the same field of view is sampled every `voxel` mm."""
    return tuple(max(1, round(n * z / voxel)) for n, z in zip(shape, zooms))


def simulate_volume(volume, zooms, target_voxel=config.TARGET_VOXEL_MM,
                    input_voxel=config.INPUT_VOXEL_MM):
    """3T-like target and 1.5T-like band of a normalized 9.4T volume, both in [0, 1].

    zooms is the voxel size of `volume` in mm. Both outputs are on the grid of
    target_voxel mm.
    """
    shape = grid_shape(volume.shape, zooms, target_voxel)
    full = resample(np.asarray(volume, dtype=np.float32), shape)
    target = np.clip(full.real, 0.0, 1.0).astype(np.float32)
    band = np.clip(lowpass(full, input_voxel / target_voxel).real, 0.0, 1.0).astype(np.float32)
    return target, band
