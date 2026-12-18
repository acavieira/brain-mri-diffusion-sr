import numpy as np

from mri_diffusion.fields import grid_shape, resample, simulate_volume


def test_resample_keeps_the_mean():
    image = np.random.default_rng(0).random((64, 80)).astype(np.float32)
    out = resample(image, (51, 64))
    assert out.shape == (51, 64)
    assert abs(out.real.mean() - image.mean()) < 1e-4


def test_grid_keeps_the_field_of_view():
    assert grid_shape((352, 352, 288), (0.6, 0.6, 0.6), 1.0) == (211, 211, 173)


def test_simulated_volumes_are_on_the_1mm_grid():
    volume = np.random.default_rng(1).random((50, 60, 40)).astype(np.float32)
    target, band = simulate_volume(volume, (0.8, 0.8, 0.8))
    assert target.shape == band.shape == (40, 48, 32)
    assert 0.0 <= band.min() and band.max() <= 1.0


def test_the_band_has_less_fine_detail_than_the_target():
    volume = np.random.default_rng(2).random((64, 64, 64)).astype(np.float32)
    target, band = simulate_volume(volume, (0.6, 0.6, 0.6))
    for axis in range(3):
        assert np.abs(np.diff(band, axis=axis)).mean() < np.abs(np.diff(target, axis=axis)).mean()


def test_the_same_voxel_size_keeps_the_volume():
    volume = 0.1 + 0.8 * np.random.default_rng(3).random((32, 32, 32)).astype(np.float32)
    target, band = simulate_volume(volume, (1.0, 1.0, 1.0), target_voxel=1.0, input_voxel=1.0)
    assert np.allclose(target, volume, atol=1e-5) and np.allclose(band, volume, atol=1e-5)
