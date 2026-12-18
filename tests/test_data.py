import nibabel as nib
import numpy as np
import pytest
import torch

from mri_diffusion import config
from mri_diffusion.data import (SliceDataset, fit_to_square, normalize, pad_to_square, save_split,
                                split_subjects, subject_of)
from mri_diffusion.degradation import degrade, make_condition


def write_cache(path, count=4, size=64, bands=True):
    rng = np.random.default_rng(0)
    arrays = dict(images=rng.random((count, size, size)).astype(np.float16),
                  subjects=np.array(["sub-1"] * count), files=np.array(["a.nii.gz"] * count),
                  orientations=np.array(["axial"] * count), indices=np.arange(count))
    if bands:
        arrays["bands"] = rng.random((count, size, size)).astype(np.float16)
    np.savez(path, **arrays)


def test_split_has_no_subject_in_two_groups():
    subjects = [f"sub-{i:02d}" for i in range(78)]
    splits = split_subjects(subjects, 0.15, 0.15, seed=23)
    groups = [set(splits[name]) for name in ("train", "val", "test")]
    assert sum(len(g) for g in groups) == 78
    assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
    assert splits == split_subjects(subjects, 0.15, 0.15, seed=23)


def test_pilot_split_keeps_one_subject_for_val_and_test():
    splits = split_subjects([f"sub-{i:02d}" for i in range(10)], 0.15, 0.15, seed=23)
    assert [len(splits[s]) for s in ("train", "val", "test")] == [8, 1, 1]


def test_subject_id_comes_from_the_bids_path():
    assert subject_of("ds005216/sub-12/anat/sub-12_acq-mp2rage_T1w.nii.gz") == "sub-12"


def test_normalize_maps_to_zero_one():
    volume = np.random.default_rng(0).normal(100, 20, size=(10, 10, 10)).astype(np.float32)
    out = normalize(volume)
    assert out.min() == 0.0 and out.max() == 1.0


def test_fit_to_square_keeps_the_aspect_ratio():
    out = fit_to_square(np.ones((200, 100), dtype=np.float32), 256)
    assert out.shape == (256, 256)
    assert np.count_nonzero(out.any(axis=0)) == 128


def test_pad_to_square_keeps_every_pixel_of_a_small_slice():
    image = np.arange(200 * 150, dtype=np.float32).reshape(200, 150)
    out = pad_to_square(image, 256)
    assert out.shape == (256, 256) and np.array_equal(out[28:228, 53:203], image)
    wide = pad_to_square(np.ones((300, 100), dtype=np.float32), 256)
    assert wide.shape == (256, 256) and np.count_nonzero(wide.any(axis=0)) == 100


def test_degradation_gives_the_1_25_mm_grid_and_repeats_with_the_same_seed():
    band = np.random.default_rng(0).random((256, 256)).astype(np.float32)
    lr1 = degrade(band, np.random.default_rng(5))
    lr2 = degrade(band, np.random.default_rng(5))
    assert lr1.shape == (205, 205) and np.array_equal(lr1, lr2)
    assert 0.0 <= lr1.min() and lr1.max() <= 1.0
    assert make_condition(lr1, 256).shape == (256, 256)


def test_degradation_keeps_the_mean_and_adds_the_asked_noise():
    band = np.full((256, 256), 0.5, dtype=np.float32)
    clean = degrade(band, np.random.default_rng(0), noise_sigma=0.0)
    assert np.allclose(clean, 0.5, atol=1e-5)
    noisy = degrade(band, np.random.default_rng(0), noise_sigma=0.05)
    # at this signal to noise ratio the Rician noise is close to Gaussian
    assert abs(noisy.std() - 0.05) < 0.005


def test_fixed_noise_dataset_gives_the_same_pair_twice(tmp_path):
    write_cache(tmp_path / "val.npz")
    dataset = SliceDataset(tmp_path / "val.npz", fixed_noise=True)
    hr, cond = dataset[2]
    assert hr.shape == (1, 64, 64) and torch.equal(cond, dataset[2][1])
    assert hr.min() >= -1 and hr.max() <= 1
    _, lr, condition = dataset.pair(2)
    assert lr.shape == (51, 51) and condition.shape == (64, 64)


def test_training_dataset_draws_new_noise(tmp_path):
    write_cache(tmp_path / "train.npz")
    dataset = SliceDataset(tmp_path / "train.npz", fixed_noise=False)
    assert not torch.equal(dataset[1][1], dataset[1][1])


def test_a_cache_of_the_old_degradation_is_refused(tmp_path):
    write_cache(tmp_path / "train.npz", bands=False)
    with pytest.raises(ValueError, match="prepare_data"):
        SliceDataset(tmp_path / "train.npz", fixed_noise=False)


def test_a_volume_becomes_1mm_hr_and_1_25mm_lr_slices(tmp_path):
    volume = np.random.default_rng(3).random((50, 60, 45)).astype(np.float32) * 1000
    path = tmp_path / "sub-1" / "anat" / "sub-1_T1w.nii.gz"
    path.parent.mkdir(parents=True)
    nib.save(nib.Nifti1Image(volume, np.diag([0.8, 0.8, 0.8, 1.0])), str(path))
    count = save_split([path], tmp_path / "test.npz")
    assert count == 3 * config.SLICES_PER_ORIENTATION
    dataset = SliceDataset(tmp_path / "test.npz", fixed_noise=True)
    hr, lr, condition = dataset.pair(0)
    assert hr.shape == condition.shape == (256, 256) and lr.shape == (205, 205)
    # the 1.0 mm grid of a 0.8 mm volume of 50 x 60 x 45 voxels is 40 x 48 x 36
    rows = np.flatnonzero(dataset.images[0].astype(np.float32).any(axis=1))
    assert len(rows) == 48
