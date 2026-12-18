# Brain MRI super-resolution with a conditional diffusion model

A 2D conditional DDPM that turns a 1.5T-like brain MRI slice into a 3T-like
slice. Both are simulated from the 9.4 T UltraCortex images, and the model is
compared with bicubic and Lanczos interpolation on subjects it never saw.

```text
UltraCortex T1w volumes, 9.4 T
  -> split by subject (train / val / test)
  -> intensities in [0, 1], then cut in k-space to a 3T-like volume (1.0 mm
     voxels) and to the band of a 1.5T-like volume (1.25 mm voxels)
  -> 30 central slices per orientation, 1.0 mm pixels on 256 x 256
  -> LR: the 1.5T-like slice on a 205 x 205 grid, with the noise of real 1.5T scans
  -> condition: bicubic upsampled LR slice
  -> U-Net learns to predict v, a mix of the added noise and the HR slice
  -> DDIM sampling on the test subjects
  -> PSNR, SSIM against HR, next to bicubic and Lanczos
```

Why each piece is the way it is, with the papers behind it, is in
[docs/design.md](docs/design.md). The order to run things in, on the Mac and
on Colab, is in [docs/test_plan.md](docs/test_plan.md).

## Layout

```text
src/mri_diffusion/
  config.py        every setting, no command-line arguments
  data.py          find volumes, split by subject, cache slices, Dataset
  fields.py        3T-like and 1.5T-like volumes, cut in k-space
  degradation.py   1.5T-like LR slice with Rician noise
  model.py         conditional U-Net with dropout and self-attention
  diffusion.py     noise schedule, training loss, DDIM / DDPM sampler
  metrics.py       PSNR and SSIM, same definitions as the baselines
  utils.py         device, seeds, model from config, EMA
scripts/
  prepare_data.py  run once, writes data/cache/{train,val,test}.npz
  overfit_check.py learn 8 slices at 64 x 64, checks the pipeline
  train.py         training with EMA, validation and resumable checkpoints
  evaluate.py      test set, metrics per slice and per method, figures
  super_resolve_folder.py  x2 for small images, written for the x2 model of main
  super_resolve_all.py     every image of that dataset at 205 -> 256, with metrics
notebooks/
  colab.ipynb      data, training, evaluation and the Kaggle images on a Colab GPU
tests/             short pytest checks
docs/              design choices and test plan
```

## Running

```bash
pip install -r requirements.txt
python -m pytest
python scripts/prepare_data.py
python scripts/overfit_check.py
python scripts/train.py
python scripts/evaluate.py
python scripts/super_resolve_folder.py
python scripts/super_resolve_all.py
```

The dataset goes in `data/ds005216` with its BIDS folders (OpenNeuro
ds005216, version 1.0.0). `MAX_SUBJECTS` in `config.py` is 10 for the pilot,
set `MRI_MAX_SUBJECTS=all` to use every subject. Each run writes to `runs/<RUN_NAME>/`:

```text
config.json      settings used
log.csv          losses, validation PSNR and SSIM over training
last.pt          everything needed to resume
best.pt          EMA weights with the best validation psnr_brain
test/            metrics.csv, summary.csv, sr.npz (one sample, the mean of
                 TEST_SAMPLES samples and their spread) and example figures
```

`super_resolve_folder.py` applies `best.pt` to another folder of 2D images,
by default the Kaggle tumour images of brain-mri-few-shot-learning. Images
smaller than `SR_TARGET_SIZE` are enlarged x2 with the model and with
bicubic, the rest are copied, so the classifiers can be trained on the
original, bicubic and diffusion versions (see the end of `docs/test_plan.md`).
It was written for the x2 model of the main branch, and the notebook of this
branch does not use it.

`super_resolve_all.py` passes every image of that dataset through the model.
Each image is resized to 256 x 256 (its 3T-like HR), degraded like the
UltraCortex slices to 205 x 205 (its 1.5T-like LR) and enlarged back with
bicubic and with the model, so every class changes in the same way and every image gets PSNR and
SSIM against its HR.

## Related repositories

- [brain-mri-sr-baselines](https://github.com/acavieira/brain-mri-sr-baselines)
  uses the same normalization and metrics, with the x2 degradation of the
  main branch. `evaluate.py`
  also computes bicubic and Lanczos on exactly the same LR slices, so the
  comparison inside this repository is paired slice by slice.
- [brain-mri-few-shot-learning](https://github.com/acavieira/brain-mri-few-shot-learning)
  holds the tumour classifiers that will later receive the super-resolved
  images.
