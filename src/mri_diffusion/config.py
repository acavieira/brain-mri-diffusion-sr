"""Every setting used by the scripts.

Change the values here instead of passing command-line arguments. The paths
and the number of training steps can also be set with environment variables,
which is easier on Colab where the data and the runs live on Google Drive.
"""

import os
from pathlib import Path


# Paths
# UltraCortex, OpenNeuro ds005216 version 1.0.0 (Mahler et al. 2025)
DATA_DIR = Path(os.environ.get("MRI_DATA_DIR", "data/ds005216"))
CACHE_DIR = Path(os.environ.get("MRI_CACHE_DIR", "data/cache"))
RUNS_DIR = Path(os.environ.get("MRI_RUNS_DIR", "runs"))
RUN_NAME = os.environ.get("MRI_RUN_NAME", "pilot")

# Subjects and splits
_subjects = os.environ.get("MRI_MAX_SUBJECTS", "10")
MAX_SUBJECTS = None if _subjects == "all" else int(_subjects)   # 10 for the pilot run, "all" for every subject
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15
SEED = 23

# Slices, same protocol as brain-mri-sr-baselines
ORIENTATIONS = ("axial", "coronal", "sagittal")
SLICES_PER_ORIENTATION = 30
IMAGE_SIZE = 256
LOW_PERCENTILE = 1.0
HIGH_PERCENTILE = 99.0

# Degradation. Every 9.4T volume gives a 3T-like target and a 1.5T-like input
# (fields.py), with the voxel sizes of the ADNI MP-RAGE at 3T and at 1.5T
# (Jack et al. 2008).
TARGET_VOXEL_MM = 1.0
INPUT_VOXEL_MM = 1.25
# Noise of the 1.5T-like input, as a fraction of the 1st to 99th percentile
# range. Background noise of 60 IXI T1 scans from the two 1.5T sites (Guy's and
# IOP), measured with scripts/calibrate_noise.py of brain-mri-slice-sampling.
# Validation and test use the median, training the 10th to 90th percentile.
NOISE_SIGMA = 0.00529
TRAIN_NOISE_RANGE = (0.00472, 0.00606)
BRAIN_THRESHOLD = 0.05     # HR pixels above this count as brain in psnr_brain

# Diffusion schedule (Ho et al. 2020)
TIMESTEPS = 1000
BETA_START = 1e-4
BETA_END = 0.02

# U-Net
BASE_CHANNELS = 64
CHANNEL_MULTS = (1, 2, 4, 4)   # feature maps of 256, 128, 64 and 32 pixels
RES_BLOCKS = 2
ATTENTION_RESOLUTIONS = (32,)
HEAD_CHANNELS = 64
DROPOUT = 0.1

# Training
BATCH_SIZE = 8
LEARNING_RATE = 1e-4
WARMUP_STEPS = 1000
TRAIN_STEPS = int(os.environ.get("MRI_TRAIN_STEPS", 40_000))   # the notebook sets 20k for the pilot
GRAD_CLIP = 1.0
EMA_DECAY = 0.999
USE_AMP = True             # mixed precision, only switched on with CUDA
NUM_WORKERS = 2            # 0 is safer on a Mac

# Validation and test sampling
VALIDATE_EVERY = 2000
VAL_SAMPLES = 16
VAL_SAMPLING_STEPS = 50
TEST_SAMPLING_STEPS = 100
TEST_SAMPLES = 4           # samples per test slice, evaluate.py reports one and their mean

# Applying the trained model to another 2D dataset (scripts/super_resolve_folder.py)
SR_INPUT_DIR = Path(os.environ.get("MRI_SR_INPUT_DIR", "data/kaggle"))
SR_OUTPUT_DIR = Path(os.environ.get("MRI_SR_OUTPUT_DIR", "data/kaggle_x2"))
SR_TARGET_SIZE = 256       # size the classifier will use, smaller images are super-resolved
SR_SAMPLES = 1             # samples averaged per image
SR_SAMPLING_STEPS = 50
SR_BATCH_SIZE = 8          # images of the same size are sampled together

# Every image of that dataset at the classifier size (scripts/super_resolve_all.py)
ALL_OUTPUT_DIR = Path(os.environ.get("MRI_ALL_OUTPUT_DIR", "data/kaggle_256"))
ALL_SAMPLES = 4            # samples averaged per image, as in the test
ALL_SAMPLING_STEPS = 50
