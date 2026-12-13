# ANDi

This repository contains the code for the [Unsupervised Anomaly Detection using Aggregated Normative Diffusion](https://arxiv.org/pdf/2312.01904.pdf) publication. Aggregated Normative Diffusion (ANDi) is made for detecting anomalies in brain MRI and is based on Denoising Diffusion Probabilistic Models. ANDi operates by aggregating differences between predicted denoising steps and ground truth backwards transitions. The model for ANDi has been trained on pyramidal Gaussian noise.

&nbsp;

![Workflow](andi_fig1.png)

First, we train a DDPM model using our proposed Gaussian pyramidal noise on healthy brain slices to approximate the normative distribution. In order to obtain an anomaly map for a possibly anomalous image, we first partially noise it using the Gaussian forward process (indicated by the gray arrow). We then calculate the pixel-wise Euclidean distance between the ground truth backwards transition and the denoising step for a partial range of t. The denoising step can be thought of as normative diffusion as it is taking one step
towards the normative distribution. Finally, using the geometric mean, we aggregate deviations over the time steps.

## Bender stage 1

Released-EMA reproduction runs on Bender CUDA through `python eval.py preflight --run-id UNIQUE_ID` and `python eval.py evaluate --run-id UNIQUE_ID --gate runs/PREFLIGHT_ID/gate.json`. These commands require the pinned runtime and environment. The exact allocation wrapper is `slurm/baseline.sbatch`; configuration is in `conf/baseline.json`. Deployment and GPU submission require stage review acceptance.

Read the [runtime contract](docs/runtime.md) for the module/venv lock, author and paired RNG protocols, parity gate, output storage, scoring, W&B and recovery. No training is required for this stage. Root `modules`, `diffusion` and `utils` imports remain compatible with the shared `andi` package.

The existing BraTS21 directory is linked at `data/BraTS21`; each subject directory contains its FLAIR, T1, T1ce, T2 and segmentation NIfTI files. The released checkpoint is linked at `checkpoints/232_ema_ckpt.pt`. Runtime code reads these inputs without moving or copying them. The checked-in splits preserve 938 training, 62 validation and 251 test subjects.

Historical training, preprocessing, registration and alternative baseline helpers remain available in source history and their original entry points. They are outside the stage 1 launch pipeline. In particular, do not run the historical preprocessing helper against the read-only linked dataset: its old default writes an LMDB beside raw data. Later training stages must configure independent scratch storage.

## Attribution

Original ANDi implementation: Alexander Frotscher. The original source attribution and history are preserved. This code is based on @dome272's [DDPM implementation](https://github.com/dome272/Diffusion-Models-pytorch). Alternative baseline implementations remain in [baselines](baselines).
