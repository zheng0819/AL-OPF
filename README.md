# AL-OPF

Code for **Adaptive Local Orthogonal Plane Fusion (AL-OPF)** for LiDAR-based 3D object detection.
Paper: **Orthogonal Plane Fusion of Sparse Features via Adaptive Local Region Partitioning for 3D Object Detection**.
AL-OPF combines Adaptive Local Region Partition (ALRP), Single-Plane Feature Extraction (SPFE), and Voxel-Feature-Guided Orthogonal Feature Aggregation (VFOFA).

## Available integrations

| Integration | Dataset | Voxel size (m) | Epochs | Setup |
| --- | --- | --- | --- | --- |
| HEDNet-nusc + AL-OPF | nuScenes | 0.075 × 0.075 × 0.2 | 20 | [Instructions](HEDNet-nusc-ALOPF/README.md) |
| VoxelNeXt + AL-OPF | nuScenes | 0.075 × 0.075 × 0.2 | 20 | [Instructions](VoxelNeXt-ALOPF/README.md) |

LION-Mamba and CasPV integrations are pending confirmation of their final source versions.

This repository contains the AL-OPF backbones, configurations, and integration files. `prepare.py` combines them with a **pinned upstream revision** to create a complete training/evaluation project:

```bash
git clone https://github.com/zheng0819/AL-OPF.git
cd AL-OPF
python prepare.py HEDNet-nusc-ALOPF ../hednet-alopf
python prepare.py VoxelNeXt-ALOPF ../voxelnext-alopf
```

Git and Python 3.8+ are sufficient for this preparation step. Use Linux, an NVIDIA GPU, and a CUDA toolkit for training and evaluation. Install each project in its **own environment**. Model-specific instructions below cover dependencies, nuScenes preparation, training, and evaluation.

## Environment and dataset

- HEDNet-nusc: reference environment Python 3.8, PyTorch 1.10.0 / CUDA 11.3, spconv 2.x, mmcv-full 1.3.17, and mmdet 2.11.0. Use the pinned repository's bundled `mmdet3d`.
- VoxelNeXt: OpenPCDet-based HEDNet development snapshot used by the archived experiment, spconv 2.x, and `torch-scatter`. The configuration selects the VoxelNeXt detector. See its setup page for a compatible starting environment.
- Download **nuScenes v1.0-trainval** from the [official nuScenes website](https://www.nuscenes.org/nuscenes). Both integrations use ten-sweep inputs and the standard train/validation split. Generate metadata separately for MMDetection3D and OpenPCDet; their `.pkl` files are not interchangeable.

The paper uses a point-cloud range of `[-54, -54, -5, 54, 54, 3]`, eight RTX 4090D GPUs, and no test-time augmentation for these two integrations.

## Release status

This initial source release was organized from local experimental code. It includes no datasets or trained checkpoints. Python syntax, active-definition preservation, configuration paths, and integration with the pinned upstream files were checked. CUDA compilation, GPU inference, and full retraining have **not** been run for this release; no reproduced accuracy is claimed. See [source and validation notes](SOURCE_NOTES.md).

## Acknowledgements and license

Built on [HEDNet-nusc](https://github.com/zhanggang001/HEDNet-nusc), [HEDNet / OpenPCDet](https://github.com/zhanggang001/HEDNet), and [VoxelNeXt](https://github.com/JIA-Lab-research/VoxelNeXt). Please also cite their original papers when using the corresponding integration.

Released under [Apache-2.0](LICENSE). Upstream license files are retained in each integration folder; upstream components keep their original notices and license terms.
