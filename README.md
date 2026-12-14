# AL-OPF

Code for **Adaptive Local Orthogonal Plane Fusion (AL-OPF)** for LiDAR-based 3D object detection.
AL-OPF combines Adaptive Local Region Partition (ALRP), Single-Plane Feature Extraction (SPFE), and Voxel-Feature-Guided Orthogonal Feature Aggregation (VFOFA).

## Available integrations

| Integration | Dataset | Voxel size (m) | Epochs | Setup |
| --- | --- | --- | --- | --- |
| HEDNet-nusc + AL-OPF | nuScenes | 0.075 × 0.075 × 0.2 | 20 | [Instructions](HEDNet-nusc-ALOPF/README.md) |
| VoxelNeXt + AL-OPF | nuScenes | 0.075 × 0.075 × 0.2 | 20 | [Instructions](VoxelNeXt-ALOPF/README.md) |

This repository provides AL-OPF implementations for HEDNet-nusc and VoxelNeXt. Run `prepare.py` to download the corresponding framework and apply the AL-OPF modules and configurations:

```bash
git clone https://github.com/zheng0819/AL-OPF.git
cd AL-OPF
python prepare.py HEDNet-nusc-ALOPF ../hednet-alopf
python prepare.py VoxelNeXt-ALOPF ../voxelnext-alopf
```

The preparation script requires Git and Python 3.8+. Training and evaluation use Linux, an NVIDIA GPU, and CUDA. Follow the instructions linked above to set up a separate environment for each model.

## Environment and dataset

- HEDNet-nusc: Python 3.8, PyTorch 1.10.0 / CUDA 11.3, spconv 2.x, mmcv-full 1.3.17, mmdet 2.11.0, and the framework's bundled `mmdet3d`.
- VoxelNeXt: Python 3.8, PyTorch 1.10.0 / CUDA 11.3, spconv 2.x, and `torch-scatter`, using the OpenPCDet-based HEDNet framework.
- Download **nuScenes v1.0-trainval** from the [official nuScenes website](https://www.nuscenes.org/nuscenes). Both integrations use ten-sweep inputs and the standard train/validation split. Generate metadata with the preparation commands provided for each model.

The paper uses a point-cloud range of `[-54, -54, -5, 54, 54, 3]`, eight RTX 4090D GPUs, and no test-time augmentation for these two integrations.

## Acknowledgements and license

Built on [HEDNet-nusc](https://github.com/zhanggang001/HEDNet-nusc), [HEDNet / OpenPCDet](https://github.com/zhanggang001/HEDNet), and [VoxelNeXt](https://github.com/JIA-Lab-research/VoxelNeXt).

Licensed under [Apache-2.0](LICENSE). See each integration folder for upstream license notices.
