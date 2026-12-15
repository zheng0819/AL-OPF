# AL-OPF

Code for **Adaptive Local Orthogonal Plane Fusion (AL-OPF)** for LiDAR-based 3D object detection.
AL-OPF combines Adaptive Local Region Partition (ALRP), Single-Plane Feature Extraction (SPFE), and Voxel-Feature-Guided Orthogonal Feature Aggregation (VFOFA).

## nuScenes validation results

Each row reports the results of the linked checkpoint on the 6,019 nuScenes validation keyframes.

| Model | mAP (%) ↑ | NDS (%) ↑ | mATE ↓ | mASE ↓ | mAOE ↓ | mAVE ↓ | mAAE ↓ | Checkpoint |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| HEDNet-nusc + AL-OPF | 68.33 | 72.26 | 0.2646 | 0.2494 | 0.2735 | 0.2340 | 0.1692 | [Download](https://github.com/zheng0819/AL-OPF/releases/download/nuscenes-val-v1/hednet-nusc-alopf-nuscenes-val.pth) |
| VoxelNeXt + AL-OPF | 61.71 | 67.65 | 0.2976 | 0.2513 | 0.3722 | 0.2158 | 0.1841 | [Download](https://github.com/zheng0819/AL-OPF/releases/download/nuscenes-val-v1/voxelnext-alopf-nuscenes-val.pth) |
| LION-Mamba + AL-OPF | 68.69 | 72.75 | 0.2612 | 0.2398 | 0.2584 | 0.2222 | 0.1779 | [Download](https://github.com/zheng0819/AL-OPF/releases/download/nuscenes-val-v1/lion-mamba-alopf-nuscenes-val.pth) |

mATE is measured in meters, mAOE in radians, and mAVE in meters per second. mASE and mAAE are unitless.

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
