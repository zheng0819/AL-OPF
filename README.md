# AL-OPF

**Adaptive Local Orthogonal Plane Fusion (AL-OPF)** groups sparse LiDAR voxels into local regions, extracts features from three orthogonal planes and fuses them with channel-wise gates.

## Results on nuScenes val

| Model | mAP (%) ↑ | NDS (%) ↑ | mATE (m) ↓ | mASE ↓ | mAOE (rad) ↓ | mAVE (m/s) ↓ | mAAE ↓ | Checkpoint |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| HEDNet-nusc + AL-OPF | 68.33 | 72.26 | 0.2646 | 0.2494 | 0.2735 | 0.2340 | 0.1692 | [Download](https://github.com/zheng0819/AL-OPF/releases/download/nuscenes-val-v1/hednet-nusc-alopf-nuscenes-val.pth) |
| VoxelNeXt + AL-OPF | 61.71 | 67.65 | 0.2976 | 0.2513 | 0.3722 | 0.2158 | 0.1841 | [Download](https://github.com/zheng0819/AL-OPF/releases/download/nuscenes-val-v1/voxelnext-alopf-nuscenes-val.pth) |
| LION-Mamba + AL-OPF | 68.69 | 72.75 | 0.2612 | 0.2398 | 0.2584 | 0.2222 | 0.1779 | [Download](https://github.com/zheng0819/AL-OPF/releases/download/nuscenes-val-v1/lion-mamba-alopf-nuscenes-val.pth) |

Scores are for the linked checkpoints. The paper reports the mean over three runs.

## Requirements

For installation, see [MMDetection](https://github.com/open-mmlab/mmdetection/blob/v2.11.0/docs/get_started.md) and [MMDetection3D](https://github.com/open-mmlab/mmdetection3d/blob/v0.18.1/docs/en/getting_started.md) for [HEDNet-nusc](HEDNet-nusc-ALOPF/README.md), or [OpenPCDet](https://github.com/open-mmlab/OpenPCDet/blob/master/docs/INSTALL.md) for [VoxelNeXt](VoxelNeXt-ALOPF/README.md).

AL-OPF requires [torch-scatter](https://github.com/rusty1s/pytorch_scatter#installation). Install the build matching your PyTorch and CUDA versions.

```bash
pip install -r requirements.txt
```

## Dataset

[nuScenes v1.0-trainval](https://www.nuscenes.org/nuscenes)

## Acknowledgements and license

Built on [HEDNet-nusc](https://github.com/zhanggang001/HEDNet-nusc), [HEDNet / OpenPCDet](https://github.com/zhanggang001/HEDNet), and [VoxelNeXt](https://github.com/JIA-Lab-research/VoxelNeXt).

Licensed under [Apache-2.0](LICENSE). See each integration folder for upstream license notices.
