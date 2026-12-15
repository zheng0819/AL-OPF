# AL-OPF

**Adaptive Local Orthogonal Plane Fusion (AL-OPF)** groups sparse LiDAR voxels into local regions, extracts features from three orthogonal planes and fuses them with channel-wise gates.

## nuScenes validation results

The table shows single-checkpoint results from the original evaluation logs on the 6,019 nuScenes validation keyframes. The paper reports averages over three runs.

| Model | mAP (%) ↑ | NDS (%) ↑ | mATE ↓ | mASE ↓ | mAOE ↓ | mAVE ↓ | mAAE ↓ | Checkpoint |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| HEDNet-nusc + AL-OPF | 68.33 | 72.26 | 0.2646 | 0.2494 | 0.2735 | 0.2340 | 0.1692 | [Download](https://github.com/zheng0819/AL-OPF/releases/download/nuscenes-val-v1/hednet-nusc-alopf-nuscenes-val.pth) |
| VoxelNeXt + AL-OPF | 61.71 | 67.65 | 0.2976 | 0.2513 | 0.3722 | 0.2158 | 0.1841 | [Download](https://github.com/zheng0819/AL-OPF/releases/download/nuscenes-val-v1/voxelnext-alopf-nuscenes-val.pth) |
| LION-Mamba + AL-OPF | 68.69 | 72.75 | 0.2612 | 0.2398 | 0.2584 | 0.2222 | 0.1779 | [Download](https://github.com/zheng0819/AL-OPF/releases/download/nuscenes-val-v1/lion-mamba-alopf-nuscenes-val.pth) |

mATE is measured in meters, mAOE in radians, and mAVE in meters per second. mASE and mAAE are unitless.

## Evaluating a checkpoint

The guides below cover installation, data preparation and evaluation. LION-Mamba is available as a checkpoint only.

Both models default to the paper’s region assignment and gating equations. The guides include the earlier window settings for comparison. The original logs do not specify the region fallback or gate direction.

| Integration | Dataset | Voxel size (m) | Epochs | Setup |
| --- | --- | --- | --- | --- |
| HEDNet-nusc + AL-OPF | nuScenes | 0.075 × 0.075 × 0.2 | 20 | [Instructions](HEDNet-nusc-ALOPF/README.md) |
| VoxelNeXt + AL-OPF | nuScenes | 0.075 × 0.075 × 0.2 | 20 | [Instructions](VoxelNeXt-ALOPF/README.md) |

Run the preparation command for the model you want to evaluate.

```bash
git clone https://github.com/zheng0819/AL-OPF.git
cd AL-OPF
python prepare.py HEDNet-nusc-ALOPF ../hednet-alopf
python prepare.py VoxelNeXt-ALOPF ../voxelnext-alopf
```

Setup requires Git and Python 3.8+. Each command creates a new directory with the framework version specified in [upstreams.json](upstreams.json).

## Check the AL-OPF layers on CPU

With PyTorch and torch-scatter installed, run this command from the repository root for any of the three downloads. It verifies the file hash, loads the AL-OPF layers strictly and runs a small example without nuScenes data. Full detector evaluation uses the guides above.

```bash
python check_module.py /path/to/checkpoint.pth
```

Run `python -m unittest -v test_alopf` to check peak connectivity, height-based assignment, slice pooling and the gate equation on small inputs.

## Model code

[alopf.py](alopf.py) contains the three operations shared by both backbones.

- **ALRP** groups 8-connected peak columns, assigns each non-peak to the closest original peak by height in its neighborhood and gives each remaining column its own region.
- **SPFE** uses max pooling followed by mean pooling within each slice. Fixing x, y or z selects a YZ, XZ or XY slice.
- **VFOFA** computes a separate channel gate for each plane from the voxel feature minus the plane feature, then fuses the gated features with a residual connection.

## Dataset

Download [nuScenes v1.0-trainval](https://www.nuscenes.org/nuscenes). The two frameworks use different metadata formats. Generate the info files with the commands in the corresponding guide.

## Acknowledgements and license

Built on [HEDNet-nusc](https://github.com/zhanggang001/HEDNet-nusc), [HEDNet / OpenPCDet](https://github.com/zhanggang001/HEDNet), and [VoxelNeXt](https://github.com/JIA-Lab-research/VoxelNeXt).

Licensed under [Apache-2.0](LICENSE). See each integration folder for upstream license notices.
