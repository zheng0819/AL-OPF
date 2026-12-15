# VoxelNeXt + AL-OPF

AL-OPF follows `conv4` in the VoxelNeXt backbone. The input grid uses 0.075 × 0.075 × 0.2 m voxels.

## Requirements

Use the [OpenPCDet fork in HEDNet](https://github.com/zhanggang001/HEDNet/tree/9d934f18dd3ea210ab8d5eaa1642b6ffed1f0af4). See [OpenPCDet](https://github.com/open-mmlab/OpenPCDet/blob/master/docs/INSTALL.md) for installation.

Run the following commands from `HEDNet/` with `AL-OPF/` alongside it.

```bash
pip install -r ../AL-OPF/requirements.txt
cp -r ../AL-OPF/VoxelNeXt-ALOPF/pcdet ../AL-OPF/VoxelNeXt-ALOPF/tools .
cp ../AL-OPF/alopf.py pcdet/models/backbones_3d/
git apply ../AL-OPF/VoxelNeXt-ALOPF/evaluation.patch
```

## nuScenes

The OpenPCDet loader appends the version name to `data/nuscenes`. Use this layout.

```text
HEDNet/data/nuscenes/v1.0-trainval/
  samples/
  sweeps/
  maps/
  v1.0-trainval/       # metadata JSON files
```

Generate the metadata from the project root.

```bash
python -m pcdet.datasets.nuscenes.nuscenes_dataset \
  --func create_nuscenes_infos \
  --cfg_file tools/cfgs/dataset_configs/nuscenes_dataset.yaml \
  --version v1.0-trainval
```

This creates `nuscenes_infos_10sweeps_train.pkl`, `nuscenes_infos_10sweeps_val.pkl`, and `nuscenes_dbinfos_10sweeps_withvelo.pkl` under the version directory, together with the sampling database.

## Evaluate on nuScenes val

```bash
mkdir -p checkpoints
curl -fL https://github.com/zheng0819/AL-OPF/releases/download/nuscenes-val-v1/voxelnext-alopf-nuscenes-val.pth \
  -o checkpoints/voxelnext-alopf-nuscenes-val.pth
cd tools
python test.py --cfg_file cfgs/nuscenes_models/cbgs_voxel0075_voxelnext_alopf.yaml \
  --dataset nuscenes --root_dir .. --output_dir ../output/voxelnext_alopf \
  --batch_size 1 --ckpt ../checkpoints/voxelnext-alopf-nuscenes-val.pth
```

## Train

Train for 20 epochs on eight GPUs.

```bash
cd tools
python -m torch.distributed.launch --nproc_per_node=8 train.py \
  --launcher pytorch --cfg_file cfgs/nuscenes_models/cbgs_voxel0075_voxelnext_alopf.yaml \
  --dataset nuscenes --root_dir .. --output_dir ../output/voxelnext_alopf \
  --batch_size 32 --epochs 20 --extra_tag alopf
```
