# VoxelNeXt + AL-OPF

Run `python prepare.py VoxelNeXt-ALOPF ../voxelnext-alopf` from the AL-OPF repository. Then run the commands below in `voxelnext-alopf`.

This implementation uses the VoxelNeXt detector and `VoxelResBackBone8xVoxelNeXt` backbone within the OpenPCDet-based HEDNet framework.

## Environment

Dependencies: Linux, Python 3.8, PyTorch 1.10.0+cu113, torchvision 0.11.1+cu113, spconv 2.x, and torch-scatter. CUDA extensions require the CUDA 11.3 toolkit (`nvcc`) and a C++ compiler.

```bash
conda create -n voxelnext-alopf python=3.8 -y
conda activate voxelnext-alopf
cd /path/to/voxelnext-alopf
python -m pip install 'pip<24.1' 'setuptools<60' wheel
python -m pip install torch==1.10.0+cu113 torchvision==0.11.1+cu113 \
  -f https://download.pytorch.org/whl/torch_stable.html
python -m pip install spconv-cu113==2.3.3
python -m pip install torch-scatter==2.0.9 \
  -f https://data.pyg.org/whl/torch-1.10.0+cu113.html
python -m pip install -r requirements-extra.txt
python -m pip install --no-build-isolation --no-deps -e .
```

For other Torch/CUDA versions, install matching spconv and torch-scatter packages and rebuild the CUDA extensions. Framework installation details are in `docs/INSTALL.md`.

Install dependencies from `requirements-extra.txt` in place of `requirements.txt`. It includes the packages required by the framework's dataset imports.

## nuScenes

The OpenPCDet loader appends the version name to `data/nuscenes`. Put or link your trainval data under this layout:

```text
voxelnext-alopf/data/nuscenes/v1.0-trainval/
  samples/
  sweeps/
  maps/
  v1.0-trainval/       # metadata JSON files
```

From the project root:

```bash
python -m pcdet.datasets.nuscenes.nuscenes_dataset \
  --func create_nuscenes_infos \
  --cfg_file tools/cfgs/dataset_configs/nuscenes_dataset.yaml \
  --version v1.0-trainval
```

This creates `nuscenes_infos_10sweeps_train.pkl`, `nuscenes_infos_10sweeps_val.pkl`, and `nuscenes_dbinfos_10sweeps_withvelo.pkl` under the version directory, together with the sampling database.

## Train and evaluate

```bash
cd tools
# 8 GPUs, total batch size 32, 20 epochs (4 samples/GPU).
python -m torch.distributed.launch --nproc_per_node=8 train.py \
  --launcher pytorch --cfg_file cfgs/nuscenes_models/cbgs_voxel0075_voxelnext_alopf.yaml \
  --batch_size 32 --epochs 20 --extra_tag alopf

# Replace the checkpoint path with one trained for this integration.
python test.py --cfg_file cfgs/nuscenes_models/cbgs_voxel0075_voxelnext_alopf.yaml \
  --batch_size 1 --ckpt /path/to/checkpoint_epoch_20.pth
```

AL-OPF is inserted after `conv4` in `pcdet/models/backbones_3d/spconv_backbone_voxelnext.py`. Evaluation uses the nuScenes metrics through `NuScenesDataset`.

Training disables `gt_sampling` for the last five epochs.
