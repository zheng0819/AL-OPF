# VoxelNeXt + AL-OPF

AL-OPF follows `conv4` in the VoxelNeXt backbone. The input grid uses 0.075 × 0.075 × 0.2 m voxels.

## Environment

Start in the AL-OPF repository. Skip the first command if you already prepared the project. CUDA extensions require Linux, an NVIDIA GPU, CUDA 11.3 with `nvcc` and a C++ compiler.

```bash
python prepare.py VoxelNeXt-ALOPF ../voxelnext-alopf
cd ../voxelnext-alopf
conda create -n voxelnext-alopf python=3.8 -y
conda activate voxelnext-alopf
python -m pip install 'pip<24.1' 'setuptools<60' wheel
python -m pip install torch==1.10.0+cu113 torchvision==0.11.1+cu113 \
  -f https://download.pytorch.org/whl/torch_stable.html
python -m pip install spconv-cu113==2.3.3
python -m pip install torch-scatter==2.0.9 \
  -f https://data.pyg.org/whl/torch-1.10.0+cu113.html
python -m pip install -r requirements-extra.txt
python -m pip install --no-build-isolation --no-deps -e .
```

Use `requirements-extra.txt` in place of the framework’s `requirements.txt`.

## nuScenes

The OpenPCDet loader appends the version name to `data/nuscenes`. Use this layout.

```text
voxelnext-alopf/data/nuscenes/v1.0-trainval/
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

Run from the prepared project root. The evaluator checks checkpoint keys and tensor shapes before inference.

```bash
mkdir -p checkpoints
curl -fL https://github.com/zheng0819/AL-OPF/releases/download/nuscenes-val-v1/voxelnext-alopf-nuscenes-val.pth \
  -o checkpoints/voxelnext-alopf-nuscenes-val.pth
cd tools
python test.py --cfg_file cfgs/nuscenes_models/cbgs_voxel0075_voxelnext_alopf.yaml \
  --dataset nuscenes --root_dir .. --output_dir ../output/voxelnext_alopf \
  --batch_size 1 --ckpt ../checkpoints/voxelnext-alopf-nuscenes-val.pth
```

The default setting follows Algorithm 1 and uses voxel-minus-plane gates. The earlier implementation used a 10-round propagation cap, a 20 × 20 window fallback and plane-minus-voxel gates. To compare that version, append `--set MODEL.BACKBONE_3D.ALOPF_MODE voxel_window` to the evaluation command.

## Train

Run from the prepared project root with eight GPUs for 20 epochs.

```bash
cd tools
python -m torch.distributed.launch --nproc_per_node=8 train.py \
  --launcher pytorch --cfg_file cfgs/nuscenes_models/cbgs_voxel0075_voxelnext_alopf.yaml \
  --dataset nuscenes --root_dir .. --output_dir ../output/voxelnext_alopf \
  --batch_size 32 --epochs 20 --extra_tag alopf
```
