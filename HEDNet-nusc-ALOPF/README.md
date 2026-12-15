# HEDNet-nusc + AL-OPF

AL-OPF follows `conv3` and precedes the SED layers. The input grid uses 0.075 × 0.075 × 0.2 m voxels.

## Environment

Start in the AL-OPF repository. Skip the first command if you already prepared the project. CUDA extensions require Linux, an NVIDIA GPU, CUDA 11.3 with `nvcc` and a C++ compiler.

```bash
python prepare.py HEDNet-nusc-ALOPF ../hednet-alopf
cd ../hednet-alopf
conda create -n hednet-alopf python=3.8 -y
conda activate hednet-alopf
python -m pip install 'pip<24.1' 'setuptools<60' wheel
python -m pip install torch==1.10.0+cu113 torchvision==0.11.1+cu113 \
  -f https://download.pytorch.org/whl/torch_stable.html
python -m pip install spconv-cu113==2.3.3
python -m pip install torch-scatter==2.0.9 \
  -f https://data.pyg.org/whl/torch-1.10.0+cu113.html
python -m pip install mmcv-full==1.3.17 \
  -f https://download.openmmlab.com/mmcv/dist/cu113/torch1.10.0/index.html
python -m pip install mmdet==2.11.0
python -m pip install -r requirements-extra.txt
python -m pip install --no-build-isolation --no-deps -e .
```

Use the bundled MMDetection3D package and `requirements-extra.txt` in place of `requirements/runtime.txt`.

## nuScenes

Place the nuScenes trainval data, metadata and maps under the project root.

```text
hednet-alopf/data/nuscenes/
  samples/
  sweeps/
  maps/
  v1.0-trainval/
```

`data/nuscenes` may be a symbolic link to your dataset. Run the first command to generate train and validation metadata. The second builds the sampling database for training.

```bash
python -c "from tools.data_converter.nuscenes_converter import create_nuscenes_infos; create_nuscenes_infos('data/nuscenes', 'nuscenes', version='v1.0-trainval', max_sweeps=10)"
python -c "from tools.data_converter.create_gt_database import create_groundtruth_database; create_groundtruth_database('NuScenesDataset', 'data/nuscenes', 'nuscenes', 'data/nuscenes/nuscenes_infos_train.pkl')"
```

Training and validation use `nuscenes_infos_train.pkl`, `nuscenes_infos_val.pkl`, `nuscenes_dbinfos_train.pkl`, and the ground-truth database directory.

## Evaluate on nuScenes val

Run from the prepared project root. The evaluator checks checkpoint keys and tensor shapes before inference.

```bash
mkdir -p checkpoints
curl -fL https://github.com/zheng0819/AL-OPF/releases/download/nuscenes-val-v1/hednet-nusc-alopf-nuscenes-val.pth \
  -o checkpoints/hednet-nusc-alopf-nuscenes-val.pth
python tools/test.py configs/hednet/hednet_transfusion_L_nusc_ALOPF.py \
  checkpoints/hednet-nusc-alopf-nuscenes-val.pth --eval bbox
```

The default setting follows Algorithm 1 and uses voxel-minus-plane gates. The earlier implementation grouped columns without a positive neighboring component ID in 20 × 20 windows. To compare that version, append `--cfg-options model.pts_middle_encoder.model_cfg.ALOPF_MODE=hed_window` to the evaluation command.

## Train

Run from the prepared project root with eight GPUs for 20 epochs.

```bash
bash tools/dist_train.sh configs/hednet/hednet_transfusion_L_nusc_ALOPF.py 8 \
  --work-dir work_dirs/hednet_alopf
```
