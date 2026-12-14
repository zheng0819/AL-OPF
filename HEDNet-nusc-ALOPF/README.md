# HEDNet-nusc + AL-OPF

Run `python prepare.py HEDNet-nusc-ALOPF ../hednet-alopf` from the AL-OPF repository first. The following commands run inside the resulting **complete** `hednet-alopf` project.

## Environment

Reference from the local experiment: Linux, Python 3.8.10, PyTorch 1.10.0+cu113, torchvision 0.11.1+cu113, mmcv-full 1.3.17, mmdet 2.11.0, spconv 2.x, and torch-scatter. Install a matching CUDA 11.3 development toolkit (`nvcc`) and C++ compiler before compiling extensions. These legacy versions are a starting point, not a newly tested environment lock.

```bash
conda create -n hednet-alopf python=3.8 -y
conda activate hednet-alopf
cd /path/to/hednet-alopf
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

Use the prepared project's `mmdet3d`, rather than installing a current PyPI MMDetection3D release. See the [upstream HEDNet-nusc instructions](https://github.com/zhanggang001/HEDNet-nusc) for the original dependency stack.

`requirements-extra.txt` replaces the archived runtime dependency list for this setup. Do not subsequently install `requirements/runtime.txt`: its NumPy/Numba pins conflict with this Python 3.8 setup. The editable install uses `--no-deps` for that reason. Upstream package metadata still contains those old pins, so `pip check` may report them. This is a documented compatibility adaptation, not a validated training environment.

## nuScenes

Download the nuScenes trainval data, metadata, and maps. Arrange them as:

```text
hednet-alopf/data/nuscenes/
  samples/
  sweeps/
  maps/
  v1.0-trainval/
```

`data/nuscenes` may be a symbolic link to your dataset. From the project root, generate **this framework's** metadata and ground-truth sampling database:

```bash
python -c "from tools.data_converter.nuscenes_converter import create_nuscenes_infos; create_nuscenes_infos('data/nuscenes', 'nuscenes', version='v1.0-trainval', max_sweeps=10)"
python -c "from tools.data_converter.create_gt_database import create_groundtruth_database; create_groundtruth_database('NuScenesDataset', 'data/nuscenes', 'nuscenes', 'data/nuscenes/nuscenes_infos_train.pkl')"
```

Expected outputs include `nuscenes_infos_train.pkl`, `nuscenes_infos_val.pkl`, `nuscenes_dbinfos_train.pkl`, and the ground-truth database directory. Do not substitute OpenPCDet metadata.

## Train and evaluate

```bash
# Project root; 8 GPUs, 20 epochs from the inherited config.
bash tools/dist_train.sh configs/hednet/hednet_transfusion_L_nusc_ALOPF.py 8 \
  --work-dir work_dirs/hednet_alopf

# Replace the checkpoint path with one trained for this integration.
python tools/test.py configs/hednet/hednet_transfusion_L_nusc_ALOPF.py \
  /path/to/epoch_20.pth --eval bbox
```

The AL-OPF entry point is `mmdet3d/models/middle_encoders/hednet_ALOPF.py`. No checkpoint is distributed in this initial release. Changing GPU count or batch size may require retuning training settings.
