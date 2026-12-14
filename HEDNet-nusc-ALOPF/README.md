# HEDNet-nusc + AL-OPF

Run `python prepare.py HEDNet-nusc-ALOPF ../hednet-alopf` from the AL-OPF repository. Then run the commands below in `hednet-alopf`.

## Environment

Dependencies: Linux, Python 3.8, PyTorch 1.10.0+cu113, torchvision 0.11.1+cu113, mmcv-full 1.3.17, mmdet 2.11.0, spconv 2.x, and torch-scatter. CUDA extensions require the CUDA 11.3 toolkit (`nvcc`) and a C++ compiler.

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

Use the `mmdet3d` package included in the prepared project. Additional framework documentation is available in [HEDNet-nusc](https://github.com/zhanggang001/HEDNet-nusc).

Install dependencies from `requirements-extra.txt` in place of `requirements/runtime.txt`, then use the editable installation command above with `--no-deps` to keep these dependency versions.

## nuScenes

Download the nuScenes trainval data, metadata, and maps. Arrange them as:

```text
hednet-alopf/data/nuscenes/
  samples/
  sweeps/
  maps/
  v1.0-trainval/
```

`data/nuscenes` may be a symbolic link to your dataset. From the project root, generate the metadata and ground-truth sampling database:

```bash
python -c "from tools.data_converter.nuscenes_converter import create_nuscenes_infos; create_nuscenes_infos('data/nuscenes', 'nuscenes', version='v1.0-trainval', max_sweeps=10)"
python -c "from tools.data_converter.create_gt_database import create_groundtruth_database; create_groundtruth_database('NuScenesDataset', 'data/nuscenes', 'nuscenes', 'data/nuscenes/nuscenes_infos_train.pkl')"
```

Expected outputs include `nuscenes_infos_train.pkl`, `nuscenes_infos_val.pkl`, `nuscenes_dbinfos_train.pkl`, and the ground-truth database directory.

## Train and evaluate

```bash
# Project root; 8 GPUs, 20 epochs from the inherited config.
bash tools/dist_train.sh configs/hednet/hednet_transfusion_L_nusc_ALOPF.py 8 \
  --work-dir work_dirs/hednet_alopf

# Replace the checkpoint path with one trained for this integration.
python tools/test.py configs/hednet/hednet_transfusion_L_nusc_ALOPF.py \
  /path/to/epoch_20.pth --eval bbox
```

AL-OPF is implemented in `mmdet3d/models/middle_encoders/hednet_ALOPF.py` and applied after `conv3`, before the SED layers.
