# HEDNet-nusc + AL-OPF

AL-OPF follows `conv3` and precedes the SED layers. The input grid uses 0.075 × 0.075 × 0.2 m voxels.

## Requirements

Use [HEDNet-nusc](https://github.com/zhanggang001/HEDNet-nusc/tree/2109148f271bbdb60e3a8863541e2ddba38a546e) with its bundled MMDetection3D package. See [MMDetection](https://github.com/open-mmlab/mmdetection/blob/v2.11.0/docs/get_started.md) and [MMDetection3D](https://github.com/open-mmlab/mmdetection3d/blob/v0.18.1/docs/en/getting_started.md) for installation.

Run the following commands from `HEDNet-nusc/` with `AL-OPF/` alongside it.

```bash
pip install -r ../AL-OPF/requirements.txt
cp -r ../AL-OPF/HEDNet-nusc-ALOPF/configs ../AL-OPF/HEDNet-nusc-ALOPF/mmdet3d .
cp ../AL-OPF/alopf.py mmdet3d/models/middle_encoders/
git apply ../AL-OPF/HEDNet-nusc-ALOPF/evaluation.patch
```

## nuScenes

Place the nuScenes trainval data, metadata and maps under the project root.

```text
HEDNet-nusc/data/nuscenes/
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

```bash
mkdir -p checkpoints
curl -fL https://github.com/zheng0819/AL-OPF/releases/download/nuscenes-val-v1/hednet-nusc-alopf-nuscenes-val.pth \
  -o checkpoints/hednet-nusc-alopf-nuscenes-val.pth
python tools/test.py configs/hednet/hednet_transfusion_L_nusc_ALOPF.py \
  checkpoints/hednet-nusc-alopf-nuscenes-val.pth --eval bbox
```

## Train

Train for 20 epochs on eight GPUs.

```bash
bash tools/dist_train.sh configs/hednet/hednet_transfusion_L_nusc_ALOPF.py 8 \
  --work-dir work_dirs/hednet_alopf
```
