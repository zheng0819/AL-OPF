# Source and validation notes

## Included files

- **HEDNet-nusc:** the archived `HEDNet_ALOPF` middle encoder and matching configuration. AL-OPF is applied after `conv3` and before the subsequent SED layers. The backbone is registered through `mmdet3d/models/middle_encoders/__init__.py`.
- **VoxelNeXt:** the archived `VoxelResBackBone8xVoxelNeXt` with `Tri_fusion` after `conv4`, and its 20-epoch nuScenes configuration. The experiment was configured against an OpenPCDet-based HEDNet development tree. That framework revision is pinned here because its training loop implements the configured last-five-epochs augmentation hook; the older standalone VoxelNeXt training loop does not.

`upstreams.json` records the pinned upstream commits and SHA-256 hashes of the local backbone source snapshots. The pins were recovered from the original GitHub source archives. Local machine paths, experiment logs, checkpoints, and review materials are not included.

## Release preparation

The archived source files contain repeated definitions and unused experimental variants. This release retains the final active definitions needed by each published backbone and its dependencies. Formatting and comments were cleaned; the retained Python syntax trees are checked against the source. No learned layers, tensor operations, grouping thresholds, training schedules, or post-processing thresholds were intentionally changed. Historical class/attribute names are retained to avoid unnecessary checkpoint-key changes.

The VoxelNeXt dataset-config reference was changed from a server-specific absolute path to `cfgs/dataset_configs/nuscenes_dataset.yaml`. Run its train/test commands from the prepared project's `tools` directory.

## Verification boundary

Release checks cover Python parsing, retained-definition equivalence, local relative imports, config dependencies, the model registry entries, and application to the pinned upstream trees. They do not establish checkpoint compatibility, numerical equivalence on CUDA, or reproduction of paper metrics. Runtime validation and full evaluation must be performed in the target Linux/CUDA environment.

LION-Mamba and CasPV are intentionally not included in this release while their final source paths are being confirmed.
