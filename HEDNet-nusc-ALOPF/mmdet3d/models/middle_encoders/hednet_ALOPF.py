"""HEDNet-nusc with AL-OPF between the third downsampling stage and the SED layers."""

from mmdet3d.ops import spconv

from ..registry import MIDDLE_ENCODERS
from .alopf import ALOPF
from .spconv_backbone import HEDNet


@MIDDLE_ENCODERS.register_module()
class HEDNet_ALOPF(HEDNet):
    def __init__(self, model_cfg, in_channels, sparse_shape, **kwargs):
        super().__init__(model_cfg, in_channels, sparse_shape, **kwargs)
        self.tri_pillar4 = ALOPF(model_cfg["FEATURE_DIM"], model_cfg["ALOPF_MODE"])

    def forward(self, voxel_features, voxel_coords, batch_size):
        x = spconv.SparseConvTensor(
            features=voxel_features,
            indices=voxel_coords.int(),
            spatial_shape=self.sparse_shape,
            batch_size=batch_size,
        )
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.tri_pillar4(x)
        for layer in self.layers:
            x = layer(x)
        out = self.conv_out(x).dense()
        return out.flatten(1, 2)
