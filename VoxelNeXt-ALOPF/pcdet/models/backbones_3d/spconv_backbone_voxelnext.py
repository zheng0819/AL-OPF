# AL-OPF release copy: active definitions extracted from the local experiment archive.
# Inactive experimental variants/comments were removed; see SOURCE_NOTES.md.
from ...utils.spconv_utils import replace_feature, spconv

def post_act_block(in_channels, out_channels, kernel_size, indice_key=None, stride=1, padding=0, conv_type='subm', norm_fn=None):
    if conv_type == 'subm':
        conv = spconv.SubMConv3d(in_channels, out_channels, kernel_size, bias=False, indice_key=indice_key)
    elif conv_type == 'spconv':
        conv = spconv.SparseConv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=False, indice_key=indice_key)
    elif conv_type == 'inverseconv':
        conv = spconv.SparseInverseConv3d(in_channels, out_channels, kernel_size, indice_key=indice_key, bias=False)
    else:
        raise NotImplementedError
    m = spconv.SparseSequential(conv, norm_fn(out_channels), nn.ReLU())
    return m

class SparseBasicBlock(spconv.SparseModule):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, norm_fn=None, downsample=None, indice_key=None):
        super(SparseBasicBlock, self).__init__()
        assert norm_fn is not None
        bias = norm_fn is not None
        self.conv1 = spconv.SubMConv3d(inplanes, planes, kernel_size=3, stride=stride, padding=1, bias=bias, indice_key=indice_key)
        self.bn1 = norm_fn(planes)
        self.relu = nn.ReLU()
        self.conv2 = spconv.SubMConv3d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=bias, indice_key=indice_key)
        self.bn2 = norm_fn(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = replace_feature(out, self.bn1(out.features))
        out = replace_feature(out, self.relu(out.features))
        out = self.conv2(out)
        out = replace_feature(out, self.bn2(out.features))
        if self.downsample is not None:
            identity = self.downsample(x)
        out = replace_feature(out, out.features + identity.features)
        out = replace_feature(out, self.relu(out.features))
        return out
from functools import partial
import torch.nn as nn
import torch.nn.functional as F

class final_fusion(nn.Module):

    def __init__(self, f_dim):
        super().__init__()
        norm_fn = partial(nn.BatchNorm1d, eps=0.001, momentum=0.01)
        self.f_dim = f_dim
        self.ln_weight_xz = nn.Sequential(nn.Linear(f_dim, f_dim))
        self.ln_weight_yz = nn.Sequential(nn.Linear(f_dim, f_dim))
        self.ln_weight_xy = nn.Sequential(nn.Linear(f_dim, f_dim))
        self.act = nn.Sigmoid()
        self.ln_out = nn.Sequential(nn.Linear(3 * f_dim, f_dim), norm_fn(f_dim))

    def forward(self, f_xz, f_yz, f_xy, iden):
        f_weight_xz = f_xz - iden
        f_weight_xz = self.act(self.ln_weight_xz(f_weight_xz))
        f_weight_yz = f_yz - iden
        f_weight_yz = self.act(self.ln_weight_yz(f_weight_yz))
        f_weight_xy = f_xy - iden
        f_weight_xy = self.act(self.ln_weight_xy(f_weight_xy))
        f_value_xz = f_xz
        f_value_yz = f_yz
        f_value_xy = f_xy
        f_out = torch.cat([f_weight_xz * f_value_xz, f_weight_yz * f_value_yz, f_weight_xy * f_value_xy], dim=-1)
        f_out = self.ln_out(f_out)
        f_out = F.relu(f_out + iden)
        return f_out

def unique_z_only_idx(indices):
    indices_cat = indices[:, [0, 2, 3]]
    indices_unique, _inv, counts = torch.unique(indices_cat, dim=0, return_inverse=True, return_counts=True)
    return (indices_unique, _inv, counts)
import torch
import torch_scatter

def find_localmax_components(data: torch.Tensor, intensity: torch.Tensor, grid_width: int=763, max_iterations: int=10):
    """
    高效版：基于局部峰检测的二维连通域查找
    --------------------------------------------------
    输入:
        data: (N, 3) 张量, [b, y, x] 坐标（整数）
        intensity: (N,) 张量, 每个坐标的强度
        grid_width: 每个 batch 的 2D 平面宽度
        max_iterations: LPA 最大传播轮数

    输出:
        component_idx: (N,) 每个位置的连通域索引；
                        仅局部峰的输出为连通域id，非峰值为 -1。
        neighbor_idx: (N, 8) 每个位置周围 8 个邻居的索引（为空则 -1）。
    """
    device = data.device
    N = data.shape[0]
    if N == 0:
        return (torch.empty(0, dtype=torch.long, device=device), torch.empty(0, 8, dtype=torch.long, device=device))
    batch, y, x = (data[:, 0].long(), data[:, 1].long(), data[:, 2].long())
    key = batch * grid_width * grid_width + y * grid_width + x
    key_to_idx = torch.full((int(batch.max().item() + 1) * grid_width * grid_width,), -1, dtype=torch.long, device=device)
    key_to_idx[key] = torch.arange(N, device=device)
    offsets = torch.tensor([[-1, -1], [-1, 0], [-1, 1], [0, -1], [0, 1], [1, -1], [1, 0], [1, 1]], device=device, dtype=torch.int)
    neighbor_coords = torch.stack([batch.unsqueeze(1).repeat(1, 8), y.unsqueeze(1) + offsets[:, 0], x.unsqueeze(1) + offsets[:, 1]], dim=-1)
    valid_mask = (neighbor_coords[..., 1] >= 0) & (neighbor_coords[..., 1] < grid_width) & (neighbor_coords[..., 2] >= 0) & (neighbor_coords[..., 2] < grid_width)
    neighbor_keys = neighbor_coords[..., 0] * grid_width * grid_width + neighbor_coords[..., 1] * grid_width + neighbor_coords[..., 2]
    neighbor_idx = key_to_idx[neighbor_keys]
    neighbor_idx[~valid_mask] = -1
    neighbor_intensity = torch.full((N, 8), -1, dtype=intensity.dtype, device=device)
    valid_neighbors = neighbor_idx != -1
    neighbor_intensity[valid_neighbors] = intensity[neighbor_idx[valid_neighbors]]
    is_peak = (intensity.unsqueeze(1) >= neighbor_intensity).all(dim=1)
    peak_idx = torch.nonzero(is_peak, as_tuple=False).squeeze(1)
    component_idx = torch.full((N,), -1, dtype=torch.long, device=device)
    if len(peak_idx) > 0:
        peak_mask = torch.zeros(N, dtype=torch.bool, device=device)
        peak_mask[peak_idx] = True
        src_flat = torch.arange(N, device=device).unsqueeze(1).expand(-1, 8)[valid_neighbors]
        dst_flat = neighbor_idx[valid_neighbors]
        mask = peak_mask[src_flat] & peak_mask[dst_flat]
        src_edges, dst_edges = (src_flat[mask], dst_flat[mask])
        src_all = torch.cat([src_edges, dst_edges, peak_idx])
        dst_all = torch.cat([dst_edges, src_edges, peak_idx])
        labels = torch.arange(N, device=device)
        for _ in range(max_iterations):
            old = labels
            labels = torch_scatter.scatter_min(labels[src_all], dst_all, dim=0, dim_size=N)[0]
            labels = labels[labels]
            if torch.equal(labels, old):
                break
        _, comp_map, _ = torch.unique(labels[peak_idx], return_inverse=True, return_counts=True)
        component_idx[peak_idx] = comp_map
    return (component_idx, neighbor_idx)

class SingleView_ln(nn.Module):

    def __init__(self, f_dim):
        super().__init__()
        norm_fn = partial(nn.BatchNorm1d, eps=0.001, momentum=0.01)
        self.f_dim = f_dim
        self.ln1 = nn.Sequential(nn.Linear(2 * f_dim, f_dim), norm_fn(f_dim), nn.ReLU())
        self.ln2 = nn.Sequential(nn.Linear(2 * f_dim, f_dim), norm_fn(f_dim))

    def forward(self, f, _inv, scale=None):
        f_max = torch_scatter.scatter_max(f, _inv, dim=0)[0]
        f_max = f_max[_inv.long(), :]
        if scale is not None:
            f_max = scale.unsqueeze(1) * f_max
        f_1 = torch.cat([f - f_max, f_max], dim=-1)
        f_1 = self.ln1(f_1)
        f_mean = torch_scatter.scatter_mean(f_1, _inv, dim=0)
        f_mean = f_mean[_inv.long(), :]
        if scale is not None:
            f_mean = scale.unsqueeze(1) * f_mean
        f_2 = torch.cat([f_1 - f_mean, f_mean], dim=-1)
        f_2 = self.ln2(f_2)
        return f_2

def get_front_voxel_new(coord_voxel):
    indices_unique, _inv, counts = unique_z_only_idx(coord_voxel)
    z = coord_voxel[:, 1]
    z_max = torch_scatter.scatter_max(z, _inv, dim=0)[0]
    return (indices_unique, _inv, counts, z_max)

class Tri_single_view(nn.Module):

    def __init__(self, f_dim):
        super().__init__()
        self.f_dim = f_dim
        norm_fn = partial(nn.BatchNorm1d, eps=0.001, momentum=0.01)
        self.single_xy = SingleView_ln(f_dim)
        self.single_yz = SingleView_ln(f_dim)
        self.single_xz = SingleView_ln(f_dim)
        self.final_fusion = final_fusion(f_dim)

    def forward(self, x_conv, use_nonlocal=True):
        features = x_conv.features
        batch_size = x_conv.batch_size
        coord_voxel = x_conv.indices
        indices_voxel = x_conv.indices
        batch_idx = coord_voxel[:, 0]
        f = features
        iden = features
        spatial_shape = x_conv.spatial_shape
        z_shape = spatial_shape[0]
        f = features
        iden = features
        indices_unique, _inv, counts, z_max = get_front_voxel_new(coord_voxel)
        component_idx, neighbor_idx = find_localmax_components(indices_unique.long(), z_max)
        element_to_add = torch.tensor([-100], dtype=z_max.dtype, device=z_max.device)
        component_idx_tmp = torch.cat((component_idx, element_to_add))
        idx_component_neighbor = component_idx_tmp[neighbor_idx]
        mask = idx_component_neighbor == -1
        z_max_tmp = torch.cat((z_max, element_to_add))
        height_neighbor = z_max_tmp[neighbor_idx]
        height_neighbor[mask] = -100
        delta_height = height_neighbor - z_max.unsqueeze(1)
        mask2 = delta_height < 0
        delta_height[mask2] = 100
        min_idx = torch.min(delta_height, dim=-1)[1]
        result = idx_component_neighbor[torch.arange(idx_component_neighbor.shape[0]), min_idx]
        win_x = 20
        win_y = 20
        set_idx_x = indices_unique[:, 2] // win_x
        set_idx_y = indices_unique[:, 1] // win_y
        max_grid_size = 300
        space_flag = (set_idx_x * 300 + set_idx_y).long()
        idx_mask = result > 0
        space_flag[idx_mask] = result[idx_mask] + max_grid_size * max_grid_size
        _, _inv_new = torch.unique(space_flag, dim=0, return_inverse=True)
        _inv_all = _inv_new[_inv.long()]
        flag_all_3d = torch.cat([indices_voxel, _inv_all.unsqueeze(1)], dim=-1)
        flag_3d_xy = flag_all_3d[:, [0, 1, 4]]
        flag_3d_zy = flag_all_3d[:, [0, 2, 4]]
        flag_3d_zx = flag_all_3d[:, [0, 3, 4]]
        _, _inv_xy = torch.unique(flag_3d_xy, dim=0, return_inverse=True)
        _, _inv_zy = torch.unique(flag_3d_zy, dim=0, return_inverse=True)
        _, _inv_zx = torch.unique(flag_3d_zx, dim=0, return_inverse=True)
        f_xy_ln_attn = self.single_xy(f, _inv_xy)
        f_yz_ln_attn = self.single_yz(f, _inv_zy)
        f_xz_ln_attn = self.single_xz(f, _inv_zx)
        f_out = self.final_fusion(f_xy_ln_attn, f_yz_ln_attn, f_xz_ln_attn, iden)
        x_conv = x_conv.replace_feature(f_out)
        return x_conv

class VoxelResBackBone8xVoxelNeXt(nn.Module):

    def __init__(self, model_cfg, input_channels, grid_size, **kwargs):
        super().__init__()
        self.model_cfg = model_cfg
        norm_fn = partial(nn.BatchNorm1d, eps=0.001, momentum=0.01)
        spconv_kernel_sizes = model_cfg.get('SPCONV_KERNEL_SIZES', [3, 3, 3, 3])
        channels = model_cfg.get('CHANNELS', [16, 32, 64, 128, 128])
        out_channel = model_cfg.get('OUT_CHANNEL', 128)
        self.sparse_shape = grid_size[::-1] + [1, 0, 0]
        self.conv_input = spconv.SparseSequential(spconv.SubMConv3d(input_channels, channels[0], 3, padding=1, bias=False, indice_key='subm1'), norm_fn(channels[0]), nn.ReLU())
        block = post_act_block
        self.conv1 = spconv.SparseSequential(SparseBasicBlock(channels[0], channels[0], norm_fn=norm_fn, indice_key='res1'), SparseBasicBlock(channels[0], channels[0], norm_fn=norm_fn, indice_key='res1'))
        self.conv2 = spconv.SparseSequential(block(channels[0], channels[1], spconv_kernel_sizes[0], norm_fn=norm_fn, stride=2, padding=int(spconv_kernel_sizes[0] // 2), indice_key='spconv2', conv_type='spconv'), SparseBasicBlock(channels[1], channels[1], norm_fn=norm_fn, indice_key='res2'), SparseBasicBlock(channels[1], channels[1], norm_fn=norm_fn, indice_key='res2'))
        self.conv3 = spconv.SparseSequential(block(channels[1], channels[2], spconv_kernel_sizes[1], norm_fn=norm_fn, stride=2, padding=int(spconv_kernel_sizes[1] // 2), indice_key='spconv3', conv_type='spconv'), SparseBasicBlock(channels[2], channels[2], norm_fn=norm_fn, indice_key='res3'), SparseBasicBlock(channels[2], channels[2], norm_fn=norm_fn, indice_key='res3'))
        self.conv4 = spconv.SparseSequential(block(channels[2], channels[3], spconv_kernel_sizes[2], norm_fn=norm_fn, stride=2, padding=int(spconv_kernel_sizes[2] // 2), indice_key='spconv4', conv_type='spconv'), SparseBasicBlock(channels[3], channels[3], norm_fn=norm_fn, indice_key='res4'), SparseBasicBlock(channels[3], channels[3], norm_fn=norm_fn, indice_key='res4'))
        self.conv5 = spconv.SparseSequential(block(channels[3], channels[4], spconv_kernel_sizes[3], norm_fn=norm_fn, stride=2, padding=int(spconv_kernel_sizes[3] // 2), indice_key='spconv5', conv_type='spconv'), SparseBasicBlock(channels[4], channels[4], norm_fn=norm_fn, indice_key='res5'), SparseBasicBlock(channels[4], channels[4], norm_fn=norm_fn, indice_key='res5'))
        self.conv6 = spconv.SparseSequential(block(channels[4], channels[4], spconv_kernel_sizes[3], norm_fn=norm_fn, stride=2, padding=int(spconv_kernel_sizes[3] // 2), indice_key='spconv6', conv_type='spconv'), SparseBasicBlock(channels[4], channels[4], norm_fn=norm_fn, indice_key='res6'), SparseBasicBlock(channels[4], channels[4], norm_fn=norm_fn, indice_key='res6'))
        self.conv_out = spconv.SparseSequential(spconv.SparseConv2d(channels[3], out_channel, 3, stride=1, padding=1, bias=False, indice_key='spconv_down2'), norm_fn(out_channel), nn.ReLU())
        self.shared_conv = spconv.SparseSequential(spconv.SubMConv2d(out_channel, out_channel, 3, stride=1, padding=1, bias=True), nn.BatchNorm1d(out_channel), nn.ReLU(True))
        self.Tri_fusion = Tri_single_view(128)
        self.forward_ret_dict = {}
        self.num_point_features = out_channel
        self.backbone_channels = {'x_conv1': channels[0], 'x_conv2': channels[1], 'x_conv3': channels[2], 'x_conv4': channels[3]}

    def bev_out(self, x_conv):
        features_cat = x_conv.features
        indices_cat = x_conv.indices[:, [0, 2, 3]]
        spatial_shape = x_conv.spatial_shape[1:]
        indices_unique, _inv = torch.unique(indices_cat, dim=0, return_inverse=True)
        features_unique = features_cat.new_zeros((indices_unique.shape[0], features_cat.shape[1]))
        features_unique.index_add_(0, _inv, features_cat)
        x_out = spconv.SparseConvTensor(features=features_unique, indices=indices_unique, spatial_shape=spatial_shape, batch_size=x_conv.batch_size)
        return x_out

    def forward(self, batch_dict):
        """
        Args:
            batch_dict:
                batch_size: int
                vfe_features: (num_voxels, C)
                voxel_coords: (num_voxels, 4), [batch_idx, z_idx, y_idx, x_idx]
        Returns:
            batch_dict:
                encoded_spconv_tensor: sparse tensor
        """
        voxel_features, voxel_coords = (batch_dict['voxel_features'], batch_dict['voxel_coords'])
        batch_size = batch_dict['batch_size']
        input_sp_tensor = spconv.SparseConvTensor(features=voxel_features, indices=voxel_coords.int(), spatial_shape=self.sparse_shape, batch_size=batch_size)
        x = self.conv_input(input_sp_tensor)
        x_conv1 = self.conv1(x)
        x_conv2 = self.conv2(x_conv1)
        x_conv3 = self.conv3(x_conv2)
        x_conv4 = self.conv4(x_conv3)
        x_conv4 = self.Tri_fusion(x_conv4)
        x_conv5 = self.conv5(x_conv4)
        x_conv6 = self.conv6(x_conv5)
        x_conv5.indices[:, 1:] *= 2
        x_conv6.indices[:, 1:] *= 4
        x_conv4 = x_conv4.replace_feature(torch.cat([x_conv4.features, x_conv5.features, x_conv6.features]))
        x_conv4.indices = torch.cat([x_conv4.indices, x_conv5.indices, x_conv6.indices])
        out = self.bev_out(x_conv4)
        out = self.conv_out(out)
        out = self.shared_conv(out)
        batch_dict.update({'encoded_spconv_tensor': out, 'encoded_spconv_tensor_stride': 8})
        batch_dict.update({'multi_scale_3d_features': {'x_conv1': x_conv1, 'x_conv2': x_conv2, 'x_conv3': x_conv3, 'x_conv4': x_conv4}})
        batch_dict.update({'multi_scale_3d_strides': {'x_conv1': 1, 'x_conv2': 2, 'x_conv3': 4, 'x_conv4': 8}})
        return batch_dict
