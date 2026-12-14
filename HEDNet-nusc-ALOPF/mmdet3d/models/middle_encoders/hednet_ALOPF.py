# AL-OPF release copy: active definitions extracted from the local experiment archive.
# Inactive experimental variants/comments were removed; see SOURCE_NOTES.md.
from functools import partial
from mmdet3d.ops import spconv as spconv
from ..registry import MIDDLE_ENCODERS
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_scatter

def post_act_block(in_channels, out_channels, kernel_size, indice_key=None, stride=1, padding=0, conv_type='subm', norm_fn=None):
    assert conv_type in ['subm', 'spconv', 'inverseconv']
    if conv_type == 'subm':
        conv = spconv.SubMConv3d(in_channels, out_channels, kernel_size, padding=padding, bias=False, indice_key=indice_key)
    elif conv_type == 'spconv':
        conv = spconv.SparseConv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=False, indice_key=indice_key)
    elif conv_type == 'inverseconv':
        conv = spconv.SparseInverseConv3d(in_channels, out_channels, kernel_size, indice_key=indice_key, bias=False)
    return spconv.SparseSequential(conv, norm_fn(out_channels), nn.ReLU())

class SparseBasicBlock(spconv.SparseModule):

    def __init__(self, inplanes, planes, norm_fn, indice_key):
        super(SparseBasicBlock, self).__init__()
        self.conv1 = spconv.SubMConv3d(inplanes, planes, kernel_size=3, stride=1, padding=1, bias=True, indice_key=indice_key)
        self.bn1 = norm_fn(planes)
        self.relu = nn.ReLU()
        self.conv2 = spconv.SubMConv3d(planes, planes, kernel_size=3, stride=1, padding=1, bias=True, indice_key=indice_key)
        self.bn2 = norm_fn(planes)

    def forward(self, x):
        out = self.conv1(x)
        out = out.replace_feature(self.bn1(out.features))
        out = out.replace_feature(self.relu(out.features))
        out = self.conv2(out)
        out = out.replace_feature(self.bn2(out.features))
        out = out.replace_feature(self.relu(out.features + x.features))
        return out

class SEDBlock(spconv.SparseModule):

    def __init__(self, dim, kernel_size, stride, num_SBB, norm_fn, indice_key):
        super(SEDBlock, self).__init__()
        first_block = post_act_block(dim, dim, kernel_size=kernel_size, stride=stride, padding=kernel_size // 2, norm_fn=norm_fn, indice_key=f'spconv_{indice_key}', conv_type='spconv')
        block_list = [first_block if stride > 1 else nn.Identity()]
        for _ in range(num_SBB):
            block_list.append(SparseBasicBlock(dim, dim, norm_fn=norm_fn, indice_key=indice_key))
        self.blocks = spconv.SparseSequential(*block_list)

    def forward(self, x):
        return self.blocks(x)

class SEDLayer(spconv.SparseModule):

    def __init__(self, dim: int, down_kernel_size: list, down_stride: list, num_SBB: list, norm_fn, indice_key):
        super().__init__()
        assert down_stride[0] == 1
        assert len(down_kernel_size) == len(down_stride) == len(num_SBB)
        self.encoder = nn.ModuleList()
        for idx in range(len(down_stride)):
            self.encoder.append(SEDBlock(dim, down_kernel_size[idx], down_stride[idx], num_SBB[idx], norm_fn, f'{indice_key}_{idx}'))
        downsample_times = len(down_stride[1:])
        self.decoder = nn.ModuleList()
        self.decoder_norm = nn.ModuleList()
        for idx, kernel_size in enumerate(down_kernel_size[1:]):
            self.decoder.append(post_act_block(dim, dim, kernel_size, norm_fn=norm_fn, conv_type='inverseconv', indice_key=f'spconv_{indice_key}_{downsample_times - idx}'))
            self.decoder_norm.append(norm_fn(dim))

    def forward(self, x):
        features = []
        for conv in self.encoder:
            x = conv(x)
            features.append(x)
        x = features[-1]
        for deconv, norm, up_x in zip(self.decoder, self.decoder_norm, features[:-1][::-1]):
            x = deconv(x)
            x = x.replace_feature(x.features + up_x.features)
            x = x.replace_feature(norm(x.features))
        return x

def unique_z_only_idx(indices):
    indices_cat = indices[:, [0, 2, 3]]
    indices_unique, _inv, counts = torch.unique(indices_cat, dim=0, return_inverse=True, return_counts=True)
    return (indices_unique, _inv, counts)

class SingleView_ln(nn.Module):

    def __init__(self, f_dim):
        super().__init__()
        norm_fn = partial(nn.BatchNorm1d, eps=0.001, momentum=0.01)
        self.f_dim = f_dim
        self.ln1 = nn.Sequential(nn.Linear(2 * f_dim, f_dim), norm_fn(f_dim), nn.ReLU())
        self.ln2 = nn.Sequential(nn.Linear(2 * f_dim, f_dim), norm_fn(f_dim))

    def forward(self, f, _inv):
        f_max = torch_scatter.scatter_max(f, _inv, dim=0)[0]
        f_max = f_max[_inv.long(), :]
        f_1 = torch.cat([f - f_max, f_max], dim=-1)
        f_1 = self.ln1(f_1)
        f_mean = torch_scatter.scatter_mean(f_1, _inv, dim=0)
        f_mean = f_mean[_inv.long(), :]
        f_2 = torch.cat([f_1 - f_mean, f_mean], dim=-1)
        f_2 = self.ln2(f_2)
        return f_2

def get_front_voxel_new(coord_voxel):
    indices_unique, _inv, counts = unique_z_only_idx(coord_voxel)
    z = coord_voxel[:, 1]
    z_max = torch_scatter.scatter_max(z, _inv, dim=0)[0]
    return (indices_unique, _inv, counts, z_max)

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
        f_weight_xz = iden - f_xz
        f_weight_xz = self.act(self.ln_weight_xz(f_weight_xz))
        f_weight_yz = iden - f_yz
        f_weight_yz = self.act(self.ln_weight_yz(f_weight_yz))
        f_weight_xy = iden - f_xy
        f_weight_xy = self.act(self.ln_weight_xy(f_weight_xy))
        f_value_xz = f_xz
        f_value_yz = f_yz
        f_value_xy = f_xy
        f_out = torch.cat([f_weight_xz * f_value_xz, f_weight_yz * f_value_yz, f_weight_xy * f_value_xy], dim=-1)
        f_out = self.ln_out(f_out)
        f_out = F.relu(f_out + iden)
        return f_out

def find_localmax_components(data: torch.Tensor, intensity: torch.Tensor, grid_width: int=763, max_iterations=None, component_algorithm: str='hook_compress'):
    """
    高效版：基于局部峰检测的二维连通域查找
    --------------------------------------------------
    输入:
        data: (N, 3) 张量, [b, y, x] 坐标（整数）
        intensity: (N,) 张量, 每个坐标的强度
        grid_width: 每个 batch 的 2D 平面宽度
        max_iterations: 可选的LPA传播轮数上限；默认None表示迭代到收敛。
                        该参数仅保留用于旧版10轮对照实验。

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
        labels = torch.arange(N, device=device)
        iteration = 0
        if max_iterations is not None or component_algorithm == 'reference':
            src_all = torch.cat([src_edges, dst_edges, peak_idx])
            dst_all = torch.cat([dst_edges, src_edges, peak_idx])
            while True:
                old = labels
                labels = torch_scatter.scatter_min(labels[src_all], dst_all, dim=0, dim_size=N)[0]
                labels = labels[labels]
                iteration += 1
                if torch.equal(labels, old):
                    break
                if max_iterations is not None and iteration >= max_iterations:
                    break
        elif component_algorithm in ('hook_compress', 'hook_compress_1', 'hook_compress_2', 'hook_compress_3'):
            pointer_jumps = {'hook_compress': 3, 'hook_compress_1': 1, 'hook_compress_2': 2, 'hook_compress_3': 3}[component_algorithm]
            nodes = labels
            while True:
                old = labels
                root_src = labels[src_edges]
                root_dst = labels[dst_edges]
                high = torch.maximum(root_src, root_dst)
                low = torch.minimum(root_src, root_dst)
                labels = torch_scatter.scatter_min(torch.cat([labels, low]), torch.cat([nodes, high]), dim=0, dim_size=N)[0]
                labels = labels[labels]
                if pointer_jumps >= 2:
                    labels = labels[labels]
                if pointer_jumps >= 3:
                    labels = labels[labels]
                iteration += 1
                if torch.equal(labels, old):
                    break
        else:
            raise ValueError(component_algorithm)
        find_localmax_components.last_iterations = iteration
        _, comp_map, _ = torch.unique(labels[peak_idx], return_inverse=True, return_counts=True)
        component_idx[peak_idx] = comp_map
    if len(peak_idx) == 0:
        find_localmax_components.last_iterations = 0
    return (component_idx, neighbor_idx)

def alrp_postprocess_legacy(indices_unique, z_max, component_idx, neighbor_idx):
    """Exact production AL-OPF post-processing used by the frozen checkpoint.

    Deliberately preserves the original 500x500 window fallback, label-zero
    handling, sentinels, and peak-column neighbor query for reproducibility.
    """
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
    space_flag = ((set_idx_x + 1) * 300 + set_idx_y).long()
    idx_mask = result > 0
    space_flag[idx_mask] = result[idx_mask] + max_grid_size * max_grid_size
    _, inv_local = torch.unique(space_flag, dim=0, return_inverse=True)
    return (inv_local, result)

class Tri_single_view(nn.Module):

    def __init__(self, f_dim):
        super().__init__()
        self.f_dim = f_dim
        self.alrp_debug_enabled = False
        self.alrp_analysis_mode = 'off'
        self.alrp_region_override = None
        self.alrp_call_count = 0
        self.last_alrp_debug = None
        self.alrp_max_iterations = None
        norm_fn = partial(nn.BatchNorm1d, eps=0.001, momentum=0.01)
        self.single_xy = SingleView_ln(f_dim)
        self.single_yz = SingleView_ln(f_dim)
        self.single_xz = SingleView_ln(f_dim)
        self.final_fusion = final_fusion(f_dim)

    def forward(self, x_conv, use_nonlocal=True):
        self.alrp_call_count += 1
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
        component_idx, neighbor_idx = find_localmax_components(indices_unique.long(), z_max, max_iterations=self.alrp_max_iterations)
        _inv_local, result = alrp_postprocess_legacy(indices_unique, z_max, component_idx, neighbor_idx)
        _inv_all = _inv_local[_inv.long()]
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
        if self.alrp_debug_enabled or self.alrp_analysis_mode in ('light', 'detail'):
            cpu = lambda value: value.detach().cpu()
            peak_mask = component_idx >= 0
            initial_region_label = torch.full_like(component_idx, -1)
            initial_region_label[peak_mask] = torch.arange(int(peak_mask.sum().item()), device=component_idx.device, dtype=component_idx.dtype)
            support_xy = torch.bincount(_inv_xy)[_inv_xy.long()]
            support_xz = torch.bincount(_inv_zy)[_inv_zy.long()]
            support_yz = torch.bincount(_inv_zx)[_inv_zx.long()]
        return x_conv

@MIDDLE_ENCODERS.register_module()
class HEDNet_ALOPF(nn.Module):

    def __init__(self, model_cfg, in_channels, sparse_shape, **kwargs):
        super().__init__()
        self.sparse_shape = sparse_shape
        norm_fn = partial(nn.BatchNorm1d, eps=0.001, momentum=0.01)
        dim = model_cfg['FEATURE_DIM']
        num_layers = model_cfg['NUM_LAYERS']
        num_SBB = model_cfg['NUM_SBB']
        down_kernel_size = model_cfg['DOWN_KERNEL_SIZE']
        down_stride = model_cfg['DOWN_STRIDE']
        self.conv1 = spconv.SparseSequential(post_act_block(in_channels, 16, 3, norm_fn=norm_fn, padding=1, indice_key='subm1', conv_type='subm'), SparseBasicBlock(16, 16, norm_fn=norm_fn, indice_key='stem'), SparseBasicBlock(16, 16, norm_fn=norm_fn, indice_key='stem'), post_act_block(16, 32, 3, norm_fn=norm_fn, stride=2, padding=1, indice_key='spconv1', conv_type='spconv'))
        self.conv2 = spconv.SparseSequential(SEDLayer(32, down_kernel_size, down_stride, num_SBB, norm_fn=norm_fn, indice_key='sedlayer2'), post_act_block(32, 64, 3, norm_fn=norm_fn, stride=2, padding=1, indice_key='spconv2', conv_type='spconv'))
        self.conv3 = spconv.SparseSequential(SEDLayer(64, down_kernel_size, down_stride, num_SBB, norm_fn=norm_fn, indice_key='sedlayer3'), post_act_block(64, dim, 3, norm_fn=norm_fn, stride=(1, 2, 2), padding=1, indice_key='spconv3', conv_type='spconv'))
        self.layers = nn.ModuleList()
        for idx in range(num_layers):
            conv = SEDLayer(dim, down_kernel_size, down_stride, num_SBB, norm_fn=norm_fn, indice_key=f'sedlayer{idx + 4}')
            self.layers.append(conv)
        self.conv_out = spconv.SparseSequential(spconv.SparseConv3d(dim, dim, (3, 1, 1), stride=(2, 1, 1), padding=0, bias=False, indice_key='spconv4'), norm_fn(dim), nn.ReLU(), spconv.SparseConv3d(dim, dim, (3, 1, 1), stride=(2, 1, 1), padding=0, bias=False, indice_key='spconv5'), norm_fn(dim), nn.ReLU())
        self.tri_pillar4 = Tri_single_view(dim)
        self.num_point_features = dim
        self.init_weights()

    def init_weights(self):
        for _, m in self.named_modules():
            if isinstance(m, (spconv.SubMConv3d, spconv.SparseConv3d)):
                nn.init.kaiming_normal_(m.weight, a=0, mode='fan_out', nonlinearity='relu')
                if hasattr(m, 'bias') and m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                if hasattr(m, 'bias') and m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, voxel_features, voxel_coords, batch_size):
        x = spconv.SparseConvTensor(features=voxel_features, indices=voxel_coords.int(), spatial_shape=self.sparse_shape, batch_size=batch_size)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.tri_pillar4(x)
        for conv in self.layers:
            x = conv(x)
        out = self.conv_out(x).dense()
        N, C, D, H, W = out.shape
        out = out.view(N, C * D, H, W)
        return out
