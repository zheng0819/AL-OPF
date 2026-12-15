"""Adaptive Local Orthogonal Plane Fusion for sparse [batch, z, y, x] voxels."""

import torch
from torch import nn
from torch_scatter import scatter_max, scatter_mean, scatter_min


def neighbors_8(columns, shape, batch_size):
    """Return column indices in row-major neighbor order, or -1 for empty cells."""
    height, width = map(int, shape)
    batch, y, x = columns.unbind(1)
    lookup = columns.new_full((int(batch_size) * height * width,), -1)
    lookup[(batch * height + y) * width + x] = torch.arange(len(columns), device=columns.device)
    offsets = columns.new_tensor(
        [[-1, -1], [-1, 0], [-1, 1], [0, -1], [0, 1], [1, -1], [1, 0], [1, 1]]
    )
    ny = y[:, None] + offsets[:, 0]
    nx = x[:, None] + offsets[:, 1]
    valid = (ny >= 0) & (ny < height) & (nx >= 0) & (nx < width)
    keys = (batch[:, None] * height + ny) * width + nx
    return lookup[keys.masked_fill(~valid, 0)].masked_fill(~valid, -1)


def peak_components(peak, neighbors, max_rounds=None):
    """Propagate minimum labels along peak-to-peak edges with pointer jumping."""
    nodes = torch.arange(len(peak), device=peak.device)
    adjacent = (neighbors >= 0) & peak[:, None] & peak[neighbors.clamp_min(0)]
    src = nodes[:, None].expand_as(neighbors)[adjacent]
    dst = neighbors[adjacent]
    targets = torch.cat((nodes, dst))
    labels = nodes
    rounds = 0
    while True:
        previous = labels
        labels = scatter_min(torch.cat((labels, labels[src])), targets, dim=0)[0]
        labels = labels[labels]
        rounds += 1
        if torch.equal(previous, labels) or (max_rounds is not None and rounds >= max_rounds):
            break
    components = torch.full_like(nodes, -1)
    components[peak] = torch.unique(labels[peak], return_inverse=True)[1]
    return components


def partition_columns(columns, heights, neighbors, mode="paper"):
    """Assign non-peaks once, using only the original neighboring peaks."""
    idx = neighbors.clamp_min(0)
    neighbor_z = heights[idx].masked_fill(neighbors < 0, -1)
    peak = (heights[:, None] >= neighbor_z).all(dim=1)
    components = peak_components(peak, neighbors, 10 if mode == "voxel_window" else None)
    near_peak = (neighbors >= 0) & peak[idx]
    distance = (neighbor_z - heights[:, None]).abs()
    best = distance.masked_fill(~near_peak, torch.iinfo(distance.dtype).max).argmin(1)
    nearest = components[idx.gather(1, best[:, None]).squeeze(1)]
    has_peak = near_peak.any(dim=1)

    if mode == "paper":
        # Component zero is valid. Each unassigned column gets its own region.
        region = torch.where(peak, components, nearest)
        new_ids = torch.arange(len(columns), device=columns.device) + len(columns)
        region = torch.where(peak | has_peak, region, new_ids)
    else:
        # The earlier backbones grouped unassigned columns in 20-cell windows.
        batch, y, x = columns.unbind(1)
        window = torch.stack((batch, y // 20, x // 20), dim=1)
        window_id = torch.unique(window, dim=0, return_inverse=True)[1]
        region = torch.where(has_peak & (nearest > 0), nearest + len(columns), window_id)
    return torch.unique(region, return_inverse=True)[1]


def alrp(coords, spatial_shape, batch_size, mode="paper"):
    """Map each voxel to its adaptive local region (Algorithm 1)."""
    if mode not in ("paper", "hed_window", "voxel_window"):
        raise ValueError(f"Unknown AL-OPF mode: {mode}")
    if coords.numel() == 0:
        return coords.new_empty(0, dtype=torch.long)
    coords = coords.long()
    columns, inverse = torch.unique(coords[:, [0, 2, 3]], dim=0, return_inverse=True)
    heights = scatter_max(coords[:, 1], inverse, dim=0)[0]
    neighbors = neighbors_8(columns, spatial_shape[-2:], batch_size)
    return partition_columns(columns, heights, neighbors, mode)[inverse]


class SPFE(nn.Module):
    """Pool each slice twice, first by maximum and then by mean."""

    def __init__(self, channels):
        super().__init__()
        self.ln1 = nn.Sequential(
            nn.Linear(2 * channels, channels),
            nn.BatchNorm1d(channels, eps=1e-3, momentum=0.01),
            nn.ReLU(),
        )
        self.ln2 = nn.Sequential(
            nn.Linear(2 * channels, channels),
            nn.BatchNorm1d(channels, eps=1e-3, momentum=0.01),
        )

    def forward(self, features, group):
        maximum = scatter_max(features, group, dim=0)[0][group]
        mid = self.ln1(torch.cat((features - maximum, maximum), dim=1))
        mean = scatter_mean(mid, group, dim=0)[group]
        return self.ln2(torch.cat((mid - mean, mean), dim=1))


class VFOFA(nn.Module):
    """Gate the three plane features channel-wise and add the voxel residual."""

    def __init__(self, channels):
        super().__init__()
        self.ln_weight_xz = nn.Sequential(nn.Linear(channels, channels))
        self.ln_weight_yz = nn.Sequential(nn.Linear(channels, channels))
        self.ln_weight_xy = nn.Sequential(nn.Linear(channels, channels))
        self.ln_out = nn.Sequential(
            nn.Linear(3 * channels, channels),
            nn.BatchNorm1d(channels, eps=1e-3, momentum=0.01),
        )

    def forward(self, voxel, xy, xz, yz, reverse=False):
        # The layer names follow the checkpoint keys, in XY, XZ, YZ input order.
        gates = (self.ln_weight_xz, self.ln_weight_yz, self.ln_weight_xy)
        weighted = []
        for plane, gate in zip((xy, xz, yz), gates):
            delta = plane - voxel if reverse else voxel - plane
            weighted.append(torch.sigmoid(gate(delta)) * plane)
        return torch.relu(voxel + self.ln_out(torch.cat(weighted, dim=1)))


class ALOPF(nn.Module):
    def __init__(self, channels, mode="paper"):
        super().__init__()
        self.mode = mode
        self.single_xy = SPFE(channels)
        self.single_yz = SPFE(channels)
        self.single_xz = SPFE(channels)
        self.final_fusion = VFOFA(channels)

    def fuse(self, features, coords, spatial_shape, batch_size):
        if not len(features):
            return features
        region = alrp(coords, spatial_shape, batch_size, self.mode)
        batch, z, y, x = coords.long().unbind(1)

        def slices(axis):
            key = torch.stack((batch, axis, region), dim=1)
            return torch.unique(key, dim=0, return_inverse=True)[1]

        # The three stored branches use fixed z, y and x, respectively.
        xy = self.single_xy(features, slices(z))
        xz = self.single_yz(features, slices(y))
        yz = self.single_xz(features, slices(x))
        return self.final_fusion(features, xy, xz, yz, reverse=self.mode == "voxel_window")

    def forward(self, sparse):
        features = self.fuse(
            sparse.features, sparse.indices, sparse.spatial_shape, sparse.batch_size
        )
        return sparse.replace_feature(features)
