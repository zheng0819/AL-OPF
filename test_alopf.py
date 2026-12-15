"""Small examples for ALRP, SPFE and VFOFA."""

import unittest

import torch

from alopf import SPFE, VFOFA, alrp


class TestALOPF(unittest.TestCase):
    def check_regions(self, voxels, expected):
        labels = alrp(torch.tensor(voxels), spatial_shape=(8, 4, 8), batch_size=2)
        # Only membership matters, not the numerical order of region IDs.
        target = torch.tensor(expected)
        self.assertTrue(torch.equal(labels[:, None] == labels, target[:, None] == target))

    def test_diagonal_peaks_and_batches(self):
        self.check_regions(
            [[0, 0, 0, 0], [0, 4, 0, 0], [0, 4, 1, 1], [0, 4, 2, 2], [1, 4, 1, 1]],
            [0, 0, 0, 0, 1],
        )

    def test_closest_peak_by_height(self):
        self.check_regions([[0, 6, 0, 0], [0, 2, 0, 1], [0, 3, 0, 2]], [0, 1, 1])

    def test_single_hop_assignment(self):
        self.check_regions([[0, 4 - x, 0, x] for x in range(4)], [0, 0, 1, 2])

    def test_slice_pooling(self):
        block = SPFE(1).eval()
        with torch.no_grad():
            for layer in (block.ln1[0], block.ln2[0]):
                layer.weight.copy_(torch.tensor([[1.0, 2.0]]))
                layer.bias.zero_()
        features = torch.tensor([[1.0], [3.0], [2.0]])
        maximum = torch.tensor([[3.0], [3.0], [2.0]])
        mid = block.ln1(torch.cat((features - maximum, maximum), 1))
        mean = torch.cat((mid[:2].mean(0, keepdim=True).expand(2, 1), mid[2:]))
        expected = block.ln2(torch.cat((mid - mean, mean), 1))
        self.assertTrue(torch.allclose(block(features, torch.tensor([0, 0, 1])), expected))

    def test_gate_direction(self):
        block = VFOFA(1).eval()
        voxel = torch.tensor([[2.0]])
        planes = torch.tensor([[1.0, 2.0, 3.0]])
        with torch.no_grad():
            for gate in (block.ln_weight_xz, block.ln_weight_yz, block.ln_weight_xy):
                gate[0].weight.fill_(1)
                gate[0].bias.zero_()
            block.ln_out[0].weight.fill_(1)
            block.ln_out[0].bias.zero_()
        expected = voxel + block.ln_out(planes * torch.sigmoid(voxel - planes))
        self.assertTrue(torch.allclose(block(voxel, *planes.split(1, 1)), expected))


if __name__ == "__main__":
    unittest.main()
