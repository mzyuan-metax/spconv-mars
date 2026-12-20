from .apply import *
from .kernel import *
from .kernel_2d import *

import spconv.spconvcpu.utils as spconvutils
import numpy as np
import torch
from typing import List, Tuple, Union

class PointToVoxel(object):
    def __init__(self,
                 vsize_xyz: List[float],
                 coors_range_xyz: List[float],
                 num_point_features: int,
                 max_num_voxels: int,
                 max_num_points_per_voxel: int,
                 device: torch.device = torch.device("cpu")):

        self.voxel_generator = spconvutils.PointToVoxel(vsize_xyz, coors_range_xyz, num_point_features, max_num_voxels, max_num_points_per_voxel, device=device)

    def __call__(self, points, full_mean=False,max_num_voxels=None,empty_mean=False):
        return self.voxel_generator(points, full_mean, max_num_voxels, empty_mean)

    def generate_voxel_with_id(self, points, full_mean=False,max_num_voxels=None,empty_mean=False):
        return self.voxel_generator(points, full_mean, max_num_voxels, empty_mean)

    @property
    def vsize_xyz(self):
        # return self._voxel_size
        return self.voxel_generator._voxel_size

    @property
    def max_num_points_per_voxel(self):
        # return self._max_num_points
        return self.voxel_generator._max_num_points

    @property
    def coors_range_xyz(self):
        # return self._point_cloud_range
        return self.voxel_generator._point_cloud_range

    @property
    def grid_size(self):
        # return self._grid_size
        return self.voxel_generator._grid_size


if __name__ == '__main__':
    vsize = [0.2, 0.2, 0.2]
    coors_range = [-64, -64, -2, 64, 64, 6]
    num_point_features = 3
    max_num_voxels = 204800
    max_num_points_per_voxel = 16

    vg = PointToVoxel(vsize, coors_range, num_point_features, max_num_voxels, max_num_points_per_voxel)

    print(vg.vsize_xyz)
    print(vg.coors_range_xyz)

    pc = np.random.uniform(-10, 10, size=[1000, 3])
    pc_th = torch.from_numpy(pc)
    voxels, coords, num_points_per_voxel = vg(pc_th, empty_mean=True)

    print(voxels.size())
    print(coords.size())
    print(num_points_per_voxel.size())