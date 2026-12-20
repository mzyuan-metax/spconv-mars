# Copyright 2019 Yan Yan
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import numpy as np
import time
import torch
import spconv
from spconv.backend import (points_to_voxel_3d_gpu, points_to_voxel_3d_gpu_full_mean, points_to_voxel_2d_gpu, points_to_voxel_2d_gpu_full_mean)
from spconv.backend import (points_to_voxel_4d_np,
                     points_to_voxel_4d_np_full_mean,
                     points_to_voxel_4d_np_empty_mean,
                     points_to_voxel_3d_np,
                     points_to_voxel_3d_np_full_mean,
                     points_to_voxel_3d_np_empty_mean,
                     points_to_voxel_2d_np,
                     points_to_voxel_2d_np_full_mean,
                     points_to_voxel_2d_np_empty_mean,
                     points_to_voxel_1d_np,
                     points_to_voxel_1d_np_full_mean,
                     points_to_voxel_1d_np_empty_mean,
                     points_to_voxel_3d_with_filtering)


def points_to_voxel(points,
                    voxel_size,
                    coors_range,
                    coor_to_voxelidx,
                    max_points=35,
                    max_voxels=20000,
                    full_mean=False,
                    block_filtering=False,
                    block_factor=1,
                    block_size=8,
                    height_threshold=0.2,
                    height_high_threshold=3.0,
                    pad_output=False,
                    empty_mean=False,
                    dims=3,
                    device=torch.device('cpu'),
                    gettime=False,
                    module=spconv.backend):
    if full_mean:
        assert empty_mean is False
    if full_mean:
        assert block_filtering is False
    if empty_mean:
        assert block_filtering is False

    voxel_dims = len(voxel_size)
    if device.type == 'cuda':
        if not isinstance(voxel_size, torch.Tensor):
            voxel_size = torch.tensor(
                voxel_size, dtype=points.dtype, device=device)
        if not isinstance(coors_range, torch.Tensor):
            coors_range = torch.tensor(
                coors_range, dtype=points.dtype, device=device)

        voxel_dims = len(voxel_size)
        voxelmap_shape = tuple(torch.round(
            (coors_range[voxel_dims:] - coors_range[:voxel_dims]) / voxel_size).to(torch.int64).tolist())[::-1]
        num_points_per_voxel = torch.zeros(
            (max_voxels,), dtype=torch.int32, device=device)
        voxels = torch.zeros((max_voxels, max_points, points.shape[-1]),
                             dtype=points.dtype, device=device)
        voxel_point_mask = torch.zeros((max_voxels, max_points),
                                       dtype=points.dtype, device=device)
        coors = torch.zeros((max_voxels, voxel_dims),
                            dtype=torch.int32, device=device)
        point_to_voxelidx = torch.zeros(
            (points.shape[0],), dtype=torch.int32, device=device)
        # res = {
        #     "voxels": voxels,
        #     "coordinates": coors,
        #     "num_points_per_voxel": num_points_per_voxel,
        #     "voxel_point_mask": voxel_point_mask,
        #     "point_to_voxelidx": point_to_voxelidx
        # }
        # assert dims == 3, "GPU only support 3D"
        if full_mean:
            means = torch.zeros(
                (max_voxels, points.shape[-1]), dtype=points.dtype, device=device)
            if gettime:
                fwd_st = time.time()
            if voxel_dims == 3:
                points, voxels, voxel_point_mask, coors, num_points_per_voxel, coor_to_voxelidx, voxel_size, coors_range, max_points, max_voxels, point_to_voxelidx, voxel_num = points_to_voxel_3d_gpu_full_mean(
                    points, voxels, voxel_point_mask, means, coors, num_points_per_voxel, coor_to_voxelidx, voxel_size, coors_range, max_points, max_voxels, point_to_voxelidx)
            elif voxel_dims == 2:
                points, voxels, voxel_point_mask, coors, num_points_per_voxel, coor_to_voxelidx, voxel_size, coors_range, max_points, max_voxels, point_to_voxelidx, voxel_num = points_to_voxel_2d_gpu_full_mean(
                    points, voxels, voxel_point_mask, means, coors, num_points_per_voxel, coor_to_voxelidx, voxel_size, coors_range, max_points, max_voxels, point_to_voxelidx)
            torch.cuda.synchronize()
            if gettime:
                fwd_et = time.time()
                print(
                    f"fed e2e cost time : \tspconv inner:{( fwd_et-fwd_st)*1000}ms")
        elif not empty_mean and not block_filtering:
            if gettime:
                fwd_st = time.time()
            if voxel_dims == 3:
                points, voxels, voxel_point_mask, coors, num_points_per_voxel, coor_to_voxelidx, voxel_size, coors_range, max_points, max_voxels, point_to_voxelidx, voxel_num = points_to_voxel_3d_gpu(
                    points, voxels, voxel_point_mask, coors, num_points_per_voxel, coor_to_voxelidx, voxel_size, coors_range, max_points, max_voxels, point_to_voxelidx)
            elif voxel_dims == 2:
                points, voxels, voxel_point_mask, coors, num_points_per_voxel, coor_to_voxelidx, voxel_size, coors_range, max_points, max_voxels, point_to_voxelidx, voxel_num = points_to_voxel_2d_gpu(
                    points, voxels, voxel_point_mask, coors, num_points_per_voxel, coor_to_voxelidx, voxel_size, coors_range, max_points, max_voxels, point_to_voxelidx)
            torch.cuda.synchronize()
            if gettime:
                fwd_et = time.time()
                print(
                    f"fed e2e cost time : \tspconv inner:{( fwd_et-fwd_st)*1000}ms")

        res = {
            "voxels": voxels,
            "coordinates": coors,
            "num_points_per_voxel": num_points_per_voxel,
            "voxel_point_mask": voxel_point_mask,
            "point_to_voxelidx": point_to_voxelidx
        }

    else:
        # TODO: check point2voxel cpu
        if not isinstance(voxel_size, np.ndarray):
            voxel_size = np.array(voxel_size, dtype=points.dtype)
        if not isinstance(coors_range, np.ndarray):
            coors_range = np.array(coors_range, dtype=points.dtype)
        voxelmap_shape = (coors_range[voxel_dims:] - coors_range[:voxel_dims]) / voxel_size
        voxelmap_shape = tuple(
            np.round(voxelmap_shape).astype(np.int32).tolist())
        voxelmap_shape = voxelmap_shape[::-1]
        num_points_per_voxel = np.zeros(shape=(max_voxels, ), dtype=np.int32)
        voxels = np.zeros(shape=(max_voxels, max_points, points.shape[-1]),
                          dtype=points.dtype)
        voxel_point_mask = np.zeros(shape=(max_voxels, max_points),
                                    dtype=points.dtype)
        coors = np.zeros(shape=(max_voxels, voxel_dims), dtype=np.int32)
        point_to_voxelidx = np.zeros(shape=(points.shape[0],), dtype=np.int32)
        res = {
            "voxels": voxels,
            "coordinates": coors,
            "num_points_per_voxel": num_points_per_voxel,
            "voxel_point_mask": voxel_point_mask,
            "point_to_voxelidx": point_to_voxelidx
        }
        if full_mean:
            means = np.zeros(
                shape=(max_voxels, points.shape[-1]), dtype=points.dtype)
            voxel_num = getattr(module, f"points_to_voxel_{dims}d_np_full_mean")(points, voxels,
                                                                                 voxel_point_mask, means, coors,
                                                                                 num_points_per_voxel,
                                                                                 coor_to_voxelidx,
                                                                                 voxel_size.tolist(),
                                                                                 coors_range.tolist(),
                                                                                 max_points, max_voxels, point_to_voxelidx)
        elif empty_mean:
            means = np.zeros(
                shape=(max_voxels, points.shape[-1]), dtype=points.dtype)
            voxel_num = getattr(module, f"points_to_voxel_{dims}d_np_empty_mean")(points, voxels,
                                                                                  voxel_point_mask, means, coors,
                                                                                  num_points_per_voxel,
                                                                                  coor_to_voxelidx,
                                                                                  voxel_size.tolist(),
                                                                                  coors_range.tolist(),
                                                                                  max_points, max_voxels, point_to_voxelidx)
        elif block_filtering:
            assert dims == 3, "block_filtering is only supported for 3D"
            block_shape = [*voxelmap_shape[1:]]
            block_shape = [b // block_factor for b in block_shape]
            mins = np.full(block_shape, 99999999, dtype=points.dtype)
            maxs = np.full(block_shape, -99999999, dtype=points.dtype)
            voxel_mask = np.zeros((max_voxels, ), dtype=np.int32)
            voxel_num = points_to_voxel_3d_with_filtering(
                points, voxels, voxel_point_mask, voxel_mask, mins, maxs,
                coors, num_points_per_voxel, coor_to_voxelidx,
                voxel_size.tolist(), coors_range.tolist(), max_points,
                max_voxels, block_factor, block_size, height_threshold,
                height_high_threshold)
            voxel_mask = voxel_mask.astype(np.bool_)
            coors_ = coors[voxel_mask]
            if pad_output:
                res["coordinates"][:voxel_num] = coors_
                res["voxels"][:voxel_num] = voxels[voxel_mask]
                res["voxel_point_mask"][:voxel_num] = voxel_point_mask[
                    voxel_mask]
                res["num_points_per_voxel"][:voxel_num] = num_points_per_voxel[
                    voxel_mask]
                res["coordinates"][voxel_num:] = 0
                res["voxels"][voxel_num:] = 0
                res["num_points_per_voxel"][voxel_num:] = 0
                res["voxel_point_mask"][voxel_num:] = 0
            else:
                res["coordinates"] = coors_
                res["voxels"] = voxels[voxel_mask]
                res["num_points_per_voxel"] = num_points_per_voxel[voxel_mask]
                res["voxel_point_mask"] = voxel_point_mask[voxel_mask]
            voxel_num = coors_.shape[0]
        else:
            voxel_num = getattr(module, f"points_to_voxel_{dims}d_np")(points, voxels, voxel_point_mask,
                                                                       coors, num_points_per_voxel,
                                                                       coor_to_voxelidx,
                                                                       voxel_size.tolist(),
                                                                       coors_range.tolist(), max_points,
                                                                       max_voxels, point_to_voxelidx)
    res["voxel_num"] = voxel_num
    res["voxel_point_mask"] = res["voxel_point_mask"].reshape(
        -1, max_points, 1)
    return res


class VoxelGenerator():
    def __init__(self,
                 voxel_size,
                 point_cloud_range,
                 max_num_points,
                 max_voxels=20000,
                 full_mean=True):
        point_cloud_range = np.array(point_cloud_range, dtype=np.float32)
        # [0, -40, -3, 70.4, 40, 1]
        voxel_size = np.array(voxel_size, dtype=np.float32)
        grid_size = (point_cloud_range[3:] -
                     point_cloud_range[:3]) / voxel_size
        grid_size = np.round(grid_size).astype(np.int64)
        voxelmap_shape = tuple(np.round(grid_size).astype(np.int32).tolist())
        voxelmap_shape = voxelmap_shape[::-1]

        self._coor_to_voxelidx = np.full(voxelmap_shape, -1, dtype=np.int32)
        self._voxel_size = voxel_size
        self._point_cloud_range = point_cloud_range
        self._max_num_points = max_num_points
        self._max_voxels = max_voxels
        self._grid_size = grid_size
        self._full_mean = full_mean

    def generate(self, points, max_voxels=None):
        res = points_to_voxel(points, self._voxel_size,
                              self._point_cloud_range, self._coor_to_voxelidx,
                              self._max_num_points, max_voxels
                              or self._max_voxels, self._full_mean)
        voxels = res["voxels"]
        coors = res["coordinates"]
        num_points_per_voxel = res["num_points_per_voxel"]
        voxel_num = res["voxel_num"]
        coors = coors[:voxel_num]
        voxels = voxels[:voxel_num]
        num_points_per_voxel = num_points_per_voxel[:voxel_num]

        return (voxels, coors, num_points_per_voxel)

    def generate_multi_gpu(self, points, max_voxels=None):
        res = points_to_voxel(points, self._voxel_size,
                              self._point_cloud_range, self._coor_to_voxelidx,
                              self._max_num_points, max_voxels
                              or self._max_voxels, self._full_mean)
        voxels = res["voxels"]
        coors = res["coordinates"]
        num_points_per_voxel = res["num_points_per_voxel"]
        voxel_num = res["voxel_num"]
        return (voxels, coors, num_points_per_voxel)

    @property
    def voxel_size(self):
        return self._voxel_size

    @property
    def max_num_points_per_voxel(self):
        return self._max_num_points

    @property
    def point_cloud_range(self):
        return self._point_cloud_range

    @property
    def grid_size(self):
        return self._grid_size


class VoxelGeneratorV2:
    def __init__(self,
                 voxel_size,
                 point_cloud_range,
                 max_num_points,
                 max_voxels=20000,
                 full_mean=False,
                 block_filtering=False,
                 block_factor=8,
                 block_size=3,
                 height_threshold=0.1,
                 height_high_threshold=2.0):
        assert full_mean is False, "don't use this."
        point_cloud_range = np.array(point_cloud_range, dtype=np.float32)
        # [0, -40, -3, 70.4, 40, 1]
        voxel_size = np.array(voxel_size, dtype=np.float32)
        grid_size = (point_cloud_range[3:] -
                     point_cloud_range[:3]) / voxel_size
        grid_size = np.round(grid_size).astype(np.int64)
        if block_filtering:
            assert block_size > 0
            assert grid_size[0] % block_factor == 0
            assert grid_size[1] % block_factor == 0

        voxelmap_shape = tuple(np.round(grid_size).astype(np.int32).tolist())
        voxelmap_shape = voxelmap_shape[::-1]
        self._coor_to_voxelidx = np.full(voxelmap_shape, -1, dtype=np.int32)
        self._voxel_size = voxel_size
        self._point_cloud_range = point_cloud_range
        self._max_num_points = max_num_points
        self._max_voxels = max_voxels
        self._grid_size = grid_size
        self._full_mean = full_mean
        self._block_filtering = block_filtering
        self._block_factor = block_factor
        self._height_threshold = height_threshold
        self._block_size = block_size
        self._height_high_threshold = height_high_threshold

    def generate(self, points, max_voxels=None):
        res = points_to_voxel(points, self._voxel_size,
                              self._point_cloud_range, self._coor_to_voxelidx,
                              self._max_num_points, max_voxels
                              or self._max_voxels, self._full_mean,
                              self._block_filtering, self._block_factor,
                              self._block_size, self._height_threshold,
                              self._height_high_threshold)
        for k, v in res.items():
            if k != "voxel_num":
                res[k] = v[:res["voxel_num"]]
        return res

    def generate_multi_gpu(self, points, max_voxels=None):
        res = points_to_voxel(points,
                              self._voxel_size,
                              self._point_cloud_range,
                              self._coor_to_voxelidx,
                              self._max_num_points,
                              max_voxels or self._max_voxels,
                              self._full_mean,
                              self._block_filtering,
                              self._block_factor,
                              self._block_size,
                              self._height_threshold,
                              self._height_high_threshold,
                              pad_output=True)
        return res

    @property
    def voxel_size(self):
        return self._voxel_size

    @property
    def max_num_points_per_voxel(self):
        return self._max_num_points

    @property
    def point_cloud_range(self):
        return self._point_cloud_range

    @property
    def grid_size(self):
        return self._grid_size


class PointToVoxel():
    def __init__(self,
                 vsize_xyz,
                 coors_range_xyz,
                 num_point_features,
                 max_num_voxels=20000,
                 max_num_points_per_voxel=5,
                 full_mean=False,
                 empty_mean=False,
                 device=torch.device('cpu')):
        # if num_point_features != len(vsize_xyz) and len(vsize_xyz) == 3:
        #     num_point_features = 3
        voxel_dims = len(vsize_xyz)
        if device == torch.device('cuda'):
            coors_range_xyz = torch.tensor(
                coors_range_xyz, dtype=torch.float32, device=device)
            vsize_xyz = torch.tensor(
                vsize_xyz, dtype=torch.float32, device=device)
            grid_size = (coors_range_xyz[voxel_dims:] -
                         coors_range_xyz[:voxel_dims]) / vsize_xyz
            grid_size = torch.round(grid_size).to(dtype=torch.int64)
            voxelmap_shape = tuple(torch.round(
                grid_size).to(dtype=torch.int32).tolist())[::-1]
            self._coor_to_voxelidx = torch.full(
                voxelmap_shape, -1, dtype=torch.int32, device=device)
        else:
            coors_range_xyz = np.array(coors_range_xyz, dtype=np.float32)
            vsize_xyz = np.array(vsize_xyz, dtype=np.float32)
            grid_size = (coors_range_xyz[voxel_dims:] -
                         coors_range_xyz[:voxel_dims]) / vsize_xyz
            grid_size = np.round(grid_size).astype(np.int64)
            voxelmap_shape = tuple(
                np.round(grid_size).astype(np.int32).tolist())
            voxelmap_shape = voxelmap_shape[::-1]
            self._coor_to_voxelidx = np.full(
                voxelmap_shape, -1, dtype=np.int32)
        self._voxel_size = vsize_xyz
        self._point_cloud_range = coors_range_xyz
        self._max_num_points = max_num_points_per_voxel
        self._max_voxels = max_num_voxels
        self._grid_size = grid_size
        self._full_mean = full_mean
        self._device = device
        self._empty_mean = empty_mean
        self._num_point_features = num_point_features

    def __call__(self, points, full_mean=False, max_num_voxels=None, empty_mean=False, device=torch.device('cpu'), gettime=False):
        voxels, coors, num_points_per_voxel, _ = self.generate_voxel_with_id(
            points, full_mean=full_mean, max_num_voxels=max_num_voxels, empty_mean=empty_mean, device=device, gettime=gettime)
        return voxels, coors, num_points_per_voxel

    def generate_voxel_with_id(self, points, full_mean=False, max_num_voxels=None, empty_mean=False, device=torch.device('cpu'), gettime=False):
        if device == torch.device('cuda') or self._device == torch.device('cuda'):
            device = torch.device('cuda')
            if isinstance(points, np.ndarray):
                points = torch.from_numpy(points)
            if points.dtype != torch.float32:
                points = points.to(torch.float32)
            if points.device != device:
                points = points.to(device)
        else:
            device = torch.device('cpu')
            points = points.cpu().numpy()
        res = points_to_voxel(points, self._voxel_size,
                              self._point_cloud_range, self._coor_to_voxelidx,
                              self._max_num_points, max_num_voxels
                              or self._max_voxels, full_mean=full_mean or self._full_mean, empty_mean=empty_mean or self._empty_mean, dims=self._num_point_features, device=device, gettime=gettime)
        voxels = res["voxels"]
        coors = res["coordinates"]
        num_points_per_voxel = res["num_points_per_voxel"]
        voxel_num = res["voxel_num"]
        point_to_voxelidx = res["point_to_voxelidx"]
        coors = coors[:voxel_num]
        voxels = voxels[:voxel_num]
        num_points_per_voxel = num_points_per_voxel[:voxel_num]
        self._coor_to_voxelidx[:] = -1
        if device == torch.device('cuda'):
            return voxels.float(), coors, num_points_per_voxel, point_to_voxelidx.long()
        else:
            return torch.from_numpy(voxels).float(), torch.from_numpy(coors), torch.from_numpy(num_points_per_voxel), torch.from_numpy(point_to_voxelidx).long()

    @property
    def vsize_xyz(self):
        return self._voxel_size

    @property
    def max_num_points_per_voxel(self):
        return self._max_num_points

    @property
    def coors_range_xyz(self):
        return self._point_cloud_range

    @property
    def grid_size(self):
        return self._grid_size
