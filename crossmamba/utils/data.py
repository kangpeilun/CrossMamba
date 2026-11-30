from functools import partial

import numpy as np
import torch

from crossmamba.modules.ops import grid_subsample, radius_search
from crossmamba.utils.torch import build_dataloader


# Stack mode utilities


def precompute_data_stack_mode(points, lengths, num_stages, voxel_size, radius, neighbor_limits):
    """Precompute multi-scale point clouds and neighborhood indices for KPConv.

    This function builds the complete multi-scale data structure needed by the KPConvFPN
    backbone. It is called once per batch in the collate function, so that the forward pass
    can directly use precomputed indices without redundant computation.

    Args:
        points: Concatenated point coordinates for the batch, shape [N_total, 3].
        lengths: Number of points per sample in the batch (for batched radius search).
        num_stages: Number of KPConv encoder stages (typically 4).
        voxel_size: Base voxel size for grid subsampling (0.025 for 3DMatch, 0.5 for forest).
        radius: Base search radius for neighbor queries (doubles each stage).
        neighbor_limits: Max neighbor count per stage, determined by calibrate_neighbors_stack_mode.

    Returns:
        dict with keys:
            points: List of point tensors at each scale [stage0, stage1, ...].
            lengths: List of length tensors at each scale.
            neighbors: List of neighbor indices for intra-stage convolution.
            subsampling: List of indices mapping coarse points -> fine neighbors (encoder down).
            upsampling: List of indices mapping fine points -> coarse neighbors (decoder up).
    """
    assert num_stages == len(neighbor_limits)

    points_list = []
    lengths_list = []
    neighbors_list = []
    subsampling_list = []
    upsampling_list = []

    # Step 1: Build multi-scale point clouds via iterative grid subsampling.
    # Each stage halves the point count (roughly) by doubling voxel_size.
    # Stage 0 = original, Stage 1 = 2x voxel, Stage 2 = 4x, etc.
    for i in range(num_stages):
        if i > 0:
            points, lengths = grid_subsample(points, lengths, voxel_size=voxel_size)
        points_list.append(points)
        lengths_list.append(lengths)
        voxel_size *= 2

    # Step 2: Precompute three types of neighborhood indices at each scale.
    for i in range(num_stages):
        cur_points = points_list[i]
        cur_lengths = lengths_list[i]

        # neighbors[i]: For each point at stage i, find its spatial neighbors within
        # `radius`. Used by KPConv to aggregate local features (self-convolution).
        neighbors = radius_search(
            cur_points,
            cur_points,
            cur_lengths,
            cur_lengths,
            radius,
            neighbor_limits[i],
        )
        neighbors_list.append(neighbors)

        if i < num_stages - 1:
            sub_points = points_list[i + 1]
            sub_lengths = lengths_list[i + 1]

            # subsampling[i]: For each coarse point at stage i+1, find its neighbors
            # in the fine points at stage i. Used by encoder to pool fine features
            # into coarse superpoints (strided convolution / downsampling).
            subsampling = radius_search(
                sub_points,
                cur_points,
                sub_lengths,
                cur_lengths,
                radius,
                neighbor_limits[i],
            )
            subsampling_list.append(subsampling)

            # upsampling[i]: For each fine point at stage i, find its neighbors in
            # the coarse points at stage i+1. Used by decoder to interpolate coarse
            # features back to fine resolution (nearest-upsampling).
            # Search radius is 2x because coarse points are sparser.
            upsampling = radius_search(
                cur_points,
                sub_points,
                cur_lengths,
                sub_lengths,
                radius * 2,
                neighbor_limits[i + 1],
            )
            upsampling_list.append(upsampling)

        # Double the search radius for the next stage to match the doubled voxel_size.
        radius *= 2

    return {
        'points': points_list,
        'lengths': lengths_list,
        'neighbors': neighbors_list,
        'subsampling': subsampling_list,
        'upsampling': upsampling_list,
    }


def single_collate_fn_stack_mode(
    data_dicts, num_stages, voxel_size, search_radius, neighbor_limits, precompute_data=True
):
    r"""Collate function for single point cloud in stack mode.

    Points are organized in the following order: [P_1, ..., P_B].
    The correspondence indices are within each point cloud without accumulation.

    Args:
        data_dicts (List[Dict])
        num_stages (int)
        voxel_size (float)
        search_radius (float)
        neighbor_limits (List[int])
        precompute_data (bool=True)

    Returns:
        collated_dict (Dict)
    """
    batch_size = len(data_dicts)
    # merge data with the same key from different samples into a list
    collated_dict = {}
    for data_dict in data_dicts:
        for key, value in data_dict.items():
            if isinstance(value, np.ndarray):
                value = torch.from_numpy(value)
            if key not in collated_dict:
                collated_dict[key] = []
            collated_dict[key].append(value)

    # handle special keys: feats, points, normals
    if 'normals' in collated_dict:
        normals = torch.cat(collated_dict.pop('normals'), dim=0)
    else:
        normals = None
    feats = torch.cat(collated_dict.pop('feats'), dim=0)
    points_list = collated_dict.pop('points')
    lengths = torch.LongTensor([points.shape[0] for points in points_list])
    points = torch.cat(points_list, dim=0)

    if batch_size == 1:
        # remove wrapping brackets if batch_size is 1
        for key, value in collated_dict.items():
            collated_dict[key] = value[0]

    if normals is not None:
        collated_dict['normals'] = normals
    collated_dict['features'] = feats
    if precompute_data:
        input_dict = precompute_data_stack_mode(points, lengths, num_stages, voxel_size, search_radius, neighbor_limits)
        collated_dict.update(input_dict)
    else:
        collated_dict['points'] = points
        collated_dict['lengths'] = lengths
    collated_dict['batch_size'] = batch_size

    return collated_dict


def registration_collate_fn_stack_mode(
    data_dicts, num_stages, voxel_size, search_radius, neighbor_limits, precompute_data=True
):
    r"""Collate function for registration in stack mode.

    Points are organized in the following order: [ref_1, ..., ref_B, src_1, ..., src_B].
    The correspondence indices are within each point cloud without accumulation.

    Args:
        data_dicts (List[Dict])
        num_stages (int)
        voxel_size (float)
        search_radius (float)
        neighbor_limits (List[int])
        precompute_data (bool)

    Returns:
        collated_dict (Dict)
    """
    batch_size = len(data_dicts)
    # merge data with the same key from different samples into a list 将来自不同样本的具有相同键的数据合并到一个列表中
    collated_dict = {}
    for data_dict in data_dicts:
        for key, value in data_dict.items():
            if isinstance(value, np.ndarray):
                value = torch.from_numpy(value)
            if key not in collated_dict:
                collated_dict[key] = []
            collated_dict[key].append(value)

    # handle special keys: [ref_feats, src_feats] -> feats, [ref_points, src_points] -> points, lengths
    feats = torch.cat(collated_dict.pop('ref_feats') + collated_dict.pop('src_feats'), dim=0)
    points_list = collated_dict.pop('ref_points') + collated_dict.pop('src_points')
    lengths = torch.LongTensor([points.shape[0] for points in points_list])
    points = torch.cat(points_list, dim=0)

    if batch_size == 1:
        # remove wrapping brackets if batch_size is 1 如果batch_size为1，请删除括号
        for key, value in collated_dict.items():
            collated_dict[key] = value[0]

    collated_dict['features'] = feats
    if precompute_data:
        input_dict = precompute_data_stack_mode(points, lengths, num_stages, voxel_size, search_radius, neighbor_limits)
        collated_dict.update(input_dict)
    else:
        collated_dict['points'] = points
        collated_dict['lengths'] = lengths
    collated_dict['batch_size'] = batch_size

    return collated_dict


def calibrate_neighbors_stack_mode(
    dataset, collate_fn, num_stages, voxel_size, search_radius, keep_ratio=0.8, sample_threshold=2000
):
    """Auto-calibrate neighbor_limit per stage by analyzing the neighbor count distribution.

    radius_search requires a fixed neighbor_limit to preallocate output tensor [N, limit].
    Too large wastes memory; too small truncates real neighbors.
    This function finds the optimal limit per stage by:
      1. Scanning dataset samples to build a histogram of actual neighbor counts.
      2. Picking the smallest k such that keep_ratio (80%) of points have <= k neighbors.

    Args:
        dataset: The point cloud dataset to scan.
        collate_fn: Collate function (e.g. registration_collate_fn_stack_mode).
        num_stages: Number of KPConv encoder stages.
        voxel_size: Base voxel size.
        search_radius: Base search radius (before doubling per stage).
        keep_ratio: Fraction of points to cover without truncation (default 0.8).
        sample_threshold: Stop scanning after each stage has this many samples in its histogram.

    Returns:
        neighbor_limits: List of int, one neighbor_limit per stage.
    """
    # Theoretical upper bound: max points that fit in a sphere of given radius
    # at the current voxel density. This is the histogram length.
    hist_n = int(np.ceil(4 / 3 * np.pi * (search_radius / voxel_size + 1) ** 3))
    # neighbor_hists[stage][neighbor_count] = number of points with that many neighbors
    neighbor_hists = np.zeros((num_stages, hist_n), dtype=np.int32)
    # Use upper bound as limit during calibration so no neighbor is truncated
    max_neighbor_limits = [hist_n] * num_stages

    # Scan dataset to accumulate neighbor count distributions per stage.
    # Stop early once each stage has enough samples (> sample_threshold).
    for i in range(len(dataset)):
        data_dict = collate_fn(
            [dataset[i]], num_stages, voxel_size, search_radius, max_neighbor_limits, precompute_data=True
        )

        # For each stage, count valid neighbors per point (< N means not padding).
        # Then build a histogram: how many points have exactly j neighbors.
        counts = [np.sum(neighbors.numpy() < neighbors.shape[0], axis=1) for neighbors in data_dict['neighbors']]
        hists = [np.bincount(c, minlength=hist_n)[:hist_n] for c in counts]
        neighbor_hists += np.vstack(hists)

        # Early stop: if all stages have accumulated enough samples
        if np.min(np.sum(neighbor_hists, axis=1)) > sample_threshold:
            break

    # Cumulative sum along neighbor_count axis: cum_sum[k][s] = # of points at stage s
    # with <= k neighbors.
    cum_sum = np.cumsum(neighbor_hists.T, axis=0)
    # Find the smallest k per stage where cumulative count >= keep_ratio * total.
    # That k becomes the neighbor_limit for that stage.
    neighbor_limits = np.sum(cum_sum < (keep_ratio * cum_sum[hist_n - 1, :]), axis=0)

    return neighbor_limits


def build_dataloader_stack_mode(
    dataset,
    collate_fn,
    num_stages,
    voxel_size,
    search_radius,
    neighbor_limits,
    batch_size=1,
    num_workers=1,
    shuffle=False,
    drop_last=False,
    distributed=False,
    precompute_data=True,
):
    dataloader = build_dataloader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=shuffle,
        collate_fn=partial(
            collate_fn,
            num_stages=num_stages,
            voxel_size=voxel_size,
            search_radius=search_radius,
            neighbor_limits=neighbor_limits,
            precompute_data=precompute_data,
        ),
        drop_last=drop_last,
        distributed=distributed,
    )
    return dataloader
