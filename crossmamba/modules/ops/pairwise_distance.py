import torch


def pairwise_distance(
    x: torch.Tensor, y: torch.Tensor, normalized: bool = False, channel_first: bool = False
) -> torch.Tensor:
    r"""计算两个点云之间的逐对平方距离矩阵。

    利用 |x - y|^2 = |x|^2 - 2*x·y + |y|^2 避免显式构造 N×M×C 的差值张量，节省显存。

    Args:
        x: 点云，shape (*, N, C) 或 (*, C, N)。
        y: 点云，shape (*, M, C) 或 (*, C, M)。
        normalized: 如果为 True，假设点已归一化（|x|=|y|=1），简化为 d^2 = 2 - 2*x·y。
        channel_first: 如果为 True，通道维度在倒数第二维，即 shape (*, C, N)。

    Returns:
        sq_distances: 平方距离矩阵，shape (*, N, M)。
    """
    if channel_first:
        # (*, C, N).T @ (*, C, M) -> (*, N, M)
        channel_dim = -2
        xy = torch.matmul(x.transpose(-1, -2), y)
    else:
        # (*, N, C) @ (*, C, M) -> (*, N, M)
        channel_dim = -1
        xy = torch.matmul(x, y.transpose(-1, -2))
    if normalized:
        # 已归一化时 |x|^2 + |y|^2 = 2，直接用点积计算
        sq_distances = 2.0 - 2.0 * xy
    else:
        # |x|^2 -> (*, N, 1)，|y|^2 -> (*, 1, M)
        x2 = torch.sum(x ** 2, dim=channel_dim).unsqueeze(-1)
        y2 = torch.sum(y ** 2, dim=channel_dim).unsqueeze(-2)
        sq_distances = x2 - 2 * xy + y2
    # 数值稳定性：浮点误差可能导致极小的负值，截断为 0
    sq_distances = sq_distances.clamp(min=0.0)
    return sq_distances
