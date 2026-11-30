import torch
import torch.nn as nn
import torch.nn.functional as F

from crossmamba.modules.ops import point_to_node_partition, index_select
from crossmamba.modules.registration import get_node_correspondences
from crossmamba.modules.sinkhorn import LearnableLogOptimalTransport
from crossmamba.modules.heads import (
    SuperPointMatching,
    SuperPointTargetGenerator,
    LocalGlobalRegistration,
)
from crossmamba.modules.encoder import InterleavedMambaEncoder
from crossmamba.modules.density import DensityAwareGate, create_density_pipeline

from .backbone import KPConvFPN


class CrossMamba(nn.Module):
    """CrossMamba: cross-source forest point cloud registration network.

    Pipeline:
        KPConv-FPN backbone -> density-aware gating (Sec. 3.2.1)
        -> Interleaved Mamba Encoder (GSE + alternating intra/inter-cloud blocks)
        -> coarse superpoint matching -> optimal transport -> fine-level registration
    """
    def __init__(self, cfg):
        super().__init__()
        self.num_points_in_patch = cfg.model.num_points_in_patch
        self.matching_radius = cfg.model.ground_truth_matching_radius
        self.density_enabled = cfg.density.enabled

        self.backbone = KPConvFPN(
            cfg.backbone.input_dim,
            cfg.backbone.output_dim,
            cfg.backbone.init_dim,
            cfg.backbone.kernel_size,
            cfg.backbone.init_radius,
            cfg.backbone.init_sigma,
            cfg.backbone.group_norm,
        )

        # Completeness gate on coarse features (1024-dim)
        if self.density_enabled:
            self.density_gate = DensityAwareGate(cfg.mamba.input_dim)
            self.density_pipeline = create_density_pipeline('Photo-ULS')

        # InterleavedMambaEncoder v2 (GSE + alternating self/cross Hilbert Mamba)
        cfg_v2 = cfg.mamba
        self.mamba = InterleavedMambaEncoder(
            cfg_v2.input_dim,
            cfg_v2.output_dim,
            cfg_v2.trans_dim,
            cfg_v2.sigma_d,
            cfg_v2.sigma_a,
            cfg_v2.angle_k,
            reduction_a=cfg_v2.reduction_a,
            mamba_depth=cfg_v2.depth,
            self_depth=cfg_v2.self_depth,
            cross_depth=cfg_v2.cross_depth,
            blocks=cfg_v2.blocks,
            rms_norm=cfg_v2.rms_norm,
            drop_out=cfg_v2.drop_out,
            drop_path=cfg_v2.drop_path,
            max_num_nodes=cfg_v2.max_num_nodes,
        )

        self.coarse_target = SuperPointTargetGenerator(
            cfg.coarse_matching.num_targets, cfg.coarse_matching.overlap_threshold
        )

        self.coarse_matching = SuperPointMatching(
            cfg.coarse_matching.num_correspondences, cfg.coarse_matching.dual_normalization
        )

        self.fine_matching = LocalGlobalRegistration(
            cfg.fine_matching.topk,
            cfg.fine_matching.acceptance_radius,
            mutual=cfg.fine_matching.mutual,
            confidence_threshold=cfg.fine_matching.confidence_threshold,
            use_dustbin=cfg.fine_matching.use_dustbin,
            use_global_score=cfg.fine_matching.use_global_score,
            correspondence_threshold=cfg.fine_matching.correspondence_threshold,
            correspondence_limit=cfg.fine_matching.correspondence_limit,
            num_refinement_steps=cfg.fine_matching.num_refinement_steps,
        )

        self.optimal_transport = LearnableLogOptimalTransport(cfg.model.num_sinkhorn_iterations)

    def _compute_density_descriptor(self, ref_points, src_points):
        """Build the regional density descriptor d from raw point clouds.

        ``d = [C_lower_ref, C_lower_src, C_upper_ref, C_upper_src]``, where the
        lower/upper split follows a normalized-height threshold of
        theta_h = 0.30 for the photogrammetric reference and theta_h = 0.40 for
        the ULS source (Photo-ULS setting).

        Note: this path uses deterministic point statistics rather than the
        learnable estimator. The numeric clamps are kept unchanged so that
        existing checkpoints stay consistent.
        """
        with torch.no_grad():
            # normalized height per cloud
            ref_z = ref_points[:, 2]
            src_z = src_points[:, 2]

            ref_z_min, ref_z_max = ref_z.min(), ref_z.max()
            src_z_min, src_z_max = src_z.min(), src_z.max()
            ref_z_range = ref_z_max - ref_z_min + 1e-6
            src_z_range = src_z_max - src_z_min + 1e-6

            ref_norm_z = (ref_z - ref_z_min) / ref_z_range
            src_norm_z = (src_z - src_z_min) / src_z_range

            # regional point fractions
            ref_lower = (ref_norm_z < 0.30).float().mean().item()
            src_lower = (src_norm_z < 0.40).float().mean().item()
            ref_upper = 1.0 - ref_lower
            src_upper = 1.0 - src_lower

            density = {
                'ref': {
                    'C_lower': max(0.15, min(0.50, ref_lower)),
                    'C_upper': max(0.60, min(0.95, ref_upper)),
                    'sensor_type': 'Photo',
                },
                'src': {
                    'C_lower': max(0.30, min(0.70, src_lower)),
                    'C_upper': max(0.50, min(0.90, src_upper)),
                    'sensor_type': 'ULS',
                },
            }
        return density

    def forward(self, data_dict):
        output_dict = {}

        # Downsample point clouds
        feats = data_dict['features'].detach()
        transform = data_dict['transform'].detach()

        ref_length_c = data_dict['lengths'][-1][0].item()
        ref_length_f = data_dict['lengths'][1][0].item()
        ref_length = data_dict['lengths'][0][0].item()
        points_c = data_dict['points'][-1].detach()
        points_f = data_dict['points'][1].detach()
        points = data_dict['points'][0].detach()

        ref_points_c = points_c[:ref_length_c]
        src_points_c = points_c[ref_length_c:]
        ref_points_f = points_f[:ref_length_f]
        src_points_f = points_f[ref_length_f:]
        ref_points = points[:ref_length]
        src_points = points[ref_length:]

        output_dict['ref_points_c'] = ref_points_c
        output_dict['src_points_c'] = src_points_c
        output_dict['ref_points_f'] = ref_points_f
        output_dict['src_points_f'] = src_points_f
        output_dict['ref_points'] = ref_points
        output_dict['src_points'] = src_points

        # 1. Generate ground truth node correspondences
        _, ref_node_masks, ref_node_knn_indices, ref_node_knn_masks = point_to_node_partition(
            ref_points_f, ref_points_c, self.num_points_in_patch
        )
        _, src_node_masks, src_node_knn_indices, src_node_knn_masks = point_to_node_partition(
            src_points_f, src_points_c, self.num_points_in_patch
        )

        ref_padded_points_f = torch.cat([ref_points_f, torch.zeros_like(ref_points_f[:1])], dim=0)
        src_padded_points_f = torch.cat([src_points_f, torch.zeros_like(src_points_f[:1])], dim=0)
        ref_node_knn_points = index_select(ref_padded_points_f, ref_node_knn_indices, dim=0)
        src_node_knn_points = index_select(src_padded_points_f, src_node_knn_indices, dim=0)

        gt_node_corr_indices, gt_node_corr_overlaps = get_node_correspondences(
            ref_points_c,
            src_points_c,
            ref_node_knn_points,
            src_node_knn_points,
            transform,
            self.matching_radius,
            ref_masks=ref_node_masks,
            src_masks=src_node_masks,
            ref_knn_masks=ref_node_knn_masks,
            src_knn_masks=src_node_knn_masks,
        )

        output_dict['gt_node_corr_indices'] = gt_node_corr_indices
        output_dict['gt_node_corr_overlaps'] = gt_node_corr_overlaps

        # 2. KPFCNN Encoder
        feats_list = self.backbone(feats, data_dict)

        feats_c = feats_list[-1]  # [545, 1024]
        feats_f = feats_list[0]   # [12904, 256]

        # 3. Density-aware gating on the coarse features (Sec. 3.2.1)
        ref_feats_c = feats_c[:ref_length_c]
        src_feats_c = feats_c[ref_length_c:]

        if self.density_enabled:
            density = self._compute_density_descriptor(ref_points, src_points)
            output_dict['density'] = density

            ref_feats_c, src_feats_c = self.density_gate(ref_feats_c, src_feats_c, density)

        # 4. Interleaved Mamba Encoder (GSE + alternating intra/inter-cloud blocks)
        ref_feats_c, src_feats_c = self.mamba(
            ref_points_c.unsqueeze(0),
            src_points_c.unsqueeze(0),
            ref_feats_c.unsqueeze(0),
            src_feats_c.unsqueeze(0),
        )

        ref_feats_c_norm = F.normalize(ref_feats_c.squeeze(0), p=2, dim=1)
        src_feats_c_norm = F.normalize(src_feats_c.squeeze(0), p=2, dim=1)

        output_dict['ref_feats_c'] = ref_feats_c_norm
        output_dict['src_feats_c'] = src_feats_c_norm

        # 5. Head for fine level matching
        ref_feats_f = feats_f[:ref_length_f]
        src_feats_f = feats_f[ref_length_f:]
        output_dict['ref_feats_f'] = ref_feats_f
        output_dict['src_feats_f'] = src_feats_f

        # 6. Select topk nearest node correspondences
        with torch.no_grad():
            ref_node_corr_indices, src_node_corr_indices, node_corr_scores = self.coarse_matching(
                ref_feats_c_norm, src_feats_c_norm, ref_node_masks, src_node_masks
            )

            output_dict['ref_node_corr_indices'] = ref_node_corr_indices
            output_dict['src_node_corr_indices'] = src_node_corr_indices

            if self.training:
                ref_node_corr_indices, src_node_corr_indices, node_corr_scores = self.coarse_target(
                    gt_node_corr_indices, gt_node_corr_overlaps
                )

        # 7. Generate batched node points & feats
        ref_node_corr_knn_indices = ref_node_knn_indices[ref_node_corr_indices]
        src_node_corr_knn_indices = src_node_knn_indices[src_node_corr_indices]
        ref_node_corr_knn_masks = ref_node_knn_masks[ref_node_corr_indices]
        src_node_corr_knn_masks = src_node_knn_masks[src_node_corr_indices]
        ref_node_corr_knn_points = ref_node_knn_points[ref_node_corr_indices]
        src_node_corr_knn_points = src_node_knn_points[src_node_corr_indices]

        ref_padded_feats_f = torch.cat([ref_feats_f, torch.zeros_like(ref_feats_f[:1])], dim=0)
        src_padded_feats_f = torch.cat([src_feats_f, torch.zeros_like(src_feats_f[:1])], dim=0)
        ref_node_corr_knn_feats = index_select(ref_padded_feats_f, ref_node_corr_knn_indices, dim=0)
        src_node_corr_knn_feats = index_select(src_padded_feats_f, src_node_corr_knn_indices, dim=0)

        output_dict['ref_node_corr_knn_points'] = ref_node_corr_knn_points
        output_dict['src_node_corr_knn_points'] = src_node_corr_knn_points
        output_dict['ref_node_corr_knn_masks'] = ref_node_corr_knn_masks
        output_dict['src_node_corr_knn_masks'] = src_node_corr_knn_masks

        # 8. Optimal transport
        matching_scores = torch.einsum('bnd,bmd->bnm', ref_node_corr_knn_feats, src_node_corr_knn_feats)
        matching_scores = matching_scores / feats_f.shape[1] ** 0.5
        matching_scores = self.optimal_transport(matching_scores, ref_node_corr_knn_masks, src_node_corr_knn_masks)

        output_dict['matching_scores'] = matching_scores

        # 9. Generate final correspondences
        with torch.no_grad():
            if not self.fine_matching.use_dustbin:
                matching_scores = matching_scores[:, :-1, :-1]

            ref_corr_points, src_corr_points, corr_scores, estimated_transform = self.fine_matching(
                ref_node_corr_knn_points,
                src_node_corr_knn_points,
                ref_node_corr_knn_masks,
                src_node_corr_knn_masks,
                matching_scores,
                node_corr_scores,
            )

            output_dict['ref_corr_points'] = ref_corr_points
            output_dict['src_corr_points'] = src_corr_points
            output_dict['corr_scores'] = corr_scores
            output_dict['estimated_transform'] = estimated_transform

        return output_dict


def create_model(config):
    model = CrossMamba(config)
    return model


def main():
    from configs.uls_tls_dongshan import make_cfg

    cfg = make_cfg()
    model = create_model(cfg)
    print(model.state_dict().keys())
    print(model)


if __name__ == '__main__':
    main()
