from crossmamba.datasets.registration.uls_tls.dataset import ULSTLSPairDataset
from crossmamba.datasets.registration.uls_tls.patch_dataset import PatchPairDataset
from crossmamba.utils.data import (
    registration_collate_fn_stack_mode,
    calibrate_neighbors_stack_mode,
    build_dataloader_stack_mode,
)


def _create_dataset(cfg, subset, point_limit, use_augmentation=False,
                    augmentation_noise=0.0, augmentation_rotation=1.0):
    """Create dataset, using PatchPairDataset if configured."""
    if cfg.data.use_patches:
        return PatchPairDataset(
            cfg.data.dataset_root,
            subset,
            point_limit=point_limit,
            use_augmentation=use_augmentation,
            augmentation_noise=augmentation_noise,
            augmentation_rotation=augmentation_rotation,
        )
    else:
        return ULSTLSPairDataset(
            cfg.data.dataset_root,
            subset,
            point_limit=point_limit,
            use_augmentation=use_augmentation,
            augmentation_noise=augmentation_noise,
            augmentation_rotation=augmentation_rotation,
        )


def train_valid_data_loader(cfg, distributed):
    train_dataset = _create_dataset(
        cfg, 'train',
        point_limit=cfg.train.point_limit,
        use_augmentation=cfg.train.use_augmentation,
        augmentation_noise=cfg.train.augmentation_noise,
        augmentation_rotation=cfg.train.augmentation_rotation,
    )
    neighbor_limits = calibrate_neighbors_stack_mode(
        train_dataset,
        registration_collate_fn_stack_mode,
        cfg.backbone.num_stages,
        cfg.backbone.init_voxel_size,
        cfg.backbone.init_radius,
    )
    train_loader = build_dataloader_stack_mode(
        train_dataset,
        registration_collate_fn_stack_mode,
        cfg.backbone.num_stages,
        cfg.backbone.init_voxel_size,
        cfg.backbone.init_radius,
        neighbor_limits,
        batch_size=cfg.train.batch_size,
        num_workers=cfg.train.num_workers,
        shuffle=True,
        distributed=distributed,
    )

    valid_dataset = _create_dataset(
        cfg, 'val',
        point_limit=cfg.test.point_limit,
    )
    valid_loader = build_dataloader_stack_mode(
        valid_dataset,
        registration_collate_fn_stack_mode,
        cfg.backbone.num_stages,
        cfg.backbone.init_voxel_size,
        cfg.backbone.init_radius,
        neighbor_limits,
        batch_size=cfg.test.batch_size,
        num_workers=cfg.test.num_workers,
        shuffle=False,
        distributed=distributed,
    )

    return train_loader, valid_loader, neighbor_limits


def test_data_loader(cfg, benchmark):
    train_dataset = _create_dataset(
        cfg, 'train',
        point_limit=cfg.train.point_limit,
        use_augmentation=cfg.train.use_augmentation,
        augmentation_noise=cfg.train.augmentation_noise,
        augmentation_rotation=cfg.train.augmentation_rotation,
    )
    neighbor_limits = calibrate_neighbors_stack_mode(
        train_dataset,
        registration_collate_fn_stack_mode,
        cfg.backbone.num_stages,
        cfg.backbone.init_voxel_size,
        cfg.backbone.init_radius,
    )

    test_dataset = _create_dataset(
        cfg, benchmark,
        point_limit=cfg.test.point_limit,
    )
    test_loader = build_dataloader_stack_mode(
        test_dataset,
        registration_collate_fn_stack_mode,
        cfg.backbone.num_stages,
        cfg.backbone.init_voxel_size,
        cfg.backbone.init_radius,
        neighbor_limits,
        batch_size=cfg.test.batch_size,
        num_workers=cfg.test.num_workers,
        shuffle=False,
    )

    return test_loader, neighbor_limits
