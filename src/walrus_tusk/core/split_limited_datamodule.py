from __future__ import annotations

from typing import Dict, Literal, Optional, Union

from the_well.data import WellDataset
from the_well.data.augmentation import Augmentation

from walrus.data.inflated_dataset import BatchInflatedWellDataset
from walrus.data.mixed_dset_sampler import BatchedMultisetSampler
from walrus.data.multidatamodule import MixedWellDataModule
from walrus.data.multidataset import MixedWellDataset
from walrus.data.utils import get_dict_depth


class SplitLimitedMixedWellDataModule(MixedWellDataModule):
    """Walrus-compatible datamodule wrapper that adds val/test sample limits from walrus-tusk."""

    def __init__(
        self,
        *,
        well_base_path: str,
        well_dataset_info: Dict[
            str,
            Dict[
                Literal[
                    "include_filters", "exclude_filters", "path", "field_transforms"
                ],
                list[str] | str | Dict[str, str],
            ],
        ],
        batch_size: int,
        use_normalization: bool = False,
        field_index_map_override: Dict[str, int] = {},
        return_grid: bool = True,
        normalize_time_grid: bool = True,
        prefetch_field_names: bool = True,
        max_rollout_steps: int = 100,
        n_steps_input: int = 1,
        n_steps_output: int = 1,
        min_dt_stride: int = 1,
        max_dt_stride: int = 1,
        world_size: int = 1,
        rank: int = 1,
        data_workers: int = 4,
        inner_dataset_type: WellDataset = BatchInflatedWellDataset,
        epoch: int = 0,
        max_samples: int = 2000,
        recycle_datasets: bool = True,
        start_rollout_valid_output_at_t: int = -1,
        restrict_train_num_trajectories: Optional[float | int] = None,
        restrict_train_num_samples: Optional[float | int] = None,
        restrict_valid_num_samples: Optional[float | int] = None,
        restrict_test_num_samples: Optional[float | int] = None,
        restriction_seed: int = 0,
        allow_sharding_in_train: bool = False,
        transform: Optional[
            Union[
                Augmentation,
                Dict[str, Augmentation],
                Dict[
                    Literal["train", "val", "rollout_val", "test", "rollout_test"],
                    Dict[str, Augmentation],
                ],
            ]
        ] = None,
        global_field_transforms: Optional[Dict[str, str]] = None,
        storage_kwargs: Optional[Dict] = None,
        dataset_kws: Optional[
            Union[
                dict,
                Dict[str, dict],
                Dict[
                    Literal["train", "val", "rollout_val", "test", "rollout_test"],
                    Dict[str, dict],
                ],
            ]
        ] = None,
    ):
        self.global_field_transforms = global_field_transforms or {}
        if transform is not None:
            if isinstance(transform, Augmentation):
                transform = {dataset: transform for dataset in well_dataset_info.keys()}

            if isinstance(transform, dict) and all(
                isinstance(k, str) and isinstance(v, Augmentation)
                for k, v in transform.items()
            ):
                transform = {
                    data_split: transform
                    for data_split in [
                        "train",
                        "val",
                        "rollout_val",
                        "test",
                        "rollout_test",
                    ]
                }

            assert set(transform.keys()).issubset(
                {"train", "val", "rollout_val", "test", "rollout_test"}
            ), (
                f"Expected transform keys {transform.keys()} to be a subset of train, val, "
                "rollout_val, test, rollout_test."
            )

        if dataset_kws is not None:
            if not isinstance(dataset_kws, dict):
                raise ValueError(
                    f"Expected dataset_kws to be None or a dict, got {type(dataset_kws)}."
                )

            if isinstance(dataset_kws, dict) and get_dict_depth(dataset_kws) == 1:
                dataset_kws = {
                    dataset: dataset_kws for dataset in well_dataset_info.keys()
                }

            if (
                isinstance(dataset_kws, dict)
                and all(isinstance(k, str) and isinstance(v, dict) for k, v in dataset_kws.items())
                and get_dict_depth(dataset_kws) == 2
            ):
                dataset_kws = {
                    data_split: dataset_kws
                    for data_split in [
                        "train",
                        "val",
                        "rollout_val",
                        "test",
                        "rollout_test",
                    ]
                }

            assert set(dataset_kws.keys()).issubset(
                {"train", "val", "rollout_val", "test", "rollout_test"}
            ), (
                f"Expected dataset_kws keys {dataset_kws.keys()} to be a subset of train, val, "
                "rollout_val, test, rollout_test."
            )

        self.allow_sharding_in_train = allow_sharding_in_train
        self.train_dataset = MixedWellDataset(
            well_base_path=well_base_path,
            well_dataset_info=well_dataset_info,
            well_split_name="train",
            use_normalization=use_normalization,
            return_grid=return_grid,
            normalize_time_grid=normalize_time_grid,
            n_steps_input=n_steps_input,
            n_steps_output=n_steps_output,
            min_dt_stride=min_dt_stride,
            max_dt_stride=max_dt_stride,
            restrict_num_trajectories=restrict_train_num_trajectories,
            restrict_num_samples=restrict_train_num_samples,
            restriction_seed=restriction_seed,
            prefetch_field_names=prefetch_field_names,
            transform=transform["train"] if transform is not None and "train" in transform else None,
            global_field_transforms=self.global_field_transforms,
            storage_options=storage_kwargs,
            field_index_map_override=field_index_map_override,
            inner_dataset_type=inner_dataset_type,
            dataset_kws=dataset_kws["train"] if dataset_kws is not None and "train" in dataset_kws else None,
        )
        self.val_datasets = [
            MixedWellDataset(
                well_base_path=well_base_path,
                well_dataset_info={dset_name: well_dataset_info[dset_name]},
                well_split_name="valid",
                use_normalization=use_normalization,
                return_grid=return_grid,
                normalize_time_grid=normalize_time_grid,
                n_steps_input=n_steps_input,
                n_steps_output=n_steps_output,
                min_dt_stride=min_dt_stride,
                max_dt_stride=min_dt_stride,
                restrict_num_samples=restrict_valid_num_samples,
                restriction_seed=restriction_seed,
                transform=transform["val"] if transform is not None and "val" in transform else None,
                global_field_transforms=self.global_field_transforms,
                storage_options=storage_kwargs,
                prefetch_field_names=False,
                field_index_map_override=self.train_dataset.field_to_index_map,
                inner_dataset_type=inner_dataset_type,
                dataset_kws=dataset_kws["val"][dset_name]
                if dataset_kws is not None and "val" in dataset_kws and dset_name in dataset_kws["val"]
                else None,
            )
            for dset_name in well_dataset_info
        ]
        self.rollout_val_datasets = [
            MixedWellDataset(
                well_base_path=well_base_path,
                well_dataset_info={dset_name: well_dataset_info[dset_name]},
                well_split_name="valid",
                use_normalization=use_normalization,
                return_grid=return_grid,
                normalize_time_grid=normalize_time_grid,
                max_rollout_steps=max_rollout_steps,
                n_steps_input=n_steps_input,
                n_steps_output=n_steps_output,
                full_trajectory_mode=True,
                min_dt_stride=min_dt_stride,
                max_dt_stride=min_dt_stride,
                restrict_num_samples=restrict_valid_num_samples,
                restriction_seed=restriction_seed,
                start_output_steps_at_t=start_rollout_valid_output_at_t,
                transform=transform["rollout_val"]
                if transform is not None and "rollout_val" in transform
                else None,
                global_field_transforms=self.global_field_transforms,
                storage_options=storage_kwargs,
                prefetch_field_names=False,
                field_index_map_override=self.train_dataset.field_to_index_map,
                inner_dataset_type=inner_dataset_type,
                dataset_kws=dataset_kws["rollout_val"][dset_name]
                if dataset_kws is not None
                and "rollout_val" in dataset_kws
                and dset_name in dataset_kws["rollout_val"]
                else None,
            )
            for dset_name in well_dataset_info
        ]
        self.test_datasets = [
            MixedWellDataset(
                well_base_path=well_base_path,
                well_dataset_info={dset_name: well_dataset_info[dset_name]},
                well_split_name="test",
                use_normalization=use_normalization,
                return_grid=return_grid,
                normalize_time_grid=normalize_time_grid,
                n_steps_input=n_steps_input,
                n_steps_output=n_steps_output,
                min_dt_stride=min_dt_stride,
                max_dt_stride=min_dt_stride,
                restrict_num_samples=restrict_test_num_samples,
                restriction_seed=restriction_seed,
                transform=transform["test"] if transform is not None and "test" in transform else None,
                global_field_transforms=self.global_field_transforms,
                storage_options=storage_kwargs,
                prefetch_field_names=False,
                field_index_map_override=self.train_dataset.field_to_index_map,
                inner_dataset_type=inner_dataset_type,
                dataset_kws=dataset_kws["test"][dset_name]
                if dataset_kws is not None and "test" in dataset_kws and dset_name in dataset_kws["test"]
                else None,
            )
            for dset_name in well_dataset_info
        ]
        self.rollout_test_datasets = [
            MixedWellDataset(
                well_base_path=well_base_path,
                well_dataset_info={dset_name: well_dataset_info[dset_name]},
                well_split_name="test",
                use_normalization=use_normalization,
                return_grid=return_grid,
                normalize_time_grid=normalize_time_grid,
                max_rollout_steps=max_rollout_steps,
                n_steps_input=n_steps_input,
                n_steps_output=n_steps_output,
                full_trajectory_mode=True,
                min_dt_stride=min_dt_stride,
                max_dt_stride=min_dt_stride,
                restrict_num_samples=restrict_test_num_samples,
                restriction_seed=restriction_seed,
                start_output_steps_at_t=start_rollout_valid_output_at_t,
                transform=transform["rollout_test"]
                if transform is not None and "rollout_test" in transform
                else None,
                global_field_transforms=self.global_field_transforms,
                storage_options=storage_kwargs,
                prefetch_field_names=False,
                field_index_map_override=self.train_dataset.field_to_index_map,
                inner_dataset_type=inner_dataset_type,
                dataset_kws=dataset_kws["rollout_test"][dset_name]
                if dataset_kws is not None
                and "rollout_test" in dataset_kws
                and dset_name in dataset_kws["rollout_test"]
                else None,
            )
            for dset_name in well_dataset_info
        ]
        self.batch_size = batch_size
        self.world_size = world_size
        self.data_workers = data_workers
        self.rank = rank
        self.epoch = epoch
        self.max_samples = max_samples
        self.recycle = recycle_datasets

