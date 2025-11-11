"""
Processes and splits particle physics data from two hadronic models.

This script reads parquet datasets from two different hadronic interaction
models (e.g., EPOS and SIBYLL), processes them, and creates various splits
for training, validation, and testing of machine learning models.

The script performs the following main steps:
  1.  Loads data and adds features for energy binning and unique IDs.
  2.  Calculates indices for splitting data into 'train', 'val', and 'test' sets
      using two strategies: 'undersampling' (to balance groups) and 'stratified'
      (to maintain original distributions).
  3.  Further categorizes data into 'outer', 'inner', and 'complete' classes
      based on the particle type.
  4.  Computes and applies standardization (z-score normalization) based on the
      training set statistics for each data split.
  5.  Generates mixed test datasets by combining data from the two hadronic
      models at various percentage ratios (e.g., 90% EPOS, 10% SIBYLL).
  6.  Saves the final datasets as PyTorch tensor files (.pt), including
      separate files for standardization statistics.

The output directory will be structured by class type (outer, inner, complete),
containing the processed datasets for each model and split configuration.
"""
import torch
import argparse
import numpy as np
import polars as pl
from pathlib import Path

def parse_arguments():
    """Parses command-line arguments."""
    parser = argparse.ArgumentParser(description="Split and mix parquet dataframes from two hadronic models.", fromfile_prefix_chars='@')
    parser.add_argument('--first_path', type=Path, required=True, help='Path to the first dataset (e.g., EPOS).')
    parser.add_argument('--second_path', type=Path, required=True, help='Path to the second dataset (e.g., SIBYLL).')
    parser.add_argument('--output_path', type=Path, required=True, help='Path where the split datasets will be saved.')
    parser.add_argument('--train_pctg', type=float, default=0.8, help='Percentage of data to use for training (default: 0.8).')
    parser.add_argument('--val_pctg', type=float, default=0.1, help='Percentage of data to use for validation (default: 0.1).')
    return parser.parse_args()

def get_dataframe(path, train_pctg = 0.8, val_pctg = 0.1):
    """Loads and preprocesses a parquet dataset using Polars.

    This function reads a parquet file, calculates the logarithm of the Monte
    Carlo energy, and bins the data based on this energy. It creates unique
    identifiers for each event and calculates boundaries for undersampling and
    stratified splitting.

    Args:
        path (Path): The file path to the parquet dataset.

    Returns:
        pl.DataFrame: A Polars DataFrame with added columns for processing,
        including split information and unique IDs.
    """
    ldf = pl.scan_parquet(path)

    bins = np.linspace(18.5, 20, 16)
    bin_labels = [f"{i}" for i in range(len(bins) + 1)]

    ldf = ldf.with_columns(
        log10_energy=pl.col("mc_energy").log10()
    ).with_columns(
        energy_bin=pl.col("log10_energy").cut(bins, labels=bin_labels)
    ).with_columns(
        primary_energy_bin=pl.format("{}_{}", pl.col("primary"), pl.col("energy_bin"))
    ).with_columns(
        ID = pl.format("{}_{}", pl.col("sd_event_id"), pl.col("hadronic_model"))
    )

    group_counts_df = ldf.group_by("primary_energy_bin").agg(pl.len()).collect()

    minimum = group_counts_df["len"].min()
    train_size_per_group = int(minimum * train_pctg)

    group_counts_df = group_counts_df.with_columns(
        train_undersampling_boundary=pl.lit(train_size_per_group),
    ).with_columns(
        val_undersampling_boundary=(pl.col("train_undersampling_boundary") + (pl.col("len") - pl.col("train_undersampling_boundary")) // 2)
    )

    group_counts_df = group_counts_df.with_columns(
        train_stratified_boundary=(pl.col("len") * train_pctg).cast(pl.Int64)
    ).with_columns(
        val_stratified_boundary=((pl.col("len") * (train_pctg + val_pctg))).cast(pl.Int64)
    )

    ranked_ldf = ldf.with_columns(
        group_rank=pl.int_range(0, pl.len()).shuffle().over("primary_energy_bin")
    )

    split_ldf = ranked_ldf.join(
        group_counts_df.lazy(), on="primary_energy_bin"
    )

    final_ldf = split_ldf.with_columns(
        split_undersampling=pl.when(pl.col("group_rank") < pl.col("train_undersampling_boundary"))
        .then(pl.lit("train"))
        .when(pl.col("group_rank") < pl.col("val_undersampling_boundary"))
        .then(pl.lit("val"))
        .otherwise(pl.lit("test")),
        split_stratified=pl.when(pl.col("group_rank") < pl.col("train_stratified_boundary"))
        .then(pl.lit("train"))
        .when(pl.col("group_rank") < pl.col("val_stratified_boundary"))
        .then(pl.lit("val"))
        .otherwise(pl.lit("test")),
    ).with_columns(
        percentage_undersampling=(
            pl.when(pl.col("split_undersampling") == "test")
            .then(
                pl.when((pl.col("len") - pl.col("val_undersampling_boundary")) > 0)
                .then(
                    (((pl.col("group_rank") - pl.col("val_undersampling_boundary")) * 10 / (pl.col("len") - pl.col("val_undersampling_boundary"))).floor() * 10 + 10)
                )
                .otherwise(pl.lit(0, dtype=pl.Float64))
            )
            .otherwise(None)
        ),
        percentage_stratified=(
            pl.when(pl.col("split_stratified") == "test")
            .then(
                pl.when((pl.col("len") - pl.col("val_stratified_boundary")) > 0)
                .then(
                    (((pl.col("group_rank") - pl.col("val_stratified_boundary")) * 10 / (pl.col("len") - pl.col("val_stratified_boundary"))).floor() * 10 + 10)
                )
                .otherwise(pl.lit(0, dtype=pl.Float64))
            )
            .otherwise(None)
        )
    ).select(
        pl.all().exclude([
            "group_rank", "len", "train_undersampling_boundary", "val_undersampling_boundary", 
            "train_stratified_boundary", "val_stratified_boundary", 'log10_energy', 'energy_bin', 'primary_energy_bin',
            "sd_event_id", "hadronic_model"
                        ])
    )

    collected_df = final_ldf.collect()

    return collected_df

def get_data(path, train_pctg = 0.8, val_pctg = 0.1):
    """Extracts and transforms data from a Polars DataFrame into PyTorch tensors.

    This function takes the path to a dataset, processes it with get_dataframe,
    and then converts the relevant columns into PyTorch tensors. It organizes
    the data into dictionaries for features, split indices, and test set
    percentages.

    Args:
        path (Path): The file path to the dataset.

    Returns:
        tuple: A tuple containing:
            - dict: A dictionary of PyTorch tensors for the features.
            - dict: A dictionary of indices for train, validation, and test splits.
            - dict: A dictionary of indices for percentage-based test splits.
            - str: The name of the hadronic model detected from the data.
    """
    
    collected_df = get_dataframe(path, train_pctg, val_pctg)

    xmax_array = torch.from_numpy(collected_df["xmax"].cast(pl.Float32).to_numpy(writable=True))
    primary_array = torch.from_numpy(collected_df["primary"].cast(pl.Int64).to_numpy(writable=True))
    ID = collected_df["ID"].to_numpy(writable=True).astype('U')
    shower_plane_shape = collected_df["shower_plane"].dtype.shape
    shower_plane_array = torch.from_numpy(collected_df["shower_plane"].cast(pl.Array(pl.Float32, shower_plane_shape)).to_numpy(writable=True))
    mc_energy = torch.from_numpy(collected_df["mc_energy"].cast(pl.Float32).to_numpy(writable=True))
    mc_zenith = torch.from_numpy(collected_df["mc_zenith"].cast(pl.Float32).to_numpy(writable=True))
    rec_energy = torch.from_numpy(collected_df["rec_energy"].cast(pl.Float32).to_numpy(writable=True))
    rec_zenith = torch.from_numpy(collected_df["rec_zenith"].cast(pl.Float32).to_numpy(writable=True))

    data_dict = {
        "ID": ID,
        "mc_energy": mc_energy,
        "mc_zenith": mc_zenith,
        "rec_energy": rec_energy,
        "rec_zenith": rec_zenith,
        "xmax_array": xmax_array, 
        "shower_plane_array": shower_plane_array, 
        "primary_array": primary_array
    }

    indices_dict = {}
    for prefix, column_name in {"s": "split_stratified", "u": "split_undersampling"}.items():
        split_data = collected_df[column_name].to_numpy(writable=True).astype('U')
        indices_dict.update({
            f"{prefix}_{split}_indices": torch.from_numpy(np.argwhere(split_data == split).reshape(-1))
            for split in ["train", "val", "test"]
        })

    hadronic_model = "epos" if "_1" in ID[0] else "sibyll" if "_2" in ID[0] else None

    percentage_dict = {}
    for prefix, column_name in {"s": "percentage_stratified", "u": "percentage_undersampling"}.items():
        data_tensor = collected_df[column_name].to_numpy(writable=True)
        if data_tensor is not None:
            percentage_dict.update({
                f"{prefix}_{hadronic_model}_{p_val}": torch.from_numpy(np.argwhere(data_tensor <= p_val))
                for p_val in range(10, 110, 10)
            })

    return data_dict, indices_dict, percentage_dict, hadronic_model

def create_class_specific_datasets(data_dict, indices_dict):
    """Creates class-specific dataset splits based on primary particle type.

    This function filters the general train, validation, and test splits into
    sub-categories ('outer', 'inner', 'complete') based on the primary particle
    ID.

    Args:
        data_dict (dict): A dictionary containing the primary particle array ('primary_array').
        indices_dict (dict): A dictionary with the original train, validation, and
            test split indices.

    Returns:
        dict: A new dictionary of indices, where keys are prefixed with the
        split type (e.g., 's_outer_train_indices').
    """

    class_datasets = {}
    outer_classes = torch.tensor([0, 3])
    inner_classes = torch.tensor([1, 2])
    complete_classes = torch.tensor([0, 1, 2, 3])

    class_groups = {
        'outer': outer_classes,
        'inner': inner_classes,
        'complete': complete_classes
    }

    primary_array = data_dict["primary_array"]

    for prefix in ["s", "u"]:
        for split in ["train", "val", "test"]:

            split_indices = indices_dict[f"{prefix}_{split}_indices"]

            if split == "test":

                class_specific_indices = split_indices
                key = f"{prefix}_complete_{split}_indices"
                class_datasets[key] = class_specific_indices

            else:
                for class_type, target_classes in class_groups.items():

                    class_mask = torch.isin(primary_array[split_indices], target_classes)
                    class_specific_indices = split_indices[class_mask]
                    key = f"{prefix}_{class_type}_{split}_indices"
                    class_datasets[key] = class_specific_indices

    return class_datasets

def compute_mean_std(array):
    """Computes the mean and standard deviation of a tensor.

    A small epsilon is added to the standard deviation to prevent division by zero.

    Args:
        array (torch.Tensor): The input tensor to compute statistics for.

    Returns:
        tuple: A tuple containing the mean and standard deviation of the tensor.
    """
    array_mean = torch.mean(array.float())
    array_std = torch.std(array.float())
    array_std = torch.where(array_std == 0, torch.ones_like(array_std), array_std)
    return array_mean, array_std

def get_training_stats(data_dict, indices_dict):
    """Calculates the mean and standard deviation for the training data.

    These statistics are computed for each feature channel and 'xmax' based on
    the training set indices for each class type and split prefix.

    Args:
        data_dict (dict): The main data dictionary containing the feature tensors.
        indices_dict (dict): A dictionary with the class-specific training indices.

    Returns:
        dict: A dictionary containing the computed mean and standard deviation
        for each feature in the training sets.
    """
    stats = {}
    for prefix in ["s", "u"]:
        for class_type in ["outer", "inner", "complete"]:
            train_indices_key = f"{prefix}_{class_type}_train_indices"
            if train_indices_key in indices_dict:
                train_indices = indices_dict[train_indices_key]
                data_to_process = {
                    "channel_1": data_dict["shower_plane_array"][train_indices][:, 0, ...],
                    "channel_2": data_dict["shower_plane_array"][train_indices][:, 1, ...],
                    "xmax": data_dict["xmax_array"][train_indices]
                }
                for name, data in data_to_process.items():
                    mean, std = compute_mean_std(data)
                    stats[f"{prefix}_{class_type}_{name}_mean"] = mean
                    stats[f"{prefix}_{class_type}_{name}_std"] = std
    return stats

def standardize_data(data, mean, std):
    """Applies Z-score standardization to a tensor.

    Args:
        data (torch.Tensor): The input data tensor.
        mean (float): The mean value to use for standardization.
        std (float): The standard deviation to use for standardization.

    Returns:
        torch.Tensor: The standardized data tensor.
    """
    return data.sub(mean).div(std)

def apply_standardization(split_data, train_stats, prefix, class_type):
    """Applies standardization to a dictionary of data tensors in-place.

    This function standardizes the feature tensors within a dataset dictionary
    using pre-computed statistics from a training set.

    Args:
        split_data (dict): A dictionary of data tensors for a specific split.
        train_stats (dict): A dictionary with the training set statistics (mean and std).
        prefix (str): The split prefix ('s' for stratified, 'u' for undersampling).
        class_type (str): The class type ('outer', 'inner', 'complete').

    Returns:
        dict: The dataset dictionary with its tensors standardized in-place.
    """

    to_standardize = {
        "channel_1": ("shower_plane_array", 0),
        "channel_2": ("shower_plane_array", 1),
        "xmax": ("xmax_array", None)
    }

    for name, (data_key, channel) in to_standardize.items():
        mean_key = f"{prefix}_{class_type}_{name}_mean"
        std_key = f"{prefix}_{class_type}_{name}_std"

        if mean_key in train_stats and std_key in train_stats:
            mean = train_stats[mean_key]
            std = train_stats[std_key]

            if channel is not None:

                original_slice = split_data[data_key][:, channel, ...]
                standardized_slice = standardize_data(original_slice, mean, std)
                split_data[data_key][:, channel, ...] = standardized_slice

            else:

                original_data = split_data[data_key]
                standardized_data = standardize_data(original_data, mean, std)
                split_data[data_key] = standardized_data

    return split_data

def create_mixed_test_datasets(
        class_indices_dict_1, class_indices_dict_2, 
        percentage_dict_1, percentage_dict_2,
        hadronic_model_1, hadronic_model_2
        ):
    """Generates indices for mixed-hadronic-model test sets.

    This function creates a dictionary of index mappings for constructing test
    datasets that are mixtures of two different hadronic models, with proportions
    ranging from 0% to 100%.

    Args:
        class_indices_dict_1 (dict): Class-specific indices for the first model.
        class_indices_dict_2 (dict): Class-specific indices for the second model.
        percentage_dict_1 (dict): Percentage-based indices for the first model.
        percentage_dict_2 (dict): Percentage-based indices for the second model.
        hadronic_model_1 (str): Name of the first hadronic model.
        hadronic_model_2 (str): Name of the second hadronic model.

    Returns:
        dict: A dictionary where keys represent the mixed dataset configuration
        (e.g., 's_complete_test_epos90_sibyll10') and values are dictionaries
        containing the corresponding indices for each model.
    """
    mixed_indices = {}
    percentage_combinations = [
        (0, 100), (10, 90), (20, 80), (30, 70), (40, 60), (50, 50),
        (60, 40), (70, 30), (80, 20), (90, 10), (100, 0)
    ]
    for prefix in ["s", "u"]:
            test_key = f"{prefix}_complete_test_indices"
            test_indices_1 = class_indices_dict_1[test_key]
            test_indices_2 = class_indices_dict_2[test_key]
            min_test_samples = min(len(test_indices_1), len(test_indices_2))
            test_indices_1 = test_indices_1[:min_test_samples]
            test_indices_2 = test_indices_2[:min_test_samples]
            for pct_1, pct_2 in percentage_combinations:
                if pct_1 == 0:
                    mixed_index = {hadronic_model_1: torch.tensor([]), hadronic_model_2: test_indices_2}
                elif pct_1 == 100:
                    mixed_index = {hadronic_model_1: test_indices_1, hadronic_model_2: torch.tensor([])}
                else:
                    percentage_key_1 = f"{prefix}_{hadronic_model_1}_{pct_1}"
                    percentage_key_2 = f"{prefix}_{hadronic_model_2}_{pct_2}" 
                    
                    percentage_indices_1 = percentage_dict_1[percentage_key_1].flatten().numpy()
                    percentage_indices_2 = percentage_dict_2[percentage_key_2].flatten().numpy()

                    test_set_1 = set(test_indices_1.numpy())
                    test_set_2 = set(test_indices_2.numpy())

                    mixed_indices_1 = torch.tensor([idx.item() for idx in percentage_indices_1 if idx in test_set_1])
                    mixed_indices_2 = torch.tensor([idx for idx in percentage_indices_2 if idx in test_set_2])

                    mixed_index = {hadronic_model_1: mixed_indices_1, hadronic_model_2: mixed_indices_2}

                dataset_key = f"{prefix}_complete_test_{hadronic_model_1}{pct_1}_{hadronic_model_2}{pct_2}"
                mixed_indices[dataset_key] = mixed_index
    return mixed_indices

def create_single_model_dataset(data_dict, indices):
    """Creates a new dataset dictionary from a subset of data.

    Args:
        data_dict (dict): The source data dictionary containing all features.
        indices (torch.Tensor): A tensor of indices to select from the source data.

    Returns:
        dict: A new dataset dictionary containing only the data at the specified indices.
    """
    return {
        "ID": data_dict["ID"][indices],
        "mc_energy": data_dict["mc_energy"][indices].clone(),
        "mc_zenith": data_dict["mc_zenith"][indices].clone(),
        "rec_energy": data_dict["rec_energy"][indices].clone(),
        "rec_zenith": data_dict["rec_zenith"][indices].clone(),
        "xmax_array": data_dict["xmax_array"][indices].clone(),
        "shower_plane_array": data_dict["shower_plane_array"][indices].clone(),
        "primary_array": data_dict["primary_array"][indices].clone()
    }

def create_mixed_model_dataset(data_dict_1, data_dict_2, indices_1, indices_2):
    """Combines data from two model dictionaries into a single dataset.

    If one set of indices is empty, it defaults to creating a single-model dataset.
    Otherwise, it concatenates the corresponding tensors from both datasets.

    Args:
        data_dict_1 (dict): The dataset for the first model.
        data_dict_2 (dict): The dataset for the second model.
        indices_1 (torch.Tensor): Indices to select from the first dataset.
        indices_2 (torch.Tensor): Indices to select from the second dataset.

    Returns:
        dict: A new, combined dataset dictionary.
    """
    if len(indices_1) == 0:
        return create_single_model_dataset(data_dict_2, indices_2)
    elif len(indices_2) == 0:
        return create_single_model_dataset(data_dict_1, indices_1)
    else:
        concat_ID = np.concatenate(
                (data_dict_1["ID"][indices_1], 
                data_dict_2["ID"][indices_2]),
                dtype='U'
                )
        
        concat_mc_energy = torch.cat(
                (data_dict_1["mc_energy"][indices_1].clone(),
                data_dict_2["mc_energy"][indices_2].clone())
        )

        concat_mc_zenith = torch.cat(
                (data_dict_1["mc_zenith"][indices_1].clone(),
                data_dict_2["mc_zenith"][indices_2].clone())
        )

        concat_rec_energy = torch.cat(
                (data_dict_1["rec_energy"][indices_1].clone(),
                data_dict_2["rec_energy"][indices_2].clone())
        )

        concat_rec_zenith = torch.cat(
                (data_dict_1["rec_zenith"][indices_1].clone(),
                data_dict_2["rec_zenith"][indices_2].clone())
        )

        concat_xmax = torch.cat(
                (data_dict_1["xmax_array"][indices_1].clone(),
                data_dict_2["xmax_array"][indices_2].clone())
        )

        concat_shower = torch.cat(
                (data_dict_1["shower_plane_array"][indices_1].clone(),
                data_dict_2["shower_plane_array"][indices_2].clone())
        )

        concat_primary = torch.cat(
                (data_dict_1["primary_array"][indices_1].clone(),
                data_dict_2["primary_array"][indices_2].clone())
        )

        split_data = {
            "ID": concat_ID,
            "mc_energy": concat_mc_energy,
            "mc_zenith": concat_mc_zenith,
            "rec_energy": concat_rec_energy,
            "rec_zenith": concat_rec_zenith,
            "xmax_array": concat_xmax,
            "shower_plane_array": concat_shower,
            "primary_array": concat_primary
        }

        return split_data

if __name__ == '__main__':
    args = parse_arguments()
    output_path = args.output_path

    data_dict_1, indices_dict_1, percentage_dict_1, hadronic_model_1 = get_data(args.first_path, args.train_pctg, args.val_pctg)
    data_dict_2, indices_dict_2, percentage_dict_2, hadronic_model_2 = get_data(args.second_path, args.train_pctg, args.val_pctg)

    class_indices_1 = create_class_specific_datasets(data_dict_1, indices_dict_1)
    class_indices_2 = create_class_specific_datasets(data_dict_2, indices_dict_2)

    stats_1 = get_training_stats(data_dict_1, class_indices_1)
    stats_2 = get_training_stats(data_dict_2, class_indices_2)


    mixed_indices = create_mixed_test_datasets(
        class_indices_1, class_indices_2, 
        percentage_dict_1, percentage_dict_2,
        hadronic_model_1, hadronic_model_2
        )

    for model_name, data_dict, class_indices, stats_dict in [
        (hadronic_model_1, data_dict_1, class_indices_1, stats_1),
        (hadronic_model_2, data_dict_2, class_indices_2, stats_2)
    ]:
        for split in ["train", "val", "test"]:
            for class_type in ["outer", "inner", "complete"]:

                class_output_path = output_path / model_name / class_type 
                class_output_path.mkdir(parents=True, exist_ok=True)

                for prefix in ["s", "u"]:

                    current_train_stats = {
                        "channel_1_mean": stats_dict[f"{prefix}_{class_type}_channel_1_mean"],
                        "channel_1_std": stats_dict[f"{prefix}_{class_type}_channel_1_std"],
                        "channel_2_mean": stats_dict[f"{prefix}_{class_type}_channel_2_mean"],
                        "channel_2_std": stats_dict[f"{prefix}_{class_type}_channel_2_std"],
                        "xmax_mean": stats_dict[f"{prefix}_{class_type}_xmax_mean"],
                        "xmax_std": stats_dict[f"{prefix}_{class_type}_xmax_std"],
                    }

                    if split == "test":
                        for pct in range(0, 110, 10):

                            mixed_key = f"{prefix}_complete_{split}_{hadronic_model_1}{pct}_{hadronic_model_2}{100 - pct}"
                            if mixed_key in mixed_indices:
                                mixed_index = mixed_indices[mixed_key]
                                indices_1 = mixed_index[hadronic_model_1]
                                indices_2 = mixed_index[hadronic_model_2]
                                dataset = create_mixed_model_dataset(data_dict_1, data_dict_2, indices_1, indices_2)
                                dataset = apply_standardization(dataset, current_train_stats, prefix, class_type)
                                file_path = class_output_path / f"{prefix}_{hadronic_model_1}{pct}_{hadronic_model_2}{100 - pct}_{split}_data.pt"
                                torch.save(dataset, file_path)

                    elif split != "test":
                        
                        indices = class_indices.get(f"{prefix}_{class_type}_{split}_indices")

                        dataset = create_single_model_dataset(data_dict, indices)
                        dataset = apply_standardization(dataset, current_train_stats, prefix, class_type)

                        file_path = class_output_path / f"{prefix}_{model_name}_{split}_data.pt"
                
                        torch.save(dataset, file_path)

                    standardization_path = class_output_path / f'{prefix}_{model_name}_standardization_stats.pt'
                    torch.save(current_train_stats, standardization_path)


    print("All datasets saved successfully!")