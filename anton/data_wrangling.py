#!/usr/bin/env python3

#==============================================================================#
#                                  DEPENDENCIES                                #
#==============================================================================#

import hashlib
import os
import re
import time
from pathlib import Path
from tqdm import tqdm

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split

#==============================================================================#
#                                HELPER FUNCTIONS                              #
#==============================================================================#

FRESHNESS_STAGE_LABELS = ["Fresh", "Semi-fresh", "Rotten"]

def extract_labels_from_dir_name(dir_name: str) -> tuple:
    """
    Label information for each image is baked into the directory names; e.g.,
    JPEGs of semi-fresh tomatoes are nested under 'Semi fresh Tomato(10-24)'.

    Here, we use regexes to parse out the freshness stage and produce type of 
    images in a given folder.
    """

    # Strip out the parentheses at the end, no use for them
    name = re.sub(r"\(.*\)", "", dir_name).replace("_", " ").lower().strip()

    # Extract freshness stage from prefix of dir name
    if name.startswith("semi"):
        stage = "Semi-fresh"
    elif name.startswith("fresh"):
        stage = "Fresh"
    else:
        stage = "Rotten"

    # Extract type of produce from the rest of the dir name
    produce_type = re.sub(r"^(semi\s*fresh|fresh|rotten)\s*", "", name).strip()
    if produce_type == "bittermelon": produce_type = "bitter melon"

    return stage, produce_type.title()


def index_all_images(
    data_dir: Path, 
    keep_augmented: bool=True,
) -> pd.DataFrame:
    """"""

    rows = []
    print("Traversing data sub-directories...")
    for folder in tqdm(sorted(list(data_dir.iterdir()))):
        if not folder.is_dir(): continue
    
        stage, produce_type = extract_labels_from_dir_name(folder.name)
    
        for f in sorted(folder.iterdir()):
            if f.suffix.lower() not in [".jpg", ".jpeg"]: continue
            
            # Ex: aug_3_banana1.jpg is an augmented copy of banana1.jpg
            matched  = re.match(r"aug_\d+_(.+)", f.name)
            original = matched.group(1) if matched else f.name

            is_augmented = matched is not None
            if (not keep_augmented) and (is_augmented): continue

            rows.append({
                "path": str(f), 
                "produce_type": produce_type, 
                "stage": stage,
                "label": stage + " " + produce_type,
                "folder": folder.name, 
                "original": original,
                "is_augmented": is_augmented,
            })

    print(f'Done! Extracted {len(rows)} total image paths.\n')
    return pd.DataFrame(rows)


def remove_duplicates(data_dir: Path, df: pd.DataFrame) -> pd.DataFrame:
    """"""

    md5_cache = dict()
    unique_groups = df[
        ["folder", "original"]
    ].drop_duplicates().itertuples(index=False)

    print('Hashing and comparing file contents...')
    for folder, original in tqdm(unique_groups):
        md5_cache[(folder, original)] = hashlib.md5(
            (data_dir / folder / original).read_bytes()
        ).hexdigest()
    
    df["photo_hash"] = [
        md5_cache[(f, o)] for f, o in zip(df["folder"], df["original"])
    ]
    print('Done!\n')
    
    # Drop photos that appear exactly under two different labels
    counts = df.groupby("photo_hash")["folder"].nunique()
    conflicted = counts[counts > 1].index
    num_drop = df["photo_hash"].isin(conflicted).sum()
    print(f'{num_drop} images appear under two different labels. Dropping...')
    df = df[~df["photo_hash"].isin(conflicted)].reset_index(drop=True)
    print(f'Done! There are {len(df)} images remaining.\n')

    # Remove byte-identical copies from within the same class
    print(f'Dropping true duplicate images in the same class...')
    df.drop_duplicates(subset=["photo_hash"], inplace=True)
    print(f'Done! There are {len(df)} unique images remaining.\n')

    return df


def read_and_split_data(
    data_dir  : str | Path,
    train_frac: float = 0.70,
    val_frac  : float = 0.50,
    seed      : int = 34,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """"""
    
    if isinstance(data_dir, str): data_dir = Path(data_dir)

    df = index_all_images(data_dir, keep_augmented=False)
    df = remove_duplicates(data_dir, df)

    train_df, tmp_df = train_test_split(
        df,
        train_size=train_frac,
        random_state=seed,
        stratify=df["label"]
    )

    # Split the remaining 30% equally into validation and test
    val_df, test_df = train_test_split(
        tmp_df,
        train_size=val_frac,
        random_state=seed,
        stratify=tmp_df["label"]
    )
    
    return train_df, val_df, test_df