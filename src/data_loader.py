"""
Data Loader for ST-Transformer
Phase 1: Basic data loading and preprocessing
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, List, Optional
from .config import Config
from .data_quality import detect_flipped_orientation, correct_flipped_orientation, print_flip_summary


def load_supplementary_data() -> pd.DataFrame:
    """
    Load supplementary data containing coverage and route labels

    Returns:
        supplementary_df: DataFrame with team_coverage_type and route_of_targeted_receiver
    """
    supp_path = Config.DATA_DIR.parent / "extra-data" / "114239_nfl_competition_files_published_analytics_final" / "supplementary_data.csv"

    if not supp_path.exists():
        print(f"WARNING: Supplementary data not found at {supp_path}")
        print("Multi-task labels will not be available")
        return pd.DataFrame()

    print(f"Loading supplementary data from {supp_path}")
    df = pd.read_csv(supp_path, low_memory=False)

    # Keep only relevant columns
    cols_to_keep = ['game_id', 'play_id', 'team_coverage_type', 'route_of_targeted_receiver']
    df = df[cols_to_keep].copy()

    print(f"Loaded supplementary data: {len(df)} plays")
    print(f"  Coverage labels: {df['team_coverage_type'].notna().sum()} non-null")
    print(f"  Route labels: {df['route_of_targeted_receiver'].notna().sum()} non-null")

    return df


def load_train_data(debug: bool = False, debug_size: int = 2) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load training input and output data, plus supplementary multi-task labels

    Args:
        debug: If True, load only debug_size weeks
        debug_size: Number of weeks to load in debug mode

    Returns:
        train_input: Input DataFrame (pre-throw tracking)
        train_output: Output DataFrame (post-throw ground truth)
        supplementary: DataFrame with multi-task labels (coverage, route)
    """
    num_weeks = debug_size if debug else 18

    train_input_files = [
        Config.DATA_DIR / f"train/input_2023_w{w:02d}.csv"
        for w in range(1, num_weeks + 1)
    ]
    train_output_files = [
        Config.DATA_DIR / f"train/output_2023_w{w:02d}.csv"
        for w in range(1, num_weeks + 1)
    ]

    print(f"Loading {num_weeks} weeks of data...")

    train_input = pd.concat(
        [pd.read_csv(f) for f in train_input_files if f.exists()],
        ignore_index=True
    )
    train_output = pd.concat(
        [pd.read_csv(f) for f in train_output_files if f.exists()],
        ignore_index=True
    )

    print(f"Loaded input: {len(train_input):,} rows, {len(train_input['game_id'].unique())} games")
    print(f"Loaded output: {len(train_output):,} rows")

    # Filter outlier plays (noisy/problematic data)
    # Ref: https://www.kaggle.com/competitions/nfl-big-data-bowl-2026-prediction/discussion/611647
    EXCLUDE_PLAYS = [
        (2023091100, 3167),  # 94 frames: post-play walking/celebration
        (2023122100, 1450),  # 55 frames: post-play movement
        (2023101512, 4337),  # ball y=0, strange data
        # Error analysis flagged anomalies (sensor/target warp/coverage confusion)
        (2023112300, 2098),
        (2023101503, 3703),
        (2023091013, 3974),
        (2023112602, 3419),
        (2023091011, 3491),
    ]

    before_in = len(train_input)
    before_out = len(train_output)

    for bad_game_id, bad_play_id in EXCLUDE_PLAYS:
        train_input = train_input[
            ~((train_input["game_id"] == bad_game_id) & (train_input["play_id"] == bad_play_id))
        ]
        train_output = train_output[
            ~((train_output["game_id"] == bad_game_id) & (train_output["play_id"] == bad_play_id))
        ]

    print(f"Filtered {len(EXCLUDE_PLAYS)} outlier plays: {before_in - len(train_input)} input rows, {before_out - len(train_output)} output rows")

    # Detect and correct flipped orientation sensors (BEFORE direction unification)
    print("\nDetecting flipped orientation sensors...")
    flip_df = detect_flipped_orientation(train_input)

    if not flip_df.empty:
        print_flip_summary(flip_df, train_input)
        print("Applying orientation corrections...")
        train_input = correct_flipped_orientation(train_input, flip_df)
        print(f"✓ Corrected 'o' for {len(flip_df)} (game_id, nfl_id) pairs")
    else:
        print("✓ No flipped orientation sensors detected")

    # Load supplementary multi-task labels
    supplementary = load_supplementary_data()

    return train_input, train_output, supplementary


def build_play_direction_map(df_input: pd.DataFrame) -> dict:
    """
    Build mapping from (game_id, play_id) to play_direction

    Args:
        df_input: Input DataFrame with play_direction column

    Returns:
        Dictionary mapping (game_id, play_id) -> play_direction
    """
    direction_map = (
        df_input[["game_id", "play_id", "play_direction"]]
        .drop_duplicates()
        .set_index(["game_id", "play_id"])["play_direction"]
        .to_dict()
    )

    print(f"Built play direction map for {len(direction_map)} plays")
    return direction_map


def unify_to_left_direction(
    df: pd.DataFrame,
    is_output: bool = False,
    direction_map: Optional[dict] = None
) -> pd.DataFrame:
    """
    Mirror all plays to 'left' orientation for consistent training

    CRITICAL: Apply to both input AND output data

    Args:
        df: DataFrame to transform
        is_output: If True, this is output data (only has x, y)

    Returns:
        Transformed DataFrame with all plays going 'left'
    """
    df = df.copy()

    #こっちは正解ラベルの変換
    if is_output:
        if "play_direction" not in df.columns:
            if direction_map is None:
                raise ValueError(
                    "`direction_map` is required when mirroring output data without play_direction column"
                )

            direction_series = pd.Series(direction_map, name="play_direction")
            direction_df = direction_series.rename_axis(["game_id", "play_id"]).reset_index()
            df = df.merge(direction_df, on=["game_id", "play_id"], how="left")

        if "play_direction" not in df.columns:
            raise ValueError("play_direction column missing for output data even after merge")

        right_mask = df["play_direction"] == "right"
        if right_mask.any():
            if "x" in df.columns:
                df.loc[right_mask, "x"] = Config.FIELD_X_MAX - df.loc[right_mask, "x"]
            if "y" in df.columns:
                df.loc[right_mask, "y"] = Config.FIELD_Y_MAX - df.loc[right_mask, "y"]

        # play_direction is only used for mirroring, drop to keep schema intact
        df = df.drop(columns=["play_direction"])
        return df

    # Input data has play_direction column
    if "play_direction" not in df.columns:
        raise ValueError("play_direction column not found in input data")

    right_mask = df["play_direction"] == "right"
    num_right = right_mask.sum()

    if num_right > 0:
        # Mirror coordinates
        if "x" in df.columns:
            df.loc[right_mask, "x"] = Config.FIELD_X_MAX - df.loc[right_mask, "x"]
        if "y" in df.columns:
            df.loc[right_mask, "y"] = Config.FIELD_Y_MAX - df.loc[right_mask, "y"]

        # Mirror ball landing coordinates
        if "ball_land_x" in df.columns:
            df.loc[right_mask, "ball_land_x"] = Config.FIELD_X_MAX - df.loc[right_mask, "ball_land_x"]
        if "ball_land_y" in df.columns:
            df.loc[right_mask, "ball_land_y"] = Config.FIELD_Y_MAX - df.loc[right_mask, "ball_land_y"]

        # Mirror angles (dir, o)
        for col in ["dir", "o"]:
            if col in df.columns:
                # Add 180 degrees and wrap to [0, 360)
                df.loc[right_mask, col] = (df.loc[right_mask, col] + 180.0) % 360.0

        #print(f"Mirrored {num_right:,} rows (right -> left)")

        # Mark mirrored rows as left for clarity
        df.loc[right_mask, "play_direction"] = "left"

    return df


def flip_y_direction(df: pd.DataFrame, is_output: bool = False) -> pd.DataFrame:
    """
    Flip y-coordinates for data augmentation (field width direction)

    This should be applied AFTER unify_to_left_direction()

    Args:
        df: DataFrame already unified to left direction
        is_output: If True, this is output data (only has x, y)

    Returns:
        DataFrame with y-coordinates flipped
    """
    df = df.copy()

    # Flip y coordinate around field center
    if "y" in df.columns:
        df["y"] = Config.FIELD_Y_MAX - df["y"]

    # Flip ball landing y coordinate
    if "ball_land_y" in df.columns:
        df["ball_land_y"] = Config.FIELD_Y_MAX - df["ball_land_y"]

    # Flip direction angle (mirror horizontally across x-axis)
    # In Azimuth system (vx=sin(θ), vy=cos(θ)):
    # When y is flipped (y → -y), velocity vy → -vy
    # This means cos(θ) → -cos(θ), which gives θ → (180 - θ) mod 360
    if "dir" in df.columns:
        df["dir"] = (180.0 - df["dir"]) % 360.0

    # Flip orientation angle similarly
    if "o" in df.columns:
        df["o"] = (180.0 - df["o"]) % 360.0

    return df


def unmirror_predictions(x: float, y: float, play_direction: str) -> Tuple[float, float]:
    """
    Convert predictions back to original play direction

    Args:
        x, y: Predicted coordinates (in 'left' orientation)
        play_direction: Original play direction ('left' or 'right')

    Returns:
        x, y in original orientation
    """
    if play_direction == "left":
        return x, y
    else:
        # Mirror back to right
        return Config.FIELD_X_MAX - x, Config.FIELD_Y_MAX - y


def get_play_ids(df: pd.DataFrame) -> List[Tuple[int, int]]:
    """
    Get unique (game_id, play_id) pairs

    Args:
        df: DataFrame with game_id and play_id columns

    Returns:
        List of (game_id, play_id) tuples
    """
    play_ids = df[["game_id", "play_id"]].drop_duplicates().values.tolist()
    return [(int(gid), int(pid)) for gid, pid in play_ids]


def validate_data_alignment(df_input: pd.DataFrame, df_output: pd.DataFrame):
    """
    Validate that input and output data are properly aligned
    #入力データと出力データが適切に整合していることを検証する

    Args:
        df_input: Input DataFrame
        df_output: Output DataFrame
    """
    input_plays = set(get_play_ids(df_input))
    output_plays = set(get_play_ids(df_output))

    # Check if all output plays have corresponding input
    missing_input = output_plays - input_plays
    if missing_input:
        print(f"WARNING: {len(missing_input)} plays in output but not in input")

    # Check if all input plays have corresponding output
    missing_output = input_plays - output_plays
    if missing_output:
        print(f"WARNING: {len(missing_output)} plays in input but not in output")

    common_plays = input_plays & output_plays
    print(f"Valid plays (in both input and output): {len(common_plays)}")

    return list(common_plays)


if __name__ == "__main__":
    # Test data loading
    print("=" * 80)
    print("Testing Phase 1: Data Loader")
    print("=" * 80)

    # Load data in debug mode
    train_input, train_output = load_train_data(debug=True, debug_size=2)

    # Build play direction map
    direction_map = build_play_direction_map(train_input)

    # Validate alignment
    valid_plays = validate_data_alignment(train_input, train_output)

    # Test direction unification
    print("\n" + "=" * 80)
    print("Testing direction unification")
    print("=" * 80)

    # Check original distribution
    right_count = (train_input["play_direction"] == "right").sum()
    left_count = (train_input["play_direction"] == "left").sum()
    print(f"Original distribution: {left_count:,} left, {right_count:,} right")

    # Unify to left
    train_input_unified = unify_to_left_direction(train_input, is_output=False)

    # Sample a few rows to verify
    sample = train_input_unified.sample(5)
    print("\nSample after unification:")
    print(sample[["game_id", "play_id", "play_direction", "x", "y", "dir", "o"]].head())

    print("\n" + "=" * 80)
    print("Phase 1 testing complete!")
    print("=" * 80)
