"""
Data Quality Module for NFL Prediction

This module detects and corrects orientation sensor errors in tracking data.
Specifically, it identifies players whose 'o' (body orientation) sensor appears
to be mounted backwards (180° flipped).

Detection methods:
1. Receivers: Body orientation opposite to movement direction at high speed
2. Defense: Body orientation away from passer in initial frames
3. Passers: Body orientation opposite to throw direction at release

All detections use majority voting across plays within a game to avoid false positives.
"""

import numpy as np
import pandas as pd
from typing import Tuple


def detect_receiver_flips(
    df: pd.DataFrame,
    speed_min: float = 5.0,
    topk: int = 3,
    cos_thresh: float = -0.7,
    majority_ratio: float = 0.5
) -> pd.DataFrame:
    """
    Detect receivers with flipped orientation sensors.

    Method: At top speed, body orientation (o) should align with movement direction (dir).
    If cos(o - dir) < -0.7 (≈134° misalignment) at multiple high-speed frames,
    the sensor is likely flipped.

    Args:
        df: Input DataFrame with tracking data
        speed_min: Minimum speed (yd/s) to consider (default: 5.0)
        topk: Number of top-speed frames to examine per play (default: 3)
        cos_thresh: Cosine threshold for "opposite" detection (default: -0.7)
        majority_ratio: Ratio of abnormal plays to flag player in game (default: 0.5)

    Returns:
        DataFrame with columns ['game_id', 'nfl_id'] for flagged players
    """
    # Required columns check
    req = {'game_id', 'play_id', 'nfl_id', 'frame_id', 's', 'o', 'dir', 'player_role'}
    missing = req - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Filter to receivers only
    target_roles = {'Targeted Receiver', 'Other Route Runner'}
    df_recv = df[df['player_role'].isin(target_roles)].copy()

    if df_recv.empty:
        return pd.DataFrame(columns=['game_id', 'nfl_id'])

    # Keep only necessary columns
    keep_cols = ['game_id', 'play_id', 'nfl_id', 'frame_id', 's', 'o', 'dir']
    x = df_recv[keep_cols].copy()

    # Convert to radians and compute angle difference
    x['o_rad'] = np.deg2rad(x['o'].astype(float))
    x['dir_rad'] = np.deg2rad(x['dir'].astype(float))
    x['cos_delta'] = np.cos(x['o_rad'] - x['dir_rad'])

    # Filter by minimum speed
    x = x[x['s'] >= speed_min]

    # Extract top-k highest speed frames per (game, play, player)
    sort_keys = ['game_id', 'play_id', 'nfl_id', 's']
    x = (
        x.sort_values(sort_keys, ascending=[True, True, True, False])
         .groupby(['game_id', 'play_id', 'nfl_id'], as_index=False)
         .head(topk)
    )

    # Flag plays with any frame showing opposite orientation
    play_flags = (
        x.assign(is_opposite=x['cos_delta'] < cos_thresh)
         .groupby(['game_id', 'play_id', 'nfl_id'], as_index=False)
         .agg(
             topk_frames=('frame_id', 'size'),
             opposite_hits=('is_opposite', 'sum'),
         )
    )
    play_flags['play_abnormal'] = play_flags['opposite_hits'] > 0

    # Game-level majority voting
    player_game_summary = (
        play_flags.groupby(['game_id', 'nfl_id'], as_index=False)
                  .agg(
                      plays=('play_id', 'nunique'),
                      abnormal_plays=('play_abnormal', 'sum')
                  )
    )
    player_game_summary['abnormal_ratio'] = (
        player_game_summary['abnormal_plays'] / player_game_summary['plays'].clip(lower=1)
    )

    # Return only players with majority abnormal plays in the game
    flipped = player_game_summary[player_game_summary['abnormal_ratio'] > majority_ratio]
    return flipped[['game_id', 'nfl_id']].copy()


def detect_defense_flips(
    df: pd.DataFrame,
    N: int = 5,
    thresh: float = 0.0,
    majority_ratio: float = 0.5,
    speed_max: float = None
) -> pd.DataFrame:
    """
    Detect defensive players with flipped orientation sensors.

    Method: In initial frames, defenders should face the passer (man/zone coverage).
    If cos(o - θ_passer) < 0 (facing away >90°) in majority of initial frames,
    the sensor is likely flipped.

    Args:
        df: Input DataFrame with tracking data
        N: Number of initial frames to examine (default: 5)
        thresh: Cosine threshold for "not facing" (default: 0.0 = 90° away)
        majority_ratio: Ratio of abnormal plays to flag player in game (default: 0.5)
        speed_max: Optional max speed to filter initial movement (default: None)

    Returns:
        DataFrame with columns ['game_id', 'nfl_id'] for flagged players
    """
    # Required columns check
    req = {'game_id', 'play_id', 'nfl_id', 'frame_id', 'o', 'player_role', 'x', 'y', 's'}
    missing = req - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Filter to defensive coverage
    d = df[df['player_role'] == 'Defensive Coverage'].copy()
    if d.empty:
        return pd.DataFrame(columns=['game_id', 'nfl_id'])

    # Get passer coordinates for same frames
    passer = df[df['player_role'] == 'Passer'][['game_id', 'play_id', 'frame_id', 'x', 'y']].rename(
        columns={'x': 'passer_x', 'y': 'passer_y'}
    )
    d = d.merge(passer, on=['game_id', 'play_id', 'frame_id'], how='left')
    d = d.dropna(subset=['passer_x', 'passer_y'])

    if d.empty:
        return pd.DataFrame(columns=['game_id', 'nfl_id'])

    # Extract first N frames (optionally filter by low speed)
    d = d.sort_values(['game_id', 'play_id', 'nfl_id', 'frame_id'])
    if speed_max is not None:
        d = d[d['s'] <= speed_max]

    firstN = d.groupby(['game_id', 'play_id', 'nfl_id'], as_index=False).head(N)

    # Compute angle to passer (NFL coordinate: 0° = +y direction)
    dx = firstN['passer_x'] - firstN['x']
    dy = firstN['passer_y'] - firstN['y']
    theta_passer = np.arctan2(dx, dy)

    # Player orientation in radians
    o_rad = np.deg2rad(firstN['o'].astype(float))

    # Compute angular difference [-π, π]
    delta = np.arctan2(np.sin(o_rad - theta_passer), np.cos(o_rad - theta_passer))
    cos_to_passer = np.cos(delta)

    firstN = firstN.assign(
        cos_to_passer=cos_to_passer,
        not_facing=cos_to_passer < thresh
    )

    # Per-play: majority of first N frames not facing passer
    per_play = (
        firstN.groupby(['game_id', 'play_id', 'nfl_id'], as_index=False)
              .agg(
                  ratio_not_facing=('not_facing', 'mean'),
                  used_frames=('frame_id', 'size')
              )
    )
    per_play['not_facing_majority'] = per_play['ratio_not_facing'] > 0.5

    # Game-level majority voting
    per_game = (
        per_play.groupby(['game_id', 'nfl_id'], as_index=False)
                .agg(
                    plays=('play_id', 'nunique'),
                    abnormal_plays=('not_facing_majority', 'sum')
                )
    )
    per_game['abnormal_ratio'] = per_game['abnormal_plays'] / per_game['plays'].clip(lower=1)

    # Return only players with majority abnormal plays in the game
    flipped = per_game[per_game['abnormal_ratio'] > majority_ratio]
    return flipped[['game_id', 'nfl_id']].copy()


def detect_passer_flips(
    df: pd.DataFrame,
    angle_thresh: float = 90.0,
    majority_ratio: float = 0.5
) -> pd.DataFrame:
    """
    Detect passers with flipped orientation sensors.

    Method: At ball release (final frame), passer's body orientation (o)
    should align with throw direction (angle to ball_land). If misalignment
    exceeds 90° in majority of throws, sensor is likely flipped.

    Args:
        df: Input DataFrame with tracking data
        angle_thresh: Angle threshold in degrees (default: 90.0)
        majority_ratio: Ratio of abnormal plays to flag player in game (default: 0.5)

    Returns:
        DataFrame with columns ['game_id', 'nfl_id'] for flagged players
    """
    # Required columns
    req = {'game_id', 'play_id', 'nfl_id', 'frame_id', 'o', 'player_role',
           'x', 'y', 'ball_land_x', 'ball_land_y'}
    missing = req - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Filter to passers only
    passers = df[df['player_role'] == 'Passer'].copy()
    if passers.empty:
        return pd.DataFrame(columns=['game_id', 'nfl_id'])

    # Get final frame for each (game_id, play_id) - assumed to be throw release
    idx = passers.groupby(['game_id', 'play_id'])['frame_id'].idxmax()
    last = passers.loc[idx].copy()

    # Compute angle to ball landing (NFL coordinate: 0° = +y, arctan2(dx, dy))
    dx = last['ball_land_x'] - last['x']
    dy = last['ball_land_y'] - last['y']
    angle_to_ball = np.degrees(np.arctan2(dx, dy)) % 360.0

    # Angular difference [-180, 180]
    def ang_diff_deg(a, b):
        return (a - b + 180.0) % 360.0 - 180.0

    last['o_diff'] = ang_diff_deg(last['o'], angle_to_ball)

    # Flag plays where orientation is opposite (≤ -90°)
    # NOTE: Only checking negative side to avoid false positives from no-look passes
    last['play_abnormal'] = last['o_diff'] <= -angle_thresh

    # Game-level majority voting
    per_game = (
        last.groupby(['game_id', 'nfl_id'], as_index=False)
            .agg(
                plays=('play_id', 'size'),
                abnormal_plays=('play_abnormal', 'sum')
            )
    )
    per_game['abnormal_ratio'] = per_game['abnormal_plays'] / per_game['plays'].clip(lower=1)

    # Return only players with majority abnormal plays in the game
    flipped = per_game[per_game['abnormal_ratio'] > majority_ratio]
    return flipped[['game_id', 'nfl_id']].copy()


def detect_flipped_orientation(df: pd.DataFrame) -> pd.DataFrame:
    """
    Detect all players with flipped orientation sensors.

    Combines three detection methods:
    - Receivers: o vs dir at high speed
    - Defense: o vs passer direction at initial frames
    - Passers: o vs throw direction at release

    Args:
        df: Input DataFrame with tracking data

    Returns:
        DataFrame with columns ['game_id', 'nfl_id', 'flip_reason']
        flip_reason: 'receiver' | 'defense' | 'passer'
    """
    # Detect flips for each role
    receiver_flips = detect_receiver_flips(df).assign(flip_reason='receiver')
    defense_flips = detect_defense_flips(df).assign(flip_reason='defense')
    passer_flips = detect_passer_flips(df).assign(flip_reason='passer')

    # Combine all detections
    all_flips = pd.concat([receiver_flips, defense_flips, passer_flips], ignore_index=True)

    # Remove duplicates (keep first detection reason)
    all_flips = all_flips.drop_duplicates(subset=['game_id', 'nfl_id'], keep='first')

    return all_flips


def correct_flipped_orientation(df: pd.DataFrame, flip_df: pd.DataFrame) -> pd.DataFrame:
    """
    Correct orientation ('o') for players flagged as having flipped sensors.

    Args:
        df: Input DataFrame with tracking data
        flip_df: DataFrame from detect_flipped_orientation() with ['game_id', 'nfl_id']

    Returns:
        DataFrame with corrected 'o' values (180° rotation for flagged players)
    """
    if flip_df.empty:
        return df

    # Merge flip flags
    df = df.merge(flip_df[['game_id', 'nfl_id']], on=['game_id', 'nfl_id'],
                  how='left', indicator=True)

    # Apply 180° correction to flagged players
    flip_mask = df['_merge'] == 'both'
    df.loc[flip_mask, 'o'] = (df.loc[flip_mask, 'o'] + 180) % 360

    # Clean up merge indicator
    df = df.drop(columns=['_merge'])

    return df


def print_flip_summary(flip_df: pd.DataFrame, df: pd.DataFrame = None):
    """
    Print summary of detected orientation flips.

    Args:
        flip_df: DataFrame from detect_flipped_orientation()
        df: Optional original DataFrame to include player names
    """
    if flip_df.empty:
        print("No orientation flips detected.")
        return

    print(f"\n{'='*60}")
    print("ORIENTATION FLIP DETECTION SUMMARY")
    print(f"{'='*60}")
    print(f"Total flagged players: {flip_df['nfl_id'].nunique()}")
    print(f"Total (game_id, nfl_id) pairs: {len(flip_df)}")

    if 'flip_reason' in flip_df.columns:
        print("\nBreakdown by detection method:")
        for reason, count in flip_df['flip_reason'].value_counts().items():
            print(f"  - {reason.capitalize()}: {count} instances")

    if df is not None and 'player_name' in df.columns:
        # Add player names
        player_info = df[['nfl_id', 'player_name']].drop_duplicates()
        flip_with_names = flip_df.merge(player_info, on='nfl_id', how='left')

        print("\nTop 10 flagged players (by number of games):")
        top_players = (
            flip_with_names.groupby(['nfl_id', 'player_name'])
                          .size()
                          .reset_index(name='num_games')
                          .sort_values('num_games', ascending=False)
                          .head(10)
        )
        for idx, row in top_players.iterrows():
            print(f"  - {row['player_name']}: {row['num_games']} games")

    print(f"{'='*60}\n")


# Example usage
if __name__ == "__main__":
    import sys
    sys.path.append('..')
    from src.data_loader import load_train_data

    print("Loading training data...")
    input_df, output_df = load_train_data(debug=True, debug_size=2)

    print("\nDetecting flipped orientations...")
    flip_df = detect_flipped_orientation(input_df)

    print_flip_summary(flip_df, input_df)

    print("Applying corrections...")
    corrected_df = correct_flipped_orientation(input_df, flip_df)

    print(f"✓ Correction complete. Sample 'o' values:")
    print(corrected_df[['game_id', 'nfl_id', 'frame_id', 'o']].head(10))
