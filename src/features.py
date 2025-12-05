"""
Feature Engineering for ST-Transformer
Phase 3: Minimal but high-quality features (15-20 features)

Strategy: Quality > Quantity
- Target: 15-20 essential features (NOT 150+)
- Focus on generalizable physics-based features
- Avoid over-engineering
"""

import numpy as np
import pandas as pd
from typing import Tuple, List
from .coordinate_system import (
    decompose_velocity_azimuth,
    compute_angle_to_target
)
from .config import Config


def create_basic_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create basic features for ST-Transformer

    Categories:
    1. Kinematic (position, velocity, acceleration, orientation)
    2. Ball-related (distance, angle to ball)
    3. Role/Context (is_offense, is_targeted_receiver, etc.)

    Target: ~15-20 features

    Args:
        df: Input DataFrame (must be unified to 'left' direction)

    Returns:
        DataFrame with added features
    """
    df = df.copy()

    # 1. Kinematic Features (already have x, y, s, dir, o)
    # Decompose velocity (CRITICAL: use Azimuth system)
    df = decompose_velocity_azimuth(df)

    # Compute acceleration from velocity changes (x,y based - more reliable than 'a')
    group_cols = ['game_id', 'play_id', 'nfl_id']
    df['velocity_x_change'] = df.groupby(group_cols)['velocity_x'].diff().fillna(0.0)
    df['velocity_y_change'] = df.groupby(group_cols)['velocity_y'].diff().fillna(0.0)

    # Acceleration magnitude from velocity change (FPS = 10)
    df['acceleration_x'] = df['velocity_x_change'] * 10.0
    df['acceleration_y'] = df['velocity_y_change'] * 10.0
    df['acceleration_magnitude'] = np.sqrt(df['acceleration_x']**2 + df['acceleration_y']**2)

    # Decompose Dir and Orientation into sin/cos components
    df['Dir_X'] = np.sin(np.deg2rad(df['dir'].fillna(0)))
    df['Dir_Y'] = np.cos(np.deg2rad(df['dir'].fillna(0)))
    df['Orientation_X'] = np.sin(np.deg2rad(df['o'].fillna(0)))
    df['Orientation_Y'] = np.cos(np.deg2rad(df['o'].fillna(0)))

    # Speed change rate (if we have lag data, otherwise skip for now)
    # df['delta_speed'] = df.groupby(['game_id', 'play_id', 'nfl_id'])['s'].diff()
    # df['delta_dir'] = df.groupby(['game_id', 'play_id', 'nfl_id'])['dir'].diff()

    # 2. Ball-Related Features
    # Ball relative coordinates
    df['BallDistanceX'] = df['ball_land_x'] - df['x']
    df['BallDistanceY'] = df['ball_land_y'] - df['y']

    # Distance to ball landing point
    df['DistanceToBall'] = np.sqrt(df['BallDistanceX']**2 + df['BallDistanceY']**2)

    # Angle to ball landing point (Azimuth system) - sin/cos components
    df['angle_to_ball'] = df.apply(
        lambda row: compute_angle_to_target(
            row['x'], row['y'],
            row['ball_land_x'], row['ball_land_y']
        ),
        axis=1
    )
    df['BallAngleX'] = np.sin(np.deg2rad(df['angle_to_ball']))
    df['BallAngleY'] = np.cos(np.deg2rad(df['angle_to_ball']))

    # Angle difference between movement direction and ball direction
    df['angle_diff_to_ball'] = (df['dir'] - df['angle_to_ball']) % 360
    # Wrap to [-180, 180]
    df['angle_diff_to_ball'] = df['angle_diff_to_ball'].apply(
        lambda x: x - 360 if x > 180 else x
    )

    # Required velocity to reach ball (simple approximation)
    # Assume ball flight time ~1-2 seconds (use num_frames_output / 10 fps)
    # For now, use a rough estimate
    estimated_time = df['num_frames_output'] / 10.0  # seconds
    df['required_v_x'] = (df['ball_land_x'] - df['x']) / (estimated_time + 1e-6)
    df['required_v_y'] = (df['ball_land_y'] - df['y']) / (estimated_time + 1e-6)

    # 3. Role/Context Features (binary indicators)
    # Offense/Defense
    df['is_offense'] = (df['player_side'] == 'Offense').astype(np.float32)

    # Player roles
    df['is_targeted_receiver'] = (df['player_role'] == 'Targeted Receiver').astype(np.float32)
    df['is_passer'] = (df['player_role'] == 'Passer').astype(np.float32)
    df['is_coverage'] = (df['player_role'] == 'Defensive Coverage').astype(np.float32)
    df['is_other_route_runner'] = (df['player_role'] == 'Other Route Runner').astype(np.float32)

    # Field position context
    df['absolute_yardline_normalized'] = df['absolute_yardline_number'] / 100.0

    # 4. Field Boundaries
    df['dist_to_sideline_left'] = df['y']
    df['dist_to_sideline_right'] = Config.FIELD_Y_MAX - df['y']

    # 5. Target Alignment Features (from feateng.py)
    # Ball direction unit vector
    ball_dx = df['ball_land_x'] - df['x']
    ball_dy = df['ball_land_y'] - df['y']
    ball_dist = np.sqrt(ball_dx**2 + ball_dy**2) + 1e-6
    ball_direction_x = ball_dx / ball_dist
    ball_direction_y = ball_dy / ball_dist

    # Velocity alignment with ball direction
    df['velocity_alignment'] = df['velocity_x'] * ball_direction_x + df['velocity_y'] * ball_direction_y
    df['velocity_perpendicular'] = df['velocity_x'] * (-ball_direction_y) + df['velocity_y'] * ball_direction_x

    # 6. Physical Properties & Momentum
    # Assume average player weight ~210 lbs for players without weight data
    player_weight = df['player_weight'].fillna(210.0)

    # BMI (Body Mass Index) - from feateng.py
    if 'player_height' in df.columns:
        # Parse height (format: "6-2" -> 6 feet 2 inches)
        def height_to_inches(height_str):
            try:
                parts = str(height_str).split('-')
                feet = float(parts[0])
                inches = float(parts[1])
                return feet * 12 + inches
            except:
                return 72.0  # Default to 6 feet

        height_inches = df['player_height'].apply(height_to_inches)
        df['bmi'] = (player_weight / (height_inches ** 2)) * 703
    else:
        df['bmi'] = 0.0  # Default if height not available

    # Momentum (mass × velocity)
    df['momentum_x'] = df['velocity_x'] * player_weight
    df['momentum_y'] = df['velocity_y'] * player_weight

    # Kinetic Energy (0.5 × mass × speed²) - from feateng.py
    df['kinetic_energy'] = 0.5 * player_weight * df['s'] ** 2

    # 7. Motion Change Features (temporal derivatives)
    # Note: velocity_x_change and velocity_y_change already computed for acceleration
    df['s_change'] = df.groupby(group_cols)['s'].diff().fillna(0.0)
    df['a_change'] = df.groupby(group_cols)['acceleration_magnitude'].diff().fillna(0.0)

    # Angular changes (wrap to [-180, 180])
    df['dir_change'] = df.groupby(group_cols)['dir'].diff().fillna(0.0)
    df['dir_change'] = df['dir_change'].apply(lambda x: ((x + 180) % 360) - 180)

    df['o_change'] = df.groupby(group_cols)['o'].diff().fillna(0.0)
    df['o_change'] = df['o_change'].apply(lambda x: ((x + 180) % 360) - 180)

    # Orientation Difference (body direction vs movement direction) - from feateng.py
    df['orientation_diff'] = np.abs(df['o'] - df['dir'])
    # Wrap to [0, 180] (shortest angular distance)
    df['orientation_diff'] = np.minimum(df['orientation_diff'], 360 - df['orientation_diff'])

    # 8. Geometric Features (predicted endpoint assuming constant velocity)
    estimated_time = df['num_frames_output'] / 10.0  # FPS = 10
    df['geo_endpoint_x'] = (df['x'] + df['velocity_x'] * estimated_time).clip(
        Config.FIELD_X_MIN, Config.FIELD_X_MAX
    )
    df['geo_endpoint_y'] = (df['y'] + df['velocity_y'] * estimated_time).clip(
        Config.FIELD_Y_MIN, Config.FIELD_Y_MAX
    )

    # 9. Distance Rate Features (temporal changes in distance to ball)
    df['d2ball_dt'] = df.groupby(group_cols)['DistanceToBall'].diff().fillna(0.0) * 10.0  # FPS = 10
    df['d2ball_ddt'] = df.groupby(group_cols)['d2ball_dt'].diff().fillna(0.0) * 10.0
    df['time_to_intercept'] = (df['DistanceToBall'] / (df['d2ball_dt'].abs() + 1e-3)).clip(0, 10)

    # 10. Field Position Features
    df['dist_from_sideline'] = np.minimum(
        df['y'] - Config.FIELD_Y_MIN,
        Config.FIELD_Y_MAX - df['y']
    )
    df['dist_from_endzone'] = np.minimum(
        df['x'] - Config.FIELD_X_MIN,
        Config.FIELD_X_MAX - df['x']
    )

    # 11. Time Features (urgency metrics)
    max_frame = df.groupby(group_cols)['frame_id'].transform('max')
    df['time_to_end'] = max_frame - df['frame_id'] + df['num_frames_output']
    df['time_urgency'] = 1.0 / (df['time_to_end'] + 1e-6)
    df['time_dist_urgency'] = df['DistanceToBall'] / (df['time_to_end'] + 1e-6)

    # 12. Player Interaction Features (nearest opponent/teammate)
    df = _add_interaction_features(df)

    # 13. Ball Carrier Relative Features (QB or RB)
    df = _add_ball_carrier_features(df)

    # 14. Defensive Coverage Features (defender-to-WR relationships)
    df = _add_defensive_coverage_features(df)

    # 15. Team Spread Features (team formation analysis)
    df = _add_team_spread_features(df)

    # 16. Distance to Ball Ranking Features
    df = _add_distance_rank_features(df)

    return df


def _add_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add player interaction features (nearest defender/teammate, density, etc.)

    Vectorized implementation to avoid Python-level loops per player.
    """
    if df.empty:
        return df

    df = df.copy()
    df['_row_id'] = np.arange(len(df))

    interaction_cols = [
        'nearest_opp_dist', 'nearest_opp_angle', 'nearest_opp_rel_vx', 'nearest_opp_rel_vy',
        'is_being_chased', 'nearest_tm_dist', 'nearest_tm_angle',
        'opp_density_3y', 'opp_density_5y', 'tm_density_3y', 'tm_density_5y', 'local_congestion'
    ]
    defaults = {
        'nearest_opp_dist': 100.0,
        'nearest_opp_angle': 0.0,
        'nearest_opp_rel_vx': 0.0,
        'nearest_opp_rel_vy': 0.0,
        'is_being_chased': 0.0,
        'nearest_tm_dist': 100.0,
        'nearest_tm_angle': 0.0,
        'opp_density_3y': 0.0,
        'opp_density_5y': 0.0,
        'tm_density_3y': 0.0,
        'tm_density_5y': 0.0,
        'local_congestion': 0.0,
    }
    buffers = {col: np.full(len(df), defaults[col], dtype=np.float32) for col in interaction_cols}

    for _, frame_group in df.groupby(['game_id', 'play_id', 'frame_id']):
        idx = frame_group['_row_id'].values
        if len(idx) <= 1:
            continue

        positions = frame_group[['x', 'y']].values.astype(np.float32)
        velocities = frame_group[['velocity_x', 'velocity_y']].values.astype(np.float32)
        dirs = frame_group['dir'].values.astype(np.float32)
        is_offense = frame_group['is_offense'].values.astype(bool)

        delta_full = positions[:, None, :] - positions[None, :, :]
        dist_full = np.sqrt(np.sum(delta_full * delta_full, axis=2))

        opp_matrix = is_offense[:, None] != is_offense[None, :]
        tm_matrix = is_offense[:, None] == is_offense[None, :]
        np.fill_diagonal(tm_matrix, False)
        arange_idx = np.arange(len(idx))

        # Opponents
        opp_dist = np.where(opp_matrix, dist_full, np.inf)
        nearest_idx = np.argmin(opp_dist, axis=1)
        nearest_dist = opp_dist[arange_idx, nearest_idx]
        valid_opp = np.isfinite(nearest_dist)
        if np.any(valid_opp):
            vec_to_opp = -delta_full[arange_idx, nearest_idx]
            rel_vel = velocities[nearest_idx] - velocities
            angles = (np.degrees(np.arctan2(vec_to_opp[:, 0], vec_to_opp[:, 1])) % 360).astype(np.float32)
            angle_diff = ((angles - dirs + 180) % 360) - 180
            chase_flag = ((np.abs(angle_diff) < 60) &
                          (np.sum(rel_vel * vec_to_opp, axis=1) > 0)).astype(np.float32)

            rows = idx[valid_opp]
            buffers['nearest_opp_dist'][rows] = nearest_dist[valid_opp].astype(np.float32)
            buffers['nearest_opp_angle'][rows] = angles[valid_opp]
            buffers['nearest_opp_rel_vx'][rows] = rel_vel[valid_opp, 0]
            buffers['nearest_opp_rel_vy'][rows] = rel_vel[valid_opp, 1]
            buffers['is_being_chased'][rows] = chase_flag[valid_opp]

        opp_density_3 = np.sum((opp_dist <= 3.0), axis=1).astype(np.float32)
        opp_density_5 = np.sum((opp_dist <= 5.0), axis=1).astype(np.float32)
        buffers['opp_density_3y'][idx] = opp_density_3
        buffers['opp_density_5y'][idx] = opp_density_5

        # Teammates
        tm_dist = np.where(tm_matrix, dist_full, np.inf)
        nearest_tm_idx = np.argmin(tm_dist, axis=1)
        nearest_tm_dist = tm_dist[arange_idx, nearest_tm_idx]
        valid_tm = np.isfinite(nearest_tm_dist)
        if np.any(valid_tm):
            vec_to_tm = -delta_full[arange_idx, nearest_tm_idx]
            tm_angles = (np.degrees(np.arctan2(vec_to_tm[:, 0], vec_to_tm[:, 1])) % 360).astype(np.float32)
            rows = idx[valid_tm]
            buffers['nearest_tm_dist'][rows] = nearest_tm_dist[valid_tm].astype(np.float32)
            buffers['nearest_tm_angle'][rows] = tm_angles[valid_tm]

        tm_density_3 = np.sum((tm_dist <= 3.0), axis=1).astype(np.float32)
        tm_density_5 = np.sum((tm_dist <= 5.0), axis=1).astype(np.float32)
        buffers['tm_density_3y'][idx] = tm_density_3
        buffers['tm_density_5y'][idx] = tm_density_5

        buffers['local_congestion'][idx] = (opp_density_3 + tm_density_3).astype(np.float32)

    for col, arr in buffers.items():
        df[col] = arr.astype(np.float32)

    df = df.drop(columns=['_row_id'])
    return df


def _add_ball_carrier_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add ball carrier (QB) and Targeted Receiver relative features

    For each player, compute features relative to:
    1. Passer (QB): Distance, angle, relative velocity/acceleration
    2. Targeted Receiver: Distance, angle, relative velocity/acceleration
    """
    if df.empty:
        return df

    df = df.copy()
    df['_row_id'] = np.arange(len(df))

    # Initialize feature buffers with default values
    ball_carrier_cols = [
        # Passer features
        'dist_to_passer',
        'angle_to_passer_x', 'angle_to_passer_y',  # sin/cos components
        'relative_velocity_to_passer_x', 'relative_velocity_to_passer_y',
        'relative_acceleration_to_passer_x', 'relative_acceleration_to_passer_y',
        'is_passer_flag',
        # Targeted Receiver features
        'dist_to_target_receiver',
        'angle_to_target_receiver_x', 'angle_to_target_receiver_y',  # sin/cos components
        'relative_velocity_to_tr_x', 'relative_velocity_to_tr_y',
        'relative_acceleration_to_tr_x', 'relative_acceleration_to_tr_y',
        'is_target_receiver_flag'
    ]
    defaults = {col: 0.0 for col in ball_carrier_cols}
    buffers = {col: np.full(len(df), defaults[col], dtype=np.float32) for col in ball_carrier_cols}

    # Process each frame
    for _, frame_group in df.groupby(['game_id', 'play_id', 'frame_id']):
        idx = frame_group['_row_id'].values

        # Find Passer (QB)
        is_passer = frame_group['is_passer'].values.astype(bool)
        is_tr = frame_group['is_targeted_receiver'].values.astype(bool)

        positions = frame_group[['x', 'y']].values.astype(np.float32)
        velocities = frame_group[['velocity_x', 'velocity_y']].values.astype(np.float32)
        accelerations = frame_group[['acceleration_x', 'acceleration_y']].values.astype(np.float32)

        # Process Passer features
        if np.any(is_passer):
            passer_idx = np.where(is_passer)[0][0]
            passer_global_idx = idx[passer_idx]

            # Mark as passer
            buffers['is_passer_flag'][passer_global_idx] = 1.0

            # Get Passer position, velocity, acceleration
            passer_x = positions[passer_idx, 0]
            passer_y = positions[passer_idx, 1]
            passer_vx = velocities[passer_idx, 0]
            passer_vy = velocities[passer_idx, 1]
            passer_ax = accelerations[passer_idx, 0]
            passer_ay = accelerations[passer_idx, 1]

            # Compute relative features for all players
            delta_x = positions[:, 0] - passer_x
            delta_y = positions[:, 1] - passer_y
            distances = np.sqrt(delta_x**2 + delta_y**2).astype(np.float32)

            # Angle as sin/cos components (Azimuth system)
            angles_rad = np.arctan2(delta_x, delta_y)
            angle_x = np.sin(angles_rad).astype(np.float32)
            angle_y = np.cos(angles_rad).astype(np.float32)

            rel_vx = velocities[:, 0] - passer_vx
            rel_vy = velocities[:, 1] - passer_vy
            rel_ax = accelerations[:, 0] - passer_ax
            rel_ay = accelerations[:, 1] - passer_ay

            # Store in buffers
            buffers['dist_to_passer'][idx] = distances
            buffers['angle_to_passer_x'][idx] = angle_x
            buffers['angle_to_passer_y'][idx] = angle_y
            buffers['relative_velocity_to_passer_x'][idx] = rel_vx
            buffers['relative_velocity_to_passer_y'][idx] = rel_vy
            buffers['relative_acceleration_to_passer_x'][idx] = rel_ax
            buffers['relative_acceleration_to_passer_y'][idx] = rel_ay

        # Process Targeted Receiver features
        if np.any(is_tr):
            tr_idx = np.where(is_tr)[0][0]
            tr_global_idx = idx[tr_idx]

            # Mark as targeted receiver
            buffers['is_target_receiver_flag'][tr_global_idx] = 1.0

            # Get TR position, velocity, acceleration
            tr_x = positions[tr_idx, 0]
            tr_y = positions[tr_idx, 1]
            tr_vx = velocities[tr_idx, 0]
            tr_vy = velocities[tr_idx, 1]
            tr_ax = accelerations[tr_idx, 0]
            tr_ay = accelerations[tr_idx, 1]

            # Compute relative features for all players
            delta_x = positions[:, 0] - tr_x
            delta_y = positions[:, 1] - tr_y
            distances = np.sqrt(delta_x**2 + delta_y**2).astype(np.float32)

            # Angle as sin/cos components (Azimuth system)
            angles_rad = np.arctan2(delta_x, delta_y)
            angle_x = np.sin(angles_rad).astype(np.float32)
            angle_y = np.cos(angles_rad).astype(np.float32)

            rel_vx = velocities[:, 0] - tr_vx
            rel_vy = velocities[:, 1] - tr_vy
            rel_ax = accelerations[:, 0] - tr_ax
            rel_ay = accelerations[:, 1] - tr_ay

            # Store in buffers
            buffers['dist_to_target_receiver'][idx] = distances
            buffers['angle_to_target_receiver_x'][idx] = angle_x
            buffers['angle_to_target_receiver_y'][idx] = angle_y
            buffers['relative_velocity_to_tr_x'][idx] = rel_vx
            buffers['relative_velocity_to_tr_y'][idx] = rel_vy
            buffers['relative_acceleration_to_tr_x'][idx] = rel_ax
            buffers['relative_acceleration_to_tr_y'][idx] = rel_ay

    # Add buffers to dataframe
    for col, arr in buffers.items():
        df[col] = arr.astype(np.float32)

    df = df.drop(columns=['_row_id'])
    return df


def _add_defensive_coverage_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add defensive coverage oriented features
    - target_ambiguity_score: ambiguity between nearest and 2nd nearest WR
    - dist_to_2nd_nearest_wr: absolute distance to 2nd nearest WR
    - nearest_is_TR: whether nearest WR is the targeted receiver
    - num_wrs_in_radius_5 / 10: local WR density around defenders
    - coverage_switch_indicator: nearest WR changed vs previous frame
    """
    if df.empty:
        return df

    df = df.copy()
    df['_row_id'] = np.arange(len(df))

    coverage_cols = [
        'target_ambiguity_score',
        'dist_to_2nd_nearest_wr',
        'nearest_is_TR',
        'num_wrs_in_radius_5',
        'num_wrs_in_radius_10',
        'coverage_switch_indicator',
        'dist_to_TR_change_rate',
        'is_closing_on_TR',
        'TR_pursuit_consistency',
        'dist_to_nearest_non_TR_wr',
        'threat_score_of_nearest_non_TR',
        'TR_distance_vs_nearest_wr_distance',
    ]
    defaults = {
        'target_ambiguity_score': 0.0,
        'dist_to_2nd_nearest_wr': 100.0,
        'nearest_is_TR': 0.0,
        'num_wrs_in_radius_5': 0.0,
        'num_wrs_in_radius_10': 0.0,
        'coverage_switch_indicator': 0.0,
        'dist_to_TR_change_rate': 0.0,
        'is_closing_on_TR': 0.0,
        'TR_pursuit_consistency': 0.0,
        'dist_to_nearest_non_TR_wr': 100.0,
        'threat_score_of_nearest_non_TR': 0.0,
        'TR_distance_vs_nearest_wr_distance': 0.0,
    }
    buffers = {col: np.full(len(df), defaults[col], dtype=np.float32) for col in coverage_cols}
    # Temporary storage for nearest WR id per defender (for switch detection)
    nearest_wr_buffer = np.full(len(df), -1, dtype=np.int64)

    eps = 0.1  # numerical stability for ambiguity score

    for _, frame_group in df.groupby(['game_id', 'play_id', 'frame_id']):
        idx = frame_group['_row_id'].values
        if len(idx) <= 1:
            continue

        positions = frame_group[['x', 'y']].values.astype(np.float32)
        is_offense = frame_group['is_offense'].values.astype(bool)
        is_tr = frame_group['is_targeted_receiver'].values.astype(bool)
        is_other_rr = frame_group['is_other_route_runner'].values.astype(bool)

        # WR candidates: offense players excluding passer/linemen (targeted or other route runners)
        wr_mask = is_offense & (is_tr | is_other_rr)
        def_mask = ~is_offense

        if not np.any(def_mask) or not np.any(wr_mask):
            continue

        wr_positions = positions[wr_mask]
        wr_ids = frame_group.loc[wr_mask, 'nfl_id'].values
        wr_is_tr = is_tr[wr_mask]

        defender_positions = positions[def_mask]
        defender_rows = idx[def_mask]

        # Distances: defenders x WRs
        delta = defender_positions[:, None, :] - wr_positions[None, :, :]
        dist_matrix = np.sqrt(np.sum(delta * delta, axis=2))

        # Nearest WR per defender
        nearest_wr_idx = np.argmin(dist_matrix, axis=1)
        nearest_dist = dist_matrix[np.arange(len(defender_rows)), nearest_wr_idx]
        nearest_wr_ids = wr_ids[nearest_wr_idx]

        buffers['nearest_is_TR'][defender_rows] = wr_is_tr[nearest_wr_idx].astype(np.float32)
        nearest_wr_buffer[defender_rows] = nearest_wr_ids

        # Density within radius
        buffers['num_wrs_in_radius_5'][defender_rows] = np.sum(dist_matrix <= 5.0, axis=1).astype(np.float32)
        buffers['num_wrs_in_radius_10'][defender_rows] = np.sum(dist_matrix <= 10.0, axis=1).astype(np.float32)

        # Nearest non-TR WR (if exists)
        non_tr_mask = ~wr_is_tr
        if np.any(non_tr_mask):
            non_tr_positions = wr_positions[non_tr_mask]
            delta_non_tr = defender_positions[:, None, :] - non_tr_positions[None, :, :]
            dist_non_tr = np.sqrt(np.sum(delta_non_tr * delta_non_tr, axis=2))
            nearest_non_tr_idx = np.argmin(dist_non_tr, axis=1)
            nearest_non_tr_dist = dist_non_tr[np.arange(len(defender_rows)), nearest_non_tr_idx]
            buffers['dist_to_nearest_non_TR_wr'][defender_rows] = nearest_non_tr_dist.astype(np.float32)
            buffers['threat_score_of_nearest_non_TR'][defender_rows] = (1.0 / (nearest_non_tr_dist + 0.5)).astype(np.float32)

        # 2nd nearest distance and ambiguity score (only if at least 2 WRs in frame)
        if wr_positions.shape[0] >= 2:
            top2 = np.partition(dist_matrix, kth=1, axis=1)[:, :2]
            sorted_top2 = np.sort(top2, axis=1)
            d1 = sorted_top2[:, 0]
            d2 = sorted_top2[:, 1]
            ambiguity = 1.0 / (d2 - d1 + eps)

            buffers['dist_to_2nd_nearest_wr'][defender_rows] = d2.astype(np.float32)
            buffers['target_ambiguity_score'][defender_rows] = ambiguity.astype(np.float32)
        else:
            # Only one WR present: keep defaults (large distance, zero ambiguity)
            buffers['dist_to_2nd_nearest_wr'][defender_rows] = buffers['dist_to_2nd_nearest_wr'][defender_rows]
            buffers['target_ambiguity_score'][defender_rows] = buffers['target_ambiguity_score'][defender_rows]

    # Coverage switch: nearest WR id changes frame-to-frame per defender
    nearest_wr_series = pd.Series(nearest_wr_buffer, index=df.index, name='nearest_wr_id')

    def _switch_flags(s: pd.Series) -> pd.Series:
        prev = s.shift()
        changed = (s != prev) & prev.notna() & (s != -1) & (prev != -1)
        return changed.astype(np.float32)

    switch_flag = (
        df[['game_id', 'play_id', 'nfl_id']]
        .assign(nearest_wr_id=nearest_wr_series)
        .groupby(['game_id', 'play_id', 'nfl_id'])['nearest_wr_id']
        .transform(_switch_flags)
        .fillna(0.0)
        .astype(np.float32)
    )
    buffers['coverage_switch_indicator'] = switch_flag.values

    # Temporal dynamics (defenders only)
    coverage_mask = df['is_coverage'].astype(bool).values
    dist_to_tr = df['dist_to_target_receiver']

    # Use DataFrame groupby to keep grouping keys available
    dist_change = (
        df.groupby(['game_id', 'play_id', 'nfl_id'])['dist_to_target_receiver']
          .diff()
          .fillna(0.0) * 10.0  # per second (10 FPS)
    )
    pursuit_consistency = dist_change.groupby(
        [df['game_id'], df['play_id'], df['nfl_id']]
    ).transform(lambda s: s.rolling(window=5, min_periods=1).mean()).fillna(0.0)
    is_closing = (dist_change < 0).astype(np.float32)

    buffers['dist_to_TR_change_rate'][coverage_mask] = dist_change[coverage_mask].astype(np.float32)
    buffers['TR_pursuit_consistency'][coverage_mask] = pursuit_consistency[coverage_mask].astype(np.float32)
    buffers['is_closing_on_TR'][coverage_mask] = is_closing[coverage_mask].astype(np.float32)

    # TR vs nearest non-TR WR distance gap
    tr_dist_values = dist_to_tr.values.astype(np.float32)
    gap = tr_dist_values - buffers['dist_to_nearest_non_TR_wr']
    buffers['TR_distance_vs_nearest_wr_distance'][coverage_mask] = gap[coverage_mask].astype(np.float32)

    for col, arr in buffers.items():
        df[col] = arr.astype(np.float32)

    df = df.drop(columns=['_row_id'])
    return df


def _add_team_spread_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add team formation spread features
    - TeamDistance, EnemyTeamDistance: Average distance to teammates/opponents
    - TeamXstd, EnemyXstd, TeamYstd, EnemyYstd: Team spread in X and Y directions
    """
    if df.empty:
        return df

    df = df.copy()
    df['_row_id'] = np.arange(len(df))

    # Initialize feature buffers with default values
    spread_cols = [
        'TeamDistance', 'EnemyTeamDistance',
        'TeamXstd', 'EnemyXstd', 'TeamYstd', 'EnemyYstd'
    ]
    defaults = {col: 0.0 for col in spread_cols}
    buffers = {col: np.full(len(df), defaults[col], dtype=np.float32) for col in spread_cols}

    # Process each frame
    for _, frame_group in df.groupby(['game_id', 'play_id', 'frame_id']):
        idx = frame_group['_row_id'].values
        if len(idx) <= 1:
            continue

        positions = frame_group[['x', 'y']].values.astype(np.float32)
        is_offense = frame_group['is_offense'].values.astype(bool)

        # Compute distance matrix
        delta_full = positions[:, None, :] - positions[None, :, :]
        dist_full = np.sqrt(np.sum(delta_full * delta_full, axis=2))

        # Team and opponent matrices
        tm_matrix = is_offense[:, None] == is_offense[None, :]
        opp_matrix = is_offense[:, None] != is_offense[None, :]
        np.fill_diagonal(tm_matrix, False)

        # For each player, compute team spread
        for i, player_idx in enumerate(idx):
            # Teammates
            tm_mask = tm_matrix[i]
            if np.any(tm_mask):
                tm_distances = dist_full[i, tm_mask]
                buffers['TeamDistance'][player_idx] = np.mean(tm_distances).astype(np.float32)

                tm_positions = positions[tm_mask]
                buffers['TeamXstd'][player_idx] = np.std(tm_positions[:, 0]).astype(np.float32)
                buffers['TeamYstd'][player_idx] = np.std(tm_positions[:, 1]).astype(np.float32)

            # Opponents
            opp_mask = opp_matrix[i]
            if np.any(opp_mask):
                opp_distances = dist_full[i, opp_mask]
                buffers['EnemyTeamDistance'][player_idx] = np.mean(opp_distances).astype(np.float32)

                opp_positions = positions[opp_mask]
                buffers['EnemyXstd'][player_idx] = np.std(opp_positions[:, 0]).astype(np.float32)
                buffers['EnemyYstd'][player_idx] = np.std(opp_positions[:, 1]).astype(np.float32)

    # Add buffers to dataframe
    for col, arr in buffers.items():
        df[col] = arr.astype(np.float32)

    df = df.drop(columns=['_row_id'])
    return df


def _add_distance_rank_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add ranking features based on distance to ball
    - DistanceToBallRank: Overall rank
    - DistanceToBallRank_AttTeam: Rank within attacking team
    - DistanceToBallRank_DefTeam: Rank within defensive team
    """
    if df.empty:
        return df

    df = df.copy()
    df['_row_id'] = np.arange(len(df))

    # Initialize feature buffers
    rank_cols = [
        'DistanceToBallRank',
        'DistanceToBallRank_AttTeam',
        'DistanceToBallRank_DefTeam'
    ]
    buffers = {col: np.zeros(len(df), dtype=np.float32) for col in rank_cols}

    # Process each frame
    for _, frame_group in df.groupby(['game_id', 'play_id', 'frame_id']):
        idx = frame_group['_row_id'].values
        distances = frame_group['DistanceToBall'].values
        is_offense = frame_group['is_offense'].values.astype(bool)

        # Overall rank (1 = closest to ball)
        overall_rank = distances.argsort().argsort() + 1
        buffers['DistanceToBallRank'][idx] = overall_rank.astype(np.float32)

        # Attacking team rank
        att_mask = is_offense
        if np.any(att_mask):
            att_distances = distances[att_mask]
            att_rank = att_distances.argsort().argsort() + 1
            buffers['DistanceToBallRank_AttTeam'][idx[att_mask]] = att_rank.astype(np.float32)

        # Defensive team rank
        def_mask = ~is_offense
        if np.any(def_mask):
            def_distances = distances[def_mask]
            def_rank = def_distances.argsort().argsort() + 1
            buffers['DistanceToBallRank_DefTeam'][idx[def_mask]] = def_rank.astype(np.float32)

    # Add buffers to dataframe
    for col, arr in buffers.items():
        df[col] = arr.astype(np.float32)

    df = df.drop(columns=['_row_id'])
    return df


def add_player_to_predict_features(df: pd.DataFrame, player_to_predict_id: int) -> pd.DataFrame:
    """
    Add relative features for all players relative to player_to_predict

    NOTE: This should be called during dataset creation (e.g., in dataset.py)
    when player_to_predict is known for each sample, NOT during basic feature engineering.

    Args:
        df: DataFrame with basic features already computed
        player_to_predict_id: The nfl_id of the player to predict

    Returns:
        DataFrame with added player_to_predict relative features (8 features):
        - dist_to_player_to_predict
        - angle_to_player_to_predict_x, angle_to_player_to_predict_y (sin/cos)
        - relative_velocity_to_p2p_x, relative_velocity_to_p2p_y
        - relative_acceleration_to_p2p_x, relative_acceleration_to_p2p_y
        - is_player_to_predict
    """
    if df.empty:
        return df

    df = df.copy()
    df['_row_id'] = np.arange(len(df))

    # Initialize buffers with consistent default values (all 0.0)
    p2p_cols = [
        'dist_to_player_to_predict',
        'angle_to_player_to_predict_x', 'angle_to_player_to_predict_y',
        'relative_velocity_to_p2p_x', 'relative_velocity_to_p2p_y',
        'relative_acceleration_to_p2p_x', 'relative_acceleration_to_p2p_y',
        'is_player_to_predict'
    ]
    defaults = {col: 0.0 for col in p2p_cols}
    buffers = {col: np.full(len(df), defaults[col], dtype=np.float32) for col in p2p_cols}

    # Process each frame (CRITICAL: frame_id level, not play level!)
    for _, frame_group in df.groupby(['game_id', 'play_id', 'frame_id']):
        idx = frame_group['_row_id'].values

        # Find player_to_predict in this frame
        p2p_mask = frame_group['nfl_id'] == player_to_predict_id

        if not np.any(p2p_mask):
            # player_to_predict not found in this frame - leave as default (0.0)
            continue

        # Get player_to_predict's data for THIS frame
        p2p_idx = np.where(p2p_mask)[0][0]
        p2p_global_idx = idx[p2p_idx]

        # Get positions, velocities, accelerations for all players in this frame
        positions = frame_group[['x', 'y']].values.astype(np.float32)
        velocities = frame_group[['velocity_x', 'velocity_y']].values.astype(np.float32)
        accelerations = frame_group[['acceleration_x', 'acceleration_y']].values.astype(np.float32)

        # player_to_predict's values
        p2p_x = positions[p2p_idx, 0]
        p2p_y = positions[p2p_idx, 1]
        p2p_vx = velocities[p2p_idx, 0]
        p2p_vy = velocities[p2p_idx, 1]
        p2p_ax = accelerations[p2p_idx, 0]
        p2p_ay = accelerations[p2p_idx, 1]

        # Compute relative features for all players in this frame
        delta_x = p2p_x - positions[:, 0]
        delta_y = p2p_y - positions[:, 1]
        distances = np.sqrt(delta_x**2 + delta_y**2).astype(np.float32)

        # Angle to player_to_predict (Azimuth system: sin/cos components)
        angles_rad = np.arctan2(delta_x, delta_y)
        angle_x = np.sin(angles_rad).astype(np.float32)
        angle_y = np.cos(angles_rad).astype(np.float32)

        # Relative velocity (player_to_predict's velocity - other player's velocity)
        rel_vx = (p2p_vx - velocities[:, 0]).astype(np.float32)
        rel_vy = (p2p_vy - velocities[:, 1]).astype(np.float32)

        # Relative acceleration (player_to_predict's acceleration - other player's acceleration)
        rel_ax = (p2p_ax - accelerations[:, 0]).astype(np.float32)
        rel_ay = (p2p_ay - accelerations[:, 1]).astype(np.float32)

        # Store in buffers
        buffers['dist_to_player_to_predict'][idx] = distances
        buffers['angle_to_player_to_predict_x'][idx] = angle_x
        buffers['angle_to_player_to_predict_y'][idx] = angle_y
        buffers['relative_velocity_to_p2p_x'][idx] = rel_vx
        buffers['relative_velocity_to_p2p_y'][idx] = rel_vy
        buffers['relative_acceleration_to_p2p_x'][idx] = rel_ax
        buffers['relative_acceleration_to_p2p_y'][idx] = rel_ay

        # Mark the player_to_predict row (THIS frame only)
        buffers['is_player_to_predict'][p2p_global_idx] = 1.0

    # Add buffers to dataframe
    for col, arr in buffers.items():
        df[col] = arr.astype(np.float32)

    df = df.drop(columns=['_row_id'])
    return df


def get_feature_columns(include_p2p_features: bool = None) -> list:
    """
    Get list of feature column names

    Args:
        include_p2p_features: Whether to include player_to_predict relative features.
                             If None, uses Config.USE_PLAYER_TO_PREDICT_FEATURES

    Returns:
        List of feature column names
    """
    from .config import Config

    if include_p2p_features is None:
        include_p2p_features = Config.USE_PLAYER_TO_PREDICT_FEATURES

    features = [
        # Position (2)
        'x', 'y',
        # Velocity (3)
        'velocity_x', 'velocity_y', 's',
        # Acceleration (3) - NOW COMPUTED FROM VELOCITY CHANGES
        'acceleration_x', 'acceleration_y', 'acceleration_magnitude',
        # Direction and Orientation as sin/cos (8)
        'Dir_X', 'Dir_Y', 'Orientation_X', 'Orientation_Y',
        'dir', 'o',  # Keep original for some computations
        # Ball-related features (9)
        'BallDistanceX', 'BallDistanceY', 'DistanceToBall',
        'BallAngleX', 'BallAngleY',
        'angle_to_ball', 'angle_diff_to_ball',
        'required_v_x', 'required_v_y',
        # Role/Context (6)
        'is_offense', 'is_targeted_receiver', 'is_passer',
        'is_coverage', 'is_other_route_runner',
        'absolute_yardline_normalized',
        # Field boundaries (2)
        'dist_to_sideline_left', 'dist_to_sideline_right',
        # Target alignment (2)
        'velocity_alignment', 'velocity_perpendicular',
        # Physical properties (2)
        'bmi', 'kinetic_energy',
        # Momentum (2)
        'momentum_x', 'momentum_y',
        # Motion change (4) - velocity_x_change, velocity_y_change now used for acceleration
        's_change', 'dir_change', 'o_change',
        'a_change',
        # Orientation difference (1)
        'orientation_diff',
        # Geometric (2)
        'geo_endpoint_x', 'geo_endpoint_y',
        # Distance rate (3)
        'd2ball_dt', 'd2ball_ddt', 'time_to_intercept',
        # Field position (2)
        'dist_from_sideline', 'dist_from_endzone',
        # Time urgency (3)
        'time_to_end', 'time_urgency', 'time_dist_urgency',
        # Player Interaction (12)
        'nearest_opp_dist', 'nearest_opp_angle', 'nearest_opp_rel_vx', 'nearest_opp_rel_vy',
        'is_being_chased', 'nearest_tm_dist', 'nearest_tm_angle',
        'opp_density_3y', 'opp_density_5y', 'tm_density_3y', 'tm_density_5y', 'local_congestion',
        # Passer Relative Features (8)
        'dist_to_passer',
        'angle_to_passer_x', 'angle_to_passer_y',  # sin/cos components
        'relative_velocity_to_passer_x', 'relative_velocity_to_passer_y',
        'relative_acceleration_to_passer_x', 'relative_acceleration_to_passer_y',
        'is_passer_flag',
        # Targeted Receiver Relative Features (8)
        'dist_to_target_receiver',
        'angle_to_target_receiver_x', 'angle_to_target_receiver_y',  # sin/cos components
        'relative_velocity_to_tr_x', 'relative_velocity_to_tr_y',
        'relative_acceleration_to_tr_x', 'relative_acceleration_to_tr_y',
        'is_target_receiver_flag',
        # Defensive Coverage Features (12)
        'target_ambiguity_score',
        'dist_to_2nd_nearest_wr',
        'nearest_is_TR',
        'num_wrs_in_radius_5', 'num_wrs_in_radius_10',
        'coverage_switch_indicator',
        'dist_to_TR_change_rate', 'is_closing_on_TR', 'TR_pursuit_consistency',
        'dist_to_nearest_non_TR_wr', 'threat_score_of_nearest_non_TR',
        'TR_distance_vs_nearest_wr_distance',
        # Team Spread Features (6)
        'TeamDistance', 'EnemyTeamDistance',
        'TeamXstd', 'EnemyXstd', 'TeamYstd', 'EnemyYstd',
        # Distance to Ball Ranking (3)
        'DistanceToBallRank', 'DistanceToBallRank_AttTeam', 'DistanceToBallRank_DefTeam',
    ]
    # Total so far: 2+3+3+8+9+6+2+2+2+4+1+2+3+2+3+12+8+8+12+6+3 = 101 features

    # Player to Predict Features (8) - conditionally added
    if include_p2p_features:
        features.extend([
            'dist_to_player_to_predict',
            'angle_to_player_to_predict_x', 'angle_to_player_to_predict_y',  # sin/cos
            'relative_velocity_to_p2p_x', 'relative_velocity_to_p2p_y',
            'relative_acceleration_to_p2p_x', 'relative_acceleration_to_p2p_y',
            'is_player_to_predict',
        ])
        # Total with p2p: 101 + 8 = 109 features

    # Note: All angle features use sin/cos components for better handling of periodicity
    return features


def create_displacement_labels(df_output: pd.DataFrame, play_info: dict, player_order: List[int] = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create displacement labels (Δx, Δy) for training
    （学習用の変位ラベル（Δx, Δy）を作成する）

    IMPORTANT: Predict frame-to-frame displacement (not cumulative)
    重要（IMPORTANT）： フレーム間の変位を予測する（累積ではない）

    - Each timestep predicts displacement from previous frame
    各タイムステップでは、直前フレームからの変位を予測する
    - During inference, use cumsum to get cumulative displacement
    - This approach keeps displacement values small and stable

    Args:
        df_output: Output DataFrame for a single play
        play_info: Dictionary with 'last_x', 'last_y' (last known position before throw)
        player_order: List of player IDs in the same order as input tensor (CRITICAL for alignment!)
                      If None, uses sorted unique player IDs from df_output

    Returns:
        dx: Array of x displacements from previous frame [num_frames, num_players]
        dy: Array of y displacements from previous frame [num_frames, num_players]
    """
    # Get unique players and frames
    # CRITICAL: Use player_order to match input tensor's player dimension
    if player_order is not None:
        players = player_order
    else:
        players = sorted(df_output['nfl_id'].unique())
    frames = sorted(df_output['frame_id'].unique())

    num_frames = len(frames)
    num_players = len(players)

    # Initialize displacement arrays
    dx = np.zeros((num_frames, num_players), dtype=np.float32)
    dy = np.zeros((num_frames, num_players), dtype=np.float32)

    # Get last known positions (before throw)
    last_x = play_info.get('last_x', {})
    last_y = play_info.get('last_y', {})

    for player_idx, player_id in enumerate(players):
        player_data = df_output[df_output['nfl_id'] == player_id].sort_values('frame_id')

        # Skip if player not in output (will remain zeros - masked out in loss)
        if len(player_data) == 0:
            continue

        # Initialize with last known position (before throw)
        prev_x = last_x.get(player_id, player_data.iloc[0]['x'])
        prev_y = last_y.get(player_id, player_data.iloc[0]['y'])

        for frame_idx, (_, row) in enumerate(player_data.iterrows()):
            # Frame-to-frame displacement
            dx[frame_idx, player_idx] = row['x'] - prev_x
            dy[frame_idx, player_idx] = row['y'] - prev_y

            # Update previous position for next frame
            prev_x = row['x']
            prev_y = row['y']

    return dx, dy


def create_cumulative_displacement_labels(
    df_output: pd.DataFrame,
    play_info: dict,
    player_order: List[int] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create CUMULATIVE displacement labels from last observation
    (最終観測地点からの累積変位ラベルを作成する)

    This is the version4 approach:
    - Each timestep contains displacement FROM THE LAST OBSERVATION
    - targets_dx[0] = x[0] - last_x
    - targets_dx[1] = x[1] - last_x
    - targets_dx[t] = x[t] - last_x

    Args:
        df_output: Output DataFrame for a single play
        play_info: Dictionary with 'last_x', 'last_y' (last known position)
        player_order: List of player IDs in the same order as input tensor

    Returns:
        dx: Cumulative x displacement from last observation [num_frames, num_players]
        dy: Cumulative y displacement from last observation [num_frames, num_players]
    """
    # Get unique players and frames
    if player_order is not None:
        players = player_order
    else:
        players = sorted(df_output['nfl_id'].unique())
    frames = sorted(df_output['frame_id'].unique())

    num_frames = len(frames)
    num_players = len(players)

    # Initialize displacement arrays
    dx = np.zeros((num_frames, num_players), dtype=np.float32)
    dy = np.zeros((num_frames, num_players), dtype=np.float32)

    # Get last known positions (before throw)
    last_x = play_info.get('last_x', {})
    last_y = play_info.get('last_y', {})

    for player_idx, player_id in enumerate(players):
        player_data = df_output[df_output['nfl_id'] == player_id].sort_values('frame_id')

        # Skip if player not in output
        if len(player_data) == 0:
            continue

        # Get last known position
        ref_x = last_x.get(player_id, player_data.iloc[0]['x'])
        ref_y = last_y.get(player_id, player_data.iloc[0]['y'])

        # For each future frame, compute cumulative displacement from last observation
        for frame_idx, (_, row) in enumerate(player_data.iterrows()):
            dx[frame_idx, player_idx] = row['x'] - ref_x
            dy[frame_idx, player_idx] = row['y'] - ref_y

    return dx, dy


def create_cumulative_displacement_labels_single_player(
    df_output: pd.DataFrame,
    play_info: dict,
    target_player_id: int
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create CUMULATIVE displacement labels for a SINGLE player (NEW for Next.md approach)
    (単一プレイヤーの累積変位ラベルを作成)

    Args:
        df_output: Output DataFrame for a single play
        play_info: Dictionary with 'last_x', 'last_y' (last known position)
        target_player_id: nfl_id of player_to_predict

    Returns:
        dx: Cumulative x displacement [num_frames] (1D array for single player)
        dy: Cumulative y displacement [num_frames] (1D array for single player)
    """
    # Get player data
    player_data = df_output[df_output['nfl_id'] == target_player_id].sort_values('frame_id')

    if len(player_data) == 0:
        # No output for this player, return empty arrays
        return np.array([], dtype=np.float32), np.array([], dtype=np.float32)

    num_frames = len(player_data)

    # Get last known position
    last_x = play_info.get('last_x', {})
    last_y = play_info.get('last_y', {})

    ref_x = last_x.get(target_player_id, player_data.iloc[0]['x'])
    ref_y = last_y.get(target_player_id, player_data.iloc[0]['y'])

    # Initialize displacement arrays
    dx = np.zeros(num_frames, dtype=np.float32)
    dy = np.zeros(num_frames, dtype=np.float32)

    # Compute cumulative displacement from last observation
    for frame_idx, (_, row) in enumerate(player_data.iterrows()):
        dx[frame_idx] = row['x'] - ref_x
        dy[frame_idx] = row['y'] - ref_y

    return dx, dy


def extract_last_known_positions(df_input: pd.DataFrame, game_id: int, play_id: int) -> dict:
    """
    Extract last known positions (before throw) for all players in a play
    #各プレーにおいて、スロー前の全選手の最後に観測された位置を抽出する

    Args:
        df_input: Input DataFrame
        game_id, play_id: Play identifiers

    Returns:
        Dictionary with 'last_x', 'last_y' (player_id -> position)
    """
    play_data = df_input[
        (df_input['game_id'] == game_id) &
        (df_input['play_id'] == play_id)
    ]

    last_x = {}
    last_y = {}

    for player_id in sorted(play_data['nfl_id'].unique()):
        player_data = play_data[play_data['nfl_id'] == player_id].sort_values('frame_id')
        # Take last recorded position (just before throw)
        last_row = player_data.iloc[-1]
        last_x[player_id] = last_row['x']
        last_y[player_id] = last_row['y']

    return {'last_x': last_x, 'last_y': last_y}


if __name__ == "__main__":
    from .data_loader import load_train_data, unify_to_left_direction, build_play_direction_map

    print("=" * 80)
    print("Testing Phase 3: Feature Engineering")
    print("=" * 80)

    # Load data
    train_input, train_output, supplementary = load_train_data(debug=True, debug_size=2)

    direction_map = build_play_direction_map(train_input)

    # Unify direction
    train_input = unify_to_left_direction(train_input, is_output=False)

    train_output = unify_to_left_direction(
        train_output,
        is_output=True,
        direction_map=direction_map
    )

    print("\n" + "=" * 80)
    print("Test 1: Feature Creation")
    print("=" * 80)

    # Create features for first play
    sample_play = train_input[
        (train_input['game_id'] == train_input.iloc[0]['game_id']) &
        (train_input['play_id'] == train_input.iloc[0]['play_id'])
    ].copy()

    print(f"Sample play: {len(sample_play)} rows, {sample_play['nfl_id'].nunique()} players")

    # Create features
    sample_play_features = create_basic_features(sample_play)

    # Get feature columns
    feature_cols = get_feature_columns()
    print(f"\nTotal features: {len(feature_cols)}")
    print("Feature columns:")
    for i, col in enumerate(feature_cols, 1):
        print(f"  {i:2d}. {col}")

    # Display sample
    print("\nSample feature values (first 3 players):")
    print(sample_play_features[feature_cols].head(3))

    print("\n" + "=" * 80)
    print("Test 2: Displacement Label Creation")
    print("=" * 80)

    # Get a play from output
    game_id = train_output.iloc[0]['game_id']
    play_id = train_output.iloc[0]['play_id']

    output_play = train_output[
        (train_output['game_id'] == game_id) &
        (train_output['play_id'] == play_id)
    ]

    print(f"Output play: {len(output_play)} rows")
    print(f"  Frames: {output_play['frame_id'].nunique()}")
    print(f"  Players: {output_play['nfl_id'].nunique()}")

    # Extract last known positions
    play_info = extract_last_known_positions(train_input, game_id, play_id)
    print(f"  Last known positions: {len(play_info['last_x'])} players")

    # Get input play to extract player order
    input_play = train_input[
        (train_input['game_id'] == game_id) &
        (train_input['play_id'] == play_id)
    ]
    player_order = sorted(input_play['nfl_id'].unique())

    # Create displacement labels with player order from input
    dx, dy = create_displacement_labels(output_play, play_info, player_order=player_order)
    print(f"\nDisplacement labels shape: {dx.shape}")
    print(f"  dx range: [{dx.min():.2f}, {dx.max():.2f}]")
    print(f"  dy range: [{dy.min():.2f}, {dy.max():.2f}]")

    # Display sample displacements
    print("\nSample displacements (first 3 frames, first 3 players):")
    print("dx:")
    print(dx)
    print(dx.shape)
    print("dy:")
    print(dy)
    print(dy.shape)

    print("\n" + "=" * 80)
    print("Phase 3 testing complete!")
    print("=" * 80)
