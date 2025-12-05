"""
Coordinate System Processing for ST-Transformer
Phase 2: Azimuth coordinate system and velocity decomposition

CRITICAL: NFL uses Azimuth (North-up, Clockwise) coordinate system
- +y axis = 0° (upfield direction)
- Clockwise positive
- Velocity decomposition: vx = s * sin(θ), vy = s * cos(θ)
"""

import numpy as np
import pandas as pd
from typing import Tuple


def decompose_velocity_azimuth(df: pd.DataFrame) -> pd.DataFrame:
    """
    Decompose speed and direction into velocity components
    速度と進行方向を速度成分に分解する

    CRITICAL: Use Azimuth coordinate system
    - +y axis = 0° (North/upfield)
    - Clockwise positive
    - vx = speed * sin(dir)  # sin for x
    - vy = speed * cos(dir)  # cos for y

    Args:
        df: DataFrame with 's' (speed) and 'dir' (direction) columns

    Returns:
        DataFrame with added velocity_x, velocity_y columns
    """
    df = df.copy()

    # Convert degrees to radians
    theta_rad = np.deg2rad(df['dir'].fillna(0))

    # Decompose using Azimuth system
    # IMPORTANT: sin for x, cos for y (NOT the standard math convention!)
    df['velocity_x'] = df['s'] * np.sin(theta_rad)
    df['velocity_y'] = df['s'] * np.cos(theta_rad)

    return df


def decompose_acceleration_azimuth(df: pd.DataFrame) -> pd.DataFrame:
    """
    Decompose acceleration into x/y components
    （加速度を x/y 成分に分解する）

    Uses same Azimuth convention as velocity

    Args:
        df: DataFrame with 'a' (acceleration) and 'dir' (direction) columns

    Returns:
        DataFrame with added acceleration_x, acceleration_y columns
    """
    df = df.copy()

    # Use direction for acceleration decomposition
    theta_rad = np.deg2rad(df['dir'].fillna(0))

    df['acceleration_x'] = df['a'] * np.sin(theta_rad)
    df['acceleration_y'] = df['a'] * np.cos(theta_rad)

    return df


def compute_angle_to_target(x: float, y: float, target_x: float, target_y: float) -> float:
    """
    Compute angle from current position to target

    Returns angle in degrees (Azimuth system: 0=North, clockwise)

    Args:
        x, y: Current position
        target_x, target_y: Target position

    Returns:
        Angle in degrees [0, 360)
    """
    dx = target_x - x
    dy = target_y - y

    # atan2 returns angle in standard math convention (counterclockwise from +x)
    # Need to convert to Azimuth (clockwise from +y)
    angle_rad = np.arctan2(dx, dy)  # Note: dx, dy order (swapped for Azimuth)

    # Convert to degrees and normalize to [0, 360)
    angle_deg = np.rad2deg(angle_rad)
    if angle_deg < 0:
        angle_deg += 360.0

    return angle_deg


def wrap_angle_to_pm180(angle: float) -> float:
    """
    Wrap angle to (-180, 180] range

    Useful for computing angle differences

    Args:
        angle: Angle in degrees

    Returns:
        Angle wrapped to (-180, 180]
    """
    return ((angle + 180.0) % 360.0) - 180.0


def angle_difference(angle1: float, angle2: float) -> float:
    """
    Compute smallest angle difference (angle1 - angle2)

    Returns value in (-180, 180]

    Args:
        angle1, angle2: Angles in degrees

    Returns:
        Angle difference in degrees
    """
    diff = angle1 - angle2
    return wrap_angle_to_pm180(diff)


def verify_velocity_decomposition(speed: float, direction: float) -> Tuple[float, float]:
    """
    Verify velocity decomposition with detailed output

    Args:
        speed: Speed in yards/second
        direction: Direction in degrees (Azimuth)

    Returns:
        (velocity_x, velocity_y)
    """
    theta_rad = np.deg2rad(direction)
    vx = speed * np.sin(theta_rad)
    vy = speed * np.cos(theta_rad)

    # Verify reconstruction
    reconstructed_speed = np.sqrt(vx**2 + vy**2)
    reconstructed_dir = np.rad2deg(np.arctan2(vx, vy)) % 360

    print(f"Original: speed={speed:.2f}, dir={direction:.1f}°")
    print(f"Decomposed: vx={vx:.2f}, vy={vy:.2f}")
    print(f"Reconstructed: speed={reconstructed_speed:.2f}, dir={reconstructed_dir:.1f}°")
    print(f"Error: speed={abs(speed - reconstructed_speed):.6f}, dir={abs(direction - reconstructed_dir):.6f}°")

    return vx, vy


if __name__ == "__main__":
    print("=" * 80)
    print("Testing Phase 2: Coordinate System & Velocity Decomposition")
    print("=" * 80)

    # Test 1: Velocity decomposition for cardinal directions
    print("\n" + "=" * 80)
    print("Test 1: Cardinal Directions")
    print("=" * 80)

    test_cases = [
        (10.0, 0.0, "North (+y direction)"),
        (10.0, 90.0, "East (+x direction)"),
        (10.0, 180.0, "South (-y direction)"),
        (10.0, 270.0, "West (-x direction)"),
    ]

    for speed, direction, description in test_cases:
        print(f"\n{description}:")
        vx, vy = verify_velocity_decomposition(speed, direction)
        print(f"Expected: ", end="")
        if direction == 0.0:
            print("vx ≈ 0, vy ≈ 10")
        elif direction == 90.0:
            print("vx ≈ 10, vy ≈ 0")
        elif direction == 180.0:
            print("vx ≈ 0, vy ≈ -10")
        elif direction == 270.0:
            print("vx ≈ -10, vy ≈ 0")

    # Test 2: DataFrame processing
    print("\n" + "=" * 80)
    print("Test 2: DataFrame Processing")
    print("=" * 80)

    test_df = pd.DataFrame({
        'player_id': [1, 2, 3, 4],
        's': [10.0, 8.5, 12.3, 5.2],
        'dir': [0.0, 45.0, 135.0, 270.0],
        'a': [2.0, 1.5, 0.8, 0.3],
    })

    print("\nOriginal DataFrame:")
    print(test_df)

    # Decompose velocity
    test_df = decompose_velocity_azimuth(test_df)
    print("\nAfter velocity decomposition:")
    print(test_df[['player_id', 's', 'dir', 'velocity_x', 'velocity_y']])

    # Decompose acceleration
    test_df = decompose_acceleration_azimuth(test_df)
    print("\nAfter acceleration decomposition:")
    print(test_df[['player_id', 'a', 'dir', 'acceleration_x', 'acceleration_y']])

    # Test 3: Angle to target
    print("\n" + "=" * 80)
    print("Test 3: Angle to Target")
    print("=" * 80)

    current_pos = (50.0, 26.65)  # Center of field
    targets = [
        (50.0, 40.0, "Upfield (North)"),
        (70.0, 26.65, "Right (East)"),
        (50.0, 10.0, "Downfield (South)"),
        (30.0, 26.65, "Left (West)"),
    ]

    for target_x, target_y, description in targets:
        angle = compute_angle_to_target(current_pos[0], current_pos[1], target_x, target_y)
        print(f"{description}: angle = {angle:.1f}°")

    # Test 4: Angle difference
    print("\n" + "=" * 80)
    print("Test 4: Angle Difference")
    print("=" * 80)

    angle_pairs = [
        (10.0, 350.0, "Small positive difference"),
        (350.0, 10.0, "Small negative difference"),
        (180.0, 0.0, "180° difference"),
        (90.0, 270.0, "180° difference (reversed)"),
    ]

    for a1, a2, description in angle_pairs:
        diff = angle_difference(a1, a2)
        print(f"{description}: {a1:.0f}° - {a2:.0f}° = {diff:.1f}°")

    print("\n" + "=" * 80)
    print("Phase 2 testing complete!")
    print("=" * 80)
