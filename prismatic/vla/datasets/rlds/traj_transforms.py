"""
traj_transforms.py

Contains trajectory transforms used in the orca data pipeline. Trajectory transforms operate on a dictionary
that represents a single trajectory, meaning each tensor has the same leading dimension (the trajectory length).
"""

import logging
from typing import Dict

import tensorflow as tf


def chunk_act_obs(traj: Dict, window_size: int, future_action_window_size: int = 0) -> Dict:
    """
    Chunks actions and observations into the given window_size.

    "observation" keys are given a new axis (at index 1) of size `window_size` containing `window_size - 1`
    observations from the past and the current observation. "action" is given a new axis (at index 1) of size
    `window_size + future_action_window_size` containing `window_size - 1` actions from the past, the current
    action, and `future_action_window_size` actions from the future. "pad_mask" is added to "observation" and
    indicates whether an observation should be considered padding (i.e. if it had come from a timestep
    before the start of the trajectory).
    """
    traj_len = tf.shape(traj["action"])[0]
    action_dim = traj["action"].shape[-1]
    chunk_indices = tf.broadcast_to(tf.range(-window_size + 1, 1), [traj_len, window_size]) + tf.broadcast_to(
        tf.range(traj_len)[:, None], [traj_len, window_size]
    )

    action_chunk_indices = tf.broadcast_to(
        tf.range(-window_size + 1, 1 + future_action_window_size),
        [traj_len, window_size + future_action_window_size],
    ) + tf.broadcast_to(
        tf.range(traj_len)[:, None],
        [traj_len, window_size + future_action_window_size],
    )

    floored_chunk_indices = tf.maximum(chunk_indices, 0)

    if "timestep" in traj["task"]:
        goal_timestep = traj["task"]["timestep"]
    else:
        goal_timestep = tf.fill([traj_len], traj_len - 1)

    floored_action_chunk_indices = tf.minimum(tf.maximum(action_chunk_indices, 0), goal_timestep[:, None])

    traj["observation"] = tf.nest.map_structure(lambda x: tf.gather(x, floored_chunk_indices), traj["observation"])
    traj["action"] = tf.gather(traj["action"], floored_action_chunk_indices)

    # indicates whether an entire observation is padding
    traj["observation"]["pad_mask"] = chunk_indices >= 0

    # if no absolute_action_mask was provided, assume all actions are relative
    if "absolute_action_mask" not in traj and future_action_window_size > 0:
        logging.warning(
            "future_action_window_size > 0 but no absolute_action_mask was provided. "
            "Assuming all actions are relative for the purpose of making neutral actions."
        )
    absolute_action_mask = traj.get("absolute_action_mask", tf.zeros([traj_len, action_dim], dtype=tf.bool))
    neutral_actions = tf.where(
        absolute_action_mask[:, None, :],
        traj["action"],  # absolute actions are repeated (already done during chunking)
        tf.zeros_like(traj["action"]),  # relative actions are zeroed
    )

    # actions past the goal timestep become neutral
    action_past_goal = action_chunk_indices > goal_timestep[:, None]
    traj["action"] = tf.where(action_past_goal[:, :, None], neutral_actions, traj["action"])

    return traj


def sample_contiguous_segment(
    traj: Dict,
    segment_size: int,
    future_action_window_size: int = 0,
    sampling_strategy: str = "uniform",
) -> Dict:
    """Sample one fixed-length contiguous trajectory segment, padding only at its end."""
    if segment_size < 1:
        raise ValueError("segment_size must be at least 1")
    if future_action_window_size < 0:
        raise ValueError("future_action_window_size must be non-negative")
    if sampling_strategy not in {"uniform", "motion"}:
        raise ValueError(
            "sampling_strategy must be 'uniform' or 'motion', "
            f"got {sampling_strategy!r}"
        )

    traj_len = tf.shape(traj["action"])[0]
    tf.debugging.assert_positive(traj_len, "Cannot sample an empty trajectory")
    max_start = tf.maximum(traj_len - segment_size, 0)
    candidate_starts = tf.range(max_start + 1)
    if sampling_strategy == "motion":
        action_magnitudes = tf.reduce_mean(tf.abs(traj["action"]), axis=-1)
        logits = tf.math.log(tf.gather(action_magnitudes, candidate_starts) + 1e-6)
        start = tf.cast(tf.random.categorical(logits[None, :], 1)[0, 0], tf.int32)
    else:
        start = tf.random.uniform([], minval=0, maxval=max_start + 1, dtype=tf.int32)

    observation_indices = start + tf.range(segment_size)
    observation_valid = observation_indices < traj_len
    observation_indices = tf.minimum(observation_indices, traj_len - 1)
    traj["observation"] = tf.nest.map_structure(
        lambda value: tf.gather(value, observation_indices),
        traj["observation"],
    )
    traj["observation"]["sequence_mask"] = observation_valid

    action_indices = start + tf.range(segment_size + future_action_window_size)
    action_valid = action_indices < traj_len
    clipped_action_indices = tf.minimum(action_indices, traj_len - 1)
    if "timestep" in traj["task"]:
        goal_timestep = tf.gather(
            traj["task"]["timestep"], clipped_action_indices
        )
        action_valid &= action_indices <= goal_timestep

    actions = tf.gather(traj["action"], clipped_action_indices)
    if "absolute_action_mask" in traj:
        absolute_action_mask = tf.gather(
            traj["absolute_action_mask"], clipped_action_indices
        )
    else:
        absolute_action_mask = tf.zeros_like(actions, dtype=tf.bool)
    neutral_actions = tf.where(absolute_action_mask, actions, tf.zeros_like(actions))
    traj["action"] = tf.where(action_valid[:, None], actions, neutral_actions)
    traj["action_valid_mask"] = action_valid
    if "absolute_action_mask" in traj:
        traj["absolute_action_mask"] = absolute_action_mask

    traj["task"] = tf.nest.map_structure(
        lambda value: tf.gather(value, start),
        traj["task"],
    )
    return traj


def subsample(traj: Dict, subsample_length: int) -> Dict:
    """Subsamples trajectories to the given length."""
    traj_len = tf.shape(traj["action"])[0]
    if traj_len > subsample_length:
        indices = tf.random.shuffle(tf.range(traj_len))[:subsample_length]
        traj = tf.nest.map_structure(lambda x: tf.gather(x, indices), traj)

    return traj


def add_pad_mask_dict(traj: Dict) -> Dict:
    """
    Adds a dictionary indicating which elements of the observation/task should be treated as padding.
        =>> traj["observation"|"task"]["pad_mask_dict"] = {k: traj["observation"|"task"][k] is not padding}
    """
    traj_len = tf.shape(traj["action"])[0]

    for key in ["observation", "task"]:
        pad_mask_dict = {}
        for subkey in traj[key]:
            # Handles "language_instruction", "image_*", and "depth_*"
            if traj[key][subkey].dtype == tf.string:
                pad_mask_dict[subkey] = tf.strings.length(traj[key][subkey]) != 0

            # All other keys should not be treated as padding
            else:
                pad_mask_dict[subkey] = tf.ones([traj_len], dtype=tf.bool)

        traj[key]["pad_mask_dict"] = pad_mask_dict

    return traj
