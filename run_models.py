import argparse
import time

import cv2
import numpy as np
from stable_baselines3 import PPO

from train.reward.staged_lift_reward import STAGE_NAMES
from train.runtime import make_train_env, resolve_model_load_path


DEFAULT_EPISODES = 3
DEFAULT_HORIZON = 600
DEFAULT_SLEEP = 0.01
TRAIN_CAMERA_WINDOW = "robot0_eye_in_hand"
TRAIN_CAMERA_DISPLAY_WIDTH = 600
TRAIN_CAMERA_DISPLAY_HEIGHT = 600


def parse_args():
    parser = argparse.ArgumentParser(description="Run short playback for the current PPO lift model.")
    parser.add_argument("--episodes", type=int, default=DEFAULT_EPISODES, help="Number of evaluation episodes.")
    parser.add_argument("--horizon", type=int, default=DEFAULT_HORIZON, help="Maximum steps per episode.")
    parser.add_argument("--sleep", type=float, default=DEFAULT_SLEEP, help="Sleep time between rendered steps.")
    parser.add_argument("--no-render", action="store_true", help="Disable on-screen rendering for faster evaluation.")
    return parser.parse_args()


def format_vec(values):
    if values is None:
        return "n/a"
    return "[" + ", ".join(f"{float(v):.4f}" for v in values) + "]"


def format_pad_centers(pad_centers):
    if pad_centers is None:
        return "L=n/a R=n/a"
    return f"L={format_vec(pad_centers.get('left_pad'))} R={format_vec(pad_centers.get('right_pad'))}"


def format_stage_steps(stage_steps):
    parts = []
    for stage_idx, stage_name in enumerate(STAGE_NAMES):
        parts.append(f"{stage_name}={int(stage_steps.get(stage_idx, 0))}")
    return " | ".join(parts)


def format_stage_rewards(stage_rewards):
    parts = []
    for stage_idx, stage_name in enumerate(STAGE_NAMES):
        parts.append(f"{stage_name}={float(stage_rewards.get(stage_idx, 0.0)):.3f}")
    return " | ".join(parts)


def format_stage_reaches(stage_reaches):
    parts = []
    for stage_idx, stage_name in enumerate(STAGE_NAMES):
        parts.append(f"{stage_name}={int(stage_reaches.get(stage_idx, 0))}")
    return " | ".join(parts)


def show_training_camera(obs):
    vision = obs.get("vision")
    if vision is None:
        return

    image = np.asarray(vision, dtype=np.float32)
    if image.ndim != 3:
        return

    image = np.transpose(image, (1, 2, 0))
    image = np.clip(image * 255.0, 0.0, 255.0).astype(np.uint8)
    image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    display_image = cv2.resize(
        image_bgr,
        (TRAIN_CAMERA_DISPLAY_WIDTH, TRAIN_CAMERA_DISPLAY_HEIGHT),
        interpolation=cv2.INTER_NEAREST,
    )
    cv2.namedWindow(TRAIN_CAMERA_WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(TRAIN_CAMERA_WINDOW, TRAIN_CAMERA_DISPLAY_WIDTH, TRAIN_CAMERA_DISPLAY_HEIGHT)
    cv2.imshow(TRAIN_CAMERA_WINDOW, display_image)
    cv2.waitKey(1)


def mean_stage_dict(dicts):
    if not dicts:
        return {idx: 0.0 for idx, _ in enumerate(STAGE_NAMES)}
    result = {idx: 0.0 for idx, _ in enumerate(STAGE_NAMES)}
    for item in dicts:
        for idx in result:
            result[idx] += float(item.get(idx, 0.0))
    count = float(len(dicts))
    for idx in result:
        result[idx] /= count
    return result


def main():
    args = parse_args()
    model_path = resolve_model_load_path()
    use_renderer = not args.no_render
    env = make_train_env(
        has_renderer=use_renderer,
        has_offscreen_renderer=True,
        horizon=args.horizon,
    )

    model = PPO.load(str(model_path))

    print(f"Loaded model: {model_path}")
    print(
        f"Evaluation config | episodes={args.episodes} | horizon={args.horizon} | render={use_renderer}"
    )

    episode_rewards = []
    episode_lengths = []
    episode_successes = []
    episode_stage_steps = []
    episode_stage_rewards = []
    stage_reaches = {idx: 0 for idx, _ in enumerate(STAGE_NAMES)}

    try:
        for episode_idx in range(args.episodes):
            obs, info = env.reset()
            episode_reward = 0.0
            stage_steps = {idx: 0 for idx, _ in enumerate(STAGE_NAMES)}
            stage_rewards = {idx: 0.0 for idx, _ in enumerate(STAGE_NAMES)}
            initial_cube_pos = info.get("episode_initial_cube_pos")
            initial_pad_centers = info.get("episode_initial_pad_centers")
            final_cube_pos = info.get("cube_pos")
            final_pad_centers = info.get("pad_centers")
            max_stage_reached = int(info.get("stage", 0))
            final_info = info

            for step_idx in range(args.horizon):
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                final_info = info
                if use_renderer:
                    env.render()
                show_training_camera(obs)

                episode_reward += float(reward)
                reward_stage = int(info.get("reward_stage", info.get("stage", 0)))
                current_stage = int(info.get("stage", reward_stage))
                stage_steps[reward_stage] += 1
                stage_rewards[reward_stage] += float(reward)
                max_stage_reached = max(max_stage_reached, current_stage, reward_stage)
                final_cube_pos = info.get("cube_pos")
                final_pad_centers = info.get("pad_centers")

                if terminated or truncated:
                    episode_len = step_idx + 1
                    success = bool(info.get("success", False))
                    episode_rewards.append(float(episode_reward))
                    episode_lengths.append(int(episode_len))
                    episode_successes.append(success)
                    episode_stage_steps.append(stage_steps)
                    episode_stage_rewards.append(stage_rewards)
                    for reached_stage in range(max_stage_reached + 1):
                        stage_reaches[reached_stage] += 1

                    print(
                        f"[episode-summary] episode={episode_idx} | "
                        f"start_cube={format_vec(initial_cube_pos)} | "
                        f"start_pads={format_pad_centers(initial_pad_centers)} | "
                        f"end_cube={format_vec(final_cube_pos)} | "
                        f"end_pads={format_pad_centers(final_pad_centers)}"
                    )
                    print(
                        f"[episode-stages] episode={episode_idx} | "
                        f"steps: {format_stage_steps(stage_steps)} | max_stage={STAGE_NAMES[max_stage_reached]}"
                    )
                    print(
                        f"[episode-rewards] episode={episode_idx} | "
                        f"rewards: {format_stage_rewards(stage_rewards)} | "
                        f"total={episode_reward:.3f} | terminated={terminated} | truncated={truncated} | success={success}"
                    )
                    print(
                        f"[episode-final-metrics] episode={episode_idx} | "
                        f"xy_err={float(final_info.get('xy_err', 0.0)):.4f} | "
                        f"z_err={float(final_info.get('z_err', 0.0)):.4f} | "
                        f"gap_err={float(final_info.get('gap_err', 0.0)):.4f} | "
                        f"lift_delta={float(final_info.get('lift_delta', 0.0)):.4f} | "
                        f"cube_contact={bool(final_info.get('cube_contact', False))} | "
                        f"grasp_valid={bool(final_info.get('grasp_valid', False))}"
                    )
                    break

                if use_renderer and args.sleep > 0.0:
                    time.sleep(args.sleep)

        mean_reward = sum(episode_rewards) / max(len(episode_rewards), 1)
        mean_length = sum(episode_lengths) / max(len(episode_lengths), 1)
        success_rate = sum(1 for success in episode_successes if success) / max(len(episode_successes), 1)
        mean_stage_steps = mean_stage_dict(episode_stage_steps)
        mean_stage_rewards = mean_stage_dict(episode_stage_rewards)

        print("[evaluation-summary]")
        print(
            f"episodes={len(episode_rewards)} | successes={sum(1 for success in episode_successes if success)} | success_rate={success_rate:.3f}"
        )
        print(f"mean_reward={mean_reward:.3f} | mean_length={mean_length:.1f}")
        print(f"stage_reaches: {format_stage_reaches(stage_reaches)}")
        print(f"mean_stage_steps: {format_stage_steps(mean_stage_steps)}")
        print(f"mean_stage_rewards: {format_stage_rewards(mean_stage_rewards)}")
    finally:
        env.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()