import argparse
import sys
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from train.main.train_OSC_POSE import V30LocateTrainingEnv, load_reward_config


DEFAULT_SINGLE_MODEL = ROOT_DIR / "models" / "fianl models" / "train_single_states" / "train_single_states.zip"
DEFAULT_VISION_MODEL = ROOT_DIR / "models" / "fianl models" / "train_vision_states" / "train_vision_states.zip"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run v30 trained model with rendering.")
    parser.add_argument("-vision", "--vision", action="store_true", default=False)
    parser.add_argument("--model-path", type=str, default="", help="Optional override model path.")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--episode-steps", type=int, default=400)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--reward-config",
        type=str,
        default=str(ROOT_DIR / "train" / "reward_config"),
        help="Path to reward config JSON file.",
    )
    parser.add_argument("--deterministic", action="store_true", default=False)
    return parser.parse_args()


def _resolve_model_path(args: argparse.Namespace) -> Path:
    if args.model_path:
        return Path(args.model_path).expanduser().resolve()
    return (DEFAULT_VISION_MODEL if args.vision else DEFAULT_SINGLE_MODEL).resolve()


def _render_drgb_eye_in_hand(env: V30LocateTrainingEnv) -> None:
    import cv2

    rgb, depth = env.base_env.sim.render(
        camera_name="robot0_eye_in_hand",
        width=128,
        height=128,
        depth=True,
    )

    rgb = np.asarray(rgb, dtype=np.uint8)
    depth = np.asarray(depth, dtype=np.float32)

    depth = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
    d_min = float(np.min(depth))
    d_max = float(np.max(depth))
    if d_max > d_min:
        depth_norm = (depth - d_min) / (d_max - d_min)
    else:
        depth_norm = np.zeros_like(depth, dtype=np.float32)

    depth_u8 = np.clip(depth_norm * 255.0, 0, 255).astype(np.uint8)
    depth_bgr = cv2.cvtColor(depth_u8, cv2.COLOR_GRAY2BGR)
    rgb_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    drgb = np.concatenate([depth_bgr, rgb_bgr], axis=1)
    cv2.imshow("v30 robot0_eye_in_hand DRGB (D|RGB, 128x128)", drgb)
    cv2.waitKey(1)


def main() -> None:
    args = parse_args()
    model_path = _resolve_model_path(args)
    if not model_path.exists():
        raise FileNotFoundError(f"Model file does not exist: {model_path}")

    reward_cfg = load_reward_config(Path(args.reward_config).expanduser().resolve())

    env = V30LocateTrainingEnv(
        seed=int(args.seed),
        horizon=max(int(args.episode_steps), 50) + 50,
        max_episode_steps=int(args.episode_steps),
        render=True,
        terminate_on_success=False,
        vision_enabled=bool(args.vision),
        reward_config=reward_cfg,
    )

    model = PPO.load(str(model_path))

    print(f"[RUN] model={model_path}")
    print(f"[RUN] obs_mode={'vision' if args.vision else 'states_only'}")

    cv2_module = None
    if args.vision:
        try:
            import cv2 as cv2_module
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "Vision mode requires OpenCV (`cv2`). Install it with: pip install opencv-python"
            ) from exc

    try:
        for ep in range(1, int(args.episodes) + 1):
            obs, _ = env.reset()
            ep_return = 0.0
            done = False
            steps = 0

            while not done and steps < int(args.episode_steps):
                action, _ = model.predict(obs, deterministic=bool(args.deterministic))
                obs, reward, terminated, truncated, info = env.step(action)
                env.render()

                if args.vision:
                    _render_drgb_eye_in_hand(env)

                ep_return += float(reward)
                steps += 1
                done = bool(terminated or truncated)

            print(
                f"[EP {ep:03d}] steps={steps} return={ep_return:.3f} "
                f"success={bool(info.get('is_success', False))} "
                f"stage={info.get('pipeline_stage_name', 'unknown')}"
            )
    finally:
        env.close()
        if cv2_module is not None:
            cv2_module.destroyAllWindows()


if __name__ == "__main__":
    main()
