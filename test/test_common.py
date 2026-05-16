import argparse
import csv
import sys
from pathlib import Path
from typing import Any

import numpy as np
from stable_baselines3 import PPO

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
	sys.path.insert(0, str(ROOT_DIR))

def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(
		description="Common test runner for locate-stage policy."
	)
	default_model_path = ROOT_DIR / "train_locate_001" / "model_final.zip"
	parser.add_argument(
		"--model-path",
		type=str,
		default=str(default_model_path),
		help="Path to SB3 PPO model zip. Default: <project_root>/train_locate_001/model_final.zip",
	)
	parser.add_argument("--episodes", type=int, default=10)
	parser.add_argument("--episode-steps", type=int, default=400)
	parser.add_argument("--seed", type=int, default=42)
	parser.add_argument(
		"--render",
		dest="render",
		action="store_true",
		default=True,
		help="Enable renderer (default: on).",
	)
	parser.add_argument(
		"--no-render",
		dest="render",
		action="store_false",
		help="Disable renderer.",
	)
	parser.add_argument("--deterministic", action="store_true")
	parser.add_argument(
		"--vision",
		dest="vision",
		action="store_true",
		default=False,
		help="Enable vision+state observation mode (Dict observation).",
	)
	parser.add_argument(
		"--csv-path",
		type=str,
		default="",
		help="Optional csv output path for episode summaries.",
	)
	parser.add_argument(
		"--reward-config",
		type=str,
		default=str(ROOT_DIR / "train" / "reward_config"),
		help="Path to reward config JSON file. Default: <project_root>/train/reward_config",
	)
	return parser.parse_args()


def _fmt_vec3(vec: Any) -> str:
	if vec is None:
		return "[nan,nan,nan]"
	arr = np.asarray(vec, dtype=np.float64).reshape(-1)
	if arr.size < 3:
		return "[nan,nan,nan]"
	return f"[{arr[0]:+.4f},{arr[1]:+.4f},{arr[2]:+.4f}]"


def run_test(args: argparse.Namespace) -> list[dict[str, Any]]:
	from train.main.train_OSC_POSE import V30LocateTrainingEnv, load_reward_config

	model_path = Path(args.model_path).expanduser().resolve()
	if not model_path.exists():
		raise FileNotFoundError(f"Model file does not exist: {model_path}")

	reward_config_path = Path(args.reward_config).expanduser().resolve()
	reward_cfg = load_reward_config(reward_config_path)

	env = V30LocateTrainingEnv(
		seed=args.seed,
		horizon=max(args.episode_steps, 50) + 50,
		max_episode_steps=args.episode_steps,
		render=bool(args.render),
		terminate_on_success=False,
		vision_enabled=bool(args.vision),
		reward_config=reward_cfg,
	)

	model = PPO.load(str(model_path))
	results: list[dict[str, Any]] = []

	try:
		for ep in range(1, int(args.episodes) + 1):
			obs, info = env.reset(seed=args.seed + ep)
			ep_return = 0.0
			final_info = dict(info) if isinstance(info, dict) else {}

			for _ in range(int(args.episode_steps)):
				action, _ = model.predict(obs, deterministic=bool(args.deterministic))
				obs, reward, terminated, truncated, step_info = env.step(action)
				ep_return += float(reward)
				if isinstance(step_info, dict):
					final_info = step_info
				if terminated or truncated:
					break

			row = {
				"episode": ep,
				"return": float(ep_return),
				"steps": int(final_info.get("step_count", args.episode_steps)),
				"success": bool(final_info.get("is_success", False)),
				"reward_reaching": float(final_info.get("reward_reaching", np.nan)),
				"dist_error": float(final_info.get("dist_error", np.nan)),
				"x_error": float(final_info.get("x_error", np.nan)),
				"y_error": float(final_info.get("y_error", np.nan)),
				"z_error": float(final_info.get("z_error", np.nan)),
				"z_to_target_error": float(final_info.get("z_to_target_error", np.nan)),
				"eef_pos": _fmt_vec3(final_info.get("eef_pos", None)),
				"target_pos": _fmt_vec3(final_info.get("target_pos", None)),
				"cube_pos": _fmt_vec3(final_info.get("cube_pos", None)),
			}
			results.append(row)

			print(
				"[TEST EP] "
				f"ep={row['episode']} "
				f"steps={row['steps']} "
				f"return={row['return']:.4f} "
				f"success={row['success']} "
				f"dist={row['dist_error']:.4f} "
				f"z_to_target={row['z_to_target_error']:.4f} "
				f"eef={row['eef_pos']} "
				f"target={row['target_pos']}"
			)
	finally:
		env.close()

	return results


def save_csv(rows: list[dict[str, Any]], csv_path: Path) -> None:
	if not rows:
		return
	csv_path.parent.mkdir(parents=True, exist_ok=True)
	with csv_path.open("w", newline="", encoding="utf-8") as f:
		writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
		writer.writeheader()
		writer.writerows(rows)


def main() -> None:
	args = parse_args()
	rows = run_test(args)

	success_rate = float(np.mean([float(r["success"]) for r in rows])) if rows else float("nan")
	mean_return = float(np.mean([r["return"] for r in rows])) if rows else float("nan")
	mean_steps = float(np.mean([r["steps"] for r in rows])) if rows else float("nan")
	mean_dist = float(np.mean([r["dist_error"] for r in rows])) if rows else float("nan")
	mean_z_target = float(np.mean([r["z_to_target_error"] for r in rows])) if rows else float("nan")

	print("[TEST SUMMARY]")
	print(f"model={Path(args.model_path).resolve()}")
	print(f"episodes={args.episodes} success_rate={success_rate:.3f}")
	print(f"mean_steps={mean_steps:.1f} mean_return={mean_return:.4f} mean_dist={mean_dist:.4f} mean_z_to_target={mean_z_target:.4f}")

	if args.csv_path:
		output = Path(args.csv_path).expanduser().resolve()
		save_csv(rows, output)
		print(f"csv_saved={output}")


if __name__ == "__main__":
	main()

