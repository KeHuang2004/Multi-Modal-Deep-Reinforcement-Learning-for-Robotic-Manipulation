import argparse
import csv
import sys
from pathlib import Path
from typing import Any

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Parallel large-scale evaluator for v30 locate policy.")
    parser.add_argument("--model-path", type=str, required=True, help="Path to SB3 PPO model zip.")
    parser.add_argument("--episodes", type=int, default=3000, help="Total episodes to evaluate.")
    parser.add_argument("--episode-steps", type=int, default=400, help="Max steps per episode.")
    parser.add_argument("--num-envs", type=int, default=8, help="Parallel env workers.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument(
        "--vision",
        dest="vision",
        action="store_true",
        default=False,
        help="Enable vision+state observation mode (Dict observation).",
    )
    parser.add_argument(
        "--reward-config",
        type=str,
        default=str(ROOT_DIR / "train" / "reward_config"),
        help="Path to reward config JSON file.",
    )
    parser.add_argument("--csv-path", type=str, default="", help="Optional CSV output path.")
    parser.add_argument(
        "--start-method",
        type=str,
        default="spawn",
        choices=["spawn", "forkserver", "fork"],
        help="SubprocVecEnv multiprocessing start method.",
    )
    return parser.parse_args()


def _as_vec3(value: Any) -> np.ndarray:
    if value is None:
        return np.array([np.nan, np.nan, np.nan], dtype=np.float64)
    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    if arr.size < 3:
        return np.array([np.nan, np.nan, np.nan], dtype=np.float64)
    return arr[:3].copy()


def _q(arr: np.ndarray, p: float) -> float:
    valid = arr[np.isfinite(arr)]
    if valid.size == 0:
        return float("nan")
    return float(np.quantile(valid, p))


def _mean(arr: np.ndarray) -> float:
    valid = arr[np.isfinite(arr)]
    if valid.size == 0:
        return float("nan")
    return float(np.mean(valid))


def run_eval(args: argparse.Namespace) -> list[dict[str, Any]]:
    from train.main.train_OSC_POSE import V30LocateTrainingEnv, load_reward_config

    model_path = Path(args.model_path).expanduser().resolve()
    if not model_path.exists():
        raise FileNotFoundError(f"Model file does not exist: {model_path}")

    reward_cfg = load_reward_config(Path(args.reward_config).expanduser().resolve())

    env_kwargs = {
        "horizon": max(int(args.episode_steps), 50) + 50,
        "max_episode_steps": int(args.episode_steps),
        "render": False,
        "terminate_on_success": False,
        "vision_enabled": bool(args.vision),
        "reward_config": reward_cfg,
    }
    req_envs = int(args.num_envs)
    cur_envs = req_envs
    vec_env = None
    last_err: Exception | None = None
    while cur_envs >= 1:
        try:
            vec_env = make_vec_env(
                V30LocateTrainingEnv,
                n_envs=cur_envs,
                seed=int(args.seed),
                vec_env_cls=SubprocVecEnv,
                vec_env_kwargs={"start_method": str(args.start_method)},
                env_kwargs=env_kwargs,
            )
            if cur_envs != req_envs:
                print(f"[WARN] requested num_envs={req_envs}, fallback to num_envs={cur_envs}")
            break
        except Exception as e:
            last_err = e
            msg = str(e).lower()
            is_mem_err = ("could not allocate memory" in msg) or ("broken pipe" in msg) or ("eoferror" in msg)
            if not is_mem_err or cur_envs == 1:
                raise
            next_envs = max(1, cur_envs // 2)
            print(f"[WARN] make_vec_env failed at num_envs={cur_envs}: {e}")
            print(f"[WARN] retry with num_envs={next_envs}")
            cur_envs = next_envs

    if vec_env is None:
        if last_err is not None:
            raise last_err
        raise RuntimeError("Failed to create vec env for unknown reason.")

    model = PPO.load(str(model_path))
    obs = vec_env.reset()

    n_envs = int(vec_env.num_envs)
    ep_returns = np.zeros(n_envs, dtype=np.float64)
    ep_steps = np.zeros(n_envs, dtype=np.int64)
    done_count = 0
    rows: list[dict[str, Any]] = []

    try:
        while done_count < int(args.episodes):
            actions, _ = model.predict(obs, deterministic=bool(args.deterministic))
            obs, rewards, dones, infos = vec_env.step(actions)
            ep_returns += np.asarray(rewards, dtype=np.float64)
            ep_steps += 1

            for i in range(n_envs):
                if not bool(dones[i]):
                    continue
                if done_count >= int(args.episodes):
                    break

                info = infos[i] if isinstance(infos[i], dict) else {}
                eef_pos = _as_vec3(info.get("eef_pos"))
                target_pos = _as_vec3(info.get("target_pos"))
                cube_pos = _as_vec3(info.get("cube_pos"))

                done_count += 1
                row = {
                    "obs_mode": "vision" if bool(args.vision) else "states_only",
                    "episode": int(done_count),
                    "env_idx": int(i),
                    "steps": int(info.get("step_count", ep_steps[i])),
                    "return": float(ep_returns[i]),
                    "success": bool(info.get("is_success", False)),
                    "stage": str(info.get("pipeline_stage_name", "unknown")),
                    "reward_reaching": float(info.get("reward_reaching", np.nan)),
                    "reward_grasping": float(info.get("reward_grasping", np.nan)),
                    "reward_lifting": float(info.get("reward_lifting", np.nan)),
                    "total_reward": float(info.get("total_reward", np.nan)),
                    "x_error": float(info.get("x_error", np.nan)),
                    "y_error": float(info.get("y_error", np.nan)),
                    "z_error": float(info.get("z_error", np.nan)),
                    "dist_error": float(info.get("dist_error", np.nan)),
                    "eef_x": float(eef_pos[0]),
                    "eef_y": float(eef_pos[1]),
                    "eef_z": float(eef_pos[2]),
                    "target_x": float(target_pos[0]),
                    "target_y": float(target_pos[1]),
                    "target_z": float(target_pos[2]),
                    "cube_x": float(cube_pos[0]),
                    "cube_y": float(cube_pos[1]),
                    "cube_z": float(cube_pos[2]),
                }
                rows.append(row)

                if done_count % 100 == 0 or done_count == int(args.episodes):
                    print(
                        f"[PROGRESS] done={done_count}/{args.episodes} "
                        f"last: success={row['success']} steps={row['steps']} "
                        f"ret={row['return']:.3f} stage={row['stage']} "
                        f"eef_z={row['eef_z']:.4f}"
                    )

                ep_returns[i] = 0.0
                ep_steps[i] = 0
    finally:
        vec_env.close()

    return rows


def save_csv(rows: list[dict[str, Any]], csv_path: Path) -> None:
    if not rows:
        return
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def print_summary(rows: list[dict[str, Any]], model_path: Path, args: argparse.Namespace) -> None:
    if not rows:
        print("[SUMMARY] no rows")
        return

    ret = np.asarray([r["return"] for r in rows], dtype=np.float64)
    steps = np.asarray([r["steps"] for r in rows], dtype=np.float64)
    succ = np.asarray([1.0 if r["success"] else 0.0 for r in rows], dtype=np.float64)
    eef_z = np.asarray([r["eef_z"] for r in rows], dtype=np.float64)
    dist = np.asarray([r["dist_error"] for r in rows], dtype=np.float64)
    xerr = np.asarray([r["x_error"] for r in rows], dtype=np.float64)
    yerr = np.asarray([r["y_error"] for r in rows], dtype=np.float64)

    stage_count: dict[str, int] = {}
    for r in rows:
        s = str(r["stage"])
        stage_count[s] = stage_count.get(s, 0) + 1

    print("[TEST 3000 SUMMARY]")
    print(f"model={model_path}")
    print(f"obs_mode={'vision' if bool(args.vision) else 'states_only'}")
    print(f"episodes={len(rows)} num_envs={args.num_envs} episode_steps={args.episode_steps}")
    print(f"success_rate={_mean(succ):.4f} success_count={int(np.sum(succ))}")
    print(
        f"return: mean={_mean(ret):.4f} p50={_q(ret, 0.5):.4f} "
        f"p90={_q(ret, 0.9):.4f} p99={_q(ret, 0.99):.4f}"
    )
    print(
        f"steps:  mean={_mean(steps):.2f} p50={_q(steps, 0.5):.2f} "
        f"p90={_q(steps, 0.9):.2f} p99={_q(steps, 0.99):.2f}"
    )
    print(
        f"eef_z: mean={_mean(eef_z):.4f} p50={_q(eef_z, 0.5):.4f} "
        f"p10={_q(eef_z, 0.1):.4f} p90={_q(eef_z, 0.9):.4f}"
    )
    print(
        f"errors: dist_mean={_mean(dist):.4f} x_mean={_mean(xerr):.4f} y_mean={_mean(yerr):.4f}"
    )
    print("stage_counts=" + ", ".join(f"{k}:{v}" for k, v in sorted(stage_count.items())))


def main() -> None:
    args = parse_args()
    model_path = Path(args.model_path).expanduser().resolve()
    rows = run_eval(args)
    print_summary(rows, model_path, args)

    if args.csv_path:
        out = Path(args.csv_path).expanduser().resolve()
        save_csv(rows, out)
        print(f"csv_saved={out}")


if __name__ == "__main__":
    main()
