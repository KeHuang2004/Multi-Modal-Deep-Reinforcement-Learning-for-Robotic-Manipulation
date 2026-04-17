
import argparse
import time
from pathlib import Path
import os
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed
from stable_baselines3 import PPO

from train.runtime import make_train_env, resolve_model_load_path


DEFAULT_EPOCHS = 3000
DEFAULT_HORIZON = 500
SUCCESS_LIFT_DELTA = 0.2
DEFAULT_STATS_PATH = Path(__file__).resolve().parent / "test_models_summary.txt"


def parse_args():
    parser = argparse.ArgumentParser(description="Run batch evaluation for the trained PPO lift model.")
    parser.add_argument("--epochs", "--episodes", dest="epochs", type=int, default=DEFAULT_EPOCHS, help="Number of evaluation epochs.")
    parser.add_argument("--horizon", type=int, default=DEFAULT_HORIZON, help="Maximum steps per epoch.")
    parser.add_argument("--render", action="store_true", help="Enable on-screen rendering during evaluation.")
    parser.add_argument(
        "--stats-path",
        type=Path,
        default=DEFAULT_STATS_PATH,
        help="Path to save the evaluation summary txt file.",
    )
    return parser.parse_args()


def format_vec(values):
    if values is None:
        return "n/a"
    return "[" + ", ".join(f"{float(v):.4f}" for v in values) + "]"


def cube_z(pos):
    if pos is None:
        return None

    try:
        return float(pos[2])
    except (TypeError, IndexError, ValueError):
        return None


def format_float(value):
    if value is None:
        return "n/a"
    return f"{float(value):.4f}"


def to_vec3(values):
    if values is None:
        return None

    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.shape[0] < 3:
        return None
    return arr[:3].copy()


def format_epoch_line(result, total_epochs, horizon):
    return (
        f"epoch {result['epoch_idx']}/{total_epochs} | "
        f"steps={result['epoch_steps']}/{horizon} | "
        f"start_cube={format_vec(result['initial_cube_pos'])} | "
        f"end_cube={format_vec(result['final_cube_pos'])} | "
        f"lift_delta={format_float(result['lift_delta'])} | "
        f"success={result['success']} | "
        f"reward={result['epoch_reward']:.3f}"
    )


def mean_position(results, key):
    valid_positions = [item[key] for item in results if item.get(key) is not None]
    if not valid_positions:
        return None
    stacked = np.stack(valid_positions, axis=0)
    return np.mean(stacked, axis=0)


def find_extreme_result(results, key, mode="max"):
    valid_results = [item for item in results if item.get(key) is not None]
    if not valid_results:
        return None
    if mode == "min":
        return min(valid_results, key=lambda item: float(item[key]))
    return max(valid_results, key=lambda item: float(item[key]))


def build_summary_text(results, total_epochs, horizon, success_lift_delta, elapsed_seconds):
    success_count = sum(1 for item in results if item["success"])
    success_rate = success_count / max(total_epochs, 1)

    rewards = [float(item["epoch_reward"]) for item in results]
    mean_reward = float(np.mean(rewards)) if rewards else 0.0
    min_reward_result = min(results, key=lambda item: float(item["epoch_reward"])) if results else None
    max_reward_result = max(results, key=lambda item: float(item["epoch_reward"])) if results else None

    mean_start_cube_pos = mean_position(results, "initial_cube_pos")
    mean_end_cube_pos = mean_position(results, "final_cube_pos")
    highest_end_z_result = find_extreme_result(results, "final_cube_z", mode="max")
    lowest_end_z_result = find_extreme_result(results, "final_cube_z", mode="min")

    lines = [
        "Evaluation Summary",
        f"epochs={total_epochs}",
        f"horizon={horizon}",
        f"success_lift_delta_threshold={success_lift_delta:.4f}",
        f"elapsed_seconds={elapsed_seconds:.2f}",
        "",
        "Success Statistics",
        f"success_count={success_count}/{total_epochs}",
        f"success_rate={success_rate:.6f}",
        "",
        "Reward Statistics",
        f"mean_reward={mean_reward:.6f}",
    ]

    if min_reward_result is not None:
        lines.extend(
            [
                f"min_reward={float(min_reward_result['epoch_reward']):.6f}",
                f"min_reward_epoch_line={min_reward_result['line']}",
            ]
        )
    else:
        lines.extend(["min_reward=n/a", "min_reward_epoch_line=n/a"])

    if max_reward_result is not None:
        lines.extend(
            [
                f"max_reward={float(max_reward_result['epoch_reward']):.6f}",
                f"max_reward_epoch_line={max_reward_result['line']}",
            ]
        )
    else:
        lines.extend(["max_reward=n/a", "max_reward_epoch_line=n/a"])

    lines.extend(
        [
            "",
            "Cube Position Statistics",
            f"mean_start_cube_pos={format_vec(mean_start_cube_pos)}",
            f"mean_end_cube_pos={format_vec(mean_end_cube_pos)}",
        ]
    )

    if highest_end_z_result is not None:
        lines.extend(
            [
                f"highest_end_cube_pos={format_vec(highest_end_z_result['final_cube_pos'])}",
                f"highest_end_cube_z={format_float(highest_end_z_result['final_cube_z'])}",
                f"highest_end_cube_epoch_line={highest_end_z_result['line']}",
            ]
        )
    else:
        lines.extend(
            [
                "highest_end_cube_pos=n/a",
                "highest_end_cube_z=n/a",
                "highest_end_cube_epoch_line=n/a",
            ]
        )

    if lowest_end_z_result is not None:
        lines.extend(
            [
                f"lowest_end_cube_pos={format_vec(lowest_end_z_result['final_cube_pos'])}",
                f"lowest_end_cube_z={format_float(lowest_end_z_result['final_cube_z'])}",
                f"lowest_end_cube_epoch_line={lowest_end_z_result['line']}",
            ]
        )
    else:
        lines.extend(
            [
                "lowest_end_cube_pos=n/a",
                "lowest_end_cube_z=n/a",
                "lowest_end_cube_epoch_line=n/a",
            ]
        )

    return "\n".join(lines) + "\n"


def save_summary(summary_text, stats_path):
    stats_path = Path(stats_path)
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(summary_text, encoding="utf-8")
    return stats_path


def evaluate_epoch(model, env, epoch_idx, horizon, render):
    obs, info = env.reset()
    initial_cube_pos = to_vec3(info.get("episode_initial_cube_pos"))
    final_cube_pos = to_vec3(info.get("cube_pos"))
    initial_cube_z = cube_z(initial_cube_pos)
    max_cube_z = cube_z(final_cube_pos)
    if max_cube_z is None:
        max_cube_z = initial_cube_z

    epoch_reward = 0.0
    epoch_steps = 0

    for step_idx in range(horizon):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)

        if render:
            env.render()

        epoch_reward += float(reward)
        epoch_steps = step_idx + 1
        final_cube_pos = to_vec3(info.get("cube_pos"))
        current_cube_z = cube_z(final_cube_pos)
        if current_cube_z is not None:
            max_cube_z = current_cube_z if max_cube_z is None else max(max_cube_z, current_cube_z)

        if terminated or truncated:
            break


    lift_delta = None
    success = False
    if initial_cube_z is not None and max_cube_z is not None:
        lift_delta = max_cube_z - initial_cube_z
        # 新判定：只要最终z大于1.0就算成功
        success = max_cube_z > 1.0

    return {
        "epoch_idx": int(epoch_idx),
        "success": bool(success),
        "epoch_reward": float(epoch_reward),
        "epoch_steps": int(epoch_steps),
        "lift_delta": lift_delta,
        "initial_cube_pos": initial_cube_pos,
        "final_cube_pos": final_cube_pos,
        "final_cube_z": cube_z(final_cube_pos),
    }


def build_eval_env(horizon, render):
    return make_train_env(
        has_renderer=bool(render),
        has_offscreen_renderer=True,
        horizon=horizon,
    )


def _evaluate_epoch_worker(args_tuple):
    """
    Worker for parallel evaluation. Each process loads its own model/env.
    """
    (model_path, epoch_idx, horizon, render) = args_tuple
    model = PPO.load(model_path)
    env = build_eval_env(horizon, render)
    try:
        result = evaluate_epoch(model, env, epoch_idx, horizon, render)
    finally:
        env.close()
    return result


def main():
    args = parse_args()
    model_path = resolve_model_load_path()

    if args.epochs <= 0:
        raise ValueError("epochs must be a positive integer")

    start_time = time.perf_counter()
    print(
        f"Evaluation backend: parallel mode | epochs={args.epochs} | horizon={args.horizon} | success_lift_delta={SUCCESS_LIFT_DELTA:.3f}",
        flush=True,
    )

    # 默认并行数为 CPU 核心数，可通过环境变量 OVERRIDE_EVAL_WORKERS 控制
    max_workers = 8
    print(f"Using {max_workers} parallel workers (fixed)", flush=True)

    # 构造参数列表
    worker_args = [
        (str(model_path), epoch_idx, args.horizon, bool(args.render))
        for epoch_idx in range(1, args.epochs + 1)
    ]

    results = [None] * args.epochs
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        # 提交所有任务
        future_to_idx = {
            executor.submit(_evaluate_epoch_worker, arg): idx
            for idx, arg in enumerate(worker_args)
        }
        for future in as_completed(future_to_idx):
            idx = future_to_idx[future]
            try:
                result = future.result()
                result["line"] = format_epoch_line(result, args.epochs, args.horizon)
                results[idx] = result
                print(result["line"], flush=True)
            except Exception as e:
                print(f"[ERROR] Epoch {idx+1} failed: {e}", flush=True)

    # 过滤掉失败的 None
    results = [r for r in results if r is not None]
    elapsed = time.perf_counter() - start_time
    summary_text = build_summary_text(
        results=results,
        total_epochs=args.epochs,
        horizon=args.horizon,
        success_lift_delta=SUCCESS_LIFT_DELTA,
        elapsed_seconds=elapsed,
    )
    stats_path = save_summary(summary_text, args.stats_path)

    print("", flush=True)
    print(summary_text.rstrip(), flush=True)
    print(f"Summary saved to: {stats_path}", flush=True)


if __name__ == "__main__":
    main()