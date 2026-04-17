from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure

from train.network import get_policy_kwargs
from train.reward.staged_lift_reward import STAGE_NAMES
from train.runtime import (
    MODEL_STEM,
    TENSORBOARD_DIR,
    ensure_runtime_dirs,
    make_train_env,
)


class RolloutOverwriteCallback(BaseCallback):
    def __init__(self, save_stem, verbose=1):
        super().__init__(verbose=verbose)
        self.save_stem = str(save_stem)
        self.rollout_idx = 0
        self.stage_names = {idx: name for idx, name in enumerate(STAGE_NAMES)}
        self._reset_rollout_stats()

    def _reset_rollout_stats(self):
        self.rollout_step_count = 0
        self.current_episode_idx = 1
        self.completed_episode_count = 0
        self.current_episode = None

    def _new_stage_counter(self):
        return {stage_idx: 0 for stage_idx in self.stage_names}

    def _new_reward_counter(self):
        return {stage_idx: 0.0 for stage_idx in self.stage_names}

    def _copy_vec(self, values):
        if values is None:
            return None
        return [float(v) for v in values]

    def _copy_pad_centers(self, pad_centers):
        if not pad_centers:
            return {"left_pad": None, "right_pad": None}
        return {
            "left_pad": self._copy_vec(pad_centers.get("left_pad")),
            "right_pad": self._copy_vec(pad_centers.get("right_pad")),
        }

    def _format_vec(self, values):
        if values is None:
            return "n/a"
        return "[" + ", ".join(f"{float(v):.4f}" for v in values) + "]"

    def _format_pad_centers(self, pad_centers):
        if pad_centers is None:
            return "L=n/a R=n/a"
        left_pad = self._format_vec(pad_centers.get("left_pad"))
        right_pad = self._format_vec(pad_centers.get("right_pad"))
        return f"L={left_pad} R={right_pad}"

    def _format_stage_steps(self, stage_steps):
        parts = []
        for stage_idx in sorted(self.stage_names):
            parts.append(f"{self.stage_names[stage_idx]}={int(stage_steps.get(stage_idx, 0))}")
        return " | ".join(parts)

    def _format_stage_rewards(self, stage_rewards):
        parts = []
        for stage_idx in sorted(self.stage_names):
            parts.append(f"{self.stage_names[stage_idx]}={float(stage_rewards.get(stage_idx, 0.0)):.3f}")
        return " | ".join(parts)

    def _start_episode_from_info(self, info):
        self.current_episode = {
            "index": self.current_episode_idx,
            "initial_cube_pos": self._copy_vec(info.get("episode_initial_cube_pos")),
            "initial_pad_centers": self._copy_pad_centers(info.get("episode_initial_pad_centers")),
            "final_cube_pos": self._copy_vec(info.get("cube_pos")),
            "final_pad_centers": self._copy_pad_centers(info.get("pad_centers")),
            "stage_steps": self._new_stage_counter(),
            "stage_rewards": self._new_reward_counter(),
            "total_reward": 0.0,
        }

    def _print_episode_summary(self, episode, terminated, truncated, success):
        print(
            f"[episode-summary] rollout={self.rollout_idx + 1} | episode={episode['index']} | "
            f"start_cube={self._format_vec(episode['initial_cube_pos'])} | "
            f"start_pads={self._format_pad_centers(episode['initial_pad_centers'])} | "
            f"end_cube={self._format_vec(episode['final_cube_pos'])} | "
            f"end_pads={self._format_pad_centers(episode['final_pad_centers'])}"
        )
        print(
            f"[episode-stages] rollout={self.rollout_idx + 1} | episode={episode['index']} | "
            f"steps: {self._format_stage_steps(episode['stage_steps'])}"
        )
        print(
            f"[episode-rewards] rollout={self.rollout_idx + 1} | episode={episode['index']} | "
            f"rewards: {self._format_stage_rewards(episode['stage_rewards'])} | "
            f"total={episode['total_reward']:.3f} | terminated={bool(terminated)} | truncated={bool(truncated)} | success={bool(success)}"
        )

    def _on_rollout_start(self):
        self._reset_rollout_stats()
        if self.verbose:
            print(f"[rollout-start] rollout={self.rollout_idx + 1}")

    def _on_step(self):
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [])
        rewards = self.locals.get("rewards", [])

        for env_idx, info in enumerate(infos):
            if not info:
                continue

            if self.current_episode is None:
                self._start_episode_from_info(info)

            reward_stage = int(info.get("reward_stage", info.get("stage", 0)))
            reward_value = float(rewards[env_idx]) if env_idx < len(rewards) else 0.0

            self.rollout_step_count += 1
            self.current_episode["stage_steps"][reward_stage] += 1
            self.current_episode["stage_rewards"][reward_stage] += reward_value
            self.current_episode["total_reward"] += reward_value
            self.current_episode["final_cube_pos"] = self._copy_vec(info.get("cube_pos"))
            self.current_episode["final_pad_centers"] = self._copy_pad_centers(info.get("pad_centers"))

            if env_idx < len(dones) and bool(dones[env_idx]):
                self._print_episode_summary(
                    episode=self.current_episode,
                    terminated=info.get("success", False),
                    truncated=info.get("TimeLimit.truncated", False),
                    success=info.get("success", False),
                )
                self.completed_episode_count += 1
                self.current_episode_idx += 1
                self.current_episode = None

        return True

    def _on_rollout_end(self):
        self.rollout_idx += 1
        self.model.save(self.save_stem)

        if self.verbose:
            print(
                f"[rollout-save] rollout={self.rollout_idx} | checkpoint={self.save_stem}.zip | completed_episodes={self.completed_episode_count} | rollout_steps={self.rollout_step_count}"
            )


def main():
    ensure_runtime_dirs()

    env = make_train_env()
    tb_run_dir = TENSORBOARD_DIR / "ppo_multimodal_lift"
    tb_run_dir.mkdir(parents=True, exist_ok=True)

    policy_kwargs = get_policy_kwargs()

    model = PPO(
        policy="MultiInputPolicy",
        env=env,
        learning_rate=3e-4,
        n_steps=4096,
        batch_size=256,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.0,
        vf_coef=0.5,
        max_grad_norm=0.5,
        policy_kwargs=policy_kwargs,
        verbose=1,
        tensorboard_log=None,
    )

    model.set_logger(
        configure(
            folder=str(tb_run_dir),
            format_strings=["stdout", "tensorboard"],
        )
    )

    rollout_save_callback = RolloutOverwriteCallback(save_stem=MODEL_STEM)

    model.learn(
        total_timesteps=200_000,
        callback=rollout_save_callback,
        progress_bar=True,
    )

    env.close()


if __name__ == "__main__":
    main()