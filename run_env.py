import argparse
import time
import tkinter as tk
from tkinter import messagebox, ttk

import cv2
import numpy as np
from robosuite.controllers import load_composite_controller_config

from env import CubeObject, PandaRobotObject, ResetEnvironment, TableObject


def build_osc_pose_controller_config():
    controller_config = load_composite_controller_config(controller="BASIC")
    right = controller_config["body_parts"]["right"]

    # Keep only the Panda right-arm controller config to avoid unrelated part warnings.
    controller_config["body_parts"] = {"right": right}

    right["type"] = "OSC_POSE"
    right["input_max"] = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    right["input_min"] = [-1.0, -1.0, -1.0, -1.0, -1.0, -1.0]
    right["output_max"] = [0.01, 0.01, 0.01, 0.01, 0.01, 0.01]
    right["output_min"] = [-0.01, -0.01, -0.01, -0.01, -0.01, -0.01]
    right["input_type"] = "delta"
    right["input_ref_frame"] = "base"
    right["impedance_mode"] = "fixed"

    return controller_config


def make_env(
    has_renderer: bool = True,
    has_offscreen_renderer: bool = False,
    horizon: int = 1000,
    seed: int | None = None,
    render_camera: str = "robot0_eye_in_hand",
):
    return ResetEnvironment(
        robot_obj=PandaRobotObject(),
        table_obj=TableObject(
            length=0.8,
            width=1.0,
            thickness=0.05,
            tabletop_center_world=(0.0, 0.0, 0.9),
        ),
        cube_obj=CubeObject(
            size=0.04,
            x_random_range=0.15,
            y_random_range=0.25,
            rgba=(1.0, 0.0, 0.0, 1.0),
            name="cube",
        ),
        controller_configs=build_osc_pose_controller_config(),
        has_renderer=has_renderer,
        has_offscreen_renderer=has_offscreen_renderer,
        use_camera_obs=False,
        use_object_obs=True,
        render_camera=render_camera,
        control_freq=20,
        horizon=horizon,
        ignore_done=True,
        seed=seed,
    )


def format_vec(vec):
    if vec is None:
        return "None"
    vec = np.asarray(vec, dtype=np.float64)
    return "[" + ", ".join(f"{v:+.4f}" for v in vec) + "]"


def print_debug(prefix, env):
    debug = env.get_debug_info()
    print(
        f"{prefix} "
        f"cube={format_vec(debug['cube_pos'])} "
        f"cube_offset={format_vec(debug['cube_xy_offset'])} "
        f"cube_xy_in_range={debug['cube_xy_in_range']} | "
        f"eef={format_vec(debug['eef_pos'])} "
        f"target={format_vec(debug['eef_target_pos'])} "
        f"pos_err={debug['eef_pos_error']:.6f} | "
        f"R[:,2]={format_vec(debug['gripper_local_z_world'])} "
        f"pad_xy={format_vec(debug['gripper_pad_line_xy_unit'])} "
        f"down={debug['gripper_is_down']} "
        f"angle={debug['gripper_down_angle_deg']:.3f} deg | "
        f"reset_success={debug['reset_success']}"
    )


class V30EnvControlApp:
    def __init__(self, root, seed: int, render_camera: str):
        self.root = root
        self.root.title("v30 Panda OSC_POSE Control")

        self.env = make_env(
            has_renderer=True,
            has_offscreen_renderer=True,
            horizon=100000,
            seed=seed,
            render_camera=render_camera,
        )
        self.env.reset()

        self.running = True
        self.translation_scale = 0.05
        self.position_tolerance = 0.003
        self.target_pos = self.env.get_eef_pos().copy()

        # robosuite Panda gripper convention in this setup:
        # -1.0 opens, +1.0 closes.
        self.gripper_cmd = -1.0

        self._build_ui()
        self.update_display()
        self.root.after(50, self.simulation_step)

    def _render_dual_views(self):
        eye_rgb = self.env.sim.render(
            camera_name="robot0_eye_in_hand",
            width=128,
            height=128,
            depth=False,
        )
        eye_bgr = cv2.cvtColor(np.asarray(eye_rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)
        cv2.imshow("v30 eye_in_hand (128x128)", eye_bgr)
        cv2.waitKey(1)

    def _build_ui(self):
        frame = ttk.Frame(self.root, padding=12)
        frame.grid(row=0, column=0, sticky="nsew")

        self.eef_var = tk.StringVar(value="eef = ?")
        self.cube_var = tk.StringVar(value="cube = ?")
        self.down_var = tk.StringVar(value="orientation = ?")
        self.pad_var = tk.StringVar(value="pad line = ?")
        self.status_var = tk.StringVar(value="ready")

        ttk.Label(frame, text="Current EEF").grid(row=0, column=0, columnspan=3, sticky="w")
        ttk.Label(frame, textvariable=self.eef_var).grid(row=1, column=0, columnspan=3, sticky="w")

        ttk.Label(frame, text="Cube").grid(row=2, column=0, columnspan=3, sticky="w", pady=(10, 0))
        ttk.Label(frame, textvariable=self.cube_var).grid(row=3, column=0, columnspan=3, sticky="w")

        ttk.Label(frame, text="Reset Orientation").grid(row=4, column=0, columnspan=3, sticky="w", pady=(10, 0))
        ttk.Label(frame, textvariable=self.down_var).grid(row=5, column=0, columnspan=3, sticky="w")
        ttk.Label(frame, textvariable=self.pad_var).grid(row=6, column=0, columnspan=3, sticky="w")

        ttk.Label(frame, text="Target EEF Position").grid(row=7, column=0, columnspan=3, sticky="w", pady=(12, 0))
        ttk.Label(frame, text="x").grid(row=8, column=0, sticky="w")
        ttk.Label(frame, text="y").grid(row=8, column=1, sticky="w")
        ttk.Label(frame, text="z").grid(row=8, column=2, sticky="w")

        self.x_entry = ttk.Entry(frame, width=12)
        self.y_entry = ttk.Entry(frame, width=12)
        self.z_entry = ttk.Entry(frame, width=12)
        self.x_entry.grid(row=9, column=0, padx=2, pady=2)
        self.y_entry.grid(row=9, column=1, padx=2, pady=2)
        self.z_entry.grid(row=9, column=2, padx=2, pady=2)
        self._write_target_entries(self.target_pos)

        ttk.Button(frame, text="Move EEF to Target", command=self.set_target_from_entries).grid(
            row=10, column=0, columnspan=3, sticky="ew", pady=(8, 4)
        )
        ttk.Button(frame, text="Use Current EEF", command=self.use_current_eef).grid(
            row=11, column=0, columnspan=3, sticky="ew", pady=4
        )

        ttk.Button(frame, text="Open Gripper", command=self.open_gripper).grid(
            row=12, column=0, sticky="ew", padx=2, pady=(12, 4)
        )
        ttk.Button(frame, text="Close Gripper", command=self.close_gripper).grid(
            row=12, column=1, sticky="ew", padx=2, pady=(12, 4)
        )
        ttk.Button(frame, text="Stop Motion", command=self.stop_motion).grid(
            row=12, column=2, sticky="ew", padx=2, pady=(12, 4)
        )

        ttk.Button(frame, text="Reset", command=self.reset_env).grid(
            row=13, column=0, columnspan=3, sticky="ew", pady=(8, 4)
        )
        ttk.Button(frame, text="Close", command=self.close).grid(
            row=14, column=0, columnspan=3, sticky="ew", pady=(8, 4)
        )

        ttk.Label(frame, text="Status").grid(row=15, column=0, columnspan=3, sticky="w", pady=(10, 0))
        ttk.Label(frame, textvariable=self.status_var).grid(row=16, column=0, columnspan=3, sticky="w")

    def _write_target_entries(self, pos):
        self.x_entry.delete(0, tk.END)
        self.y_entry.delete(0, tk.END)
        self.z_entry.delete(0, tk.END)
        self.x_entry.insert(0, f"{pos[0]:.4f}")
        self.y_entry.insert(0, f"{pos[1]:.4f}")
        self.z_entry.insert(0, f"{pos[2]:.4f}")

    def set_target_from_entries(self):
        try:
            self.target_pos = np.array(
                [
                    float(self.x_entry.get()),
                    float(self.y_entry.get()),
                    float(self.z_entry.get()),
                ],
                dtype=np.float64,
            )
        except ValueError:
            messagebox.showerror("Invalid target", "Please enter numeric x, y, and z values.")
            return

        self.status_var.set(f"moving to {format_vec(self.target_pos)}")

    def use_current_eef(self):
        self.target_pos = self.env.get_eef_pos().copy()
        self._write_target_entries(self.target_pos)
        self.status_var.set("target set to current EEF")

    def open_gripper(self):
        self.gripper_cmd = -1.0
        self.status_var.set("gripper opening")

    def close_gripper(self):
        self.gripper_cmd = 1.0
        self.status_var.set("gripper closing")

    def stop_motion(self):
        self.target_pos = self.env.get_eef_pos().copy()
        self._write_target_entries(self.target_pos)
        self.status_var.set("motion stopped")

    def reset_env(self):
        self.env.reset()
        self.target_pos = self.env.get_eef_pos().copy()
        self.gripper_cmd = -1.0
        self._write_target_entries(self.target_pos)
        self.status_var.set("reset done")
        self.update_display()
        print_debug("[RESET]", self.env)

    def simulation_step(self):
        if not self.running:
            return

        current_pos = self.env.get_eef_pos()
        diff = self.target_pos - current_pos
        distance = float(np.linalg.norm(diff))

        if distance <= self.position_tolerance:
            xyz_action = np.zeros(3, dtype=np.float32)
        else:
            xyz_action = np.clip(diff / self.translation_scale, -1.0, 1.0).astype(np.float32)

        action = np.array(
            [
                xyz_action[0],
                xyz_action[1],
                xyz_action[2],
                0.0,
                0.0,
                0.0,
                self.gripper_cmd,
            ],
            dtype=np.float32,
        )

        try:
            self.env.step(action)
            self.env.render()
            self._render_dual_views()
            self.update_display()
        except Exception as exc:
            self.running = False
            messagebox.showerror("Simulation error", str(exc))
            raise

        self.root.after(50, self.simulation_step)

    def update_display(self):
        debug = self.env.get_debug_info()
        self.eef_var.set(f"eef = {format_vec(debug['eef_pos'])}")
        self.cube_var.set(
            f"cube = {format_vec(debug['cube_pos'])} | offset = {format_vec(debug['cube_xy_offset'])}"
        )
        self.down_var.set(
            "R[:,2] = "
            f"{format_vec(debug['gripper_local_z_world'])} | "
            f"down_angle = {debug['gripper_down_angle_deg']:.3f} deg"
        )
        self.pad_var.set(
            "pad line xy = "
            f"{format_vec(debug['gripper_pad_line_xy_unit'])} "
            "(target: parallel to world Y / front-back)"
        )

    def close(self):
        self.running = False
        try:
            self.env.close()
        except Exception:
            pass
        cv2.destroyAllWindows()
        self.root.destroy()


def run_console_check(seed: int, resets: int, steps: int, sleep: float):
    env = make_env(
        has_renderer=False,
        has_offscreen_renderer=False,
        horizon=max(steps, 1) + 10,
        seed=seed,
        render_camera="robot0_eye_in_hand",
    )

    try:
        zero_action = None
        for reset_idx in range(resets):
            env.reset()
            print_debug(f"[RESET {reset_idx:03d}]", env)

            if zero_action is None:
                zero_action = np.zeros_like(env.action_spec[0], dtype=np.float32)

            for step in range(steps):
                env.step(zero_action)
                if step % 50 == 0:
                    print_debug(f"[STEP  {step:03d}]", env)
                if sleep > 0:
                    time.sleep(sleep)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description="Run v30 fixed-reset Panda environment.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--console-check", action="store_true", help="Run a no-GUI reset check.")
    parser.add_argument("--resets", type=int, default=3)
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--sleep", type=float, default=0.01)
    parser.add_argument("--render-camera", type=str, default="frontview")
    args = parser.parse_args()

    if args.console_check:
        run_console_check(
            seed=args.seed,
            resets=args.resets,
            steps=args.steps,
            sleep=args.sleep,
        )
        return

    root = tk.Tk()
    app = V30EnvControlApp(root, seed=args.seed, render_camera=args.render_camera)
    root.protocol("WM_DELETE_WINDOW", app.close)
    root.mainloop()


if __name__ == "__main__":
    main()
