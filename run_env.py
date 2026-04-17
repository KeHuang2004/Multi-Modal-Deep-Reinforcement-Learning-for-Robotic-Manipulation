import time
import cv2
import numpy as np

from robosuite.controllers import load_composite_controller_config
from env import PandaObject, TableObject, CubeObject, LiftTask, CustomEnvironment


def get_available_camera_names(env):
    names = []
    ncam = env.sim.model.ncam
    for i in range(ncam):
        try:
            name = env.sim.model.camera_id2name(i)
            names.append(name)
        except Exception:
            pass
    return names


def pick_existing_cameras(available_names):
    """
    Select the camera names that are actually available in the current environment.
    """
    preferred = [
        "robot0_eye_in_hand",
        "frontview",
        "agentview",
        "sideview",
        "topview",
    ]
    return [name for name in preferred if name in available_names]


def main():
    controller_config = load_composite_controller_config(controller="BASIC")

    # Start with a default camera and print the actual available names after the env is created.
    panda = PandaObject(
        controller_configs=controller_config,
        use_camera_obs=True,
        use_object_obs=True,
        camera_names="robot0_eye_in_hand",
        camera_heights=256,
        camera_widths=256,
        camera_depths=False,
        render_camera="frontview",
        control_freq=20,
        horizon=100000,
    )

    table = TableObject(
        length=1.0,
        width=1.0,
        thickness=0.05,
        tabletop_center_world=(0.0, 0.0, 0.9),
    )

    cube = CubeObject(
        size=0.04,
        rgba=(1.0, 0.0, 0.0, 1.0),
        name="cube",
    )

    task = LiftTask(
        name="lift",
        target_lift_height=0.1,
    )

    env = CustomEnvironment(
        panda_obj=panda,
        table_obj=table,
        cube_obj=cube,
        task_obj=task,
        has_renderer=True,
        has_offscreen_renderer=True,
    )

    obs = env.reset()

    available_cameras = get_available_camera_names(env)
    print("=" * 80)
    print("Available cameras:")
    for cam in available_cameras:
        print("  -", cam)
    print("=" * 80)

    selected_cameras = pick_existing_cameras(available_cameras)
    if not selected_cameras:
        print("No preferred cameras found. Falling back to the first available camera.")
        if len(available_cameras) == 0:
            raise RuntimeError("No cameras found in the environment.")
        selected_cameras = [available_cameras[0]]

    print("Selected cameras for cv2 windows:", selected_cameras)


    # 指定 frontview 作为 base 窗口
    main_render_camera = "frontview" if "frontview" in available_cameras else selected_cameras[0]
    print("Main render camera:", main_render_camera)

    # 保证 frontview 在 selected_cameras 中且排第一
    if main_render_camera in selected_cameras:
        selected_cameras = [main_render_camera] + [c for c in selected_cameras if c != main_render_camera]
    else:
        selected_cameras = [main_render_camera] + selected_cameras

    # 最多5个窗口（base+4个小窗口）
    selected_cameras = selected_cameras[:5]

    panda = PandaObject(
        controller_configs=controller_config,
        use_camera_obs=True,
        use_object_obs=True,
        camera_names=selected_cameras,
        camera_heights=[256] * len(selected_cameras),
        camera_widths=[256] * len(selected_cameras),
        camera_depths=[False] * len(selected_cameras),
        render_camera=main_render_camera,
        control_freq=20,
        horizon=100000,
    )

    env.close()

    env = CustomEnvironment(
        panda_obj=panda,
        table_obj=table,
        cube_obj=cube,
        task_obj=task,
        has_renderer=True,
        has_offscreen_renderer=True,
    )

    obs = env.reset()

    print("=" * 80)
    print("Environment reset done.")
    print("Observation keys:", list(obs.keys()))
    print("Debug info:", env.get_debug_info())
    print("Press 'q' in any OpenCV window to quit.")
    print("=" * 80)

    # Keep the robot arm still by sending zero actions continuously.
    action = np.zeros_like(env.action_spec[0], dtype=np.float32)

    step = 0

    # 窗口布局参数
    win_w, win_h = 256, 256
    base_x, base_y = 0, 0
    gap = 10  # 窗口间距

    while True:
        obs, reward, done, info = env.step(action)

        # Main robosuite viewer window.
        env.render()

        # 窗口布局：base窗口最左，其余4个窗口分两行两列在右侧
        for idx, cam_name in enumerate(selected_cameras):
            rgb_key = f"{cam_name}_image"
            if rgb_key in obs:
                img = obs[rgb_key]
                if img.dtype != np.uint8:
                    img = np.clip(img, 0, 255).astype(np.uint8)
                img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                cv2.imshow(cam_name, img_bgr)

                # 计算窗口位置
                if idx == 0:
                    # base窗口
                    cv2.moveWindow(cam_name, base_x, base_y)
                else:
                    # 其余4个窗口
                    col = (idx - 1) % 2
                    row = (idx - 1) // 2
                    x = base_x + win_w + gap + col * (win_w + gap)
                    y = base_y + row * (win_h + gap)
                    cv2.moveWindow(cam_name, x, y)

        if step % 50 == 0:
            dbg = env.get_debug_info()
            print(
                f"step={step:05d} | "
                f"cube_pos={dbg['cube_pos']} | "
                f"eef_pos={dbg['eef_pos']} | "
                f"pad_centers={dbg['gripper_pad_centers']} | "
                f"task_success={dbg['task_success']}"
            )

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

        if done:
            obs = env.reset()

        step += 1
        time.sleep(0.01)

    cv2.destroyAllWindows()
    env.close()


if __name__ == "__main__":
    main()