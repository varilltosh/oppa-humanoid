"""
Watch a trained policy dance.

Live viewer (opens a MuJoCo window, real time):
    .venv/bin/python play.py models/run1_20261129_201257/final

    A see-through GREEN GHOST shows the reference dance (what the robot is TOLD to do).
    Turn it off with --no-ghost.

Save a video instead (dancer | reference ghost | your robot):
    .venv/bin/python play.py models/run1_20261129_201257/final --video

Options:
    --start 5.0     start at 5 s into the song (default 0 = beginning)
    --loop          when the song ends or the robot falls, start again (viewer only)
    --slow 2        play 2x slower (viewer only)
"""
import os
import json
import time
import argparse
import warnings

import numpy as np
import mujoco
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from g1_dance_env import G1DanceEnv

warnings.filterwarnings("ignore")
GHOST_RGBA = np.array([0.2, 1.0, 0.3, 0.35], np.float32)    # green, see-through


def find_config(folder):
    """config.json lives in the run folder: models/<run>/config.json (folder = .../final or .../checkpoints)."""
    for c in [os.path.join(folder, "config.json"), os.path.join(os.path.dirname(os.path.normpath(folder)), "config.json")]:
        if os.path.exists(c):
            with open(c) as f:
                return json.load(f)
    return {}


def policy_files(path):
    """A final/ folder, or a checkpoint file like checkpoints/ppo_11999968_steps.zip."""
    if path.endswith(".zip"):
        folder, name = os.path.split(path)
        vec = os.path.join(folder, name.replace("ppo_", "ppo_vecnormalize_").replace(".zip", ".pkl"))
        return path, vec, folder
    return os.path.join(path, "model.zip"), os.path.join(path, "vecnormalize.pkl"), path


def load_policy(folder):
    """Load model + normalizer and rebuild the SAME world the model was trained in."""
    model_path, vec_path, folder = policy_files(folder)
    cfg = find_config(folder)
    kw = dict(cfg.get("env_kwargs", {}))
    if not kw:                                   # old runs (run1) saved no env_kwargs
        kw = dict(action_scale=cfg.get("action_scale", 0.4))
    kw.update(random_start=False, max_seconds=60.0, max_yaw_err=None)   # watch the whole song, no turn limit
    model = PPO.load(model_path, device="cpu")
    env = G1DanceEnv(**kw)
    vn = VecNormalize.load(vec_path, DummyVecEnv([lambda: env]))
    vn.training = False            # don't update the normalizer while watching
    vn.norm_reward = False
    print(f"World: motion={env.motion_file_name}  compass={'on' if env.heading_obs else 'off'}  "
          f"action_scale={env.action_scale}")
    return model, env, vn


def start_at(env, vn, t0):
    """Reset the robot to the dance pose at time t0 and return the normalized observation."""
    env.reset(seed=0)
    env.t = t0
    q, v = env.motion.get(t0)
    env.data.qpos[:], env.data.qvel[:] = q, v
    mujoco.mj_forward(env.model, env.data)
    return vn.normalize_obs(env._get_obs()[None])


def add_ghost(env, scn, opt, cam):
    """Draw the reference pose (env.ref_data) as see-through green geoms into scene `scn`."""
    q_ref, _ = env.motion.get(env.t)
    env.ref_data.qpos[:] = q_ref
    mujoco.mj_forward(env.model, env.ref_data)
    start = scn.ngeom
    mujoco.mjv_addGeoms(env.model, env.ref_data, opt, mujoco.MjvPerturb(),
                        mujoco.mjtCatBit.mjCAT_DYNAMIC, scn)
    for i in range(start, scn.ngeom):
        scn.geoms[i].rgba[:] = GHOST_RGBA


def run_viewer(model, env, vn, args):
    import mujoco.viewer
    obs = start_at(env, vn, args.start)
    opt = mujoco.MjvOption()
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = env.model.body("pelvis").id
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 3.0, 180, -10
        total, steps = 0.0, 0
        while viewer.is_running():
            tic = time.time()
            action, _ = model.predict(obs, deterministic=True)
            raw_obs, r, term, trunc, info = env.step(action[0])
            obs = vn.normalize_obs(raw_obs[None])
            total, steps = total + r, steps + 1
            with viewer.lock():
                viewer.user_scn.ngeom = 0
                if not args.no_ghost:
                    add_ghost(env, viewer.user_scn, opt, viewer.cam)
            viewer.sync()
            if term or trunc:
                why = "FELL" if term else "song finished"
                print(f"{why} at t = {env.t:.2f} s   reward/step {total / steps:.3f}")
                if not args.loop:
                    time.sleep(2.0)
                    break
                obs, total, steps = start_at(env, vn, args.start), 0.0, 0
            time.sleep(max(0.0, env.dt * args.slow - (time.time() - tic)))   # real time


def run_video(model, env, vn, args, out):
    import cv2
    from motions import VIDEO
    W, H = 360, 640
    env.model.vis.global_.offwidth = max(env.model.vis.global_.offwidth, W)
    env.model.vis.global_.offheight = max(env.model.vis.global_.offheight, H)
    r = mujoco.Renderer(env.model, H, W)
    cam = mujoco.MjvCamera()
    cam.azimuth, cam.elevation, cam.distance = 180, -5, 3.0

    cap = cv2.VideoCapture(VIDEO)
    vid_fps = cap.get(cv2.CAP_PROP_FPS)
    fps = int(round(1 / env.dt))                       # 50 frames per second
    vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (3 * W, H))
    label = lambda img, txt: cv2.putText(img, txt, (10, H - 15), 0, 0.7, (255, 255, 255), 2)

    obs = start_at(env, vn, args.start)
    total, steps, status = 0.0, 0, "song finished"
    while True:
        action, _ = model.predict(obs, deterministic=True)
        raw_obs, rew, term, trunc, info = env.step(action[0])
        obs = vn.normalize_obs(raw_obs[None])
        total, steps = total + rew, steps + 1

        # 1) the dancer
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(env.t * vid_fps))
        ok, frame = cap.read()
        frame = cv2.resize(frame, (W, H)) if ok else np.zeros((H, W, 3), np.uint8)
        label(frame, "dancer")
        # 2) the reference (what the robot is told to do)
        q_ref, _ = env.motion.get(env.t)
        env.ref_data.qpos[:] = q_ref
        mujoco.mj_forward(env.model, env.ref_data)
        cam.lookat[:] = [q_ref[0], q_ref[1], 0.6]
        r.update_scene(env.ref_data, cam)
        ref_img = cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR)
        label(ref_img, "reference (target)")
        # 3) your trained robot
        cam.lookat[:] = [env.data.qpos[0], env.data.qpos[1], 0.6]
        r.update_scene(env.data, cam)
        robot = cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR)
        cv2.putText(robot, f"t={env.t:4.1f}s  r={rew:.2f}", (10, 30), 0, 0.7, (255, 255, 255), 2)
        label(robot, "your robot")
        vw.write(np.hstack([frame, ref_img, robot]))
        if term or trunc:
            status = "FELL" if term else "song finished"
            break
    vw.release()
    from video_utils import to_h264
    to_h264(out)                                   # make it playable in any player/browser
    print(f"{status} at t = {env.t:.2f} s   reward/step {total / steps:.3f}")
    print(f"Saved video: {out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", help="folder with model.zip and vecnormalize.pkl (e.g. models/<run>/final)")
    p.add_argument("--video", action="store_true", help="save mp4 instead of opening the viewer")
    p.add_argument("--out", default=None, help="video file name")
    p.add_argument("--start", type=float, default=0.0, help="start time in the song (s)")
    p.add_argument("--loop", action="store_true", help="viewer: restart after fall/end")
    p.add_argument("--slow", type=float, default=1.0, help="viewer: slow-motion factor")
    p.add_argument("--no-ghost", action="store_true", help="viewer: hide the green reference ghost")
    args = p.parse_args()

    model, env, vn = load_policy(args.folder)
    if args.video:
        os.environ.setdefault("MUJOCO_GL", "egl")
        run_name = os.path.basename(os.path.dirname(os.path.normpath(args.folder)))
        if args.folder.endswith(".zip"):
            run_name = os.path.basename(os.path.dirname(os.path.dirname(args.folder))) + "_" + \
                os.path.basename(args.folder).replace(".zip", "")
        out = args.out or os.path.join("videos", f"{run_name}_from{args.start:g}s.mp4")
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        run_video(model, env, vn, args, out)
    else:
        run_viewer(model, env, vn, args)


if __name__ == "__main__":
    main()
