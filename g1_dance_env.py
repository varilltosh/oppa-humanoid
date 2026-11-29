"""
Step 4: The training world (a Gymnasium environment).

The AI (policy) sees the robot + "what the dance wants next",
outputs 29 numbers, and gets a reward for copying the dance without falling.

Quick test:  .venv/bin/python g1_dance_env.py
"""
import os
import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces

from motions import Motion, SCENE, MOTION_FILE

# Bodies whose positions we compare with the dance (hands, feet, elbows, knees).
KEY_BODIES = ["left_ankle_roll_link", "right_ankle_roll_link",
              "left_knee_link", "right_knee_link",
              "left_wrist_roll_link", "right_wrist_roll_link",
              "left_elbow_link", "right_elbow_link"]

# Reward weights (sum = 1.0, so a perfect step scores 1.0).
W_POSE, W_VEL, W_KEY, W_ROOT, W_SMOOTH = 0.5, 0.1, 0.15, 0.15, 0.1


def yaw_of(q):
    """Heading (rad) of a quaternion [w, x, y, z]: which way the robot faces on the floor."""
    w, x, y, z = q
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def quat_angle(q1, q2):
    """Angle (rad) between two orientations given as quaternions [w, x, y, z]."""
    d = abs(float(np.dot(q1, q2)))
    return 2.0 * np.arccos(min(d, 1.0))


class G1DanceEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(self, motion_file=MOTION_FILE, frame_skip=10, action_scale=0.4,
                 random_start=True, max_seconds=10.0, render_mode=None,
                 heading_obs=False, max_yaw_err=None):
        # heading_obs: add a "compass" to the observation (yaw error + where the dance centre is).
        #              run1 was trained WITHOUT it and spun around (see LEARNING_LOG).
        # max_yaw_err: end the try if the robot faces more than this many degrees away from the dance.
        self.heading_obs = heading_obs
        self.max_yaw_err = None if max_yaw_err is None else np.radians(max_yaw_err)
        self.model = mujoco.MjModel.from_xml_path(SCENE)
        self.data = mujoco.MjData(self.model)
        self.ref_data = mujoco.MjData(self.model)      # a "ghost" robot posed exactly like the dance
        self.motion = Motion(motion_file)
        self.motion_file_name = os.path.basename(motion_file)

        self.frame_skip = frame_skip                   # 10 physics steps per decision
        self.dt = self.model.opt.timestep * frame_skip # 0.02 s -> 50 decisions per second
        self.action_scale = action_scale
        self.random_start = random_start
        self.max_steps = int(max_seconds / self.dt)
        self.render_mode = render_mode
        self._renderer = None

        self.nu = self.model.nu                        # 29 motors
        self.jnt_lo = self.model.jnt_range[1:, 0]
        self.jnt_hi = self.model.jnt_range[1:, 1]
        self.key_ids = [self.model.body(b).id for b in KEY_BODIES]
        self.pelvis_id = self.model.body("pelvis").id

        self.action_space = spaces.Box(-1.0, 1.0, (self.nu,), np.float32)
        obs_dim = len(self._dummy_obs())
        self.observation_space = spaces.Box(-np.inf, np.inf, (obs_dim,), np.float32)

    # -----------------------------------------------------------
    # Reference ("what the dance wants") at the current time
    # -----------------------------------------------------------
    def _ref(self, t):
        q_ref, v_ref = self.motion.get(t)
        self.ref_data.qpos[:] = q_ref
        mujoco.mj_kinematics(self.model, self.ref_data)
        return q_ref, v_ref

    # -----------------------------------------------------------
    # Observation: what the AI sees
    # -----------------------------------------------------------
    def _base_frame(self, data):
        R = data.xmat[self.pelvis_id].reshape(3, 3)    # pelvis orientation (world <- body)
        gravity = R.T @ np.array([0.0, 0.0, -1.0])     # "which way is down?" in the robot's eyes
        lin_vel = R.T @ data.qvel[0:3]
        ang_vel = data.qvel[3:6]                       # free-joint angular velocity is already in the body frame
        return gravity, lin_vel, ang_vel

    def _get_obs(self):
        d = self.data
        gravity, lin_vel, ang_vel = self._base_frame(d)
        q_next, _ = self._ref(self.t + self.dt)        # where the dance goes NEXT
        ref_gravity, _, _ = self._base_frame(self.ref_data)
        phase = 2 * np.pi * self.t / self.motion.duration
        obs = np.concatenate([
            d.qpos[7:],                     # 29 joint angles
            d.qvel[6:] * 0.05,              # 29 joint speeds (scaled down)
            gravity, lin_vel, ang_vel * 0.25,
            [d.qpos[2]],                    # pelvis height
            self.prev_action,               # 29: what I did last time
            q_next[7:],                     # 29: dance target angles for the next step
            [q_next[2]], ref_gravity,       # dance target height and tilt
            [np.sin(phase), np.cos(phase)], # where are we in the song?
        ])
        if self.heading_obs:
            obs = np.concatenate([obs, self._compass(q_next)])
        return obs.astype(np.float32)

    def _dummy_obs(self):
        self.t, self.prev_action = 0.0, np.zeros(self.nu)
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.model.key("stand").id)
        mujoco.mj_forward(self.model, self.data)
        return self._get_obs()

    # -----------------------------------------------------------
    # Reward: how well did we dance this step?
    # -----------------------------------------------------------
    def _reward(self, action):
        d = self.data
        q_ref, v_ref = self._ref(self.t)
        ref = self.ref_data

        # (1) Pose: are the 29 joint angles like the dance?
        joint_err = d.qpos[7:] - q_ref[7:]
        # TODO (solved): score between 0 and 1.
        #   all errors 0 -> exp(0) = 1.0;  big errors -> exp(-big) ~ 0.
        #   k = 2.0: e.g. every joint off by 0.1 rad -> sum = 0.29 -> exp(-0.58) = 0.56
        r_pose = np.exp(-2.0 * np.sum(joint_err ** 2))

        # (2) Velocity: are the joints moving at the dance's speed?
        # k = 0.002: measured typical sum(vel_err^2) ~ 200-1000, so k = 0.1 gave exp(-44) = 0 always
        # (a "dead" reward that teaches nothing). Now 441 -> 0.41, perfect -> 1.0.
        r_vel = np.exp(-0.002 * np.sum((d.qvel[6:] - v_ref[6:]) ** 2))

        # (3) Key points: hands/feet/elbows/knees in the right place?
        #     (measured relative to the pelvis, so drifting a bit is not punished twice)
        root, root_ref = d.xpos[self.pelvis_id], ref.xpos[self.pelvis_id]
        key_err = sum(np.sum(((d.xpos[i] - root) - (ref.xpos[i] - root_ref)) ** 2)
                      for i in self.key_ids)
        r_key = np.exp(-10.0 * key_err)

        # (4) Root: body height, tilt/turn, and not wandering off.
        h_err = d.qpos[2] - q_ref[2]
        ang_err = quat_angle(d.qpos[3:7], q_ref[3:7])
        xy_err = np.sum((d.qpos[0:2] - q_ref[0:2]) ** 2)
        r_root = np.exp(-20.0 * h_err ** 2 - 2.0 * ang_err ** 2 - 1.0 * xy_err)

        # (5) Smoothness: don't jerk the motors around.
        # k = 0.1: measured typical sum(da^2) ~ 7-13, so k = 0.5 gave ~0.01 (dead). Now 7 -> 0.50.
        r_smooth = np.exp(-0.1 * np.sum((action - self.prev_action) ** 2))

        parts = dict(pose=r_pose, vel=r_vel, key=r_key, root=r_root, smooth=r_smooth)
        total = (W_POSE * r_pose + W_VEL * r_vel + W_KEY * r_key
                 + W_ROOT * r_root + W_SMOOTH * r_smooth)
        return float(total), parts

    def _yaw_err(self, q_ref):
        e = yaw_of(self.data.qpos[3:7]) - yaw_of(q_ref[3:7])
        return (e + np.pi) % (2 * np.pi) - np.pi          # wrap to -180..180 degrees

    def _compass(self, q_ref):
        """4 numbers: how far I'm turned from the dance (sin, cos), and where the
        dance centre is, seen from my own heading (forward, left)."""
        e = self._yaw_err(q_ref)
        yaw = yaw_of(self.data.qpos[3:7])
        dx, dy = q_ref[0] - self.data.qpos[0], q_ref[1] - self.data.qpos[1]
        fwd = np.cos(yaw) * dx + np.sin(yaw) * dy
        left = -np.sin(yaw) * dx + np.cos(yaw) * dy
        return np.array([np.sin(e), np.cos(e), fwd, left])

    def _fallen(self):
        gravity, _, _ = self._base_frame(self.data)
        too_low = self.data.qpos[2] < 0.4
        too_tilted = gravity[2] > -0.5          # body tilted more than 60 degrees
        turned_away = False
        if self.max_yaw_err is not None:
            q_ref, _ = self.motion.get(self.t)
            turned_away = abs(self._yaw_err(q_ref)) > self.max_yaw_err
        return bool(too_low or too_tilted or turned_away)

    # -----------------------------------------------------------
    # Gym API
    # -----------------------------------------------------------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        # Reference State Initialization: start at a random moment of the dance.
        if self.random_start:
            self.t = float(self.np_random.uniform(0, self.motion.duration - 1.0))
        else:
            self.t = 0.0
        q, v = self.motion.get(self.t)
        self.data.qpos[:] = q
        self.data.qvel[:] = v
        self.data.qpos[7:] += self.np_random.normal(0, 0.02, self.nu)   # tiny noise
        mujoco.mj_forward(self.model, self.data)
        self.prev_action = np.zeros(self.nu)
        self.steps = 0
        return self._get_obs(), {}

    def step(self, action):
        action = np.clip(action, -1.0, 1.0)
        q_target, _ = self.motion.get(self.t + self.dt)
        # Residual action: dance angle + small correction chosen by the AI.
        ctrl = q_target[7:] + self.action_scale * action
        self.data.ctrl[:] = np.clip(ctrl, self.jnt_lo, self.jnt_hi)
        mujoco.mj_step(self.model, self.data, nstep=self.frame_skip)
        self.t += self.dt
        self.steps += 1

        reward, parts = self._reward(action)
        self.prev_action = action.copy()
        terminated = self._fallen()
        truncated = (self.steps >= self.max_steps) or (self.t >= self.motion.duration - self.dt)
        if terminated:
            reward = 0.0
        info = dict(parts, t=self.t, fell=terminated)
        return self._get_obs(), reward, terminated, truncated, info

    def render(self):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, 480, 360)
            self._cam = mujoco.MjvCamera()
            self._cam.azimuth, self._cam.elevation, self._cam.distance = 180, -5, 3.0
        self._cam.lookat[:] = [self.data.qpos[0], self.data.qpos[1], 0.6]
        self._renderer.update_scene(self.data, self._cam)
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


# ===============================================================
# Self-test
# ===============================================================
def run_episodes(env, policy, n=20, seed=0):
    lengths, rewards, parts_sum = [], [], {}
    for k in range(n):
        obs, _ = env.reset(seed=seed + k)
        total, steps = 0.0, 0
        while True:
            obs, r, term, trunc, info = env.step(policy(obs))
            total += r
            steps += 1
            for p in ("pose", "vel", "key", "root", "smooth"):
                parts_sum[p] = parts_sum.get(p, 0.0) + info[p]
            if term or trunc:
                break
        lengths.append(steps * env.dt)
        rewards.append(total / steps)
    n_steps = sum(int(l / env.dt + 0.5) for l in lengths)
    parts = {p: round(float(v / n_steps), 3) for p, v in parts_sum.items()}
    return np.mean(lengths), np.mean(rewards), parts


if __name__ == "__main__":
    import time
    from stable_baselines3.common.env_checker import check_env

    env = G1DanceEnv()
    check_env(env, warn=True)
    print("Gymnasium check passed")
    print(f"Observation size: {env.observation_space.shape[0]}   Action size: {env.action_space.shape[0]}")
    print(f"Decisions per second: {1 / env.dt:.0f}   Max episode: {env.max_steps * env.dt:.0f} s")

    zero = lambda obs: np.zeros(env.nu)
    rand = lambda obs: env.action_space.sample()
    for name, pol in [("Zero action (just follow the dance)", zero),
                      ("Random actions", rand)]:
        L, R, parts = run_episodes(env, pol)
        print(f"{name:<38} survives {L:5.2f} s on average, reward/step {R:.3f}")
        print(f"   reward parts: {parts}")

    obs, _ = env.reset(seed=0)
    t0, n = time.time(), 2000
    for _ in range(n):
        obs, r, term, trunc, _ = env.step(np.zeros(env.nu))
        if term or trunc:
            env.reset()
    sps = n / (time.time() - t0)
    print(f"Speed: {sps:.0f} steps/s per CPU core")
