"""
Step 3: Retargeting. Human poses (MediaPipe) -> G1 joint angles.

Pipeline for every frame:
  1. Rotate MediaPipe axes into MuJoCo axes         (mp_to_mujoco)
  2. Rebuild the human skeleton with ROBOT bone lengths (rescale_skeleton)
  3. Inverse kinematics: find joint angles so the robot's
     hips/knees/ankles/shoulders/elbows/wrists hit those targets (solve_ik)
  4. Put the lowest foot on the floor, smooth, compute velocities.

Run:  .venv/bin/python motions.py
Out:  motions/dance_g1.npz          reference motion (qpos, qvel, fps)
      motions/dance_g1_preview.mp4  dancer vs. robot, side by side

Other files use:   from motions import Motion
"""
import os
import numpy as np
import mujoco

SCENE = os.path.expanduser("~/mujoco_menagerie/unitree_g1/scene.xml")
POSE_FILE = "poses/dance_pose.npz"
MOTION_FILE = "motions/dance_g1.npz"
VIDEO = os.path.expanduser("~/Downloads/dancevideo.mp4")

# MediaPipe landmark numbers
L_SH, R_SH, L_EL, R_EL, L_WR, R_WR = 11, 12, 13, 14, 15, 16
L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANK, R_ANK = 23, 24, 25, 26, 27, 28

# Which G1 body sits at each human keypoint.
KEYPOINTS = [
    # (name,        G1 body,                     IK weight)
    ("l_hip",      "left_hip_pitch_link",        1.0),
    ("r_hip",      "right_hip_pitch_link",       1.0),
    ("l_knee",     "left_knee_link",             1.0),
    ("r_knee",     "right_knee_link",            1.0),
    ("l_ankle",    "left_ankle_roll_link",       1.0),
    ("r_ankle",    "right_ankle_roll_link",      1.0),
    ("l_shoulder", "left_shoulder_roll_link",    1.0),
    ("r_shoulder", "right_shoulder_roll_link",   1.0),
    ("l_elbow",    "left_elbow_link",            1.0),
    ("r_elbow",    "right_elbow_link",           1.0),
    ("l_wrist",    "left_wrist_roll_link",       0.7),
    ("r_wrist",    "right_wrist_roll_link",      0.7),
]
FEET = ["left_ankle_roll_link", "right_ankle_roll_link"]
STANCE_SCALE = 1.0   # 1.0 = copy the dancer's sideways leg spread exactly; 0.6 = squeeze it to 60%
                     # (the dancer's stance is ~2x wider than G1's comfortable width; see LEARNING_LOG)
FOOT_CENTER = np.array([0.035, 0.0, 0.0])   # middle of the sole, in the foot's own frame
COM_WEIGHT = 0.0                             # balance term strength. Tested 3 and 10 (see LEARNING_LOG):
                                             # it trades accuracy for balance, so we leave balance to RL.


# ===============================================================
# 1) Axes: MediaPipe -> MuJoCo
# ===============================================================
def mp_to_mujoco(p):
    """
    p: array (..., 3) in MediaPipe world axes.
       MediaPipe (dancer faces the camera):
         x = image right  = dancer's LEFT
         y = DOWN
         z = away from camera = dancer's BACKWARD
       MuJoCo:
         X = forward, Y = left, Z = up
    returns: array (..., 3) in MuJoCo axes.
    """
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    # TODO (solved):
    #   forward = opposite of backward -> X = -z
    #   left    = left                  -> Y = +x
    #   up      = opposite of down      -> Z = -y
    return np.stack([-z, x, -y], axis=-1)


# ===============================================================
# 2) Rebuild the human skeleton with ROBOT bone lengths
# ===============================================================
def unit(v):
    return v / (np.linalg.norm(v) + 1e-9)


def robot_bone_lengths(model):
    """Measure the G1's bones in its 'stand' pose."""
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("stand").id)
    mujoco.mj_forward(model, data)
    P = {n: data.body(b).xpos.copy() for n, b, _ in KEYPOINTS}
    mid_hip = (P["l_hip"] + P["r_hip"]) / 2
    mid_sh = (P["l_shoulder"] + P["r_shoulder"]) / 2
    L = lambda a, b: float(np.linalg.norm(P[a] - P[b]))
    return {
        "hip_half": L("l_hip", "r_hip") / 2,
        "sh_half": L("l_shoulder", "r_shoulder") / 2,
        "torso": float(np.linalg.norm(mid_sh - mid_hip)),
        "thigh": (L("l_hip", "l_knee") + L("r_hip", "r_knee")) / 2,
        "shin": (L("l_knee", "l_ankle") + L("r_knee", "r_ankle")) / 2,
        "upper_arm": (L("l_shoulder", "l_elbow") + L("r_shoulder", "r_elbow")) / 2,
        "forearm": (L("l_elbow", "l_wrist") + L("r_elbow", "r_wrist")) / 2,
    }


def rescale_skeleton(h, B):
    """
    h: (33, 3) human landmarks (MuJoCo axes). B: robot bone lengths.
    Keep every bone's DIRECTION from the human, use the robot's LENGTH.
    Returns dict name -> target position, with mid-hip at (0, 0, 0).
    """
    T = {}
    mid_hip = (h[L_HIP] + h[R_HIP]) / 2
    mid_sh = (h[L_SH] + h[R_SH]) / 2
    hip_dir = unit(h[L_HIP] - h[R_HIP])
    sh_dir = unit(h[L_SH] - h[R_SH])

    T["l_hip"] = +B["hip_half"] * hip_dir
    T["r_hip"] = -B["hip_half"] * hip_dir
    c = B["torso"] * unit(mid_sh - mid_hip)
    T["l_shoulder"] = c + B["sh_half"] * sh_dir
    T["r_shoulder"] = c - B["sh_half"] * sh_dir

    chains = [  # parent, child, human parent idx, human child idx, bone
        ("l_hip", "l_knee", L_HIP, L_KNEE, "thigh"),
        ("r_hip", "r_knee", R_HIP, R_KNEE, "thigh"),
        ("l_knee", "l_ankle", L_KNEE, L_ANK, "shin"),
        ("r_knee", "r_ankle", R_KNEE, R_ANK, "shin"),
        ("l_shoulder", "l_elbow", L_SH, L_EL, "upper_arm"),
        ("r_shoulder", "r_elbow", R_SH, R_EL, "upper_arm"),
        ("l_elbow", "l_wrist", L_EL, L_WR, "forearm"),
        ("r_elbow", "r_wrist", R_EL, R_WR, "forearm"),
    ]
    for parent, child, hp, hc, bone in chains:
        d = unit(h[hc] - h[hp])
        if bone in ("thigh", "shin") and STANCE_SCALE != 1.0:
            # Shrink only the SIDEWAYS part of the leg direction (along the hip line),
            # so the feet end up closer together. Forward/back and up/down stay the same.
            side = (d @ hip_dir) * hip_dir
            d = unit(d - (1.0 - STANCE_SCALE) * side)
        T[child] = T[parent] + B[bone] * d
    return T


# ===============================================================
# 3) Inverse kinematics (damped least squares)
# ===============================================================
def support_point(model, data):
    """Middle of the foot that carries the weight (or of both feet)."""
    centers, heights = [], []
    for body in FEET:
        bid = model.body(body).id
        R = data.xmat[bid].reshape(3, 3)
        centers.append(data.xpos[bid] + R @ FOOT_CENTER)
        heights.append(data.xpos[bid][2])
    if abs(heights[0] - heights[1]) < 0.03:      # both feet down
        return (centers[0] + centers[1]) / 2
    return centers[int(np.argmin(heights))]      # only the lower foot is down


def solve_ik(model, data, targets, anchor, q_init, q_rest, iters=30):
    """
    Move the robot (all 35 DoF incl. floating base) so each keypoint body
    lands on its target. targets are relative to mid-hip; anchor = where
    mid-hip should be in the world.
    Returns (qpos, error) where error = mean distance to targets (m).
    """
    data.qpos[:] = q_init
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    lo, hi = model.jnt_range[1:, 0], model.jnt_range[1:, 1]
    damping = 1e-2     # keeps steps small and stable
    rest_w = 2e-3      # gently pull unused joints (wrists, waist) to rest pose

    for _ in range(iters):
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        rows, errs = [], []
        for name, body, w in KEYPOINTS:
            bid = model.body(body).id
            mujoco.mj_jacBody(model, data, jacp, None, bid)
            errs.append(w * (anchor + targets[name] - data.xpos[bid]))
            rows.append(w * jacp.copy())
        for body in FEET:                       # keep soles flat: foot z-axis -> world up
            bid = model.body(body).id
            mujoco.mj_jacBody(model, data, None, jacr, bid)
            z_now = data.xmat[bid].reshape(3, 3)[:, 2]
            errs.append(0.5 * np.cross(z_now, [0, 0, 1]))
            rows.append(0.5 * jacr.copy())

        # BALANCE: centre of mass (CoM) must be above the standing foot/feet.
        # MediaPipe's forward/back (depth) guess is weak, so without this the
        # robot leans past its toes and falls even when holding still.
        if COM_WEIGHT > 0:
            support = support_point(model, data)
            mujoco.mj_jacSubtreeCom(model, data, jacp, model.body("pelvis").id)
            com = data.subtree_com[model.body("pelvis").id]
            errs.append(COM_WEIGHT * (support[:2] - com[:2]))
            rows.append(COM_WEIGHT * jacp[:2].copy())
        J = np.vstack(rows)
        e = np.concatenate(errs)

        # Pull hinge joints toward rest pose a little (regularization).
        reg = np.zeros(model.nv)
        reg[6:] = rest_w * (q_rest[7:] - data.qpos[7:])

        H = J.T @ J + damping * np.eye(model.nv)
        dq = np.linalg.solve(H, J.T @ e + reg)
        mujoco.mj_integratePos(model, data.qpos, dq, 1.0)
        data.qpos[7:] = np.clip(data.qpos[7:], lo, hi)   # respect joint limits

    mujoco.mj_kinematics(model, data)
    err = np.mean([np.linalg.norm(anchor + targets[n] - data.body(b).xpos)
                   for n, b, _ in KEYPOINTS])
    return data.qpos.copy(), err


# ===============================================================
# 4) The whole retargeting pipeline
# ===============================================================
def retarget(pose_file=None):
    pose_file = pose_file or POSE_FILE
    from scipy.signal import savgol_filter

    raw = np.load(pose_file)
    human = mp_to_mujoco(raw["poses"])          # (T, 33, 3)
    fps = float(raw["fps"])
    T = len(human)

    model = mujoco.MjModel.from_xml_path(SCENE)
    data = mujoco.MjData(model)
    key = model.key("stand").id
    q_rest = model.key_qpos[key].copy()
    B = robot_bone_lengths(model)
    anchor = np.array([0.0, 0.0, 0.75])          # mid-hip height guess (fixed later)

    qpos = np.zeros((T, model.nq))
    q = q_rest.copy()
    restarts = 0
    for t in range(T):
        targets = rescale_skeleton(human[t], B)
        # Try 2 starting points and keep the better one. Starting only from the
        # previous frame can get STUCK in a twisted pose (a "local minimum").
        q_warm, e_warm = solve_ik(model, data, targets, anchor, q, q_rest, 30)
        q_cold, e_cold = solve_ik(model, data, targets, anchor, q_rest, q_rest, 80)
        if e_cold < e_warm - 0.005:              # clearly better (by > 5 mm)
            q, restarts = q_cold, restarts + 1
        else:
            q = q_warm                           # prefer warm start: smoother motion
        qpos[t] = q
    print(f"IK: restarted from rest pose in {restarts} of {T} frames")

    # Smooth joint angles (removes leftover jitter) and the root quaternion.
    qpos[:, 7:] = savgol_filter(qpos[:, 7:], 9, 3, axis=0)
    qpos[:, 3:7] = savgol_filter(qpos[:, 3:7], 9, 3, axis=0)
    qpos[:, 3:7] /= np.linalg.norm(qpos[:, 3:7], axis=1, keepdims=True)

    # Put the lowest foot on the floor (stand-pose ankle height).
    mujoco.mj_resetDataKeyframe(model, data, key)
    mujoco.mj_kinematics(model, data)
    ankle_h = data.body(FEET[0]).xpos[2]
    for t in range(T):
        data.qpos[:] = qpos[t]
        mujoco.mj_kinematics(model, data)
        lowest = min(data.body(f).xpos[2] for f in FEET)
        qpos[t, 2] += ankle_h - lowest

    # Velocities by finite differences: (q[t+1] - q[t]) * fps
    qvel = np.zeros((T, model.nv))
    for t in range(T - 1):
        mujoco.mj_differentiatePos(model, qvel[t], 1.0 / fps, qpos[t], qpos[t + 1])
    qvel[-1] = qvel[-2]

    return qpos, qvel, fps, human, B


# ===============================================================
# 5) Motion: "what pose should the robot be in at time t?"
# ===============================================================
class Motion:
    """Loads a reference motion and gives the pose at ANY time t (seconds)."""

    def __init__(self, path=MOTION_FILE):
        d = np.load(path)
        self.qpos, self.qvel, self.fps = d["qpos"], d["qvel"], float(d["fps"])
        self.n = len(self.qpos)
        self.duration = (self.n - 1) / self.fps

    def get(self, t):
        """Linear interpolation between the two nearest frames."""
        f = np.clip(t * self.fps, 0, self.n - 1)
        i = int(np.floor(f))
        j = min(i + 1, self.n - 1)
        a = f - i
        q = (1 - a) * self.qpos[i] + a * self.qpos[j]
        q[3:7] /= np.linalg.norm(q[3:7])           # keep quaternion valid
        v = (1 - a) * self.qvel[i] + a * self.qvel[j]
        return q, v


# ===============================================================
# Checks and experiments
# ===============================================================
def check_quality(model, qpos, human, B):
    """How well does the robot copy each limb DIRECTION? (cosine, 1.0 = perfect)"""
    data = mujoco.MjData(model)
    pairs = [("l_hip", "l_knee"), ("l_knee", "l_ankle"), ("r_hip", "r_knee"),
             ("r_knee", "r_ankle"), ("l_shoulder", "l_elbow"), ("l_elbow", "l_wrist"),
             ("r_shoulder", "r_elbow"), ("r_elbow", "r_wrist")]
    body = {n: b for n, b, _ in KEYPOINTS}
    cos = {p: [] for p in pairs}
    for t in range(len(qpos)):
        data.qpos[:] = qpos[t]
        mujoco.mj_kinematics(model, data)
        tg = rescale_skeleton(human[t], B)
        for a, b in pairs:
            r = unit(data.body(body[b]).xpos - data.body(body[a]).xpos)
            cos[(a, b)].append(float(r @ unit(tg[b] - tg[a])))
    print("Limb direction match (mean cosine, 1.0 = perfect):")
    for (a, b), c in cos.items():
        print(f"   {a:>10} -> {b:<8} {np.mean(c):.3f}   (worst {np.min(c):.2f})")


def static_balance_test(model, qpos, n=15, hold=2.0):
    """Freeze n poses from the dance, hold each for `hold` s with physics ON. Count falls."""
    data = mujoco.MjData(model)
    falls = []
    for t in np.linspace(0, len(qpos) - 1, n).astype(int):
        data.qpos[:], data.qvel[:] = qpos[t], 0
        for _ in range(int(hold / model.opt.timestep)):
            data.ctrl[:] = qpos[t, 7:]
            mujoco.mj_step(model, data)
        if data.qpos[2] < qpos[t, 2] - 0.15:
            falls.append(t)
    print(f"Static balance: {n - len(falls)}/{n} frozen poses stay up for {hold:.0f} s"
          + (f"   (fell at frames {falls})" if falls else ""))


def open_loop_test(model, motion):
    """Physics ON: just send the reference angles to the motors. Does it stay up?"""
    data = mujoco.MjData(model)
    q0, v0 = motion.get(0.0)
    data.qpos[:], data.qvel[:] = q0, v0
    t = 0.0
    while t < motion.duration:
        q_ref, _ = motion.get(t)
        data.ctrl[:] = q_ref[7:]
        mujoco.mj_step(model, data)
        t += model.opt.timestep
        if data.qpos[2] < 0.4:
            return t
    return None


def render_preview(model, qpos, fps, out="motions/dance_g1_preview.mp4"):
    import cv2
    data = mujoco.MjData(model)
    W, H = 360, 640
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, W)
    model.vis.global_.offheight = max(model.vis.global_.offheight, H)  # default is only 480
    r = mujoco.Renderer(model, H, W)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.azimuth, cam.elevation, cam.distance = 180, -5, 3.0   # look from the front
    cap = cv2.VideoCapture(VIDEO)
    vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (2 * W, H))
    for t in range(len(qpos)):
        ok, frame = cap.read()
        if not ok:
            break
        data.qpos[:] = qpos[t]
        mujoco.mj_forward(model, data)
        cam.lookat[:] = [qpos[t, 0], qpos[t, 1], 0.6]
        r.update_scene(data, cam)
        robot = cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR)
        vw.write(np.hstack([cv2.resize(frame, (W, H)), robot]))
    vw.release()
    from video_utils import to_h264
    to_h264(out)                                   # make it playable in any player/browser
    print(f"Saved preview: {out}")


def feet_width_report(model, qpos):
    data = mujoco.MjData(model)
    L, R = model.body(FEET[0]).id, model.body(FEET[1]).id
    w = []
    for t in range(len(qpos)):
        data.qpos[:] = qpos[t]
        mujoco.mj_kinematics(model, data)
        w.append(np.linalg.norm(data.xpos[L][:2] - data.xpos[R][:2]))
    print(f"Feet apart: median {np.median(w):.2f} m, max {np.max(w):.2f} m   (G1 normal stand = 0.24 m)")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--stance-scale", type=float, default=1.0,
                    help="squeeze the sideways leg spread (1.0 = as the dancer, 0.6 = 60%%)")
    ap.add_argument("--out", default=MOTION_FILE, help="output motion file")
    ap.add_argument("--no-video", action="store_true", help="skip the preview video")
    ap.add_argument("--poses", default=POSE_FILE, help="input poses from video_to_pose.py")
    ap.add_argument("--video", default=VIDEO, help="dancer video for the preview")
    args = ap.parse_args()
    STANCE_SCALE = args.stance_scale
    POSE_FILE, VIDEO = args.poses, args.video

    os.environ.setdefault("MUJOCO_GL", "egl")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    qpos, qvel, fps, human, B = retarget()
    np.savez(args.out, qpos=qpos, qvel=qvel, fps=fps, stance_scale=STANCE_SCALE)
    print(f"Saved {args.out}: qpos {qpos.shape}, qvel {qvel.shape}, {fps:.0f} fps, stance scale {STANCE_SCALE}")
    print("Robot bone lengths (m):", {k: round(v, 3) for k, v in B.items()})

    model = mujoco.MjModel.from_xml_path(SCENE)
    print(f"Pelvis height range: {qpos[:, 2].min():.2f} .. {qpos[:, 2].max():.2f} m")
    feet_width_report(model, qpos)
    check_quality(model, qpos, human, B)

    static_balance_test(model, qpos)
    motion = Motion(args.out)
    fell = open_loop_test(model, motion)
    if fell is None:
        print(f"Open-loop playback: survived all {motion.duration:.1f} s")
    else:
        print(f"Open-loop playback (no AI): FELL after {fell:.2f} s of {motion.duration:.1f} s")

    if not args.no_video:
        render_preview(model, qpos, fps, out=args.out.replace(".npz", "_preview.mp4"))
