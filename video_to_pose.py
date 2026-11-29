"""
Step 2: Turn the dance video into human poses.

For every video frame, MediaPipe Pose finds 33 body landmarks.
We keep the 3D "world landmarks" (meters, origin = middle of the hips)
and save them as one array of shape (T, 33, 3).

Run:  .venv/bin/python video_to_pose.py
Out:  poses/dance_pose.npz   (the numbers, for Step 3)
      poses/pose_check.mp4   (video with skeleton drawn, to check by eye)
"""
import os
import numpy as np
import cv2
import mediapipe as mp

import argparse
ap = argparse.ArgumentParser()
ap.add_argument("--video", default=os.path.expanduser("~/Downloads/dancevideo.mp4"))
ap.add_argument("--tag", default="", help="suffix for output names, e.g. _14s -> poses/dance_pose_14s.npz")
args = ap.parse_args()
VIDEO = args.video
OUT_DIR = "poses"
POSE_OUT = os.path.join(OUT_DIR, f"dance_pose{args.tag}.npz")
CHECK_OUT = os.path.join(OUT_DIR, f"pose_check{args.tag}.mp4")
os.makedirs(OUT_DIR, exist_ok=True)

mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils

# Landmark numbers we care about (MediaPipe has 33 in total).
# Full list: 11/12 shoulders, 13/14 elbows, 15/16 wrists,
#            23/24 hips, 25/26 knees, 27/28 ankles   (left/right)
L_SHOULDER, R_SHOULDER = 11, 12
L_HIP, R_HIP = 23, 24
L_ANKLE, R_ANKLE = 27, 28

cap = cv2.VideoCapture(VIDEO)
fps = cap.get(cv2.CAP_PROP_FPS)
n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(f"Video: {n_frames} frames, {fps:.0f} fps, {w}x{h}")

# Check video at half size (smaller file).
writer = cv2.VideoWriter(CHECK_OUT,
                         cv2.VideoWriter_fourcc(*"mp4v"), fps, (w // 2, h // 2))

all_poses = []      # one (33, 3) array per frame
visibility = []     # one (33,) array per frame: how sure MediaPipe is (0..1)
missed = 0          # frames where no person was found

with mp_pose.Pose(model_complexity=2,        # 2 = most accurate (slowest)
                  smooth_landmarks=True,     # reduce jitter between frames
                  min_detection_confidence=0.5) as pose:
    while True:
        ok, frame = cap.read()
        if not ok:
            break                                         # end of video
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)      # OpenCV = BGR, MediaPipe wants RGB
        result = pose.process(rgb)

        if result.pose_world_landmarks is not None:
            lms = result.pose_world_landmarks.landmark    # a list of 33 landmarks, each has .x .y .z .visibility

            # TODO 1 (solved): 33 landmarks -> numpy array of shape (33, 3).
            # One [x, y, z] row per landmark.
            xyz = np.array([[lm.x, lm.y, lm.z] for lm in lms])

            vis = np.array([lm.visibility for lm in lms])
            mp_draw.draw_landmarks(frame, result.pose_landmarks, mp_pose.POSE_CONNECTIONS)
        else:
            missed += 1
            # TODO 2 (solved): MediaPipe found nobody in this frame.
            # We still need ONE pose per frame, or the timing breaks.
            # Copy the previous frame's pose. If this is the very first
            # frame there is nothing to copy, so use zeros (visibility 0 = "don't trust").
            if all_poses:
                xyz, vis = all_poses[-1].copy(), visibility[-1].copy()
            else:
                xyz, vis = np.zeros((33, 3)), np.zeros(33)

        all_poses.append(xyz)
        visibility.append(vis)
        writer.write(cv2.resize(frame, (w // 2, h // 2)))

cap.release()
writer.release()
from video_utils import to_h264
to_h264(CHECK_OUT)   # make it playable in any player/browser

poses = np.stack(all_poses)          # (T, 33, 3)
visibility = np.stack(visibility)    # (T, 33)
np.savez(POSE_OUT, video=VIDEO, poses=poses, visibility=visibility, fps=fps)

# ---------------------------------------------------------------
# Sanity checks: do the numbers look like a real human body?
# ---------------------------------------------------------------
print(f"Saved poses shape: {poses.shape}   (frames, landmarks, xyz)")
print(f"Frames with no person found: {missed}")

shoulder_w = np.linalg.norm(poses[:, L_SHOULDER] - poses[:, R_SHOULDER], axis=1)
hip_w = np.linalg.norm(poses[:, L_HIP] - poses[:, R_HIP], axis=1)
mid_sh = (poses[:, L_SHOULDER] + poses[:, R_SHOULDER]) / 2
mid_ank = (poses[:, L_ANKLE] + poses[:, R_ANKLE]) / 2
height = np.abs(mid_ank[:, 1] - mid_sh[:, 1])     # y axis points DOWN in MediaPipe

print(f"Shoulder width  (median): {np.median(shoulder_w):.2f} m   (real adult ~0.35-0.45)")
print(f"Hip width       (median): {np.median(hip_w):.2f} m   (real adult ~0.20-0.35)")
print(f"Shoulder-to-ankle height: {np.median(height):.2f} m   (real adult ~1.2-1.5)")
print(f"Average visibility:       {visibility.mean():.2f}      (1.0 = very sure)")
