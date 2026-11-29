"""
Step 5: Train the dancing AI with PPO.

Every run gets its OWN folder  models/<name>_<date-time>/  so nothing is ever overwritten.
Inside:
    config.json            all settings used (for the judges / to repeat a run)
    checkpoints/           model + normalizer saved every --save-every steps
    final/model.zip        the trained policy
    final/vecnormalize.pkl observation normalizer (needed to run the policy!)
    tb/                    TensorBoard logs (graphs)

Examples:
    .venv/bin/python train.py                                   # default: 20M steps on GPU
    .venv/bin/python train.py --steps 2e6 --name quicktest      # short test run
    .venv/bin/python train.py --resume models/xxx/final --steps 10e6   # continue training
    .venv/bin/python train.py --resume models/xxx/checkpoints/ppo_4000000_steps.zip --steps 16e6  # after a crash
    .venv/bin/tensorboard --logdir models                       # watch graphs in the browser
"""
import os
import json
import time
import argparse
from datetime import datetime

import warnings
import numpy as np
import torch

# SB3 warns that MLP policies are "primarily intended to run on the CPU".
# We MEASURED this machine: GPU 4027 steps/s vs CPU 2140 steps/s -> GPU wins here.
warnings.filterwarnings("ignore", message="You are trying to run PPO on the GPU")
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, VecNormalize
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback

from g1_dance_env import G1DanceEnv


def parse_args():
    p = argparse.ArgumentParser(description="Train the G1 dance policy with PPO")
    # --- run setup ---
    p.add_argument("--name", default="dance", help="run name (folder prefix)")
    p.add_argument("--out", default="models", help="parent folder for runs")
    p.add_argument("--steps", type=float, default=20e6, help="total env steps to train")
    p.add_argument("--envs", type=int, default=16, help="parallel environments (CPU processes)")
    p.add_argument("--device", default="cuda", help="cuda or cpu (where the neural network runs)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", default=None, help="folder with model.zip + vecnormalize.pkl, OR a checkpoint .zip")
    p.add_argument("--save-every", type=float, default=1e6, help="checkpoint every N steps")
    # --- PPO knobs ---
    p.add_argument("--lr", type=float, default=None,
                   help="learning rate (new run default 3e-4; on --resume, set it to CHANGE the old one)")
    p.add_argument("--n-steps", type=int, default=256, help="steps per env per update (rollout)")
    p.add_argument("--batch", type=int, default=4096, help="minibatch size")
    p.add_argument("--epochs", type=int, default=5, help="passes over each rollout")
    p.add_argument("--gamma", type=float, default=0.99, help="how much future rewards count")
    p.add_argument("--clip", type=float, default=0.2, help="PPO clip range")
    p.add_argument("--ent", type=float, default=0.0, help="entropy bonus (more exploration)")
    p.add_argument("--log-std", type=float, default=-1.0, help="initial action noise (log std)")
    p.add_argument("--net", default="512,256,128", help="hidden layer sizes")
    # --- environment knobs ---
    p.add_argument("--action-scale", type=float, default=0.4, help="max correction (rad) on top of the dance")
    p.add_argument("--max-seconds", type=float, default=10.0, help="episode length limit")
    p.add_argument("--motion", default="motions/dance_g1.npz", help="reference motion file")
    p.add_argument("--no-heading-obs", action="store_true",
                   help="hide the compass (yaw error) from the robot, like run1")
    p.add_argument("--max-yaw-err", type=float, default=60.0,
                   help="end the try if turned more than this many degrees away (0 = off)")
    return p.parse_args()


class DanceStatsCallback(BaseCallback):
    """Logs dance-specific numbers to TensorBoard: survival time, fall rate, reward parts."""
    PARTS = ("pose", "vel", "key", "root", "smooth")

    def __init__(self, dt):
        super().__init__()
        self.dt = dt
        self._reset()

    def _reset(self):
        self.sums = {p: 0.0 for p in self.PARTS}
        self.count, self.falls, self.ends, self.ep_steps = 0, 0, 0, []

    def _on_step(self):
        for info in self.locals["infos"]:
            for p in self.PARTS:
                if p in info:
                    self.sums[p] += info[p]
            self.count += 1
            if "episode" in info:                      # added by VecMonitor at episode end
                self.ends += 1
                self.falls += int(info.get("fell", False))
                self.ep_steps.append(info["episode"]["l"])
        return True

    def _on_rollout_end(self):
        if self.count:
            for p in self.PARTS:
                self.logger.record(f"dance/reward_{p}", self.sums[p] / self.count)
        if self.ends:
            self.logger.record("dance/fall_rate", self.falls / self.ends)
            self.logger.record("dance/survive_seconds", float(np.mean(self.ep_steps)) * self.dt)
        self._reset()


def env_kwargs(args):
    """Everything that defines the training world. Saved in config.json so play.py can rebuild it."""
    return dict(motion_file=args.motion, action_scale=args.action_scale,
                max_seconds=args.max_seconds, heading_obs=not args.no_heading_obs,
                max_yaw_err=(args.max_yaw_err or None))


def resume_paths(resume):
    """Return (model.zip, vecnormalize.pkl) for a final/ folder or a checkpoint file."""
    if resume.endswith(".zip"):                          # checkpoints/ppo_4000000_steps.zip
        folder, name = os.path.split(resume)
        vec = os.path.join(folder, name.replace("ppo_", "ppo_vecnormalize_").replace(".zip", ".pkl"))
        return resume, vec
    return os.path.join(resume, "model.zip"), os.path.join(resume, "vecnormalize.pkl")


def make_env(rank, seed, kwargs):
    def _init():
        env = G1DanceEnv(**kwargs)
        env.reset(seed=seed + rank)
        return env
    return _init


def quick_eval(model, vecnorm_path, args, episodes=5):
    """Run the trained policy (no randomness) from random dance moments."""
    from stable_baselines3.common.vec_env import DummyVecEnv
    env = DummyVecEnv([make_env(1000, args.seed, env_kwargs(args))])
    env = VecNormalize.load(vecnorm_path, env)
    env.training, env.norm_reward = False, False
    lengths, rewards, falls = [], [], 0
    for _ in range(episodes):
        obs, done, steps, total = env.reset(), False, 0, 0.0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, r, done, info = env.step(action)
            steps, total = steps + 1, total + float(r[0])
        falls += int(info[0].get("fell", False))
        lengths.append(steps * env.get_attr("dt")[0])
        rewards.append(total / steps)
    print(f"Quick eval ({episodes} episodes): survives {np.mean(lengths):.2f} s, "
          f"reward/step {np.mean(rewards):.3f}, falls {falls}/{episodes}")


def main():
    args = parse_args()
    run_dir = os.path.join(args.out, f"{args.name}_{datetime.now():%Y%m%d_%H%M%S}")
    os.makedirs(run_dir, exist_ok=False)               # never reuse/overwrite a folder
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(dict(vars(args), env_kwargs=env_kwargs(args)), f, indent=2)

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available -> using CPU")
        device = "cpu"
    print(f"Run folder: {run_dir}")

    # "fork" = each simulator process starts as a COPY of this one and shares its memory
    # (libraries are loaded once). The default ("forkserver") made every process load
    # PyTorch again -> 16 copies -> the laptop ran out of RAM and Linux killed training.
    # Fork BEFORE touching CUDA (copying a process that already started CUDA is unsafe).
    env = SubprocVecEnv([make_env(i, args.seed, env_kwargs(args))
                         for i in range(args.envs)], start_method="fork")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))
    env = VecMonitor(env)
    if args.resume:
        model_path, vec_path = resume_paths(args.resume)
        env = VecNormalize.load(vec_path, env)
        env.training, env.norm_reward = True, True
    else:
        env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=args.gamma)

    if args.resume:
        model = PPO.load(model_path, env=env, device=device,
                         tensorboard_log=os.path.join(run_dir, "tb"))
        print(f"Resumed from {args.resume}")
        if args.lr is not None:            # calmer learning after instability (approx_kl spikes)
            model.learning_rate = args.lr
            model._setup_lr_schedule()
            print(f"Learning rate changed to {args.lr}")
    else:
        net = [int(x) for x in args.net.split(",")]
        model = PPO(
            "MlpPolicy", env,
            learning_rate=args.lr or 3e-4, n_steps=args.n_steps, batch_size=args.batch,
            n_epochs=args.epochs, gamma=args.gamma, gae_lambda=0.95,
            clip_range=args.clip, ent_coef=args.ent, vf_coef=0.5, max_grad_norm=1.0,
            policy_kwargs=dict(net_arch=dict(pi=net, vf=net), activation_fn=torch.nn.ELU,
                               log_std_init=args.log_std),
            tensorboard_log=os.path.join(run_dir, "tb"),
            device=device, seed=args.seed, verbose=0,
        )

    dt = env.get_attr("dt")[0]
    callbacks = [
        DanceStatsCallback(dt),
        CheckpointCallback(save_freq=max(int(args.save_every) // args.envs, 1),
                           save_path=os.path.join(run_dir, "checkpoints"),
                           name_prefix="ppo", save_vecnormalize=True),
    ]

    t0, steps0 = time.time(), model.num_timesteps     # steps0 > 0 when resuming
    try:
        model.learn(total_timesteps=int(args.steps), callback=callbacks,
                    progress_bar=True, reset_num_timesteps=not args.resume)
    except KeyboardInterrupt:
        print("\nStopped by you (Ctrl+C). Saving what we have...")

    final = os.path.join(run_dir, "final")
    os.makedirs(final, exist_ok=True)
    model.save(os.path.join(final, "model.zip"))
    env.save(os.path.join(final, "vecnormalize.pkl"))
    mins = (time.time() - t0) / 60
    print(f"Saved {final}   ({model.num_timesteps:,} steps in {mins:.1f} min, "
          f"{(model.num_timesteps - steps0) / max(mins * 60, 1):.0f} steps/s)")
    env.close()

    quick_eval(model, os.path.join(final, "vecnormalize.pkl"), args)


if __name__ == "__main__":
    main()
