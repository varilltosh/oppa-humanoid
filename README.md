# oppa-humanoid
# Video to Unitree G1 Dance: Motion Imitation Pipeline

This project takes a human dance video and teaches a simulated **Unitree G1 humanoid robot** to reproduce the movements.

The system combines human pose estimation, motion retargeting, physics simulation, and reinforcement learning to help the robot imitate human movements while maintaining balance.

The entire process is organized into five main stages.

## The Big Picture: One Pipeline, Five Stages

```text
                  dancevideo.mp4
                        |
                        | (1) video_to_pose.py
                        | Detect human body movements
                        v
               poses/dance_pose.npz
               (T frames x 33 points x 3D)
                        |
                        | (2) motions.py
                        | Convert human movements
                        | into robot movements
                        v
               motions/dance_g1.npz
               (qpos, qvel, fps)
               [Reference Motion]
                        |
                        | (3) g1_dance_env.py
                        | Simulation environment
                        | and reward system
                        |
                        | (4) train.py
                        | Train the robot using PPO
                        v
             models/<run_name>/final/
                  model.zip
                  vecnormalize.pkl
                  [Trained Policy]
                        |
                        | (5) play.py
                        | Run the trained robot
                        v
                    videos/*.mp4
```

**Key idea:** Each stage saves its results to a file, which becomes the input for the next stage. This modular design allows individual stages to be repeated without running the entire pipeline again.

## Helper Files

| File | Purpose |
|---|---|
| `look_at_g1.py` | Inspects the robot model, including its 29 motors, joint limits, and behavior with motors enabled or disabled. |
| `video_utils.py` | Converts video recordings into H.264 format for better compatibility with common video players. |

---

## Stage 1: Human Pose Detection

**File:** `video_to_pose.py`

The first stage analyzes the human dance video and identifies how the body moves.

The system uses **MediaPipe Pose**, a pre-trained model that detects 33 body landmarks, including the shoulders, elbows, hips, knees, and ankles.

For each video frame, the model estimates the 3D position (X, Y, and Z) of each landmark.

If a person cannot be detected in a particular frame, the system reuses the previous frame's pose to maintain consistent timing.

**Output:**
- `poses/dance_pose.npz` – Contains the detected human body positions with a shape of `(T, 33, 3)`.
- `pose_check.mp4` – A visual check of the detected body skeleton.

The system also checks basic body measurements, such as shoulder width, hip width, and height, to verify that the extracted positions are reasonable.

**In simple terms:** This stage watches the video and identifies the positions of the human body parts.

## Stage 2: Motion Retargeting

**File:** `motions.py`

The next stage transfers the extracted human movements to the Unitree G1.

This process is called **motion retargeting**. Since humans and robots have different body proportions and joint structures, their movements cannot be copied directly.

The system performs four main operations:

### 1. Coordinate Conversion

`mp_to_mujoco` converts the coordinate system used by MediaPipe into the coordinate system used by MuJoCo.

MediaPipe uses Y as the downward direction, while MuJoCo uses:
- X: Forward
- Y: Left
- Z: Up

### 2. Skeleton Rescaling

`rescale_skeleton` adjusts the human skeleton to match the robot's body proportions.

It preserves the general direction of each body segment while using the robot's actual bone lengths. This helps generate movements that are physically suitable for the G1.

### 3. Inverse Kinematics (IK)

`solve_ik` calculates the robot's joint angles based on the desired positions of its body parts, such as the hands and feet.

The system uses **Damped Least Squares (DLS)**, an iterative method that makes small corrections to find suitable joint angles.

It uses the Jacobian to estimate how small joint movements affect the position of different body parts.

Additional constraints include:
- Keeping the soles of the feet flat.
- Gently guiding unused joints toward their resting positions.
- Respecting the robot's joint limits.
- Trying different starting configurations to find a better solution and avoid unnatural poses.

### 4. Motion Post-processing

After calculating the joint angles, the system improves the motion quality by:
- Applying a Savitzky-Golay filter to smooth sudden changes in joint angles.

<!-- TODO: Add the remaining post-processing steps after verifying the implementation. -->

**Output:**

`motions/dance_g1.npz`

This file contains:
- `qpos` – Robot joint positions.
- `qvel` – Robot joint velocities.
- `fps` – Motion playback frame rate.

This output is called the **reference motion**. It describes how the robot is expected to move during the dance.

**In simple terms:** This stage translates human movements into robot movements that match the G1's physical structure.

## Stage 3: Simulation Environment and Reward System

**File:** `g1_dance_env.py`

Before the robot can perform the dance, it needs a virtual environment where it can practise safely.

This stage uses **MuJoCo** to simulate the Unitree G1, including gravity, motor behavior, body movement, and contact with the ground.

It also defines the robot's observations, actions, and reward system.

The robot receives information about its current physical condition and compares it with the reference dance movement.

The reward system evaluates how well the robot performs. For example:
- Does it follow the target joint positions?
- Are its hands and feet in the correct positions?
- Does it maintain its body height and orientation?
- Are its movements smooth?

The environment also defines conditions that terminate a training attempt, such as falling or losing too much balance.

**In simple terms:** This stage creates the virtual practice environment and decides how the robot's performance is evaluated.

## Stage 4: Reinforcement Learning Training

**File:** `train.py`

This is where the robot learns how to perform the dance more effectively.

The project uses **Proximal Policy Optimization (PPO)**, a reinforcement learning algorithm that improves the robot's decisions through repeated practice.

The training process follows a continuous learning loop:

1. **Observe:** The AI receives information about the robot's current condition.
2. **Act:** The AI makes adjustments to the target joint positions.
3. **Simulate:** MuJoCo calculates the robot's physical movements.
4. **Evaluate:** The reward system measures how well the robot performed.
5. **Improve:** PPO updates the AI to encourage better actions in future attempts.

The system uses two neural networks:

- **Actor:** Decides which actions the robot should take.
- **Critic:** Estimates how much future reward the robot can achieve and helps guide the learning process.

Rather than learning the dance from scratch, the robot starts with the reference motion from Stage 2. PPO teaches it how to make corrections to follow that motion while maintaining better stability.

**Output:**

The trained model is saved in `models/<run_name>/final/`.

| File | Purpose |
|---|---|
| `model.zip` | Contains the trained AI policy. |
| `vecnormalize.pkl` | Stores observation normalization settings required to use the trained policy correctly. |

**In simple terms:** The robot practises repeatedly, learns from its mistakes, and improves its ability to dance without falling.

## Stage 5: Robot Execution and Video Recording

**File:** `play.py`

After training is complete, the system loads the trained policy and runs the robot in the simulation environment.

During execution, the robot continuously:
1. Observes its current physical condition.
2. Compares its condition with the reference dance movement.
3. Makes corrections to its target joint positions.
4. Executes the next movement.

Unlike the training stage, the trained policy normally does not update its learning parameters during execution. It uses what it has already learned.

The system can also record the robot's performance for later evaluation.

**Output:**
- `videos/*.mp4` – Recorded videos of the robot performing the dance.

**In simple terms:** This is the final stage where the trained Unitree G1 performs the dance using its learned policy.

---

## Re-running Individual Stages

One advantage of this architecture is that each stage works independently through saved output files.

For example:
- If the human pose detection is changed, rerun Stage 1 and the following stages.
- If the motion retargeting is adjusted, Stage 1 does not need to be repeated. Start again from Stage 2.
- If the reward system or training parameters are changed, the existing reference motion can be reused.
- If only the video recording needs to be changed, run Stage 5 using the existing trained model.

This modular approach makes development, testing, and debugging easier.

## Final Concept

The main idea behind this project is to separate **motion generation** from **motion control**.

- **Motion Retargeting** determines what movement the robot should perform.
- **Reinforcement Learning** teaches the robot how to perform that movement while responding to its physical condition.

Think of it like a human dancer: the reference motion is the choreography, while the trained AI acts like the dancer's sense of balance and ability to adjust movements.

By combining these two approaches, the project aims to make the Unitree G1 imitate human dance movements in a more stable and controlled way.
