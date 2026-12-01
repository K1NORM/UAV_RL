"""
Soft Actor-Critic (Stable-Baselines3) for AirSim drone obstacle avoidance, Gymnasium env,
N PARALLEL environments (default 10): one AirSim/Unreal instance per environment, each on
its own RPC port (base, base+1, ..., base+N-1), driven through SubprocVecEnv.

Observation (Dict): "image" uint8 (4+K,64,64) = RGB + depth + K one-hot segmentation classes,
    "vec" float32 (10,) = goal direction in body frame (3) + goal distance (1) + body velocity (3)
    + roll, pitch (2) + altitude (1).   With --no-seg the image is the old (4,64,64).
Action (Box[-1,1]^4, continuous):
    0 roll   -> commanded roll  (+ = bank right)
    1 pitch  -> commanded forward tilt (+ = tilt forward / nose down, accelerates forward)
    2 yaw rate  (+ = turn right)
    3 climb  (+ = up), converted to an altitude target
Sent straight to the flight controller (moveByRollPitchYawrateZAsync). The sign of the API
roll / pitch / yaw-rate is auto-calibrated once at start-up (on the first instance).

SEGMENTATION (ground truth from AirSim, ImageType.Segmentation):
    Classes (channel order): ground, obstacle, then any --seg-extra classes. Sky / unlabelled
    pixels are 0 in every channel. At the first reset() each env (a) assigns AirSim object IDs by
    mesh-name regex (everything -> obstacle, then ground regex, then the extras), and (b) works
    out the RGB colour AirSim paints for each ID by itself (no palette file needed), so channel
    order / BGR-vs-RGB can never silently go wrong.
    1) See your mesh names:   python airsim_sac.py --mode list-objects
    2) Pick regexes, e.g.:    --seg-ground "Landscape[\\w]*|Floor[\\w]*|Ground[\\w]*"
                              --seg-extra "tree=Tree[\\w]*|Foliage[\\w]*" --seg-extra "pole=Pole[\\w]*"

Reward (v2, anti-loiter): progress toward the goal (retreat costs more than approach earns),
stall penalty when the closing speed is below --v-min, larger time penalty, crash penalty never
cheaper than hovering until timeout, obstacle-proximity penalty that fades near the goal.

RANDOM GOALS: a new goal is drawn from a verified goal bank (goals.json) at the start of EVERY episode.

0) Start ONE AirSim instance and build the goal bank (probes random points: teleport + depth clearance):
    python airsim_sac.py --mode build-goals --n-goals 200 --goal-box 20 90 -40 40 -10 -2
    (open goals_map.png to check it; add --verify-fly for a slow straight-line flight check)
1) Start the AirSim instances (see launch_airsim.py), 2) then:
    python airsim_sac.py --mode train --goal-file goals.json --n-envs 10 --max-ep-steps 250 --goal-radius 3.0 --dashboard
  Fixed goal instead (old behaviour):
    python airsim_sac.py --mode train --goal 60 10 -3 --n-envs 10 --max-ep-steps 250 --goal-radius 3.0 --dashboard
  RESUME an earlier run (loads <ckpt>, keeps TensorBoard curves going, trains 100k more steps):
    python airsim_sac.py --mode train --goal-file goals.json --n-envs 10 --max-ep-steps 250 --goal-radius 3.0 \
        --resume --extra-steps 100000 --dashboard
    python airsim_sac.py --mode eval  --goal 60 10 -3 --ckpt sac_airsim_seg.zip --dashboard
    tensorboard --logdir runs

NOTE: adding / removing segmentation classes changes the image channel count, so old checkpoints
and replay buffers are NOT compatible. The default checkpoint is sac_airsim_seg.zip with seg and
sac_airsim.zip with --no-seg, and replay buffers are tagged with the channel count.

Replay buffer: saved atomically (temp file + rename) so an interrupted save can never leave an
empty / truncated buffer; an unreadable buffer on --resume is skipped instead of crashing.
When stopping training press Ctrl+C ONCE and wait for the "saved ..." line.

pip install numpy msgpack-rpc-python
pip install airsim opencv-python torch tensorboard stable-baselines3 gymnasium
"""
import argparse, csv, json, math, os, pickle, shutil, time
from collections import deque
import airsim, cv2, numpy as np
import gymnasium as gym
from gymnasium import spaces
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

IMG = 64
VEC_DIM = 10
ACTION_NAMES = ["roll", "pitch", "yaw rate", "climb"]
FONT = cv2.FONT_HERSHEY_SIMPLEX
DEV = "cuda" if torch.cuda.is_available() else "cpu"
STOP_FILE = "STOP_TRAINING"   # created by pressing q / Esc in the dashboard window
REWARD_VERSION = 2            # replay buffers are tagged with this; old-reward buffers are ignored
START = (0.0, 0.0, -2.0)      # default start position (NED), also used by the goal-bank builder

# ---- segmentation
SEG_ALL = r"[\w]*"            # regex matching every mesh (used for the catch-all "obstacle" class)
SEG_GROUND_DEFAULT = r"Landscape[\w]*|Floor[\w]*|Ground[\w]*|Road[\w]*|Terrain[\w]*"
SEG_BASE_ID = 254             # temporary ID used while discovering colours
SEG_VIS = [(60, 170, 60), (60, 60, 210), (0, 200, 255), (255, 130, 0),   # BGR colours, dashboard only
           (200, 0, 200), (200, 200, 0), (120, 120, 255), (160, 255, 160)]

# ---- attitude control scaling
TILT_MAX_DEG = 18.0       # |action| = 1 -> this much roll / forward tilt
YAW_RATE_MAX = 1.0        # rad/s at |action| = 1
ALT_LEAD = 1.5            # m: altitude target offset at |climb action| = 1
Z_CEIL = 30.0             # max altitude (m)
Z_FLOOR = -0.5            # never command a z target below this (NED, ground side)
ACT_SMOOTH = 0.6          # 0..1 low-pass on actions (1 = no smoothing)
FLIP_DEG = 70.0           # terminate if |roll| or |pitch| exceeds this
V_NORM = 4.0              # m/s used to normalise the velocity observation


# ------------------------------------------------------ quaternion helpers
# Quaternions are numpy arrays (w, x, y, z); frame is AirSim NED (z points down,
# positive yaw about +z turns the drone to the right).
def q_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([aw*bw - ax*bx - ay*by - az*bz,
                     aw*bx + ax*bw + ay*bz - az*by,
                     aw*by - ax*bz + ay*bw + az*bx,
                     aw*bz + ax*by - ay*bx + az*bw])

def q_conj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])

def q_norm(q):
    return q / np.linalg.norm(q)

def q_axis_angle(axis, ang):
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    return np.concatenate([[math.cos(ang / 2)], math.sin(ang / 2) * axis])

def q_rotate(q, v):                      # v_rotated = q * v * q^-1
    return q_mul(q_mul(q, np.concatenate([[0.0], v])), q_conj(q))[1:]

def q_yaw(q):
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

def q_from_yaw(yaw):
    return q_axis_angle([0, 0, 1], yaw)

def q_rpy(q):                            # aerospace: +pitch = nose up, +roll = right wing down
    w, x, y, z = q
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw


# ----------------------------------------------------------------- env
class AirSimEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, goal=None, goal_radius=2.0, max_steps=500, dt=0.3,
                 start=START, k_prog=0.1, w_prox=0.1, safe_dist=3.0,
                 w_time=0.03, w_smooth=0.01, r_collide=-10.0, r_goal=10.0,
                 w_stall=0.05, v_min=1.0, retreat_mult=1.5, prox_fade=4.0,
                 ip="127.0.0.1", port=41451, dashboard=False,
                 pitch_sign=0, roll_sign=0, yaw_sign=0, goal_bank=None,
                 seg_classes=None):
        super().__init__()
        self.c = airsim.MultirotorClient(ip=ip, port=port)
        self.c.confirmConnection()
        self.dt, self.max_steps, self.start = dt, max_steps, start
        self.goal = None if goal is None else np.array(goal, np.float64)  # NED (x, y, z)
        # random goals: a new one is drawn from this bank at every reset()
        self.goal_bank = None if goal_bank is None else np.asarray(goal_bank, np.float64)
        if self.goal_bank is not None and self.goal is None:
            self.goal = self.goal_bank[0].copy()           # placeholder until the first reset
        self.goal_radius = goal_radius
        self.k_prog, self.w_prox, self.safe_dist = k_prog, w_prox, safe_dist
        self.w_time, self.w_smooth = w_time, w_smooth
        self.r_collide, self.r_goal = r_collide, r_goal
        self.w_stall, self.v_min = w_stall, v_min
        self.retreat_mult, self.prox_fade = retreat_mult, prox_fade

        # segmentation: list of (name, regex); class k gets AirSim object ID k + 1
        self.seg_classes = list(seg_classes) if seg_classes else []
        self.seg = len(self.seg_classes) > 0
        self.seg_k = len(self.seg_classes)
        self.seg_names = [n for n, _ in self.seg_classes]
        self.seg_colors = None                        # filled by _calibrate_seg() at the first reset
        self.n_ch = 4 + self.seg_k

        self.action_space = spaces.Box(-1.0, 1.0, (4,), np.float32)
        self.observation_space = spaces.Dict({
            "image": spaces.Box(0, 255, (self.n_ch, IMG, IMG), np.uint8),
            "vec": spaces.Box(-1.0, 1.0, (VEC_DIM,), np.float32)})

        # API sign: +1 if a positive API value gives forward / right / clockwise motion
        self.pitch_sign = pitch_sign if pitch_sign else -1
        self.roll_sign = roll_sign if roll_sign else 1
        self.yaw_sign = yaw_sign if yaw_sign else 1

        self.steps = self.ep = self.total = 0
        self.ep_r = 0.0
        self.prev_dist, self.center_depth = 0.0, 20.0
        self.p, self.v_world = np.zeros(3), np.zeros(3)
        self.q = np.array([1.0, 0, 0, 0])
        self.act = np.zeros(4, np.float32)        # smoothed action actually applied
        self.prev_a = np.zeros(4, np.float32)     # previous raw action
        self.roll_cmd = self.tilt_f = self.yaw_rate_cmd = 0.0
        self.dash = Dashboard(self) if dashboard else None

    @property
    def pitch_cmd(self):                           # aerospace sign: + = nose up
        return -self.tilt_f

    # ---------------------------------------------------------- segmentation
    def _apply_seg_ids(self):
        """Assign AirSim object IDs by mesh-name regex. The catch-all class goes first so the
        more specific regexes override it."""
        order = sorted(range(self.seg_k), key=lambda k: self.seg_classes[k][1] != SEG_ALL)
        for k in order:
            self.c.simSetSegmentationObjectID(self.seg_classes[k][1], k + 1, True)

    def _grab_seg_raw(self):
        r = self.c.simGetImages([airsim.ImageRequest("0", airsim.ImageType.Segmentation,
                                                     False, False)])[0]
        return np.frombuffer(r.image_data_uint8, np.uint8).reshape(r.height, r.width, -1)[:, :, :3]

    def _calibrate_seg(self):
        """Discover the colour AirSim paints for each class ID. Paint the whole scene with ID a,
        then with ID b: the pixels that changed are scene objects (sky does not change) and their
        most common colour in the second image is the colour of ID b."""
        c = self.c

        def grab(obj_id):
            c.simSetSegmentationObjectID(SEG_ALL, obj_id, True)
            time.sleep(0.05)
            return self._grab_seg_raw()

        base = grab(SEG_BASE_ID)
        colors = []
        for k in range(self.seg_k):
            img = grab(k + 1)
            changed = np.any(img != base, axis=-1)
            if changed.sum() < 20:
                raise RuntimeError("[seg] no scene objects visible from the start pose, cannot "
                                   "calibrate segmentation colours (check the start position / map)")
            vals, counts = np.unique(img[changed], axis=0, return_counts=True)
            colors.append(tuple(int(v) for v in vals[counts.argmax()]))
        if len(set(colors)) != len(colors):
            raise RuntimeError(f"[seg] class colours are not unique: {colors}")
        self.seg_colors = colors
        self._apply_seg_ids()                      # now the real class assignment
        print(f"[seg] classes {self.seg_names} -> colours {colors}", flush=True)

    def _seg_onehot(self, resp):
        raw = np.frombuffer(resp.image_data_uint8, np.uint8).reshape(resp.height, resp.width, -1)[:, :, :3]
        raw = cv2.resize(raw, (IMG, IMG), interpolation=cv2.INTER_NEAREST)   # NEAREST: never blend IDs
        out = np.zeros((self.seg_k, IMG, IMG), np.uint8)
        for k, col in enumerate(self.seg_colors):
            out[k][np.all(raw == col, axis=-1)] = 255
        return out

    # ---------------------------------------------------------- state / obs
    def _state(self):
        k = self.c.getMultirotorState().kinematics_estimated
        p, o, v = k.position, k.orientation, k.linear_velocity
        self.p = np.array([p.x_val, p.y_val, p.z_val])
        self.v_world = np.array([v.x_val, v.y_val, v.z_val])
        self.q = q_norm(np.array([o.w_val, o.x_val, o.y_val, o.z_val]))

    def _body_vel(self):
        return q_rotate(q_conj(q_from_yaw(q_yaw(self.q))), self.v_world)   # x fwd, y right, z down

    def goal_dist(self, p):
        return float(np.linalg.norm(np.asarray(p) - self.goal))

    def _goal_vec(self):
        if self.goal is None:
            return np.zeros(4, np.float32)
        d = self.goal - self.p
        dist = float(np.linalg.norm(d))
        b = q_rotate(q_conj(q_from_yaw(q_yaw(self.q))), d)      # world -> body (yaw)
        return np.array([*(b / (dist + 1e-6)), min(dist, 100.0) / 100.0], np.float32)

    def _observe(self):
        self._state()
        reqs = [airsim.ImageRequest("0", airsim.ImageType.Scene, False, False),
                airsim.ImageRequest("0", airsim.ImageType.DepthPerspective, True, False)]
        if self.seg:
            reqs.append(airsim.ImageRequest("0", airsim.ImageType.Segmentation, False, False))
        rs = self.c.simGetImages(reqs)                        # one RPC, all frames from the same tick
        rgb = np.frombuffer(rs[0].image_data_uint8, np.uint8)
        rgb = rgb.reshape(rs[0].height, rs[0].width, -1)[:, :, :3]
        rgb = cv2.resize(rgb, (IMG, IMG), interpolation=cv2.INTER_AREA)
        dep = airsim.list_to_2d_float_array(rs[1].image_data_float,
                                            rs[1].width, rs[1].height)
        dep = np.clip(dep, 0, 20)                             # meters, cap 20
        h, w = dep.shape                                       # center crop (middle third)
        ctr = dep[h // 3: 2 * h // 3, w // 3: 2 * w // 3]
        self.center_depth = float(np.percentile(ctr, 5))      # robust "closest ahead"
        dep = cv2.resize(dep / 20.0, (IMG, IMG), interpolation=cv2.INTER_AREA)
        dep = (dep * 255).astype(np.uint8)[:, :, None]
        img = np.concatenate([rgb, dep], axis=2).transpose(2, 0, 1)         # (4,H,W)
        if self.seg:
            img = np.concatenate([img, self._seg_onehot(rs[2])], axis=0)    # (4+K,H,W)
        img = np.ascontiguousarray(img)

        roll, pitch, _ = q_rpy(self.q)
        vec = np.concatenate([
            self._goal_vec(),
            np.clip(self._body_vel() / V_NORM, -1, 1),
            [np.clip(roll / (math.pi / 4), -1, 1), np.clip(pitch / (math.pi / 4), -1, 1)],
            [np.clip(-self.p[2] / Z_CEIL, -1, 1)]]).astype(np.float32)
        return {"image": img, "vec": vec}

    # ------------------------------------------------------------ calibration
    def _takeoff_to_start(self):
        c = self.c
        c.reset()
        c.enableApiControl(True)
        c.armDisarm(True)
        c.takeoffAsync().join()
        c.moveToPositionAsync(*self.start, 2).join()
        c.hoverAsync().join()

    def calibrate(self):
        """Find which sign of API pitch / roll / yaw-rate gives forward / right / clockwise."""
        c = self.c
        self._takeoff_to_start()
        self._state()
        yaw, z, test = q_yaw(self.q), float(self.p[2]), 0.15

        c.moveByRollPitchYawZAsync(0.0, test, yaw, z, 0.8).join()
        self._state(); vf = self._body_vel()[0]
        c.moveByVelocityAsync(0, 0, 0, 1.5).join()

        c.moveByRollPitchYawZAsync(test, 0.0, yaw, z, 0.8).join()
        self._state(); vr = self._body_vel()[1]
        c.moveByVelocityAsync(0, 0, 0, 1.5).join()

        self._state(); y0 = q_yaw(self.q)
        c.moveByRollPitchYawrateZAsync(0.0, 0.0, 0.5, z, 0.8).join()
        self._state(); dy = math.atan2(math.sin(q_yaw(self.q) - y0), math.cos(q_yaw(self.q) - y0))
        c.moveByVelocityAsync(0, 0, 0, 1.0).join()

        if abs(vf) > 0.05: self.pitch_sign = 1 if vf > 0 else -1
        else: print("[calib] pitch test inconclusive, keeping", self.pitch_sign)
        if abs(vr) > 0.05: self.roll_sign = 1 if vr > 0 else -1
        else: print("[calib] roll test inconclusive, keeping", self.roll_sign)
        if abs(dy) > 0.02: self.yaw_sign = 1 if dy > 0 else -1
        else: print("[calib] yaw test inconclusive, keeping", self.yaw_sign)
        print(f"[calib] pitch_sign {self.pitch_sign:+d} (fwd vel {vf:+.2f}), "
              f"roll_sign {self.roll_sign:+d} (right vel {vr:+.2f}), "
              f"yaw_sign {self.yaw_sign:+d} (dyaw {math.degrees(dy):+.1f} deg)", flush=True)

    # ------------------------------------------------------------ gym API
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._takeoff_to_start()
        if self.seg and self.seg_colors is None:       # once per env, needs the drone in the air
            self._calibrate_seg()
        if self.goal_bank is not None:                 # NEW RANDOM GOAL EVERY EPISODE
            self.goal = self.goal_bank[self.np_random.integers(len(self.goal_bank))].copy()
        self.steps, self.ep_r = 0, 0.0
        self.ep += 1
        self.act[:] = 0.0
        self.prev_a[:] = 0.0
        self.roll_cmd = self.tilt_f = self.yaw_rate_cmd = 0.0
        obs = self._observe()
        if self.seg and not obs["image"][4:].any():    # IDs lost (e.g. map reload)? reassign, retry once
            print("[seg] empty segmentation at reset -> re-applying object IDs", flush=True)
            self._apply_seg_ids()
            time.sleep(0.05)
            obs = self._observe()
        if self.goal is not None:
            self.prev_dist = self.goal_dist(self.p)
        if self.dash:
            self.dash.new_episode()
        return obs, {}

    def step(self, action):
        self.steps += 1
        self.total += 1
        a = np.clip(np.asarray(action, np.float32).reshape(4), -1.0, 1.0)
        self.act += ACT_SMOOTH * (a - self.act)                # low-pass: avoids twitchy attitude
        tmax = math.radians(TILT_MAX_DEG)
        self.roll_cmd = float(self.act[0]) * tmax              # + = bank right
        self.tilt_f = float(self.act[1]) * tmax                # + = forward tilt (nose down)
        self.yaw_rate_cmd = float(self.act[2]) * YAW_RATE_MAX  # + = turn right
        z_cmd = float(np.clip(self.p[2] - float(self.act[3]) * ALT_LEAD, -Z_CEIL, Z_FLOOR))

        self.c.moveByRollPitchYawrateZAsync(
            self.roll_sign * self.roll_cmd, self.pitch_sign * self.tilt_f,
            self.yaw_sign * self.yaw_rate_cmd, z_cmd, self.dt).join()

        obs = self._observe()
        x, y, z = (float(t) for t in self.p)
        ci = self.c.simGetCollisionInfo()
        collided = bool(ci.has_collided)
        roll, pitch, _ = q_rpy(self.q)
        flipped = abs(math.degrees(roll)) > FLIP_DEG or abs(math.degrees(pitch)) > FLIP_DEG
        dist = self.goal_dist((x, y, z)) if self.goal is not None else None
        reached = dist is not None and dist <= self.goal_radius

        # ---- reward v2: reach the goal fast, never profit from loitering
        remaining = self.max_steps - self.steps
        idle = self.w_time + (self.w_stall if self.goal is not None else 0.0)  # cost/step of doing nothing useful

        if collided or flipped:
            # a crash must never be cheaper than hovering until timeout
            r = min(self.r_collide, -idle * remaining)
        else:
            r = -self.w_time
            r -= self.w_smooth * float(np.sum((a - self.prev_a) ** 2))   # discourage jerky commands
            fade = 1.0
            if dist is not None:
                prog = self.prev_dist - dist                             # > 0 = got closer
                r += self.k_prog * (prog if prog > 0 else self.retreat_mult * prog)  # retreat costs more
                gdir = (self.goal - self.p) / (dist + 1e-6)
                closing = float(np.dot(self.v_world, gdir))              # m/s toward the goal
                r -= self.w_stall * float(np.clip((self.v_min - closing) / self.v_min, 0.0, 1.0))
                fade = float(np.clip((dist - self.goal_radius) / self.prox_fade, 0.0, 1.0))
            if self.center_depth < self.safe_dist:                       # proximity penalty, faded near goal
                r -= fade * self.w_prox * (self.safe_dist - self.center_depth) / self.safe_dist
            if reached:
                r += self.r_goal
        if dist is not None:
            self.prev_dist = dist
        self.prev_a = a
        self.ep_r += r

        terminated = collided or flipped or reached
        truncated = (not terminated) and self.steps >= self.max_steps
        info = {"pos": (x, y, z), "collided": collided, "flipped": flipped, "reached": reached,
                "hit": ci.object_name if collided else "", "dist": dist,
                "quat": self.q.copy(), "yaw_deg": math.degrees(q_yaw(self.q)),
                "center_depth": self.center_depth}
        if self.dash:
            self.dash.update(obs["image"], ep=self.ep, ep_step=self.steps, total=self.total,
                             pos=info["pos"], quat=info["quat"], yaw=info["yaw_deg"],
                             dist=dist, clearance=self.center_depth, action=a, r=r,
                             ep_r=self.ep_r, collided=collided or flipped, reached=reached)
        return obs, float(r), terminated, truncated, info

    def close(self):
        if self.dash:
            self.dash.close()


# ------------------------------------------------------------ dashboard
def draw_horizon(img, cx, cy, r, roll, pitch):
    """Artificial horizon. roll: + = right wing down, pitch: + = nose up (radians)."""
    S = 3 * r
    off = int(np.clip(math.degrees(pitch) / 30.0, -1.0, 1.0) * r)   # nose up -> horizon moves down
    big = np.empty((S, S, 3), np.uint8)
    big[:] = (40, 90, 140)                                          # ground
    big[: S // 2 + off] = (200, 150, 60)                            # sky
    cv2.line(big, (0, S // 2 + off), (S, S // 2 + off), (255, 255, 255), 2)
    M = cv2.getRotationMatrix2D((S / 2, S / 2), math.degrees(roll), 1.0)   # right bank -> CCW world
    big = cv2.warpAffine(big, M, (S, S))
    crop = big[S // 2 - r: S // 2 + r, S // 2 - r: S // 2 + r]
    mask = np.zeros((2 * r, 2 * r), np.uint8)
    cv2.circle(mask, (r, r), r, 255, -1)
    roi = img[cy - r: cy + r, cx - r: cx + r]
    roi[mask > 0] = crop[mask > 0]
    cv2.circle(img, (cx, cy), r, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.line(img, (cx - r + 6, cy), (cx - 8, cy), (0, 255, 255), 2)       # fixed aircraft symbol
    cv2.line(img, (cx + 8, cy), (cx + r - 6, cy), (0, 255, 255), 2)
    cv2.circle(img, (cx, cy), 3, (0, 255, 255), -1)


class Dashboard:
    """Live OpenCV window for ONE environment (env 0): top + side trajectory, RGB / depth /
    segmentation feed, pose, attitude indicator, continuous action bars. Press q or Esc in the
    window to stop training (creates the STOP_TRAINING file; the training loop saves and exits cleanly)."""
    W, H = 1300, 560

    def __init__(self, env, title="AirSim SAC (env 0)"):
        self.env, self.title, self.path, self.ok = env, title, [], True
        try:
            cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
        except cv2.error:
            self.ok = False
            print("[dashboard] no display available -> dashboard disabled")

    def new_episode(self):
        self.path = []

    @staticmethod
    def _fit(pts, w, h, equal, pad=34):
        pts = np.asarray(pts, float)
        lo, hi = pts.min(0), pts.max(0)
        span = np.maximum(hi - lo, 5.0)
        sx, sy = (w - 2 * pad) / span[0], (h - 2 * pad) / span[1]
        if equal:
            sx = sy = min(sx, sy)
        mid = (lo + hi) / 2
        return (lambda p: (int(w / 2 + (p[0] - mid[0]) * sx),
                           int(h / 2 - (p[1] - mid[1]) * sy))), min(sx, sy)

    def _panel(self, title, w, h, path, start, goal, equal, heading=None):
        img = np.full((h, w, 3), 28, np.uint8)
        pts = list(path) + [start] + ([goal] if goal is not None else [])
        px, sc = self._fit(pts, w, h, equal)
        if len(path) > 1:
            cv2.polylines(img, [np.array([px(p) for p in path], np.int32)], False,
                          (0, 165, 255), 2, cv2.LINE_AA)
        cv2.circle(img, px(start), 6, (255, 160, 0), -1)
        if goal is not None:
            cv2.circle(img, px(goal), max(6, int(self.env.goal_radius * sc)),
                       (0, 200, 0), 2, cv2.LINE_AA)
            cv2.circle(img, px(goal), 3, (0, 200, 0), -1)
        cur = px(path[-1])
        cv2.circle(img, cur, 5, (0, 0, 255), -1)
        if heading is not None:
            cv2.arrowedLine(img, cur, (cur[0] + int(heading[0]), cur[1] + int(heading[1])),
                            (255, 255, 255), 2, cv2.LINE_AA, tipLength=0.3)
        cv2.putText(img, title, (8, 18), FONT, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
        return img

    def update(self, img, **k):
        if not self.ok:
            return
        try:
            self._draw(img, k)
        except cv2.error:
            self.ok = False
            print("[dashboard] display error -> dashboard disabled")

    def _draw(self, img, k):
        env = self.env
        x, y, z = k["pos"]
        self.path.append((x, y, z))
        yaw = math.radians(k["yaw"])
        goal = env.goal
        sx, sy, sz = env.start
        top = self._panel(
            "top view (x up, y right)  start=blue goal=green", 520, 400,
            [(p[1], p[0]) for p in self.path], (sy, sx),
            None if goal is None else (goal[1], goal[0]), True,
            heading=(math.sin(yaw) * 28, -math.cos(yaw) * 28))
        side = self._panel(
            "side view (x right, altitude up)", 520, 160,
            [(p[0], -p[2]) for p in self.path], (sx, -sz),
            None if goal is None else (goal[0], -goal[2]), False)

        rgb = cv2.resize(np.ascontiguousarray(img[:3].transpose(1, 2, 0)), (260, 260),
                         interpolation=cv2.INTER_NEAREST)
        dep = cv2.resize(255 - img[3], (260, 260), interpolation=cv2.INTER_NEAREST)
        dep = cv2.applyColorMap(dep, cv2.COLORMAP_JET)              # red = near
        cv2.putText(rgb, "RGB", (6, 16), FONT, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(dep, "depth (red=near)", (6, 16), FONT, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

        # segmentation panel + legend (what the network actually sees in channels 4..)
        segp = np.full((260, 260, 3), 20, np.uint8)
        leg = np.full((300, 260, 3), 20, np.uint8)
        if img.shape[0] > 4:
            seg = img[4:]
            vis = np.zeros((IMG, IMG, 3), np.uint8)
            cv2.putText(leg, "segmentation (% of pixels)", (8, 20), FONT, 0.45,
                        (200, 200, 200), 1, cv2.LINE_AA)
            for kk in range(seg.shape[0]):
                col = SEG_VIS[kk % len(SEG_VIS)]
                m = seg[kk] > 0
                vis[m] = col
                yy = 44 + kk * 26
                cv2.rectangle(leg, (10, yy - 12), (26, yy + 2), col, -1)
                name = env.seg_names[kk] if kk < len(env.seg_names) else f"class{kk}"
                cv2.putText(leg, f"{name}  {100.0 * m.mean():4.1f}%", (34, yy), FONT, 0.45,
                            (230, 230, 230), 1, cv2.LINE_AA)
            segp = cv2.resize(vis, (260, 260), interpolation=cv2.INTER_NEAREST)
            cv2.putText(segp, "segmentation", (6, 16), FONT, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

        info = np.full((300, 520, 3), 20, np.uint8)
        q, dist = k["quat"], k["dist"]
        roll_m, pitch_m, yaw_m = q_rpy(q)
        vb = env._body_vel()
        lines = [
            f"episode {k['ep']}   step {k['ep_step']}   total {k['total']}",
            f"pos   x {x:7.2f}  y {y:7.2f}  z {z:7.2f}",
            "goal  " + ("none" if goal is None else
                        f"x {goal[0]:6.1f}  y {goal[1]:6.1f}  z {goal[2]:6.1f}"),
            "dist to goal " + ("n/a" if dist is None else f"{dist:6.2f} m"),
            f"quat  w {q[0]:+.3f} x {q[1]:+.3f}",
            f"      y {q[2]:+.3f} z {q[3]:+.3f}",
            f"meas  R {math.degrees(roll_m):+6.1f} P {math.degrees(pitch_m):+6.1f} "
            f"Y {math.degrees(yaw_m):+6.1f}",
            f"cmd   R {math.degrees(env.roll_cmd):+6.1f} P {math.degrees(env.pitch_cmd):+6.1f} "
            f"yawrate {math.degrees(env.yaw_rate_cmd):+5.0f}/s",
            f"vel   f {vb[0]:+5.2f} r {vb[1]:+5.2f} d {vb[2]:+5.2f} m/s",
            f"clearance ahead {k['clearance']:5.1f} m",
            f"reward {k['r']:+.3f}   episode {k['ep_r']:+.2f}",
        ]
        for i, t in enumerate(lines):
            cv2.putText(info, t, (10, 24 + i * 24), FONT, 0.5, (230, 230, 230), 1, cv2.LINE_AA)
        if k["collided"]:
            cv2.putText(info, "COLLIDED", (10, 290), FONT, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
        elif k["reached"]:
            cv2.putText(info, "GOAL REACHED", (10, 290), FONT, 0.8, (0, 220, 0), 2, cv2.LINE_AA)
        # attitude indicator (measured attitude)
        draw_horizon(info, 345, 252, 38, roll_m, pitch_m)
        cv2.putText(info, f"roll  {math.degrees(roll_m):+5.1f}", (400, 240), FONT, 0.45,
                    (230, 230, 230), 1, cv2.LINE_AA)
        cv2.putText(info, f"pitch {math.degrees(pitch_m):+5.1f}", (400, 262), FONT, 0.45,
                    (230, 230, 230), 1, cv2.LINE_AA)
        # continuous action bars (centered at 0, range -1..1)
        cv2.putText(info, "policy action (-1..1)", (300, 24), FONT, 0.5, (0, 200, 0), 1, cv2.LINE_AA)
        a = np.asarray(k["action"], float)
        x0, half = 440, 60
        for i, name in enumerate(ACTION_NAMES):
            yy = 56 + i * 34
            cv2.putText(info, name, (300, yy), FONT, 0.4, (220, 220, 220), 1, cv2.LINE_AA)
            cv2.line(info, (x0, yy - 14), (x0, yy + 6), (120, 120, 120), 1)
            bw = int(half * a[i])
            cv2.rectangle(info, (min(x0, x0 + bw), yy - 10), (max(x0, x0 + bw), yy + 2),
                          (0, 200, 0) if a[i] >= 0 else (0, 165, 255), -1)
            cv2.putText(info, f"{a[i]:+.2f}", (x0 + half + 8, yy), FONT, 0.4,
                        (220, 220, 220), 1, cv2.LINE_AA)

        canvas = np.zeros((self.H, self.W, 3), np.uint8)
        canvas[0:400, 0:520], canvas[400:560, 0:520] = top, side
        canvas[0:260, 520:780], canvas[0:260, 780:1040] = rgb, dep
        canvas[0:260, 1040:1300] = segp
        canvas[260:560, 520:1040] = info
        canvas[260:560, 1040:1300] = leg
        cv2.imshow(self.title, canvas)
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            open(STOP_FILE, "w").close()          # picked up by the main process (works from a worker)

    def close(self):
        if self.ok:
            cv2.destroyAllWindows()


# ------------------------------------------------------------ SB3 callback
class EpisodeLogger(BaseCallback):
    """CSV + TensorBoard episode stats over all envs, periodic + best checkpoint, stop file."""
    def __init__(self, ckpt, csv_path, append, save_every=5000):
        super().__init__()
        self.ckpt, self.csv_path, self.append, self.save_every = ckpt, csv_path, append, save_every
        self.best, self.ep, self.last_save = -1e9, 0, 0
        self.recent_ok, self.recent_r = deque(maxlen=20), deque(maxlen=20)
        self.logf = self.log = None

    def _on_training_start(self):
        self.last_save = self.num_timesteps
        new = not (self.append and os.path.exists(self.csv_path))
        if not new:                                    # continue episode numbering on resume
            with open(self.csv_path) as f:
                self.ep = max(0, sum(1 for _ in f) - 1)
        self.logf = open(self.csv_path, "w" if new else "a", newline="")
        self.log = csv.writer(self.logf)
        if new:
            self.log.writerow(["episode", "total_steps", "ep_steps", "ep_reward", "collided", "reached"])

    def _on_step(self):
        for info, done in zip(self.locals["infos"], self.locals["dones"]):
            if not done:
                continue
            ep = info.get("episode", {})
            r, n = float(ep.get("r", 0.0)), int(ep.get("l", 0))
            col = bool(info.get("collided") or info.get("flipped"))
            ok = bool(info.get("reached"))
            self.ep += 1
            self.recent_ok.append(float(ok)); self.recent_r.append(r)
            self.log.writerow([self.ep, self.num_timesteps, n, round(r, 3), int(col), int(ok)])
            self.logf.flush()
            self.logger.record("episode/success_rate20", float(np.mean(self.recent_ok)))
            self.logger.record("episode/reward_avg20", float(np.mean(self.recent_r)))
            self.logger.record("episode/collided", float(col))
            self.logger.record("episode/length", float(n))
            if info.get("dist") is not None:
                self.logger.record("episode/final_goal_dist", float(info["dist"]))
            print(f"ep {self.ep:4d} | steps {self.num_timesteps:7d} | len {n:3d} | R {r:7.2f} | "
                  f"collided {col} | reached {ok}", flush=True)
            if r > self.best:
                self.best = r
                self.model.save(self.ckpt.replace(".zip", "_best.zip"))
        if self.num_timesteps - self.last_save >= self.save_every:
            self.last_save = self.num_timesteps
            self.model.save(self.ckpt)
        if os.path.exists(STOP_FILE):
            print("stop requested from dashboard")
            return False
        return True

    def _on_training_end(self):
        if self.logf:
            self.logf.close()


# ------------------------------------------------------------ goal bank
def load_goal_bank(path):
    with open(path) as f:
        return json.load(f)["goals"]


def probe_point(c, p, clearance, ground_clear):
    """Teleport a (paused) drone to p and check free space around it.
    Returns (ok, reason). Views: 4 horizontal headings + straight down."""
    ts0 = c.simGetCollisionInfo().time_stamp           # to ignore stale collision flags
    views = [(0.0, 0.0, yaw) for yaw in (0, math.pi / 2, math.pi, -math.pi / 2)]
    views.append((-math.pi / 2, 0.0, 0.0))             # (pitch, roll, yaw): camera looking down
    for i, (pitch, roll, yaw) in enumerate(views):
        pose = airsim.Pose(airsim.Vector3r(*[float(t) for t in p]),
                           airsim.to_quaternion(pitch, roll, yaw))
        c.simSetVehiclePose(pose, True)
        c.simContinueForTime(0.1)                      # let it render, then pauses again
        r = c.simGetImages([airsim.ImageRequest("0", airsim.ImageType.DepthPerspective,
                                                True, False)])[0]
        if r.height == 0 or r.width == 0 or len(r.image_data_float) == 0:
            return False, "empty image"
        dep = airsim.list_to_2d_float_array(r.image_data_float, r.width, r.height)
        d = float(np.percentile(dep, 2))
        need = ground_clear if i == 4 else clearance
        if d < need:
            return False, "ground too close" if i == 4 else "obstacle too close"
    ci = c.simGetCollisionInfo()
    if ci.has_collided and ci.time_stamp != ts0:
        return False, "collision"
    return True, "ok"


def fly_check(c, p, args):
    """Optional: fly start -> p in a straight line; True if no collision and it arrives."""
    c.reset(); c.enableApiControl(True); c.armDisarm(True)
    c.takeoffAsync().join()
    c.moveToPositionAsync(*START, 2).join()
    c.moveToPositionAsync(float(p[0]), float(p[1]), float(p[2]), args.fly_speed,
                          timeout_sec=args.fly_timeout).join()
    c.hoverAsync().join()
    k = c.getMultirotorState().kinematics_estimated.position
    d = float(np.linalg.norm(np.array([k.x_val, k.y_val, k.z_val]) - np.asarray(p)))
    return (not c.simGetCollisionInfo().has_collided) and d < 2.0


def save_goal_map(path, accepted, rejected, box, size=700):
    xmin, xmax, ymin, ymax = box[:4]
    img = np.full((size, size, 3), 28, np.uint8)

    def px(p):                                          # top view: x up, y right
        return (int((p[1] - ymin) / (ymax - ymin + 1e-6) * (size - 1)),
                int((1 - (p[0] - xmin) / (xmax - xmin + 1e-6)) * (size - 1)))
    for p in rejected:
        cv2.circle(img, px(p), 3, (0, 0, 220), -1)
    for p in accepted:
        cv2.circle(img, px(p), 3, (0, 200, 0), -1)
    cv2.circle(img, px(START), 6, (255, 160, 0), -1)
    cv2.putText(img, f"green={len(accepted)} ok   red={len(rejected)} rejected   blue=start",
                (8, 18), FONT, 0.5, (220, 220, 220), 1, cv2.LINE_AA)
    cv2.imwrite(path, img)


def build_goal_bank(args):
    """Run ONCE on a single AirSim instance: probe random points, keep the free ones."""
    rng = np.random.default_rng(args.seed)
    box = args.goal_box                                 # xmin,xmax,ymin,ymax,zmin,zmax
    lo, hi = np.array(box[0::2]), np.array(box[1::2])   # (xmin,ymin,zmin), (xmax,ymax,zmax)
    c = airsim.MultirotorClient(ip=args.ip, port=args.port)
    c.confirmConnection()
    c.reset(); c.enableApiControl(True); c.armDisarm(True)
    accepted, rejected, reasons, tries = [], [], {}, 0
    c.simPause(True)                                    # drone must not fall while we teleport it
    try:
        while len(accepted) < args.n_goals and tries < args.max_tries:
            p = rng.uniform(lo, hi)
            if np.linalg.norm(p - np.array(START)) < args.min_goal_dist:
                continue
            tries += 1
            ok, why = probe_point(c, p, args.clearance, args.ground_clear)
            reasons[why] = reasons.get(why, 0) + 1
            (accepted if ok else rejected).append(p.round(2).tolist())
            if tries % 50 == 0:
                print(f"[goals] {tries} tried, {len(accepted)} free  {reasons}", flush=True)
    finally:
        c.simPause(False)

    if args.verify_fly and accepted:
        print(f"[goals] straight-line flight check on {len(accepted)} points (slow)...", flush=True)
        good = []
        for i, p in enumerate(accepted):
            if fly_check(c, p, args):
                good.append(p)
            else:
                rejected.append(p)
            print(f"[goals] fly {i + 1}/{len(accepted)}  kept {len(good)}", flush=True)
        accepted = good
    c.reset()

    with open(args.goals_out, "w") as f:
        json.dump({"start": START, "box": box, "clearance": args.clearance,
                   "goals": accepted}, f)
    save_goal_map(os.path.splitext(args.goals_out)[0] + "_map.png", accepted, rejected, box)
    print(f"[goals] saved {len(accepted)} goals to {args.goals_out} "
          f"(+ _map.png); rejection reasons: {reasons}", flush=True)


# ------------------------------------------------------------ segmentation helpers
def list_objects(args):
    """Print every mesh name in the scene, to write the --seg-ground / --seg-extra regexes."""
    c = airsim.MultirotorClient(ip=args.ip, port=args.port)
    c.confirmConnection()
    names = sorted(c.simListSceneObjects())
    print(f"{len(names)} scene objects:")
    for n in names:
        print(" ", n)


def seg_classes_from_args(args):
    """[(name, regex), ...] in channel order: ground, obstacle (catch-all), extras."""
    if args.no_seg:
        return None
    classes = [("ground", args.seg_ground), ("obstacle", SEG_ALL)]
    for s in args.seg_extra:
        name, _, rx = s.partition("=")
        if not name.strip() or not rx.strip():
            raise SystemExit(f"--seg-extra must look like NAME=REGEX, got {s!r}")
        classes.append((name.strip(), rx.strip()))
    if len(classes) + 4 > 4 + 32:
        raise SystemExit("too many segmentation classes")
    return classes


def n_channels(args):
    return 4 if args.no_seg else 4 + 2 + len(args.seg_extra)


# ---------------------------------------------------------------- main
def zpath(p):
    return p if p.endswith(".zip") else p + ".zip"


def env_kwargs(args):
    bank = load_goal_bank(args.goal_file) if (args.goal_file and args.mode == "train") else None
    return dict(goal=args.goal, goal_radius=args.goal_radius, max_steps=args.max_ep_steps,
                k_prog=args.k_prog, w_prox=args.w_prox, safe_dist=args.safe_dist,
                w_time=args.w_time, w_smooth=args.w_smooth,
                w_stall=args.w_stall, v_min=args.v_min,
                retreat_mult=args.retreat_mult, prox_fade=args.prox_fade,
                r_collide=args.r_collide, r_goal=args.r_goal, ip=args.ip, goal_bank=bank,
                seg_classes=seg_classes_from_args(args))


def get_signs(args):
    """Calibrate once on the first instance (all instances behave identically)."""
    signs = (args.pitch_sign, args.roll_sign, args.yaw_sign)
    if args.no_calib or all(signs):
        return tuple(s if s else d for s, d in zip(signs, (-1, 1, 1)))
    env = AirSimEnv(port=args.port, pitch_sign=signs[0], roll_sign=signs[1],
                    yaw_sign=signs[2], **env_kwargs(args))
    env.calibrate()
    out = (env.pitch_sign, env.roll_sign, env.yaw_sign)
    del env
    return out


def env_factory(args, rank, signs):
    """Builds env #rank inside its own worker process, on port (base + rank)."""
    def _init():
        env = AirSimEnv(port=args.port + rank, dashboard=args.dashboard and rank == 0,
                        pitch_sign=signs[0], roll_sign=signs[1], yaw_sign=signs[2],
                        **env_kwargs(args))
        return Monitor(env)            # adds info["episode"] = {r, l, t} at episode end
    return _init


def make_vec_env(args, signs):
    fns = [env_factory(args, i, signs) for i in range(args.n_envs)]
    return DummyVecEnv(fns) if args.n_envs == 1 else SubprocVecEnv(fns)


def save_buffer_atomic(model, buf_path):
    """Write to a temp file first, then swap it in, so an interrupted save never leaves a 0-byte buffer."""
    tmp = buf_path.replace(".pkl", "_tmp.pkl")
    model.save_replay_buffer(tmp)
    os.replace(tmp, buf_path)


def train(args):
    if os.path.exists(STOP_FILE):
        os.remove(STOP_FILE)
    if args.goal is None and not args.goal_file:
        print("[warn] neither --goal nor --goal-file given: training without a goal")
    ckpt = zpath(args.ckpt)
    nch = n_channels(args)
    # buffer for THIS reward and THIS image channel count (shapes differ with / without segmentation)
    buf_path = ckpt.replace(".zip", f"_buffer_r{REWARD_VERSION}_c{nch}.pkl")
    old_buf = ckpt.replace(".zip", "_buffer.pkl")                       # saved by the old reward code
    resumed = args.resume and os.path.exists(ckpt)
    if args.resume and not resumed:
        print(f"[resume] {ckpt} not found -> starting fresh")

    per_tr = 2 * nch * IMG * IMG                                        # obs + next_obs images, bytes
    print(f"[env] image channels {nch} (RGB + depth"
          + (f" + {nch - 4} seg: {[n for n, _ in seg_classes_from_args(args)]}" if nch > 4 else "")
          + f"), replay buffer ~{args.buffer * per_tr / 1e9:.2f} GB at {args.buffer} transitions",
          flush=True)

    signs = get_signs(args)
    print(f"[env] {args.n_envs} parallel envs on ports {args.port}..{args.port + args.n_envs - 1}",
          flush=True)
    if args.goal_file:
        print(f"[env] random goal per episode from {args.goal_file} "
              f"({len(load_goal_bank(args.goal_file))} goals)", flush=True)
    venv = make_vec_env(args, signs)
    gsteps = max(1, int(round(args.n_envs * args.utd)))       # keeps update-to-data ratio = utd

    if resumed:
        backup = ckpt.replace(".zip", "_prev.zip")
        shutil.copy(ckpt, backup)                              # safety copy of the pre-resume model
        try:
            model = SAC.load(ckpt, env=venv, device=DEV, tensorboard_log=args.logdir,
                             gradient_steps=gsteps)
        except ValueError as e:
            print(f"[resume] {ckpt} does not match the current observation space (different image "
                  f"channels, e.g. trained without segmentation): {e}\n"
                  f"         use a different --ckpt, or drop --resume to start fresh", flush=True)
            venv.close()
            return

        loaded_buf = False
        if os.path.exists(buf_path):
            if os.path.getsize(buf_path) == 0:
                print(f"[resume] {buf_path} is empty (interrupted save) -> ignoring it", flush=True)
            else:
                try:
                    model.load_replay_buffer(buf_path)
                    loaded_buf = True
                    print(f"[resume] loaded {ckpt} at step {model.num_timesteps}, replay buffer "
                          f"{model.replay_buffer.size()}/{model.replay_buffer.buffer_size} "
                          f"(backup: {backup})", flush=True)
                except (EOFError, pickle.UnpicklingError, OSError) as e:
                    print(f"[resume] replay buffer unreadable ({e!r}) -> ignoring it", flush=True)
        if not loaded_buf:
            if os.path.exists(old_buf):
                print("[resume] ignoring the old replay buffer: its rewards came from the old reward "
                      "function and would mislead the critic", flush=True)
            model.learning_starts = model.num_timesteps + args.warmup   # refill the buffer first
            print(f"[resume] loaded {ckpt} at step {model.num_timesteps}; fresh buffer, "
                  f"{args.warmup} warm-up steps (random actions) before learning resumes "
                  f"(backup: {backup})", flush=True)
    else:
        model = SAC("MultiInputPolicy", venv, learning_rate=args.lr, buffer_size=args.buffer,
                    learning_starts=args.warmup, batch_size=args.batch, tau=args.tau,
                    gamma=args.gamma, train_freq=1, gradient_steps=gsteps, ent_coef=args.ent_coef,
                    tensorboard_log=args.logdir, device=DEV, verbose=0)
        try:   # sanity check: the first conv must take all image channels
            first = next(m for m in model.policy.actor.features_extractor.extractors["image"].cnn
                         if isinstance(m, torch.nn.Conv2d))
            print(f"[env] actor image CNN first conv: in_channels={first.in_channels}", flush=True)
        except Exception:
            pass

    if resumed and args.extra_steps:
        remaining = args.extra_steps
    else:
        remaining = max(0, args.total_steps - model.num_timesteps)
    if remaining == 0:
        print(f"[resume] already at {model.num_timesteps} steps >= --total-steps "
              f"{args.total_steps}; pass --extra-steps N to train N more")
        venv.close()
        return
    print(f"[train] {remaining} more steps (model is at {model.num_timesteps})", flush=True)

    cb = EpisodeLogger(ckpt, "train_log.csv", append=resumed)
    try:
        model.learn(total_timesteps=remaining, callback=cb, reset_num_timesteps=not resumed,
                    tb_log_name="sac")
    except KeyboardInterrupt:
        print("stopped by user (saving, please wait and do NOT press Ctrl+C again)", flush=True)
    finally:
        model.save(ckpt)
        try:
            save_buffer_atomic(model, buf_path)
        except Exception as e:
            print(f"[warn] could not save replay buffer: {e!r} (previous buffer file left untouched)",
                  flush=True)
        print(f"saved {ckpt} and replay buffer at step {model.num_timesteps}", flush=True)
        try:
            venv.close()
        except Exception as e:
            print("[warn] closing envs:", e)


def evaluate(args):
    if os.path.exists(STOP_FILE):
        os.remove(STOP_FILE)
    signs = get_signs(args)
    env = AirSimEnv(port=args.port, dashboard=args.dashboard, pitch_sign=signs[0],
                    roll_sign=signs[1], yaw_sign=signs[2], **env_kwargs(args))
    model = SAC.load(zpath(args.ckpt), device=DEV)
    try:
        for ep in range(args.eval_eps):
            obs, _ = env.reset()
            done, R, n = False, 0.0, 0
            while not done and not os.path.exists(STOP_FILE):
                a, _ = model.predict(obs, deterministic=False)
                obs, r, term, trunc, info = env.step(a)
                done, R, n = term or trunc, R + r, n + 1
            print(f"eval ep {ep}: reward {R:.2f}, steps {n}, collided {info['collided']}, "
                  f"reached {info['reached']}, end pos {tuple(round(v, 1) for v in info['pos'])}")
            if os.path.exists(STOP_FILE):
                break
    except KeyboardInterrupt:
        print("stopped by user")
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["train", "eval", "build-goals", "list-objects"], default="train")
    p.add_argument("--ip", default="127.0.0.1", help="AirSim host (127.0.0.1 if using SSH tunnel)")
    p.add_argument("--port", type=int, default=41451, help="RPC port of env 0; env i uses port + i")
    p.add_argument("--n-envs", type=int, default=1, help="parallel environments (one AirSim instance each)")
    p.add_argument("--utd", type=float, default=1.0,
                   help="gradient updates per collected transition (gradient_steps = n_envs * utd)")
    p.add_argument("--ckpt", default=None,
                   help="checkpoint path (default: sac_airsim_seg.zip, or sac_airsim.zip with --no-seg)")
    p.add_argument("--goal", type=float, nargs=3, metavar=("X", "Y", "Z"), default=None,
                   help="fixed goal point in AirSim NED coords (m); z is negative up")
    p.add_argument("--goal-file", default=None,
                   help="goals.json from --mode build-goals: random goal every episode (train only)")
    p.add_argument("--goal-radius", type=float, default=2.0, help="reached if within this distance (m)")
    p.add_argument("--dashboard", action="store_true", help="live OpenCV dashboard for env 0")
    p.add_argument("--logdir", default="runs", help="TensorBoard log directory")
    p.add_argument("--max-ep-steps", type=int, default=250)
    p.add_argument("--total-steps", type=int, default=200_000, help="total env steps across all envs")
    p.add_argument("--extra-steps", type=int, default=0,
                   help="with --resume: train this many MORE steps (overrides --total-steps)")
    p.add_argument("--buffer", type=int, default=20_000,
                   help="replay size (Dict image buffer: ~2*(4+K)*4 KB per transition; ~49 KB with K=2)")
    p.add_argument("--warmup", type=int, default=2_000, help="random-action steps (all envs) before learning")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--tau", type=float, default=0.005)
    p.add_argument("--ent-coef", default="auto", help="'auto' or a float, e.g. 0.1")
    p.add_argument("--k-prog", type=float, default=0.1, help="reward per meter of progress")
    p.add_argument("--w-prox", type=float, default=0.1, help="max per-step proximity penalty")
    p.add_argument("--safe-dist", type=float, default=3.0, help="proximity penalty starts below this depth (m)")
    p.add_argument("--w-time", type=float, default=0.03, help="per-step time penalty")
    p.add_argument("--w-stall", type=float, default=0.05, help="penalty/step when closing speed < v-min")
    p.add_argument("--v-min", type=float, default=1.0, help="min speed toward goal (m/s) before stall penalty")
    p.add_argument("--retreat-mult", type=float, default=1.5, help="moving away costs this x what approaching earns")
    p.add_argument("--prox-fade", type=float, default=4.0, help="proximity penalty fades to 0 within this range of the goal (m)")
    p.add_argument("--w-smooth", type=float, default=0.01, help="penalty on action changes (jerk)")
    p.add_argument("--r-collide", type=float, default=-10.0)
    p.add_argument("--r-goal", type=float, default=10.0)
    p.add_argument("--eval-eps", type=int, default=5)
    p.add_argument("--resume", action="store_true",
                   help="continue training from <ckpt> (and its matching replay buffer if present)")
    p.add_argument("--no-calib", action="store_true", help="skip the roll/pitch/yaw sign calibration")
    p.add_argument("--pitch-sign", type=int, choices=[-1, 0, 1], default=0, help="0 = auto-calibrate")
    p.add_argument("--roll-sign", type=int, choices=[-1, 0, 1], default=0, help="0 = auto-calibrate")
    p.add_argument("--yaw-sign", type=int, choices=[-1, 0, 1], default=0, help="0 = auto-calibrate")
    # ---- segmentation
    p.add_argument("--no-seg", action="store_true", help="disable segmentation channels (old (4,64,64) obs)")
    p.add_argument("--seg-ground", default=SEG_GROUND_DEFAULT,
                   help="mesh-name regex for the 'ground' class (see --mode list-objects)")
    p.add_argument("--seg-extra", action="append", default=[], metavar="NAME=REGEX",
                   help="extra class, repeatable, e.g. --seg-extra 'tree=Tree[\\w]*|Foliage[\\w]*'. "
                        "Everything not matched by ground / extras is 'obstacle'.")
    # ---- goal-bank builder (--mode build-goals)
    p.add_argument("--goals-out", default="goals.json")
    p.add_argument("--n-goals", type=int, default=200, help="stop after this many free goals")
    p.add_argument("--max-tries", type=int, default=3000, help="max candidate points to probe")
    p.add_argument("--goal-box", type=float, nargs=6, default=[-100, 100, -100, 100, -50, -5],
                   metavar=("XMIN", "XMAX", "YMIN", "YMAX", "ZMIN", "ZMAX"),
                   help="sampling region in NED metres (z negative = up)")
    p.add_argument("--min-goal-dist", type=float, default=15.0, help="min distance from the start (m)")
    p.add_argument("--clearance", type=float, default=3.0, help="min free distance around a goal (m)")
    p.add_argument("--ground-clear", type=float, default=1.5, help="min free distance below a goal (m)")
    p.add_argument("--verify-fly", action="store_true", help="also fly start->goal in a straight line (slow)")
    p.add_argument("--fly-speed", type=float, default=5.0)
    p.add_argument("--fly-timeout", type=float, default=30.0)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    if args.ent_coef != "auto":
        args.ent_coef = float(args.ent_coef)
    if args.ckpt is None:
        args.ckpt ="seg/sac_airsim_seg.zip"
    {"train": train, "eval": evaluate, "build-goals": build_goal_bank,
     "list-objects": list_objects}[args.mode](args)