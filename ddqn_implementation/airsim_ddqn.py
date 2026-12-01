
"""
Double Dueling DQN for AirSim drone obstacle avoidance (PyTorch).
RGB + depth + goal direction, 5 discrete actions, dueling + double Q.
 
Motion uses REAL attitude control: every step sends roll / pitch / yaw / altitude to the
flight controller (moveByRollPitchYawZAsync). Pitch comes from a velocity P-controller
(tilt forward to accelerate), roll banks into yaw turns and damps sideways drift, yaw is a
quaternion-integrated heading, altitude is a z target. Roll/pitch signs are auto-calibrated
at start-up. Live OpenCV dashboard with attitude indicator; TensorBoard logging.
 
Run AirSim (Unreal) first, then:
    python airsim_ddqn_attitude.py --mode train --goal 60 10 -3 --dashboard
    python airsim_ddqn_attitude.py --mode train --goal 60 10 -3 --resume --dashboard
    python airsim_ddqn_attitude.py --mode eval  --goal 60 10 -3 --ckpt ddqn.pt --dashboard
    tensorboard --logdir runs            # then open http://localhost:6006
 
pip install numpy msgpack-rpc-python
pip install airsim opencv-python torch tensorboard
"""
import argparse, csv, math, os, random, time
from collections import deque
import airsim, cv2, numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
 
IMG = 64
N_ACTIONS = 5  # forward, yaw left, yaw right, up, down
GOAL_DIM = 4   # unit vector to goal in body frame (3) + normalised distance (1)
ACTION_NAMES = ["forward", "yaw left", "yaw right", "up", "down"]
FONT = cv2.FONT_HERSHEY_SIMPLEX
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
 
# ---- attitude control tuning
PATH_MIN_DEG, PATH_MAX_DEG = 35.0, 85.0   # climb/descent path angle limits
TILT_MAX_DEG = 18.0                       # max commanded roll / pitch tilt
ROLL_BANK_DEG = 12.0                      # extra bank applied on yaw actions
KP_V = 0.15                               # rad of tilt per m/s of velocity error
ALT_LEAD = 1.0                            # m: altitude target offset for one up/down step
TILT_SMOOTH = 0.6                         # 0..1, how fast roll/pitch follow their targets
CAM_POS = (0.5, 0.0, 0.1)                 # camera offset in body frame (match settings.json)
CAM_LIM_DEG = 35.0                        # camera gimbal limit (only with --gimbal)
 
 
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
 
def q_from_rpy(roll, pitch, yaw):        # aerospace ZYX; +pitch = nose up, +roll = right wing down
    return q_norm(q_mul(q_mul(q_axis_angle([0, 0, 1], yaw), q_axis_angle([0, 1, 0], pitch)),
                        q_axis_angle([1, 0, 0], roll)))
 
def q_rpy(q):
    w, x, y, z = q
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw
 
 
# ----------------------------------------------------------------- env
class AirSimEnv:
    def __init__(self, speed=2.0, dt=0.3, goal=None, goal_radius=2.0, max_steps=500,
                 start=(0.0, 0.0, -2.0), k_prog=0.1, w_prox=0.1,
                 safe_dist=3.0, w_time=0.01, r_collide=-10.0, r_goal=10.0,
                 ip="127.0.0.1", port=41451, yaw_step_deg=20.0, gimbal=False,
                 pitch_sign=0, roll_sign=0):
        self.c = airsim.MultirotorClient(ip=ip, port=port)
        self.c.confirmConnection()
        self.speed, self.dt = speed, dt
        self.max_steps, self.start = max_steps, start
        self.goal = None if goal is None else np.array(goal, np.float64)  # NED (x, y, z)
        self.goal_radius = goal_radius
        self.steps = 0
        self.k_prog, self.w_prox, self.safe_dist = k_prog, w_prox, safe_dist
        self.w_time, self.r_collide, self.r_goal = w_time, r_collide, r_goal
        self.prev_dist, self.center_depth = 0.0, 20.0
        self.p = np.zeros(3)                       # last read position (NED)
        self.v_world = np.zeros(3)                 # last read velocity (NED)
        self.q = np.array([1.0, 0, 0, 0])          # last read orientation quaternion
        self.q_cmd = np.array([1.0, 0, 0, 0])      # commanded heading quaternion
        self.gimbal = gimbal
        # command state (physical convention): roll_cmd + = right wing down,
        # tilt_f + = tilted forward (nose down); pitch_cmd is the same in aerospace sign
        self.roll_cmd = self.tilt_f = 0.0
        self.z_cmd = start[2]
        # API sign: +1 if a positive API angle gives right / forward motion, -1 otherwise
        self.pitch_sign = pitch_sign if pitch_sign else -1
        self.roll_sign = roll_sign if roll_sign else 1
        self.yaw_delta = {1: -math.radians(yaw_step_deg), 2: math.radians(yaw_step_deg)}
 
    @property
    def pitch_cmd(self):                           # aerospace: + = nose up
        return -self.tilt_f
 
    # ---------------------------------------------------------- state / obs
    def _state(self):
        k = self.c.getMultirotorState().kinematics_estimated
        p, o, v = k.position, k.orientation, k.linear_velocity
        self.p = np.array([p.x_val, p.y_val, p.z_val])
        self.v_world = np.array([v.x_val, v.y_val, v.z_val])
        self.q = q_norm(np.array([o.w_val, o.x_val, o.y_val, o.z_val]))
 
    def goal_dist(self, p):
        return float(np.linalg.norm(np.asarray(p) - self.goal))
 
    def _goal_vec(self):
        if self.goal is None:
            return np.zeros(GOAL_DIM, np.float32)
        d = self.goal - self.p
        dist = float(np.linalg.norm(d))
        b = q_rotate(q_conj(q_from_yaw(q_yaw(self.q))), d)      # world -> body (yaw)
        return np.array([*(b / (dist + 1e-6)), min(dist, 100.0) / 100.0], np.float32)
 
    def _observe(self):
        self._state()
        rs = self.c.simGetImages([
            airsim.ImageRequest("0", airsim.ImageType.Scene, False, False),
            airsim.ImageRequest("0", airsim.ImageType.DepthPerspective, True, False),
        ])
        rgb = np.frombuffer(rs[0].image_data_uint8, np.uint8)
        rgb = rgb.reshape(rs[0].height, rs[0].width, -1)[:, :, :3]
        rgb = cv2.resize(rgb, (IMG, IMG), interpolation=cv2.INTER_AREA)
        dep = airsim.list_to_2d_float_array(rs[1].image_data_float,
                                            rs[1].width, rs[1].height)
        dep = np.clip(dep, 0, 20)                             # meters, cap 20
        h, w = dep.shape                                       # center crop (middle third)
        ctr = dep[h // 3: 2 * h // 3, w // 3: 2 * w // 3]
        self.center_depth = float(np.percentile(ctr, 5))      # robust "closest ahead"
        dep = dep / 20.0                                       # 0..20 m -> 0..1
        dep = cv2.resize(dep, (IMG, IMG), interpolation=cv2.INTER_AREA)
        dep = (dep * 255).astype(np.uint8)[:, :, None]
        obs = np.concatenate([rgb, dep], axis=2)               # H,W,4
        return obs.transpose(2, 0, 1).copy(), self._goal_vec() # (4,H,W uint8), (GOAL_DIM,)
 
    # ------------------------------------------------------- attitude control
    def _takeoff_to_start(self):
        c = self.c
        c.reset()
        c.enableApiControl(True)
        c.armDisarm(True)
        c.takeoffAsync().join()
        c.moveToPositionAsync(*self.start, 2).join()
        c.hoverAsync().join()
 
    def _body_vel(self):
        return q_rotate(q_conj(q_from_yaw(q_yaw(self.q))), self.v_world)   # x fwd, y right, z down
 
    def calibrate(self):
        """Find out which sign of the API roll/pitch gives forward / rightward motion."""
        c = self.c
        self._takeoff_to_start()
        self._state()
        yaw, z = q_yaw(self.q), float(self.p[2])
        test = 0.15
        c.moveByRollPitchYawZAsync(0.0, test, yaw, z, 0.8).join()
        self._state()
        vf = self._body_vel()[0]
        c.moveByVelocityAsync(0, 0, 0, 1.5).join()
        c.moveByRollPitchYawZAsync(test, 0.0, yaw, z, 0.8).join()
        self._state()
        vr = self._body_vel()[1]
        c.moveByVelocityAsync(0, 0, 0, 1.5).join()
        if abs(vf) > 0.05:
            self.pitch_sign = 1 if vf > 0 else -1
        else:
            print("[calib] pitch test inconclusive, keeping pitch_sign", self.pitch_sign)
        if abs(vr) > 0.05:
            self.roll_sign = 1 if vr > 0 else -1
        else:
            print("[calib] roll test inconclusive, keeping roll_sign", self.roll_sign)
        print(f"[calib] pitch_sign {self.pitch_sign:+d} (fwd vel {vf:+.2f}), "
              f"roll_sign {self.roll_sign:+d} (right vel {vr:+.2f})", flush=True)
 
    def _path_angle(self):
        """Climb/descent angle: steep when the goal is mostly above/below, shallow otherwise."""
        if self.goal is None:
            return math.radians(45.0)
        d = self.goal - self.p
        horiz = math.hypot(d[0], d[1])
        if horiz < 0.75 * self.goal_radius:
            return math.pi / 2                                    # directly above/below
        g = math.atan2(abs(d[2]), horiz)
        return float(np.clip(g, math.radians(PATH_MIN_DEG), math.radians(PATH_MAX_DEG)))
 
    def _set_gimbal(self, target_pitch):
        """Optional: point the camera along the flight path (world-referenced pitch)."""
        if not self.gimbal:
            return
        lim = math.radians(CAM_LIM_DEG)
        body_pitch = q_rpy(self.q)[1]
        rel = float(np.clip(target_pitch - body_pitch, -lim, lim))
        qc = q_from_rpy(0.0, rel, 0.0)
        try:
            self.c.simSetCameraPose("0", airsim.Pose(
                airsim.Vector3r(*CAM_POS),
                airsim.Quaternionr(float(qc[1]), float(qc[2]), float(qc[3]), float(qc[0]))))
        except Exception as e:
            self.gimbal = False
            print(f"[gimbal] simSetCameraPose failed ({e}) -> gimbal disabled")
 
    # ------------------------------------------------------------ reset/step
    def reset(self):
        self._takeoff_to_start()
        self.steps = 0
        self.roll_cmd = self.tilt_f = 0.0
        self._set_gimbal(0.0)
        obs = self._observe()
        self.q_cmd = q_from_yaw(q_yaw(self.q))                 # start from actual heading
        self.z_cmd = float(self.p[2])
        if self.goal is not None:
            self.prev_dist = self.goal_dist(self.p)
        return obs
 
    def step(self, a):
        self.steps += 1
        a = int(a)
        # heading: integrate the commanded yaw quaternion
        self.q_cmd = q_norm(q_mul(self.q_cmd,
                                q_axis_angle([0, 0, 1], self.yaw_delta.get(a, 0.0))))
        yaw_cmd = q_yaw(self.q_cmd)
 
        gam = self._path_angle()
        vertical = a in (3, 4)
        v_des = self.speed * (math.cos(gam) if vertical else (1.0 if a == 0 else 0.5))
        vb = self._body_vel()                                  # measured, body frame
        tmax = math.radians(TILT_MAX_DEG)
 
        # pitch: tilt forward in proportion to the forward-speed error
        tilt_t = float(np.clip(KP_V * (v_des - vb[0]), -tmax, tmax))
        # roll: bank into yaw turns + damp sideways drift
        bank = {1: -1.0, 2: 1.0}.get(a, 0.0) * math.radians(ROLL_BANK_DEG)
        roll_t = float(np.clip(KP_V * (0.0 - vb[1]) + bank, -tmax, tmax))
        self.tilt_f += TILT_SMOOTH * (tilt_t - self.tilt_f)
        self.roll_cmd += TILT_SMOOTH * (roll_t - self.roll_cmd)
 
        # altitude target (z is NED: more negative = higher)
        if vertical:
            lead = ALT_LEAD * math.sin(gam)
            self.z_cmd = float(self.p[2]) + (-lead if a == 3 else lead)
        self.z_cmd = min(self.z_cmd, -0.5)                     # never command into the ground
 
        self._set_gimbal({3: gam, 4: -gam}.get(a, 0.0))
        self.c.moveByRollPitchYawZAsync(
            self.roll_sign * self.roll_cmd, self.pitch_sign * self.tilt_f,
            yaw_cmd, self.z_cmd, self.dt).join()
 
        obs = self._observe()
        x, y, z = (float(t) for t in self.p)
        ci = self.c.simGetCollisionInfo()
        collided = ci.has_collided
        dist = self.goal_dist((x, y, z)) if self.goal is not None else None
        reached = dist is not None and dist <= self.goal_radius
 
        if collided:
            r = self.r_collide
        else:
            r = -self.w_time                                   # time penalty
            if dist is not None:                               # progress toward 3D goal
                r += self.k_prog * (self.prev_dist - dist)
            if self.center_depth < self.safe_dist:             # proximity penalty
                r -= self.w_prox * (self.safe_dist - self.center_depth) / self.safe_dist
            if reached:
                r += self.r_goal
        if dist is not None:
            self.prev_dist = dist
        terminal = collided or reached                      # no bootstrapping
        done = terminal or self.steps >= self.max_steps     # episode ends
        info = {"pos": (x, y, z), "collided": collided, "reached": reached,
                "hit": ci.object_name if collided else "",
                "dist": dist, "quat": self.q.copy(),
                "yaw_deg": math.degrees(q_yaw(self.q)),
                "center_depth": self.center_depth}
        return obs, r, done, terminal, info
 
 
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
    """Live OpenCV window: top view + side view of the trajectory, RGB / depth feed,
    pose, attitude indicator, action and Q-values. Press q or Esc in the window to stop."""
    W, H = 1040, 560
 
    def __init__(self, env, title="AirSim DDQN"):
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
 
        info = np.full((300, 520, 3), 20, np.uint8)
        q, dist = k["quat"], k["dist"]
        roll_m, pitch_m, yaw_m = q_rpy(q)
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
            f"Y {math.degrees(q_yaw(env.q_cmd)):+6.1f}",
            f"clearance ahead {k['clearance']:5.1f} m",
            f"reward {k['r']:+.3f}   episode {k['ep_r']:+.2f}",
            f"epsilon {k['eps']:.2f}",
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
        # action + Q-value bars
        qv = np.asarray(k["q"], float)
        span = max(qv.max() - qv.min(), 1e-6)
        col = (0, 165, 255) if k["explore"] else (0, 200, 0)
        mode = k.get("label") or ("explore" if k["explore"] else "greedy")
        cv2.putText(info, f"action: {ACTION_NAMES[k['action']]} ({mode})",
                    (300, 24), FONT, 0.5, col, 1, cv2.LINE_AA)
        for i, name in enumerate(ACTION_NAMES):
            yy = 56 + i * 34
            bw = int(100 * (qv[i] - qv.min()) / span) + 4
            c = col if i == k["action"] else (150, 150, 150)
            cv2.rectangle(info, (385, yy - 12), (385 + bw, yy + 4), c, -1)
            cv2.putText(info, name, (300, yy), FONT, 0.4, (220, 220, 220), 1, cv2.LINE_AA)
            cv2.putText(info, f"{qv[i]:.2f}", (390 + bw, yy), FONT, 0.4, (220, 220, 220), 1, cv2.LINE_AA)
 
        canvas = np.zeros((self.H, self.W, 3), np.uint8)
        canvas[0:400, 0:520], canvas[400:560, 0:520] = top, side
        canvas[0:260, 520:780], canvas[0:260, 780:1040] = rgb, dep
        canvas[260:560, 520:1040] = info
        cv2.imshow(self.title, canvas)
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            raise KeyboardInterrupt
 
    def close(self):
        if self.ok:
            cv2.destroyAllWindows()
 
 
# -------------------------------------------------------------- network
def conv_stream(cin):
    return nn.Sequential(
        nn.Conv2d(cin, 32, 3), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(64, 64, 3), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten())
 
 
class DuelingNet(nn.Module):
    def __init__(self, n_actions=N_ACTIONS):
        super().__init__()
        self.rgb, self.dep = conv_stream(3), conv_stream(1)
        self.goal = nn.Sequential(nn.Linear(GOAL_DIM, 32), nn.ReLU())
        with torch.no_grad():
            f = self.rgb(torch.zeros(1, 3, IMG, IMG)).shape[1] * 2 + 32
        self.v = nn.Sequential(nn.Linear(f, 128), nn.ReLU(), nn.Linear(128, 1))
        self.a = nn.Sequential(nn.Linear(f, 128), nn.ReLU(), nn.Linear(128, n_actions))
 
    def forward(self, x, g):                # x: uint8 B,4,H,W ; g: float B,GOAL_DIM
        x = x.float() / 255.0
        h = torch.cat([self.rgb(x[:, :3]), self.dep(x[:, 3:]), self.goal(g)], dim=1)
        v, a = self.v(h), self.a(h)
        return v + a - a.mean(dim=1, keepdim=True)          # Eq. 14
 
 
def greedy(q, obs):
    img, g = obs
    with torch.no_grad():
        qv = q(torch.from_numpy(img)[None].to(DEV), torch.from_numpy(g)[None].to(DEV))[0]
    return int(qv.argmax()), qv.cpu().numpy()
 
 
# --------------------------------------------------------------- replay
class Replay:
    def __init__(self, cap):
        self.cap, self.n, self.i = cap, 0, 0
        self.s = np.zeros((cap, 4, IMG, IMG), np.uint8)
        self.s2 = np.zeros_like(self.s)
        self.g = np.zeros((cap, GOAL_DIM), np.float32)
        self.g2 = np.zeros_like(self.g)
        self.a = np.zeros(cap, np.int64)
        self.r = np.zeros(cap, np.float32)
        self.d = np.zeros(cap, np.float32)
 
    def add(self, s, g, a, r, s2, g2, d):
        i = self.i
        self.s[i], self.g[i], self.a[i], self.r[i] = s, g, a, r
        self.s2[i], self.g2[i], self.d[i] = s2, g2, d
        self.i = (i + 1) % self.cap
        self.n = min(self.n + 1, self.cap)
 
    def sample(self, bs):
        idx = np.random.randint(0, self.n, bs)
        t = lambda x: torch.from_numpy(x[idx]).to(DEV)
        return t(self.s), t(self.g), t(self.a), t(self.r), t(self.s2), t(self.g2), t(self.d)
 
    def save(self, path):                            # uncompressed (fast); only the filled part
        n, tmp = self.n, path + ".tmp"
        with open(tmp, "wb") as f:
            np.savez(f, cap=self.cap, n=n, i=self.i,
                     s=self.s[:n], s2=self.s2[:n], g=self.g[:n], g2=self.g2[:n],
                     a=self.a[:n], r=self.r[:n], d=self.d[:n])
        os.replace(tmp, path)
 
    def load(self, path):
        z = np.load(path)
        if int(z["cap"]) != self.cap:
            print(f"[resume] buffer size changed ({int(z['cap'])} -> {self.cap}); buffer not loaded")
            return False
        n = int(z["n"])
        self.s[:n], self.s2[:n], self.g[:n], self.g2[:n] = z["s"], z["s2"], z["g"], z["g2"]
        self.a[:n], self.r[:n], self.d[:n] = z["a"], z["r"], z["d"]
        self.n, self.i = n, int(z["i"])
        return True
 
 
# ------------------------------------------------------- resume support
def save_state(path, q, q_tgt, opt, step, ep, best):
    tmp = path + ".tmp"
    torch.save({"q": q.state_dict(), "q_tgt": q_tgt.state_dict(), "opt": opt.state_dict(),
                "step": step, "ep": ep, "best": best}, tmp)
    os.replace(tmp, path)
 
 
# ---------------------------------------------------------------- train
def make_env(args):
    env = AirSimEnv(goal=args.goal, goal_radius=args.goal_radius,
                    max_steps=args.max_ep_steps,
                    k_prog=args.k_prog, w_prox=args.w_prox,
                    safe_dist=args.safe_dist, w_time=args.w_time,
                    r_collide=args.r_collide, r_goal=args.r_goal,
                    ip=args.ip, port=args.port, yaw_step_deg=args.yaw_step,
                    gimbal=args.gimbal,
                    pitch_sign=args.pitch_sign, roll_sign=args.roll_sign)
    if not args.no_calib and not (args.pitch_sign and args.roll_sign):
        env.calibrate()
    return env
 
 
def train(args):
    env = make_env(args)
    dash = Dashboard(env) if args.dashboard else None
    writer = SummaryWriter(args.logdir)
    q, q_tgt = DuelingNet().to(DEV), DuelingNet().to(DEV)
    q_tgt.load_state_dict(q.state_dict())
    opt = torch.optim.Adam(q.parameters(), lr=args.lr)
    buf = Replay(args.buffer)
    state_path = args.ckpt.replace(".pt", "_state.pt")
    buf_path = args.ckpt.replace(".pt", "_buffer.npz")
    recent_r, recent_ok = deque(maxlen=20), deque(maxlen=20)
 
    step, ep, best = 0, 0, -1e9
    resumed = False
    if args.resume:
        if os.path.exists(state_path):
            st = torch.load(state_path, map_location=DEV)
            q.load_state_dict(st["q"]); q_tgt.load_state_dict(st["q_tgt"])
            opt.load_state_dict(st["opt"])
            step, ep, best = st["step"], st["ep"], st["best"]
            resumed = True
            if os.path.exists(buf_path):
                buf.load(buf_path)
            else:
                print("[resume] no saved replay buffer -> refilling (warmup applies)")
            print(f"[resume] continuing from episode {ep}, step {step}, "
                  f"buffer {buf.n}/{buf.cap}", flush=True)
        else:
            print(f"[resume] {state_path} not found -> starting fresh")
 
    new_log = not (resumed and os.path.exists("train_log.csv"))
    logf = open("train_log.csv", "w" if new_log else "a", newline="")
    log = csv.writer(logf)
    if new_log:
        log.writerow(["episode", "total_steps", "ep_steps", "ep_reward", "collided", "reached"])
 
    eps = args.eps_start
    try:
        while step < args.total_steps:
            obs, done, ep_r, ep_steps = env.reset(), False, 0.0, 0
            info = {"collided": False, "reached": False, "dist": None}
            if dash:
                dash.new_episode()
            while not done:
                eps = max(args.eps_end, args.eps_start - step / args.eps_steps * (args.eps_start - args.eps_end))
                a_greedy, qv = greedy(q, obs)
                explore = random.random() < eps
                a = random.randrange(N_ACTIONS) if explore else a_greedy
 
                obs2, r, done, terminal, info = env.step(a)
                buf.add(obs[0], obs[1], a, r, obs2[0], obs2[1], float(terminal))
                ep_r, ep_steps, step = ep_r + r, ep_steps + 1, step + 1
 
                if buf.n >= args.warmup:
                    bs_, bg, ba, br, bs2, bg2, bd = buf.sample(args.batch)
                    with torch.no_grad():                   # Double DQN target (Eq. 13/15)
                        a2 = q(bs2, bg2).argmax(1, keepdim=True)
                        y = br + args.gamma * (1 - bd) * q_tgt(bs2, bg2).gather(1, a2).squeeze(1)
                    pred = q(bs_, bg).gather(1, ba[:, None]).squeeze(1)
                    loss = F.smooth_l1_loss(pred, y)
                    opt.zero_grad(); loss.backward()
                    nn.utils.clip_grad_norm_(q.parameters(), 10.0)
                    opt.step()
                    if step % 100 == 0:
                        writer.add_scalar("train/loss", loss.item(), step)
                        writer.add_scalar("train/q_mean", pred.mean().item(), step)
 
                if step % args.target_every == 0:
                    q_tgt.load_state_dict(q.state_dict())
                writer.add_scalar("train/step_reward", r, step)
 
                if dash:
                    dash.update(obs2[0], ep=ep + 1, ep_step=ep_steps, total=step,
                                pos=info["pos"], quat=info["quat"], yaw=info["yaw_deg"],
                                dist=info["dist"], clearance=info["center_depth"],
                                action=a, explore=explore, q=qv, r=r, ep_r=ep_r, eps=eps,
                                collided=info["collided"], reached=info["reached"])
                obs = obs2
 
            ep += 1
            recent_r.append(ep_r); recent_ok.append(float(info["reached"]))
            log.writerow([ep, step, ep_steps, round(ep_r, 3),
                          int(info["collided"]), int(info["reached"])]); logf.flush()
            writer.add_scalar("episode/reward", ep_r, ep)
            writer.add_scalar("episode/reward_avg20", float(np.mean(recent_r)), ep)
            writer.add_scalar("episode/length", ep_steps, ep)
            writer.add_scalar("episode/collided", float(info["collided"]), ep)
            writer.add_scalar("episode/success_rate20", float(np.mean(recent_ok)), ep)
            if info["dist"] is not None:
                writer.add_scalar("episode/final_goal_dist", info["dist"], ep)
            writer.add_scalar("train/epsilon", eps, ep)
            writer.flush()
            print(f"ep {ep:4d} | steps {step:7d} | len {ep_steps:3d} | "
                  f"R {ep_r:7.2f} | eps {eps:.2f} | collided {info['collided']} | "
                  f"reached {info['reached']}", flush=True)
            if ep_r > best:
                best = ep_r
                torch.save(q.state_dict(), args.ckpt.replace(".pt", "_best.pt"))
            if ep % 10 == 0:
                torch.save(q.state_dict(), args.ckpt)
                save_state(state_path, q, q_tgt, opt, step, ep, best)
    except KeyboardInterrupt:
        print("stopped by user")
    finally:
        torch.save(q.state_dict(), args.ckpt)
        save_state(state_path, q, q_tgt, opt, step, ep, best)
        buf.save(buf_path)
        print(f"saved resume state at episode {ep}, step {step}", flush=True)
        writer.close(); logf.close()
        if dash:
            dash.close()
 
 
def evaluate(args):
    env = make_env(args)
    dash = Dashboard(env) if args.dashboard else None
    q = DuelingNet().to(DEV)
    q.load_state_dict(torch.load(args.ckpt, map_location=DEV)); q.eval()
    try:
        for ep in range(args.eval_eps):
            obs, done, R, path = env.reset(), False, 0.0, []
            if dash:
                dash.new_episode()
            while not done:
                a, qv = greedy(q, obs)
                obs, r, done, _, info = env.step(a)
                R += r; path.append(info["pos"])
                if dash:
                    dash.update(obs[0], ep=ep + 1, ep_step=len(path), total=len(path),
                                pos=info["pos"], quat=info["quat"], yaw=info["yaw_deg"],
                                dist=info["dist"], clearance=info["center_depth"],
                                action=a, explore=False, q=qv, r=r, ep_r=R, eps=0.0,
                                collided=info["collided"], reached=info["reached"])
            print(f"eval ep {ep}: reward {R:.2f}, steps {len(path)}, "
                  f"collided {info['collided']}, reached {info['reached']}, "
                  f"end pos {path[-1]}")
    except KeyboardInterrupt:
        print("stopped by user")
    finally:
        if dash:
            dash.close()
 
 
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["train", "eval"], default="train")
    p.add_argument("--ip", default="127.0.0.1", help="AirSim host (127.0.0.1 if using SSH tunnel)")
    p.add_argument("--port", type=int, default=41451)
    p.add_argument("--ckpt", default="ddqn.pt")
    p.add_argument("--goal", type=float, nargs=3, metavar=("X", "Y", "Z"), default=None,
                   help="goal point in AirSim NED coords (m); z is negative up")
    p.add_argument("--goal-radius", type=float, default=2.0, help="reached if within this distance (m)")
    p.add_argument("--yaw-step", type=float, default=20.0, help="degrees turned per yaw action")
    p.add_argument("--dashboard", action="store_true", help="show live OpenCV dashboard window")
    p.add_argument("--logdir", default="runs/ddqn", help="TensorBoard log directory")
    p.add_argument("--max-ep-steps", type=int, default=500)
    p.add_argument("--total-steps", type=int, default=100_000)
    p.add_argument("--buffer", type=int, default=20_000)
    p.add_argument("--warmup", type=int, default=1_000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--eps-start", type=float, default=1.0, help="initial epsilon")
    p.add_argument("--eps-end", type=float, default=0.05)
    p.add_argument("--eps-steps", type=int, default=30_000)
    p.add_argument("--target-every", type=int, default=1_000)
    p.add_argument("--k-prog", type=float, default=0.1, help="reward per meter of progress")
    p.add_argument("--w-prox", type=float, default=0.1, help="max per-step proximity penalty")
    p.add_argument("--safe-dist", type=float, default=3.0, help="proximity penalty starts below this depth (m)")
    p.add_argument("--w-time", type=float, default=0.01, help="per-step time penalty")
    p.add_argument("--r-collide", type=float, default=-10.0)
    p.add_argument("--r-goal", type=float, default=10.0)
    p.add_argument("--eval-eps", type=int, default=5)
    p.add_argument("--resume", action="store_true",
                   help="continue training from <ckpt>_state.pt / <ckpt>_buffer.npz if present")
    p.add_argument("--gimbal", action="store_true",
                   help="point the camera along the flight path when climbing/descending")
    p.add_argument("--no-calib", action="store_true", help="skip the roll/pitch sign calibration")
    p.add_argument("--pitch-sign", type=int, choices=[-1, 0, 1], default=0,
                   help="API pitch sign for forward motion (0 = auto-calibrate)")
    p.add_argument("--roll-sign", type=int, choices=[-1, 0, 1], default=0,
                   help="API roll sign for rightward motion (0 = auto-calibrate)")
    args = p.parse_args()
    train(args) if args.mode == "train" else evaluate(args)
 