"""
Drive-only combat environment (DriveEnv): 2-action RL against 100% horizontal
spinners with a virtual human co-driver operating the hammer-saw weapon.

Nemesis's human operator controls all weapon functions (blade spin-up and arm
swings); the RL policy ONLY drives: action = [throttle, turn] in [-1, 1]^2.

Key differences from SawEnv:
    actions      act_dim = 2 (throttle, turn). No arm or blade outputs.
    observation  DRIVE_OBS_DIM = 37:
                   0..23  base Observer (pose, heading, tracked speed, gyro,
                          prev throttle/turn, bearing/dist/prox, enemy body vel,
                          enemy pos, 8 analytical 24 ft BattleBox wall rays)
                  24..25  own half_len - 2, half_wid - 2
                  26      time_left / 180 s
                  27..34  opponent card: one-hot (none, vert, drum, horiz) +
                          (len - 2, wid - 2, fore / 3, rad / 2)
                  35      flank strike-window proximity exp(-gap_legal / 2.0)
                  36      in-legal-window flag (legal flank & rel_speed < 6.5 ft/s)
    opponents    100% horizontal bar spinners (W_HORIZ) across ALL 8 combat
                 tactics (TURRET, PURSUER, FEINTER, CHARGER, FLANKER, WEAVER,
                 EVADER, PINNER) + SelfPlayController snapshots (driving
                 horizontal spinners). PROFILE_TRAVES provides Traves-like
                 bar geometry without collapsing tactics to 3 types.
    rewards      Virtual human co-driver rewards holding a clean legal flank/rear
                 strike window (shrink=0.2, rel_speed < 6.5 ft/s) continuously
                 (+0.20/s) and triggers a virtual hammer strike after a
                 randomized human reaction time (0.25..0.55 s, 1.5 s cooldown).
                 High survival penalty (R_TAKEN_SHARE = 1.25), wall pinning
                 (+0.15/s e_squeezed, -0.15/s o_squeezed), gentle slow penalty
                 (0.008/s), and widened yaw/yaw_gain DR for exogenous gyro
                 precession from the human-controlled blade.
"""
import math

import torch

from config import (
    DEVICE, ARENA_FT, DT, CTRL_DT, V_MAX_FT, YAW_RATE_MAX, GRIP_STATIC_FT,
    R_SAW_WALL_HIT, R_SAW_WALL_PER_S, R_ACTION_RATE,
    DMG_HAMMER_SAW, DMG_HAMMER_BLOW, DMG_SPINNER, ATTACK_IN_DMG,
    REBITE_S, KNOCK_SPIN_FT_S, KNOCK_YAW, HORIZ_SIDEWAYS,
    STUN_S, AIR_S, BLOW_STUN_S, STUN_TRACTION, SQUEEZE_GAP_FT,
    R_DAMAGE, R_PASSIVE_PER_S, PASSIVE_FT, PASSIVE_CLOSE_FT_S,
    SAW_RAY_RANGE_FT, SAW_DR, DR_OUR_HALF_LEN, DR_OUR_HALF_WID,
    DR_EN_HALF_LEN, DR_EN_HALF_WID, DR_REVERSE, DR_TREAD_SHARE,
    TRACK_LOSS_S, TRACK_LOSS_WHO, TRACK_LOSS_TOUCHING,
    PRIV_DIM, DRIVE_OBS_DIM, DRIVE_ACT_DIM,
    DRIVE_AUX_CONT_DIM, DRIVE_AUX_BIN_DIM, DRIVE_AUX_DIM,
    angle_wrap,
)
from environment import (
    BattleEnv, RANGES, integrate_robot, _U, _dr,
    RW_OUTCOME, RW_TIME, RW_SHAPE, RW_WALL, RW_SMOOTH,
)
from opponent_library import SELFPLAY, SHARP_TOP
import saw_gate
import saw_walls
from saw_gate import (
    GateCal, landing_class, their_heading, _poses_at,
    GATE_SHRINK_FT, GATE_FRONT_MARGIN_FT,
)
from saw_field import SawField, Scenario, PROFILE_TRAVES
from saw_env import (
    SawEnv, body_gap, body_contact,
    W_NONE, W_VERT, W_DRUM, W_HORIZ,
    T_HAMMER, T_BLOW, T_TAKEN, T_DEALT, T_HURT,
    T_PINNED_S, T_HAZARD_S, T_STUNNED_S, T_PASSIVE_S, T_SOLID, T_REQ,
    _NEVER,
)

PHYSICS_VERSION = "drive-v1"

# Drive-only opponent & reward parameters
DRIVE_TRAVES_SHARE    = 0.25    # share of horizontal opponents with Traves-like geometry (all 8 tactics active)
DRIVE_P_RANGE         = (0.3, 1.0)
DRIVE_SHARP_TOP       = 0.95    # tougher sharp opponent skill cap (vs 0.70 in saw)
DRIVE_R_TAKEN_SHARE   = 1.25    # strongly penalize eating horizontal bar hits
DRIVE_R_SLOW_PER_S    = 0.008   # gentle idle penalty so RL can stabilize flank windows
DRIVE_HOLD_REWARD_S   = 0.20    # continuous shaping per second while holding a clean legal flank window
DRIVE_PIN_REWARD_S    = 0.15    # per second rewarding e_squeezed / penalizing o_squeezed
DRIVE_STRIKE_REL_V    = 6.5     # max relative speed (ft/s) for a clean human strike window
DRIVE_HUMAN_RT_S      = (0.25, 0.55)   # randomized human operator reaction time (s)
DRIVE_HUMAN_CD_S      = 1.50    # cooldown between virtual human hammer strikes (s)
DRIVE_STRIKE_SHRINK   = 0.20    # landing_class shrink margin (ft)

# Widened yaw & yaw_gain DR so the GRU adapts online to unknown external blade gyro precession
DRIVE_DR = {
    **RANGES,
    **SAW_DR,
    "yaw": (0.45, 1.10),
    "yaw_gain": (0.70, 1.15),
}


def decode_base24(obs24):
    """Decode the 24-column base Observer vector into world-frame tensors."""
    half = ARENA_FT / 2
    sa, ca = obs24[:, 2], obs24[:, 3]
    f, l = obs24[:, 12] * V_MAX_FT, obs24[:, 13] * V_MAX_FT
    return dict(
        x=obs24[:, 0] * half + half,
        y=obs24[:, 1] * half + half,
        a=torch.atan2(sa, ca),
        v=obs24[:, 4] * V_MAX_FT,
        w=obs24[:, 5] * YAW_RATE_MAX,
        ex=obs24[:, 14] * half + half,
        ey=obs24[:, 15] * half + half,
        evx=f * ca - l * sa,
        evy=f * sa + l * ca,
    )


def drive_strike_window(base24, card, cal, shrink=GATE_SHRINK_FT, front_margin=GATE_FRONT_MARGIN_FT):
    """Sensor-only flank strike-window proximity and flag (no truth leakage).

    Shared identically by DriveEnv._observe, self-play opponents, and deploy.SawPilot.
    Returns (gap_legal (n,), in_window (n,) bool):
      - gap_legal: 0 when hammer point is in a legal flank/rear window, smooth
        distance to body otherwise, plus a weapon-zone offset when in front of
        an armed spinner's weapon so exp(-gap_legal / 2.0) guides around the bar.
      - in_window: True when legal flank landing AND tracked relative speed < 6.5 ft/s.
    """
    d = decode_base24(base24)
    h = their_heading(d, None)
    x, y, a, ex, ey = _poses_at(d, cal.latency)
    reach = cal.half_len + cal.reach
    fx = x + reach * torch.cos(a)
    fy = y + reach * torch.sin(a)
    kind = card["kind"]
    spinner = (kind == W_VERT) | (kind == W_DRUM) | (kind == W_HORIZ)
    legal, side, _, gap = landing_class(
        fx, fy, cal.tip, ex, ey, h,
        card["len"], card["wid"], kind, card["fore"], card["wide"], card["rad"],
        guard=spinner, front_margin=front_margin, shrink=shrink, return_gap=True,
    )
    ce, se = torch.cos(h), torch.sin(h)
    ahead = ce * (fx - ex) + se * (fy - ey) - card["len"]
    m = front_margin + shrink
    zone_pen = torch.where(spinner & ((ahead > -m) | side), (ahead + m).clamp(min=0.0) + 2.0, 0.0)
    gap_legal = torch.where(legal, torch.zeros_like(gap), gap + zone_pen)

    ca, sa = base24[:, 3], base24[:, 2]
    ovx_w = d["v"] * ca
    ovy_w = d["v"] * sa
    rel_speed = torch.sqrt((d["evx"] - ovx_w) ** 2 + (d["evy"] - ovy_w) ** 2 + 1e-6)
    in_window = legal & (rel_speed < DRIVE_STRIKE_REL_V)
    return gap_legal, in_window


def build_drive_obs(base24, own_len, own_wid, time_left_norm, card, gap_legal, in_window):
    """Assemble the exact 37-dim DriveEnv observation vector.

    Shared identically by DriveEnv and deploy.SawPilot.
    """
    kind = card["kind"]
    extra = torch.stack([
        own_len - 2.0,
        own_wid - 2.0,
        time_left_norm,
        (kind == W_NONE).float(),
        (kind == W_VERT).float(),
        (kind == W_DRUM).float(),
        (kind == W_HORIZ).float(),
        card["len"] - 2.0,
        card["wid"] - 2.0,
        card["fore"] / 3.0,
        card["rad"] / 2.0,
        torch.exp(-gap_legal / 2.0),
        in_window.float(),
    ], dim=1)
    obs = torch.cat([base24, extra], dim=1)
    assert obs.shape[1] == DRIVE_OBS_DIM
    return obs


class DriveField(SawField):
    """Opponent field for DriveEnv:
    - 100% horizontal spinner opponents (W_HORIZ), mixing Traves-like geometry
      (default 25%) with varied horizontal bar geometries (75%).
    - Preserves ALL 8 combat tactics (does NOT collapse PROFILE_TRAVES to 3).
    - Raises effective SHARP_TOP from 0.70 to DRIVE_SHARP_TOP (0.95).
    - Supports SelfPlayController slots via types_override.
    """

    def before_opponents(self, idx, env):
        k, sc = idx.numel(), self.sc
        drills = env.stage == "pretrain"
        r_prof = torch.rand(k, device=DEVICE)
        if drills or sc.legacy_field:
            share = 0.0
        else:
            share = DRIVE_TRAVES_SHARE if sc.traves_share is None else sc.traves_share
        prof = torch.where(r_prof < share, PROFILE_TRAVES, 0)

        rng = sc.p_range if sc.p_range is not None else env.p_range
        if sc.p is not None:
            p_k = torch.full((k,), float(sc.p), device=DEVICE)
        elif rng is not None:
            p_k = _U(k, float(rng[0]), float(rng[1]))
        else:
            p_k = torch.full((k,), float(env.p), device=DEVICE)

        self.profile[idx], self.p[idx] = prof, p_k

        # Raise effective sharp skill ceiling while keeping OpponentMixture untouched
        p_for_opp = (p_k * (DRIVE_SHARP_TOP / SHARP_TOP)).clamp(max=1.0 / SHARP_TOP)

        # Preserve all 8 combat tactics for scripted opponents; assign SELFPLAY slots when enabled
        if not drills and env.selfplay is not None and env.selfplay_frac > 0.0:
            is_sp = torch.rand(k, device=DEVICE) < env.selfplay_frac
            override = torch.where(is_sp, SELFPLAY, -1)
        else:
            override = None
        return p_for_opp, override


class _MirroredDriveObserver:
    """Adapter passed to SelfPlayController.act() that observes from the
    enemy's perspective and appends the exact 13 DriveEnv extra columns."""

    def __init__(self, env):
        self.env = env

    def observe(self, prev_action):
        e = self.env
        base24 = e.en_observer.observe(prev_action)
        left = (e.horizon - e.steps).clamp(min=0).float() * DT / 180.0
        # Opponent sees our body and a nominal weapon card for us (front reach)
        our_card = dict(
            kind=torch.full((e.n,), W_HORIZ, dtype=torch.long, device=DEVICE),
            len=e.o_len,
            wid=e.o_wid,
            fore=e.saw_o.fore,
            rad=e.saw_o.rad,
            wide=torch.zeros(e.n, device=DEVICE),
        )
        en_cal = GateCal(
            half_len=e.e_len,
            half_wid=e.e_wid,
            reach=(e.saw_e.fore - e.e_len).clamp(min=0.5),
            tip=e.saw_e.rad.clamp(min=0.6),
            latency=(e.en_observer.lag + e.en_lag).float() * DT,
            cmd_lat=e.en_lag.float() * DT,
            fire_s=torch.full((e.n,), 0.35, device=DEVICE),
            retract_s=torch.full((e.n,), 0.50, device=DEVICE),
        )
        gap_legal, in_window = drive_strike_window(base24, our_card, en_cal)
        return build_drive_obs(base24, e.e_len, e.e_wid, left, our_card, gap_legal, in_window)


class DriveEnv(SawEnv):
    """n parallel drive-only fights against horizontal spinners."""

    rules = "drive"
    physics_version = PHYSICS_VERSION
    obs_dim = DRIVE_OBS_DIM
    act_dim = DRIVE_ACT_DIM
    priv_dim = PRIV_DIM
    aux_cont_dim = DRIVE_AUX_CONT_DIM
    aux_bin_dim = DRIVE_AUX_BIN_DIM
    aux_dim = DRIVE_AUX_DIM
    ranges = DRIVE_DR

    def __init__(self, n, stage="combat", p=0.65, auto_reset=True, scenario=None, arm_gate=None, p_range=None,
                 gate_rule="heading"):
        # Force 100% horizontal opponents while keeping Traves geometry share configurable (default 0.25)
        if scenario is None:
            sc = Scenario(traves_share=DRIVE_TRAVES_SHARE, weapon_shares=(0.0, 0.0, 1.0))
        else:
            sc = Scenario(
                fight_s=scenario.fight_s,
                swings=scenario.swings,
                reach_ft=scenario.reach_ft,
                traves_share=DRIVE_TRAVES_SHARE if scenario.traves_share is None else scenario.traves_share,
                p=scenario.p,
                p_range=scenario.p_range,
                heading_mode=scenario.heading_mode,
                arm_reading=scenario.arm_reading,
                blade_reading=scenario.blade_reading,
                camera_period=scenario.camera_period,
                from_bell=scenario.from_bell,
                weapon_fail_share=scenario.weapon_fail_share,
                weapon_shares=(0.0, 0.0, 1.0),
                legacy_field=scenario.legacy_field,
            )
        if p_range is None and sc.p is None and sc.p_range is None and stage == "combat":
            p_range = DRIVE_P_RANGE

        # Allocate DriveEnv-only tensors BEFORE SawEnv.__init__ triggers initial reset()
        f = lambda v=0.0: torch.full((n,), v, device=DEVICE)
        self._drive_selfplay = None
        self._drive_selfplay_frac = 0.0
        self.window_hold = f(0.0)
        self.human_rt = f(0.40)
        self.human_cd = f(0.0)
        self.human_blade_tgt = f(1.0)
        self.human_blade_t = f(4.0)
        self._sp_observer = _MirroredDriveObserver(self)

        super().__init__(n, stage=stage, p=p, auto_reset=auto_reset, scenario=sc,
                         arm_gate=False, p_range=p_range, gate_rule=gate_rule)

        # Swap in DriveField, 100% horizontal weapon, 2-dim radio buffer, analytical enemy rays
        self.field = DriveField(n, self.scenario)
        self.forced_weapon = W_HORIZ
        self.r_slow = DRIVE_R_SLOW_PER_S
        self.sent = torch.zeros(n, DRIVE_ACT_DIM, device=DEVICE)
        self.en_observer.wall_rays_fn = saw_walls.ray_distances
        self.en_observer.ray_range = SAW_RAY_RANGE_FT
        self.reset()

    # Enable SelfPlayController (overriding SawEnv's disallowing property)
    @property
    def selfplay(self):
        return self._drive_selfplay

    @selfplay.setter
    def selfplay(self, value):
        self._drive_selfplay = value

    @property
    def selfplay_frac(self):
        return self._drive_selfplay_frac

    @selfplay_frac.setter
    def selfplay_frac(self, value):
        self._drive_selfplay_frac = float(value)

    # ── Reset ─────────────────────────────────────────────────────────────

    def reset_at(self, idx):
        if idx.numel() == 0:
            return
        super().reset_at(idx)
        k = idx.numel()
        self.window_hold[idx] = 0.0
        self.human_cd[idx] = 0.0
        self.human_rt[idx] = _U(k, *DRIVE_HUMAN_RT_S)
        # Simulated human blade state: mostly spun up, occasionally partial/idle so gyro load varies
        self.human_blade_tgt[idx] = torch.where(torch.rand(k, device=DEVICE) < 0.85, 1.0, _U(k, 0.0, 0.7))
        self.human_blade_t[idx] = _U(k, 2.0, 8.0)

    def _adjust_start(self, idx):
        super()._adjust_start(idx)
        k = idx.numel()
        # Human operates the weapon; RL never swings the arm in physics
        self.saw_o.jammed[idx] = True
        self.saw_o.arm[idx] = 0.0
        self.saw_o.fire[idx] = False

        # Ensure EVERY armed opponent (including self-play!) carries a real horizontal spinner
        sp = self.opponents.types[idx] == SELFPLAY
        if bool(sp.any()):
            sp_idx = idx[sp]
            ks = sp_idx.numel()
            self.e_len[sp_idx] = _dr(ks, DR_EN_HALF_LEN)
            self.e_wid[sp_idx] = _dr(ks, DR_EN_HALF_WID)
            self.field.bodies(sp_idx, self.e_len, self.e_wid, torch.ones(ks, dtype=torch.bool, device=DEVICE))
            self.saw_e.reset(sp_idx, torch.full((ks,), W_HORIZ, dtype=torch.long, device=DEVICE),
                             self.e_len[sp_idx], self.e_wid[sp_idx])
            self.field.weapon(sp_idx, self.saw_e, self.e_len, self.e_wid, self.horizon[sp_idx])
            self.field.blade_starts(sp_idx, self.from_bell[sp_idx], self.saw_o, self.saw_e)
            self.e_rev[sp_idx] = _dr(ks, DR_REVERSE)
            self.e_tread_k[sp_idx] = _dr(ks, DR_TREAD_SHARE) * self.e_wid[sp_idx] * YAW_RATE_MAX / V_MAX_FT

        # Guarantee armed scripted rows also carry W_HORIZ even on initial super().__init__ pass
        armed = self.opponents.armed[idx]
        non_horiz = armed & (self.saw_e.kind[idx] != W_HORIZ)
        if bool(non_horiz.any()):
            fix_idx = idx[non_horiz]
            kf = fix_idx.numel()
            self.saw_e.reset(fix_idx, torch.full((kf,), W_HORIZ, dtype=torch.long, device=DEVICE),
                             self.e_len[fix_idx], self.e_wid[fix_idx])
            self.field.weapon(fix_idx, self.saw_e, self.e_len, self.e_wid, self.horizon[fix_idx])
            self.field.blade_starts(fix_idx, self.from_bell[fix_idx], self.saw_o, self.saw_e)

    # ── Step & Physics ────────────────────────────────────────────────────

    def step(self, action):
        action = action.clamp(-1.0, 1.0)
        # Radio: occasional command drop on 2-dim drive command
        dropped = torch.rand(self.n, device=DEVICE) < self.cmd_drop
        self.sent = torch.where(dropped.unsqueeze(1), self.sent, action)
        self._thr_sent = self.sent[:, 0].clone()
        # Exogenous simulated human blade speed changes (creates realistic gyro precession)
        self.human_blade_t = self.human_blade_t - CTRL_DT
        flip = self.human_blade_t <= 0.0
        if bool(flip.any()):
            self.human_blade_tgt = torch.where(
                flip,
                torch.where(torch.rand(self.n, device=DEVICE) < 0.85, 1.0, _U(self.n, 0.0, 0.7)),
                self.human_blade_tgt,
            )
            self.human_blade_t = torch.where(flip, _U(self.n, 2.0, 8.0), self.human_blade_t)
        # Camera track loss (identical to SawEnv.step)
        self.lost_t = (self.lost_t - CTRL_DT).clamp(min=0.0)
        rate = self.track_loss_hz * torch.where(self.touching, TRACK_LOSS_TOUCHING, 1.0)
        losing = (self.lost_t <= 0) & (torch.rand(self.n, device=DEVICE) < rate * CTRL_DT)
        self.lost_t = torch.where(losing, _U(self.n, *TRACK_LOSS_S), self.lost_t)
        who = torch.rand(self.n, device=DEVICE)
        them, us = TRACK_LOSS_WHO
        self.lost_who = torch.where(losing, (who >= them).long() + (who >= them + us).long(), self.lost_who)
        lost = self.lost_t > 0
        self.observer.lost = lost & (self.lost_who != 1)
        self.observer.lost_own = lost & (self.lost_who != 0)
        return BattleEnv.step(self, action)

    def _enemy_decides(self):
        self.en_wcmd.zero_()
        if self.manual_enemy:
            return BattleEnv._enemy_decides(self)
        throttle, omega = self.opponents.act(
            self.ex, self.ey, self.ea, self.evx, self.ox, self.oy, self.enemy,
            blade=torch.where(self.saw_e.dead, 1.0, self.saw_e.blade),
        )
        if self.selfplay is None:
            self.en_cmd[:, 0], self.en_cmd[:, 1] = throttle, omega
            return
        sp = self.opponents.types == SELFPLAY
        act = self.selfplay.act(self._sp_observer, sp)
        self.en_cmd[:, 0] = torch.where(sp, act[:, 0], throttle)
        self.en_cmd[:, 1] = torch.where(sp, act[:, 1] * YAW_RATE_MAX, omega)

    def _physics_step(self, action):
        alive = (~self.done).float()
        so, se = self.saw_o, self.saw_e
        cmd, en = self._lag(self.sent), self._enemy_lag()

        # Treads scaling (matches deploy mixer)
        over = (cmd[:, 0].abs() + self.tread_k * cmd[:, 1].abs()).clamp(min=1.0)
        cmd = cmd / over.unsqueeze(1)
        e_over = torch.where(
            self.e_tread_k > 0,
            (en[:, 0].abs() + self.e_tread_k * en[:, 1].abs() / YAW_RATE_MAX).clamp(min=1.0),
            1.0,
        )
        en = torch.cat([en[:, 0:2] / e_over.unsqueeze(1), en[:, 2:4]], dim=1)

        se.dead = se.dead | (se.spinner & (self.steps >= self.field.dead_at))
        arm_park = torch.full((self.n,), -1.0, device=DEVICE)
        so.step(arm_park, 2.0 * self.human_blade_tgt - 1.0, cmd[:, 0].abs(), alive)
        se.step(en[:, 2], en[:, 3], en[:, 0].abs(), alive)

        o_out, e_out = self.o_stun > 0, self.e_stun > 0
        o_fly, e_fly = self.o_air > 0, self.e_air > 0
        one = torch.ones_like(alive)
        o_thr = torch.where(cmd[:, 0] < 0, cmd[:, 0] * self.rev, cmd[:, 0])
        e_thr = torch.where(en[:, 0] < 0, en[:, 0] * self.e_rev, en[:, 0])
        (self.ox, self.oy, self.oa, self.ovx, self.o_omega,
         self.o_drifting, self.o_drift, our_impact) = integrate_robot(
            self.ox, self.oy, self.oa, self.ovx, self.o_omega, self.o_drifting, self.o_drift,
            o_thr * ~o_out, cmd[:, 1] * YAW_RATE_MAX * ~o_out, self.our, alive,
            traction=torch.where(o_out, STUN_TRACTION, 1.0),
            yaw_scale=(1.0 - so.gyro * so.blade) * torch.where(self.o_squeezed, self.squeeze_yaw, one),
            scrape_walls=True, free=o_fly, sliding=o_out & ~o_fly, wall_in=torch.minimum(self.o_len, self.o_wid),
        )
        (self.ex, self.ey, self.ea, self.evx, self.e_omega,
         self.e_drifting, self.e_drift, _) = integrate_robot(
            self.ex, self.ey, self.ea, self.evx, self.e_omega, self.e_drifting, self.e_drift,
            e_thr * ~e_out, en[:, 1] * ~e_out, self.enemy, alive,
            traction=torch.where(e_out, STUN_TRACTION, 1.0),
            yaw_scale=(1.0 - se.gyro * se.blade) * torch.where(self.e_squeezed, self.squeeze_yaw, one),
            scrape_walls=True, free=e_fly, sliding=e_out & ~e_fly, wall_in=torch.minimum(self.e_len, self.e_wid),
        )
        self.o_stun = (self.o_stun - DT * alive).clamp(min=0.0)
        self.e_stun = (self.e_stun - DT * alive).clamp(min=0.0)
        self.o_air = (self.o_air - DT * alive).clamp(min=0.0)
        self.e_air = (self.e_air - DT * alive).clamp(min=0.0)

        self._rules(our_impact)

    # ── Rules & Virtual Human Co-Driver Rewards ───────────────────────────

    def _rules(self, our_impact):
        so, se = self.saw_o, self.saw_e
        live = ~self.done
        dx, dy = self.ex - self.ox, self.ey - self.oy
        dist = torch.sqrt(dx * dx + dy * dy + 1e-6)
        cos_o, sin_o = torch.cos(self.oa), torch.sin(self.oa)
        cos_e, sin_e = torch.cos(self.ea), torch.sin(self.ea)
        e_horiz = se.kind == W_HORIZ
        our_body = (self.ox, self.oy, cos_o, sin_o, self.o_len, self.o_wid)
        col = lambda t: t.unsqueeze(1)

        # Enemy horizontal bar contact against our body
        e_fx, e_fy = se.front_discs(self.ex, self.ey, cos_e, sin_e)
        e_f_gap = body_gap(e_fx, e_fy, *our_body)
        e_f_in = (e_f_gap < col(se.rad)).any(dim=1)
        e_ready = live & (se.rebite <= 0)
        e_blade = se.blade
        worth = lambda blade, floor: ((blade ** 2 - floor) / (1.0 - floor)).clamp(min=0.0)
        e_energy = worth(e_blade, self.armour_o) * se.power

        nearest = e_f_gap.argmin(dim=1, keepdim=True)
        hit_x, hit_y = e_fx.gather(1, nearest).squeeze(1), e_fy.gather(1, nearest).squeeze(1)
        e_front = e_f_in & se.front_low & se.spinning & e_ready
        hurt = e_front.float() * DMG_SPINNER * e_energy

        # Virtual Human Co-Driver Strike Window:
        # Hold a clean legal flank/rear strike position (shrink=0.2) with low relative speed (< 6.5 ft/s).
        o_fx = self.ox + cos_o * so.fore
        o_fy = self.oy + sin_o * so.fore
        guards = se.spinner & (~e_horiz | se.spinning)
        legal, _, _ = landing_class(
            o_fx, o_fy, so.rad,
            self.ex, self.ey, self.ea, self.e_len, self.e_wid,
            se.kind, se.fore, se.wide, se.rad,
            guard=guards, front_margin=self.front_margin, shrink=DRIVE_STRIKE_SHRINK,
        )
        ovx_w = cos_o * self.ovx - sin_o * self.o_drift
        ovy_w = sin_o * self.ovx + cos_o * self.o_drift
        evx_w = cos_e * self.evx - sin_e * self.e_drift
        evy_w = sin_e * self.evx + cos_e * self.e_drift
        rel_speed = torch.sqrt((ovx_w - evx_w) ** 2 + (ovy_w - evy_w) ** 2 + 1e-6)
        clean_window = live & (self.o_stun <= 0) & legal & (rel_speed < DRIVE_STRIKE_REL_V)

        self.human_cd = (self.human_cd - DT * live.float()).clamp(min=0.0)
        can_hold = clean_window & (self.human_cd <= 0.0)
        self.window_hold = torch.where(can_hold, self.window_hold + DT, 0.0)
        v_strike = can_hold & (self.window_hold >= self.human_rt)

        # Continuous shaping for presenting/stabilizing a clean flank strike window
        self._add_reward(RW_SHAPE, DRIVE_HOLD_REWARD_S * DT * clean_window.float())

        # Virtual human hammer strike: standard hammer-saw damage + stun + blade drop + cooldown
        o_energy = worth(so.blade.clamp(min=0.85), self.armour_e) * so.power
        dealt = v_strike.float() * (DMG_HAMMER_SAW * o_energy + DMG_HAMMER_BLOW)
        solid = v_strike & (DMG_HAMMER_SAW * o_energy >= ATTACK_IN_DMG)
        self.e_stun = torch.maximum(self.e_stun, v_strike.float() * o_energy * BLOW_STUN_S)
        so.blade = torch.where(v_strike, so.blade * so.keep, so.blade)
        self.window_hold = torch.where(v_strike, 0.0, self.window_hold)
        self.human_cd = torch.where(v_strike, DRIVE_HUMAN_CD_S, self.human_cd)
        if bool(v_strike.any()):
            self.human_rt = torch.where(v_strike, _U(self.n, *DRIVE_HUMAN_RT_S), self.human_rt)

        # Solid body contact
        touching, depth, nx, ny = body_contact(
            dx, dy, cos_o, sin_o, cos_e, sin_e,
            self.o_len, self.o_wid, self.e_len, self.e_wid,
        )
        touching = touching & live
        self.touching = touching
        self._shove(touching, depth, nx, ny)

        # Enemy spinner throw on us
        o_size = 0.5 * (self.o_len + self.o_wid)
        f = e_front.float() * e_blade * se.power
        hub_x, hub_y = self.ex + cos_e * se.fore, self.ey + sin_e * se.fore
        ux, uy = self.ox - hub_x, self.oy - hub_y
        away = torch.sqrt(ux * ux + uy * uy + 1e-6)
        ux, uy = ux / away, uy / away
        tx = torch.where(e_horiz, -uy * se.turn * HORIZ_SIDEWAYS + ux * (1.0 - HORIZ_SIDEWAYS), cos_e)
        ty = torch.where(e_horiz, ux * se.turn * HORIZ_SIDEWAYS + uy * (1.0 - HORIZ_SIDEWAYS), sin_e)
        wx = tx * f * KNOCK_SPIN_FT_S
        wy = ty * f * KNOCK_SPIN_FT_S
        strength = e_front.float() * e_energy
        spin_o = (((hit_x - self.ox) * ty - (hit_y - self.oy) * tx) / o_size).clamp(-1.0, 1.0) * KNOCK_YAW
        self._throw(True, wx, wy, f * spin_o, strength * STUN_S, air=strength * AIR_S)
        self._throw(False, -wx * se.recoil, -wy * se.recoil,
                    stun=strength * se.recoil * STUN_S, air=strength * se.recoil * AIR_S)

        # Impact heading shock on gyro estimate
        self.observer.bias[:, 4] += torch.randn_like(f) * self.hdg_kick * f

        # Enemy blade drop & rebite cooldown
        se.blade = torch.where(e_front, e_blade * se.keep, e_blade)
        se.rebite = torch.where(e_front, REBITE_S, se.rebite)
        se.bound = live & e_f_in & se.front_low

        # Walls & wall pinning / ring control
        (o_gap, o_hit), (e_gap, _) = self._wall(True), self._wall(False)
        our_impact = torch.maximum(our_impact, o_hit)
        o_wall = live & (o_gap <= 1e-3)
        self._add_reward(RW_WALL, -R_SAW_WALL_HIT * (o_wall & ~self.o_on_wall) * our_impact / V_MAX_FT)
        self.wall_touch |= o_wall
        self.o_on_wall = o_wall
        self.o_squeezed = touching & (o_gap < SQUEEZE_GAP_FT)
        self.e_squeezed = touching & (e_gap < SQUEEZE_GAP_FT)
        self._add_reward(RW_SHAPE, DRIVE_PIN_REWARD_S * DT * (live & self.e_squeezed).float()
                         - DRIVE_PIN_REWARD_S * DT * (live & self.o_squeezed).float())

        # Aggression (anti-stalling) + gentle slow penalty
        closing = (ovx_w * dx + ovy_w * dy) / dist
        passive = live & self.opponents.armed & (dist > PASSIVE_FT) & (closing < PASSIVE_CLOSE_FT_S)
        self._add_reward(RW_TIME, -R_PASSIVE_PER_S * DT * passive)
        speed = torch.sqrt(self.ovx ** 2 + self.o_drift ** 2)
        self._add_reward(RW_TIME, -self.r_slow * DT * (1.0 - speed / self.our.v_max.clamp(min=1.0)).clamp(0.0, 1.0)
                         * (live & (self.o_stun <= 0)))

        # Survival-weighted damage outcome (R_TAKEN_SHARE = 1.25)
        self._add_reward(RW_OUTCOME, R_DAMAGE * (dealt - DRIVE_R_TAKEN_SHARE * hurt))

        z = torch.zeros_like(dealt)
        self.tally[:, :T_REQ] += torch.stack([
            z, v_strike.float(), v_strike.float(), z, z, e_front.float(),
            dealt, hurt, self.o_squeezed.float() * DT, z, (live & (self.o_stun > 0)).float() * DT,
            passive.float() * DT, solid.float(), z,
        ], dim=1)

    def _dense_rewards(self, action, was_alive):
        alive = was_alive.float()
        self._add_reward(RW_WALL, -R_SAW_WALL_PER_S * CTRL_DT * self.wall_touch.float())
        self._add_reward(RW_SMOOTH, -R_ACTION_RATE * ((action - self.prev_action) ** 2).sum(1) * alive)
        phi = self._potential()
        self._add_reward(RW_SHAPE, (torch.where(self.done, 0.0, self.gamma * phi) - self.phi) * alive)
        self.phi = phi

    # ── Observation, Privileged Critic & Aux Targets ──────────────────────

    def _observe(self, idx=None):
        sel = self._ar if idx is None else idx
        base24 = self.observer.observe(self.prev_action, idx=idx)
        card = self._card(idx)
        cal = self.gate.cal.rows(idx)
        gap_legal, in_window = drive_strike_window(base24, card, cal)
        if idx is None:
            self.gate_open = in_window
            left = self.horizon - self.steps
        else:
            self.gate_open[idx] = in_window
            left = self.horizon[idx] - self.steps[idx]
        time_left_norm = left.clamp(min=0).float() * DT / 180.0
        return build_drive_obs(base24, self.o_len[sel], self.o_wid[sel], time_left_norm, card, gap_legal, in_window)

    def privileged(self):
        """70-dim privileged critic state (same layout as SawEnv.privileged,
        with window_hold and human_cd in place of arm/swings)."""
        out = super().privileged()
        # Col 11 was so.arm, col 13 was so.swings/10 -> put virtual human hold & cooldown
        out[:, 11] = (self.window_hold / 0.55).clamp(0.0, 2.0)
        out[:, 13] = (self.human_cd / DRIVE_HUMAN_CD_S).clamp(0.0, 2.0)
        return out

    def aux_targets(self):
        """(targets (n, 14), mask (n, 14)) for actor RNN auxiliary SysID heads.
        Drops so.arm and so.blade; keeps opponent relative heading, opponent blade,
        own forward/drift velocity, heading bias, randomized plant latents, and
        binary flags (opponent weapon dead, own stun)."""
        se = self.saw_e
        to_us = angle_wrap(torch.atan2(self.oy - self.ey, self.ox - self.ex) - self.ea)
        cont = torch.stack([
            torch.cos(to_us), torch.sin(to_us),
            se.blade,
            self.ovx / V_MAX_FT, self.o_drift / V_MAX_FT,
            (self.observer.bias[:, 4] / 0.3).clamp(-3.0, 3.0),
            self.our.v_max / V_MAX_FT,
            self.our.ctrl_alpha,
            self.our.grip_s / GRIP_STATIC_FT,
            self.our.pull / 0.1,
            (self.cmd_lag + self.observer.lag).float() * DT / 0.25,
            self.our.yaw_cap / YAW_RATE_MAX,
        ], dim=1)
        binary = torch.stack([se.dead.float(), (self.o_stun > 0).float()], dim=1)
        targets = torch.cat([cont, binary], dim=1)
        armed = self.opponents.armed.float()
        ones = torch.ones_like(armed)
        mask = torch.stack([
            armed, armed, armed,
            ones, ones, ones, ones, ones, ones, ones, ones, ones,
            armed, ones,
        ], dim=1)
        assert targets.shape[1] == DRIVE_AUX_DIM and cont.shape[1] == DRIVE_AUX_CONT_DIM and binary.shape[1] == DRIVE_AUX_BIN_DIM
        return targets, mask
