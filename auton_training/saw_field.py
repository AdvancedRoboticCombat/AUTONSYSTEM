"""
The saw-v8 opponent field, and the scenarios the tools pin it with.

Every saw-only draw about the opponent and the fight it opens lives here, so
the classic rules never reach it: BattleEnv calls these hooks only when its
``field`` is set (saw_env.SawEnv sets it), and runs its old code otherwise.

    Scenario    frozen settings that pin parts of a fight (fight length,
                swings, reach, p, sensing, ...). None everywhere: the training
                randomization.
    SawField    per-fight state: the opponent's profile, its p, when its
                weapon dies, its top speed, and the card the policy is told

Profiles:
    PROFILE_FIELD   the heavyweight field: absolute top speed and turn rate,
                    not tied to ours; p is driver skill only
    PROFILE_TRAVES  a Traves-like horizontal: long thin frame, a bar at the
                    very front, slow to spin up, hits harder than we do
    PROFILE_LEGACY  the saw-v7 field (Scenario.legacy_field): speed and
                    agility as a share of ours, v7 weapons, no failures

The card (card_kind, card_len, card_wid, card_fore, card_rad, card_wide) is
what the team writes down about the opponent before the fight: its weapon
kind exactly, and its size and weapon geometry within ten percent.
"""
from dataclasses import dataclass

import torch

from config import DEVICE, DT, MPH2FT, A_LAT_MAX_FT, EN_WEAPON_SHARE, EN_BLADE_FT
from opponent_library import (
    TURRET, PURSUER, CHARGER, FEINTER, FLANKER, WEAVER, PINNER,
    W_SLOW, W_POOR_TURN, W_NO_WEAKNESS, SHARP_TOP,
)

# Weapon ids, as in saw_env (which asserts they agree)
W_NONE, W_VERT, W_DRUM, W_HORIZ = 0, 1, 2, 3

PROFILE_FIELD, PROFILE_TRAVES, PROFILE_LEGACY, PROFILE_JACKPOT = 0, 1, 2, 3
NEVER = 10 ** 12               # a physics step no fight reaches (saw_env._NEVER)

# Traves-like horizontals
TRAVES_SHARE     = 0.20               # share of horizontal-weapon combat fights that are Traves-like
TRAVES_HUB       = (0.95, 1.10)       # hub, x their half length from the centre
TRAVES_BAR_FT    = (1.4, 1.6)         # bar tip radius
TRAVES_HALF_LEN  = (2.0, 3.0)
TRAVES_HALF_WID  = (0.75, 1.25)
TRAVES_TAU_S     = (2.5, 5.0)         # spin-up time constant
TRAVES_MPH       = (8.0, 15.0)
TRAVES_YAW_CAP   = (2.6, 6.0)         # rad/s: 150 to 300 deg/s on video for big bar spinners
TRAVES_MIX       = ((TURRET, 0.50), (PURSUER, 0.30), (FEINTER, 0.20))
TRAVES_RECOIL    = (0.6, 0.8)
TRAVES_POWER     = (1.1, 1.55)        # 55 to 75 kJ over our 49

# JackPot-like 2WD vertical spinner: faster in the box, higher acceleration,
# quicker mechanical turning, heavier-hitting dual vertical discs with wide
# rigid front forks — and real 2WD vertical-spinner gyro precession on hard
# cuts at full disc speed (the physical flank window that makes it beatable).
JACKPOT_SHARE     = 0.0               # default off unless --jackpot-share or Panel J requests it
JACKPOT_HALF_LEN  = (1.35, 1.75)      # ~2.7 to 3.5 ft front-to-back
JACKPOT_HALF_WID  = (1.30, 1.65)      # ~2.6 to 3.3 ft side-to-side
JACKPOT_MPH       = (13.0, 17.5)      # 19.1 to 25.7 ft/s in-box combat speed (faster than Nemesis's ~15.5 ft/s; Witch Doctor measured 12 mph)
JACKPOT_YAW_CAP   = (5.0, 7.5)        # rad/s: brisk zero-spin pivot, heavily throttled at full disc speed by JACKPOT_GYRO
JACKPOT_YAW_ACCEL = (2.2, 3.8)        # x yaw cap per second: brisk yaw acceleration
JACKPOT_GRIP_MULT = (1.10, 1.35)      # faster longitudinal acceleration & cornering than old field
JACKPOT_DRIVE_TAU = (0.02, 0.08)      # s: snappy throttle response
JACKPOT_POWER     = (1.35, 2.00)      # heavy AR500 dual vertical discs: hits much harder than our saw
JACKPOT_TAU_S     = (0.90, 1.80)      # vertical spinner spin-up
JACKPOT_KEEP      = (0.45, 0.70)      # retains momentum well through impacts
JACKPOT_GYRO      = (0.68, 0.88)      # heavy 250lb dual-disc gyro precession: lifts a wheel on hard turns, forcing point-and-shoot driving
JACKPOT_NOSE_FT   = (0.45, 0.85)      # rigid forks + dual discs reaching ahead of front edge
JACKPOT_WIDE      = (0.65, 0.90)      # front forks feed most of front width into the discs
JACKPOT_SHARP     = 0.85              # sharp BattleBots driver: crisp point-and-shoot & respin discipline
JACKPOT_MIX       = ((CHARGER, 0.38), (TURRET, 0.17), (FEINTER, 0.18),
                     (PURSUER, 0.17), (PINNER, 0.10))

# The rest of the field: absolute physique, drawn apart from ours
EN_MPH_MIX       = ((0.30, (9.0, 13.0)), (0.55, (13.0, 20.0)), (0.15, (20.0, 24.0)))   # (share, mph range)
# Witch Doctor's fastest on camera was 12 mph (17.6 ft/s). The slow group used to stop at 12, leaving no enemy between 12 and 13.
EN_YAW_CAP       = (3.0, 8.0)         # rad/s
EN_YAW_ACCEL     = (1.5, 3.0)         # x the yaw cap, per second
HORIZ_HUB        = (0.6, 1.1)         # a horizontal's hub, x their half length
HORIZ_BAR_FT     = (1.2, 2.0)
HORIZ_TAU_S      = (2.5, 5.0)
EN_HALF_WID      = (0.75, 2.5)        # non-Traves, non-legacy bodies
EN_ACT_LAG_S     = (0.02, 0.10)       # scripted drivers' command delay (saw_env applies it)

WEAPON_FAIL_P    = 0.15               # share of armed fights in which their weapon dies
FAIL_AT_START    = 1.0 / 3.0          # of those, the share dead from the bell; the rest die somewhere inside the clock
CARD_ERR         = (0.9, 1.1)         # the card's sizes, x the truth
BLADE_START_BELL = (0.0, 0.15)        # blade speed at the start of a fight from the bell ...
BLADE_START_MID  = (0.3, 1.0)         # ... and of one that opens mid-fight

HEADING_MODES = ("none", "axis", "axis_nose")


def _U(k, lo, hi):
    return torch.empty(k, device=DEVICE).uniform_(lo, hi)


def _mixture(k, shares, lo, hi):
    """k draws from a pre-allocated (shares_cumsum, lo, hi) mixture table."""
    part = (torch.rand(k, device=DEVICE).unsqueeze(1) >= shares).sum(1).clamp(max=shares.numel() - 1)
    return lo[part] + (hi[part] - lo[part]) * torch.rand(k, device=DEVICE)


@dataclass(frozen=True)
class Scenario:
    """Settings that pin parts of a saw fight. None: the training randomization."""
    fight_s: float = None             # fight length (s), whatever auto_reset is
    swings: int = None                # the swing budget, exactly (no pro-rata)
    reach_ft: float = None            # hammer reach beyond our front edge
    traves_share: float = None        # None: TRAVES_SHARE; 0: field only; 1: every horizontal-weapon row is Traves
    jackpot_share: float = None       # None: JACKPOT_SHARE (0); share of armed fights against a JackPot-like vert
    p: float = None                   # every fight's p (beats p_range)
    p_range: tuple = None             # (lo, hi): p ~ U(lo, hi) per fight (beats the env's p_range)
    heading_mode: str = None          # "none", "axis" or "axis_nose"
    arm_reading: bool = None          # True: present in every fight; False: absent in every fight
    blade_reading: bool = None
    camera_period: int = None         # physics steps per camera frame, 1..8 (1: a new frame every step, as saw-v7)
    from_bell: bool = None
    weapon_fail_share: float = None
    weapon_shares: tuple = None       # (vert, drum, horiz) for non-Traves fights, in place of EN_WEAPON_SHARE
    legacy_field: bool = False        # the saw-v7 field: physique from ours and p, v7 weapons and weaknesses,
                                      # no failures, no Traves, no enemy command delay, v7 pressing speed

    def __post_init__(self):
        if self.heading_mode is not None and self.heading_mode not in HEADING_MODES:
            raise ValueError(f"heading_mode must be one of {HEADING_MODES}, not {self.heading_mode!r}")
        if self.camera_period is not None and (int(self.camera_period) != self.camera_period
                                               or not 1 <= self.camera_period <= 8):
            raise ValueError(f"camera_period must be a whole number of physics steps in 1..8, not {self.camera_period!r}")
        for name in ("traves_share", "jackpot_share", "weapon_fail_share"):
            v = getattr(self, name)
            if v is not None and not 0.0 <= v <= 1.0:
                raise ValueError(f"{name} must lie in [0, 1], not {v!r}")
        if self.weapon_shares is not None:
            w = tuple(self.weapon_shares)
            if len(w) != 3 or any(x < 0 for x in w) or sum(w) <= 0:
                raise ValueError(f"weapon_shares must be three non-negative numbers with a positive sum, not {w!r}")
        if self.p_range is not None:
            if len(self.p_range) != 2 or self.p_range[0] > self.p_range[1]:
                raise ValueError(f"p_range must be (lo, hi) with lo <= hi, not {self.p_range!r}")


class SawField:
    """Per-fight opponent and field state of the saw rules, reached through
    hooks in BattleEnv.reset_at and SawEnv._adjust_start. All tensors (n,)."""

    def __init__(self, n, scenario):
        self.sc = scenario
        z = lambda dtype=torch.float32: torch.zeros(n, dtype=dtype, device=DEVICE)
        self.p = z()
        self.profile = z(torch.long)
        self.drawn_kind = torch.full((n,), -1, dtype=torch.long, device=DEVICE)
        self.dead_at = torch.full((n,), NEVER, dtype=torch.long, device=DEVICE)   # physics step their weapon dies
        self.top_mph = z()
        self.card_kind = z(torch.long)
        self.card_len, self.card_wid = z(), z()
        self.card_fore, self.card_rad, self.card_wide = z(), z(), z()
        # Hoisted device constants (avoids per-reset host->device copies inside step)
        self._mph_shares = torch.tensor([s for s, _ in EN_MPH_MIX], device=DEVICE).cumsum(0)
        self._mph_lo = torch.tensor([r[0] for _, r in EN_MPH_MIX], device=DEVICE)
        self._mph_hi = torch.tensor([r[1] for _, r in EN_MPH_MIX], device=DEVICE)
        self._traves_edges = torch.tensor([s for _, s in TRAVES_MIX], device=DEVICE).cumsum(0)
        self._traves_tactics = torch.tensor([t for t, _ in TRAVES_MIX], dtype=torch.long, device=DEVICE)
        self._jackpot_edges = torch.tensor([s for _, s in JACKPOT_MIX], device=DEVICE).cumsum(0)
        self._jackpot_tactics = torch.tensor([t for t, _ in JACKPOT_MIX], dtype=torch.long, device=DEVICE)
        w_shares = torch.tensor(EN_WEAPON_SHARE if scenario.weapon_shares is None else scenario.weapon_shares,
                                dtype=torch.float32, device=DEVICE)
        self._weapon_edges = (w_shares / w_shares.sum()).cumsum(0)

    def before_opponents(self, idx, env):
        """Before the opponents are dealt: weapon kind, profile (field / Traves /
        JackPot), p, tactic override, and driver sharpness scale. Returns
        ``(p_k, types_override, sharp_scale)``."""
        k, sc = idx.numel(), self.sc
        drills = env.stage == "pretrain"
        # Draw weapon kind first so traves_share only applies to horizontal rows
        # instead of silently overwriting --weapon-shares.
        r_w = torch.rand(k, device=DEVICE)
        carried = 1 + (r_w.unsqueeze(1) >= self._weapon_edges).sum(1).clamp(max=2)  # W_VERT .. W_HORIZ
        r_jp = torch.rand(k, device=DEVICE)
        r_tr = torch.rand(k, device=DEVICE)
        if drills or sc.legacy_field:
            jp_share, tr_share = 0.0, 0.0
        else:
            jp_share = JACKPOT_SHARE if sc.jackpot_share is None else sc.jackpot_share
            tr_share = TRAVES_SHARE if sc.traves_share is None else sc.traves_share
        is_jp = r_jp < jp_share
        is_tr = (~is_jp) & (carried == W_HORIZ) & (r_tr < tr_share)
        prof = torch.where(is_jp, PROFILE_JACKPOT, torch.where(is_tr, PROFILE_TRAVES, PROFILE_FIELD))
        if sc.legacy_field:
            prof = torch.full_like(prof, PROFILE_LEGACY)
        self.drawn_kind[idx] = torch.where(prof == PROFILE_JACKPOT, W_VERT,
                                           torch.where(prof == PROFILE_TRAVES, W_HORIZ, carried))

        rng = sc.p_range if sc.p_range is not None else env.p_range
        if sc.p is not None:
            p_k = torch.full((k,), float(sc.p), device=DEVICE)
        elif rng is not None:
            p_k = _U(k, float(rng[0]), float(rng[1]))
        else:
            p_k = torch.full((k,), float(env.p), device=DEVICE)

        r_tac = torch.rand(k, device=DEVICE)
        tr_tac = self._traves_tactics[(r_tac.unsqueeze(1) >= self._traves_edges).sum(1).clamp(max=len(TRAVES_MIX) - 1)]
        jp_tac = self._jackpot_tactics[(r_tac.unsqueeze(1) >= self._jackpot_edges).sum(1).clamp(max=len(JACKPOT_MIX) - 1)]
        override = torch.where(prof == PROFILE_JACKPOT, jp_tac,
                               torch.where(prof == PROFILE_TRAVES, tr_tac, -1))
        t_jp = (p_k / 0.75).clamp(0.0, 1.0)
        sharp_jp = 0.65 + (JACKPOT_SHARP - 0.65) * t_jp
        sharp_scale = torch.where(prof == PROFILE_JACKPOT, sharp_jp, SHARP_TOP)
        self.profile[idx], self.p[idx] = prof, p_k
        return p_k, override, sharp_scale

    def _v7_rows(self, env, armed):
        """Rows that keep the saw-v7 physique: the legacy field, the drills and unarmed targets."""
        if self.sc.legacy_field or env.stage == "pretrain":
            return torch.ones_like(armed)
        return ~armed

    def enemy_physique(self, idx, env, grip):
        """The enemy robot's limits, in place of the classic expression (which
        v7 rows keep exactly). Field rows: absolute top speed from EN_MPH_MIX,
        turn rate from EN_YAW_CAP. JackPot rows: faster, higher grip/accel,
        quicker turning and snappier drive response."""
        k, opp = idx.numel(), env.opponents
        v7 = self._v7_rows(env, opp.armed[idx])
        trav = self.profile[idx] == PROFILE_TRAVES
        jp = (self.profile[idx] == PROFILE_JACKPOT) & ~v7
        # Scale JackPot's physical intensity smoothly from 0.70x at p=0 up to
        # 1.00x by p=0.75 (Nemesis is 17-22 mph; heavy gyro leaves real flank windows).
        jp_scale = 0.70 + 0.30 * (self.p[idx] / 0.75).clamp(0.0, 1.0)
        mph = _mixture(k, self._mph_shares, self._mph_lo, self._mph_hi)
        mph = torch.where(trav, _U(k, *TRAVES_MPH), mph)
        mph = torch.where(jp, _U(k, *JACKPOT_MPH) * jp_scale, mph)
        cap = _U(k, *EN_YAW_CAP)
        cap = torch.where(trav, _U(k, *TRAVES_YAW_CAP), cap)
        cap = torch.where(jp, _U(k, *JACKPOT_YAW_CAP) * jp_scale, cap)
        alpha = cap * _U(k, *EN_YAW_ACCEL)
        alpha = torch.where(jp, cap * _U(k, *JACKPOT_YAW_ACCEL), alpha)
        e_grip = torch.where(jp, grip * (1.0 + (_U(k, *JACKPOT_GRIP_MULT) - 1.0) * jp_scale), grip * _U(k, 0.85, 1.15))
        v_l = env.our.v_max[idx] * opp.speed_ratio[idx]
        y_l = env.our.yaw_cap[idx] * opp.agility_ratio[idx]
        a_l = env.our.dalpha[idx] / DT * opp.agility_ratio[idx]
        env.enemy.randomize(idx,
                            v_max=torch.where(v7, v_l, mph * MPH2FT),
                            yaw_cap=torch.where(v7, y_l, cap),
                            alpha=torch.where(v7, a_l, alpha),
                            grip=e_grip, ranges=env.ranges)
        tau_jp = _U(k, *JACKPOT_DRIVE_TAU)
        env.enemy.ctrl_alpha[idx] = torch.where(jp, tau_jp / (tau_jp + DT), env.enemy.ctrl_alpha[idx])
        # Painted steel BattleBox floor limits lateral cornering for everyone,
        # so high-speed charges carry authentic momentum and overshoot late jukes.
        env.enemy.a_lat_cap[idx] = A_LAT_MAX_FT * torch.where(jp, _U(k, 0.75, 1.05), _U(k, 0.8, 1.1))
        self.top_mph[idx] = env.enemy.v_max[idx] / MPH2FT
        # A slow or poorly turning robot is a physique, and the physique no
        # longer comes from the driver: those two weaknesses would do nothing
        w = opp.weakness[idx]
        opp.weakness[idx] = torch.where(~v7 & ((w == W_SLOW) | (w == W_POOR_TURN)), W_NO_WEAKNESS, w)

    def bodies(self, idx, e_len, e_wid, armed):
        """In place, after the v7 body draw. Field rows get a width from
        EN_HALF_WID; armed Traves/JackPot rows get their profile dimensions."""
        k = idx.numel()
        wid_f = _U(k, *EN_HALF_WID)
        len_t = _U(k, *TRAVES_HALF_LEN)
        wid_t = _U(k, *TRAVES_HALF_WID)
        len_j = _U(k, *JACKPOT_HALF_LEN)
        wid_j = _U(k, *JACKPOT_HALF_WID)
        prof = self.profile[idx]
        field = (prof == PROFILE_FIELD) & armed
        trav = (prof == PROFILE_TRAVES) & armed
        jp = (prof == PROFILE_JACKPOT) & armed
        e_len[idx] = torch.where(jp, len_j, torch.where(trav, len_t, e_len[idx]))
        e_wid[idx] = torch.where(jp, wid_j, torch.where(trav, wid_t, torch.where(field, wid_f, e_wid[idx])))

    def force_kind(self, idx, carried):
        """Use the weapon kind drawn in before_opponents (respects both
        weapon_shares and Traves/JackPot profiles); falls back cleanly for
        subclasses like DriveField that do not populate drawn_kind."""
        dk = self.drawn_kind[idx]
        return torch.where(dk >= 0, dk, torch.where(self.profile[idx] == PROFILE_TRAVES, W_HORIZ, carried))

    def weapon(self, idx, saw_e, e_len, e_wid, horizon):
        """After Weapon.reset: horizontal, Traves and JackPot geometry, weapon
        failure and the card."""
        k, sc = idx.numel(), self.sc
        leg = sc.legacy_field
        hub_h, bar_h, tau_h = _U(k, *HORIZ_HUB), _U(k, *HORIZ_BAR_FT), _U(k, *HORIZ_TAU_S)
        hub_t, bar_t, tau_t = _U(k, *TRAVES_HUB), _U(k, *TRAVES_BAR_FT), _U(k, *TRAVES_TAU_S)
        rec_t, pow_t = _U(k, *TRAVES_RECOIL), _U(k, *TRAVES_POWER)
        nose_j, wide_j = _U(k, *JACKPOT_NOSE_FT), _U(k, *JACKPOT_WIDE)
        jp_pow_scale = 0.65 + 0.35 * (self.p[idx] / 0.75).clamp(0.0, 1.0)
        pow_j, tau_j = _U(k, *JACKPOT_POWER) * jp_pow_scale, _U(k, *JACKPOT_TAU_S)
        keep_j, gyro_j = _U(k, *JACKPOT_KEEP), _U(k, *JACKPOT_GYRO)
        if sc.weapon_fail_share is not None:
            share = sc.weapon_fail_share
        else:
            share = 0.0 if leg else WEAPON_FAIL_P
        fail = torch.rand(k, device=DEVICE) < share
        at_start = torch.rand(k, device=DEVICE) < FAIL_AT_START
        when = torch.rand(k, device=DEVICE)
        f_len, f_wid, f_fore, f_rad, f_wide = (_U(k, *CARD_ERR) for _ in range(5))

        # A Traves/JackPot profile on a row whose weapon was overridden to
        # something else (or unarmed) falls back to an ordinary field row
        horiz = saw_e.kind[idx] == W_HORIZ
        vert = saw_e.kind[idx] == W_VERT
        trav = (self.profile[idx] == PROFILE_TRAVES) & horiz
        jp = (self.profile[idx] == PROFILE_JACKPOT) & vert
        bad_prof = ((self.profile[idx] == PROFILE_TRAVES) & ~trav) | ((self.profile[idx] == PROFILE_JACKPOT) & ~jp)
        self.profile[idx] = torch.where(bad_prof, PROFILE_FIELD, self.profile[idx])
        if not leg:
            half = e_len[idx]
            fore = torch.where(trav, half * hub_t, torch.where(horiz, half * hub_h, saw_e.fore[idx]))
            fore = torch.where(jp, half + nose_j - EN_BLADE_FT, fore)
            rad  = torch.where(trav, bar_t, torch.where(horiz, bar_h, saw_e.rad[idx]))
            wide = torch.where(jp, e_wid[idx] * wide_j, saw_e.wide[idx])
            tau  = torch.where(jp, tau_j, torch.where(trav, tau_t, torch.where(horiz, tau_h, saw_e.tau[idx])))
            saw_e.recoil[idx] = torch.where(trav, rec_t, saw_e.recoil[idx])
            saw_e.power[idx] = torch.where(jp, pow_j, torch.where(trav, pow_t, saw_e.power[idx]))
            saw_e.keep[idx] = torch.where(jp, keep_j, saw_e.keep[idx])
            saw_e.gyro[idx] = torch.where(jp, gyro_j, saw_e.gyro[idx])
            saw_e.fore[idx], saw_e.rad[idx], saw_e.wide[idx], saw_e.tau[idx] = fore, rad, wide, tau

        armed = saw_e.spinner[idx]
        self.dead_at[idx] = torch.where(armed & fail, torch.where(at_start, 0, (when * horizon).long()), NEVER)

        on = armed.float()                     # an unarmed target's card has no weapon geometry
        self.card_kind[idx] = saw_e.kind[idx]
        self.card_len[idx] = e_len[idx] * f_len
        self.card_wid[idx] = e_wid[idx] * f_wid
        self.card_fore[idx] = saw_e.fore[idx] * f_fore * on
        self.card_rad[idx] = saw_e.rad[idx] * f_rad * on
        self.card_wide[idx] = saw_e.wide[idx] * f_wide * on

    def blade_starts(self, idx, from_bell, saw_o, saw_e):
        """Blade speeds as the fight opens: barely turning from the bell, part
        or fully spun up in a fight that opens mid-way. ``from_bell`` is (k,)
        bool. Draws for all rows: ours bell, ours mid, theirs bell, theirs mid."""
        k = idx.numel()
        o_bell, o_mid = _U(k, *BLADE_START_BELL), _U(k, *BLADE_START_MID)
        e_bell, e_mid = _U(k, *BLADE_START_BELL), _U(k, *BLADE_START_MID)
        saw_o.blade[idx] = torch.where(from_bell, o_bell, o_mid)
        saw_e.blade[idx] = torch.where(saw_e.spinner[idx], torch.where(from_bell, e_bell, e_mid), 0.0)
