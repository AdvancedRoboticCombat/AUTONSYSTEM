"""
Adversarial JackPot RL opponent: trains a small recurrent policy (GRU) to drive
JackPot against frozen Nemesis checkpoints, then drops into Nemesis training,
evaluation, and replay export with minimal hooks.

Why human-realistic latency matters:
    Without perception lag, an RL JackPot becomes an unphysical 30 ms aimbot.
    JackPotObserver gives the RL driver the same human-like visual reaction
    delay (0.22-0.38 s) and velocity lead window as real BattleBots drivers,
    while letting it learn real human tactics: corner trapping, feints,
    post-swing punishes, and cutting off Nemesis's escape vectors.

Usage:
    # 1. Train an RL JackPot adversary against your Nemesis run (~3 min on 5090):
    python jackpot_rl.py --nemesis ppo_models/jackpot_v11 --name jackpot_opp/JP

    # 2. Train Nemesis against a mix of scripted + RL JackPot (35% RL slots):
    python train_ppo.py --rules saw --init ppo_models/jackpot_v11/SAW_latest.pt \\
        --name jackpot_v11_nohit/SAW --jackpot-share 0.85 \\
        --jp-rl ppo_models/jackpot_opp --jp-rl-share 0.35 ...

    # 3. Eval or export replays directly against the RL JackPot:
    python eval/poc180.py CKPT --panels J --lite --jp-rl ppo_models/jackpot_opp
    python web/export_replays.py CKPT --panels J --fights 2 --jp-rl ppo_models/jackpot_opp
"""
import argparse
import math
import time
from pathlib import Path

import torch
from torch.optim import Adam

from agent import (
    Agent, load_agent, save_checkpoint, gate_from_meta,
    clone_state, slice_state, scatter_state,
)
from config import (
    DEVICE, ARENA_FT, CTRL_DT, YAW_RATE_MAX, SAVE_DIR, SAW_OBS_DIM,
)
from environment import make_env, END_PTS_WIN, END_PTS_LOSS
from saw_env import T_DEALT, T_HURT, T_TAKEN, T_SOLID
from saw_field import Scenario, PROFILE_JACKPOT

JP_OBS_DIM = 22
JP_ACT_DIM = 2          # (throttle, turn_rate_norm) in [-1, 1]
JP_HIDDEN = 128
JP_RING = 24            # 0.72 s perception history at 30 ms control steps
JP_VEL_SLOTS = 4        # 0.12 s finite-difference velocity window
JP_REACT_S = (0.22, 0.38)
JP_MAX_POOL = 8


def _resolve_ckpts(spec, max_items=JP_MAX_POOL):
    """Accept a single .pt file, a comma-separated list, or a directory of
    checkpoints; return up to ``max_items`` paths spread across the run."""
    parts = [p.strip() for p in str(spec).split(",") if p.strip()]
    found = []
    for item in parts:
        p = Path(item)
        if not p.is_absolute() and not p.exists():
            alt = Path(__file__).resolve().parent / item
            if alt.exists():
                p = alt
        if p.is_file():
            found.append(p)
        elif p.is_dir():
            numbered = sorted(p.glob("*_upd*.pt"), key=lambda x: x.stat().st_mtime)
            latest = sorted(p.glob("*_latest.pt"), key=lambda x: x.stat().st_mtime)
            pool = numbered if numbered else latest or sorted(p.glob("*.pt"), key=lambda x: x.stat().st_mtime)
            if len(pool) > max_items:
                idxs = [round(i * (len(pool) - 1) / (max_items - 1)) for i in range(max_items)]
                pool = [pool[i] for i in dict.fromkeys(idxs)]
            found.extend(pool)
    if not found:
        raise FileNotFoundError(f"no checkpoints found for --jp-rl / --nemesis: {spec!r}")
    return [str(p) for p in found[:max_items]]


def _box_ray(x, y, ux, uy):
    """Distance to the 48x48 arena walls along unit vector (ux, uy), scaled to [0, 1]."""
    big = torch.full_like(x, ARENA_FT)
    dx = torch.where(ux > 1e-4, (ARENA_FT - x) / ux.clamp(min=1e-4),
                     torch.where(ux < -1e-4, x / (-ux).clamp(min=1e-4), big))
    dy = torch.where(uy > 1e-4, (ARENA_FT - y) / uy.clamp(min=1e-4),
                     torch.where(uy < -1e-4, y / (-uy).clamp(min=1e-4), big))
    return torch.minimum(dx, dy).clamp(0.0, 24.0) / 24.0


class JackPotObserver:
    """Shared 22-dim body-frame observation for JackPot RL (training & inference).
    Uses a per-fight delayed ring buffer so the RL driver has human reaction lag."""

    def __init__(self, n, react_s=JP_REACT_S, device=DEVICE):
        self.n = n
        self.react_s = react_s
        self.device = device
        self._ar = torch.arange(n, device=device)
        self.seen = torch.zeros(n, JP_RING, 3, device=device)
        self.delay = torch.full((n,), round(0.30 / CTRL_DT), dtype=torch.long, device=device)
        self.prev_act = torch.zeros(n, JP_ACT_DIM, device=device)
        self.ptr = 0
        self.ready = False

    def reset(self, idx, env):
        k = idx.numel()
        if k == 0:
            return
        init = torch.stack([env.ox[idx], env.oy[idx], (env.saw_o.arm[idx] > 0.35).float()], dim=1)
        self.seen[idx] = init.unsqueeze(1)
        react = torch.empty(k, device=self.device).uniform_(self.react_s[0], self.react_s[1])
        self.delay[idx] = (react / CTRL_DT).round().long().clamp(1, JP_RING - JP_VEL_SLOTS - 1)
        self.prev_act[idx] = 0.0
        self.ready = True

    def push(self, env):
        if not self.ready:
            self.reset(self._ar, env)
        self.ptr = (self.ptr + 1) % JP_RING
        self.seen[:, self.ptr, 0] = env.ox
        self.seen[:, self.ptr, 1] = env.oy
        self.seen[:, self.ptr, 2] = (env.saw_o.arm > 0.35).float()

    def observe(self, env):
        now = self.seen[self._ar, (self.ptr - self.delay) % JP_RING]
        old = self.seen[self._ar, (self.ptr - self.delay - JP_VEL_SLOTS) % JP_RING]
        tx, ty, o_swing = now[:, 0], now[:, 1], now[:, 2]
        dt_v = JP_VEL_SLOTS * CTRL_DT
        tvx, tvy = (tx - old[:, 0]) / dt_v, (ty - old[:, 1]) / dt_v

        cos_e, sin_e = torch.cos(env.ea), torch.sin(env.ea)
        dx, dy = tx - env.ex, ty - env.ey
        rx = cos_e * dx + sin_e * dy
        ry = -sin_e * dx + cos_e * dy
        dist = torch.sqrt(rx * rx + ry * ry + 1e-6)
        rvx = cos_e * tvx + sin_e * tvy
        rvy = -sin_e * tvx + cos_e * tvy

        w_fwd = _box_ray(env.ex, env.ey, cos_e, sin_e)
        w_bck = _box_ray(env.ex, env.ey, -cos_e, -sin_e)
        w_lft = _box_ray(env.ex, env.ey, -sin_e, cos_e)
        w_rgt = _box_ray(env.ex, env.ey, sin_e, -cos_e)
        o_wall = torch.minimum(torch.minimum(tx, ARENA_FT - tx), torch.minimum(ty, ARENA_FT - ty)).clamp(0.0, 24.0) / 24.0
        time_left = (env.horizon - env.steps).clamp(min=0).float() / env.horizon.clamp(min=1).float()

        obs = torch.stack([
            rx / 24.0, ry / 24.0, dist / 24.0, rx / dist, ry / dist,
            rvx / 20.0, rvy / 20.0,
            env.evx / 25.0, env.e_drift / 15.0, env.e_omega / YAW_RATE_MAX,
            env.saw_e.blade, (env.e_stun > 0).float(), env.saw_e.gyro, o_swing,
            w_fwd, w_bck, w_lft, w_rgt,
            self.prev_act[:, 0], self.prev_act[:, 1],
            o_wall, time_left,
        ], dim=1)
        return obs.clamp(-4.0, 4.0)


class JackPotOpponent:
    """Drop-in RL opponent attached to ``SawEnv.rl_opponent``. Drives a chosen
    ``share`` of JackPot-profile fights using a frozen pool of RL checkpoints."""

    def __init__(self, n, ckpt_spec, share=0.35, react_s=JP_REACT_S, device=DEVICE):
        self.n = n
        self.share = float(share)
        self.device = device
        self.paths = _resolve_ckpts(ckpt_spec)
        self.agents = []
        for p in self.paths:
            ag, _ = load_agent(p, device)
            if ag.obs_dim != JP_OBS_DIM or ag.act_dim != JP_ACT_DIM:
                raise ValueError(f"{p} is not a JackPot RL checkpoint (got obs={ag.obs_dim}, act={ag.act_dim})")
            for prm in ag.parameters():
                prm.requires_grad_(False)
            ag.use_amp = (device.type == "cuda")
            self.agents.append(ag)
        self.obs = JackPotObserver(n, react_s=react_s, device=device)
        self.active = torch.zeros(n, dtype=torch.bool, device=device)
        self.slot_model = torch.zeros(n, dtype=torch.long, device=device)
        self.fresh = torch.ones(n, device=device)
        self.state = self.agents[0].initial_state(n, device)

    def reset(self, idx, env):
        k = idx.numel()
        if k == 0:
            return
        is_jp = env.field.profile[idx] == PROFILE_JACKPOT
        self.active[idx] = is_jp & (torch.rand(k, device=self.device) < self.share)
        if len(self.agents) > 1:
            self.slot_model[idx] = torch.randint(0, len(self.agents), (k,), device=self.device)
        self.fresh[idx] = 1.0
        self.obs.reset(idx, env)

    @torch.no_grad()
    def act(self, env, throttle, omega):
        self.obs.push(env)
        if not bool(self.active.any()):
            return throttle, omega
        jp_obs = self.obs.observe(env)
        act_all = torch.zeros(self.n, JP_ACT_DIM, device=self.device)
        for m, ag in enumerate(self.agents):
            mask = self.active if len(self.agents) == 1 else (self.active & (self.slot_model == m))
            idx = mask.nonzero(as_tuple=False).squeeze(1)
            if idx.numel() == 0:
                continue
            a, ns = ag.act_deterministic(jp_obs[idx], slice_state(self.state, idx), self.fresh[idx])
            scatter_state(self.state, idx, ns)
            act_all[idx] = a
            self.fresh[idx] = 0.0
        self.obs.prev_act = torch.where(self.active.unsqueeze(1), act_all, self.obs.prev_act)
        return (torch.where(self.active, act_all[:, 0], throttle),
                torch.where(self.active, act_all[:, 1] * YAW_RATE_MAX, omega))


def _evasive_nemesis(env):
    """Simple lateral dodger mixed into 15% of slots so JackPot RL learns
    general pursuit & corner-cutting, not just one checkpoint's exact habits."""
    dx, dy = env.ox - env.ex, env.oy - env.ey
    dist = torch.sqrt(dx * dx + dy * dy + 1e-6)
    ecx, esy = torch.cos(env.ea), torch.sin(env.ea)
    rel_y = -dx * esy + dy * ecx
    side = torch.where(rel_y >= 0, 1.0, -1.0)
    tx = (env.ex - ecx * 3.0 - side * esy * 7.5).clamp(4.0, 44.0)
    ty = (env.ey - esy * 3.0 + side * ecx * 7.5).clamp(4.0, 44.0)
    want = torch.atan2(ty - env.oy, tx - env.ox)
    err = torch.atan2(torch.sin(want - env.oa), torch.cos(want - env.oa))
    turn = (err * 3.0).clamp(-1.0, 1.0)
    thr = torch.where(err.abs() < 1.2, torch.ones_like(err), -0.4 * torch.ones_like(err))
    arm = torch.where(env.gate_open, torch.ones_like(err), -torch.ones_like(err))
    return torch.stack([thr, turn, arm, torch.ones_like(err)], dim=1)


def train_jackpot(args):
    from train_ppo import ppo_update

    n, n_steps = args.n_envs, args.n_steps
    nem_paths = [] if args.nemesis.lower() == "evade" else _resolve_ckpts(args.nemesis, max_items=4)
    nem_agents, nem_metas = [], []
    for p in nem_paths:
        ag, m = load_agent(p, DEVICE)
        for prm in ag.parameters():
            prm.requires_grad_(False)
        ag.use_amp = (DEVICE.type == "cuda")
        nem_agents.append(ag)
        nem_metas.append(m)

    # Match SawEnv obs/gate settings to the newest Nemesis checkpoint
    ref_meta = nem_metas[-1] if nem_metas else {}
    gated = gate_from_meta(ref_meta) if ref_meta else True
    legacy_obs = bool(ref_meta and int(ref_meta.get("obs_dim", SAW_OBS_DIM)) < SAW_OBS_DIM)
    if nem_agents:
        want_dim = nem_agents[-1].obs_dim
        keep = [(a, m) for a, m in zip(nem_agents, nem_metas) if a.obs_dim == want_dim]
        nem_agents, nem_metas = [x[0] for x in keep], [x[1] for x in keep]

    sc = Scenario(jackpot_share=1.0, p_range=(args.p_lo, args.p_hi), swings=10,
                  reach_ft=args.reach_ft, weapon_fail_share=0.0)
    env = make_env("saw", n, "combat", p=args.p_hi, auto_reset=True, scenario=sc,
                   arm_gate=gated, legacy_obs=legacy_obs)
    env.gate_rule = ref_meta.get("gate_rule") or "body"
    if ref_meta.get("gate_persist"):
        env.gate_persist = int(ref_meta["gate_persist"])
    env.manual_enemy = True

    # JackPot RL policy: reuses Agent (tiny 128-hidden decoupled GRU)
    jp_agent = Agent(
        JP_OBS_DIM, JP_ACT_DIM, priv_dim=0, hidden=JP_HIDDEN, rnn_type="gru",
        decoupled=True, squashed=True, bernoulli_arm=False, aux_dim=0, use_value_norm=True,
    ).to(DEVICE)
    jp_agent.use_amp = (DEVICE.type == "cuda")
    actor_params = list(jp_agent.actor_parameters())
    critic_params = list(jp_agent.critic_parameters())
    fused = (DEVICE.type == "cuda")
    opt_a = Adam(actor_params, lr=args.lr, eps=1e-5, fused=fused)
    opt_c = Adam(critic_params, lr=args.lr * 2.0, eps=1e-5, fused=fused)
    start_upd = 0
    if args.resume:
        ag_loaded, meta = load_agent(args.resume, DEVICE)
        jp_agent.load_state_dict(ag_loaded.state_dict())
        start_upd = int(meta.get("update", 0))

    prefix = Path(SAVE_DIR) / args.name
    prefix.parent.mkdir(parents=True, exist_ok=True)
    print(f"[JP-RL] n={n} steps={n_steps} updates={args.updates} react={args.react_lo:.2f}..{args.react_hi:.2f}s "
          f"nemesis={len(nem_agents)} ckpt(s) + {args.evade_share:.0%} evader -> {prefix}", flush=True)

    nem_obs = env.reset()
    env.manual_enemy = True
    jp_obs_builder = JackPotObserver(n, react_s=(args.react_lo, args.react_hi), device=DEVICE)
    jp_obs_builder.reset(env._ar, env)

    jp_a_state = jp_agent.initial_state(n, DEVICE)
    jp_c_state = jp_agent.initial_state(n, DEVICE)
    jp_done = torch.ones(n, device=DEVICE)

    nem_states = [ag.initial_state(n, DEVICE) for ag in nem_agents]
    nem_slot = torch.randint(0, max(1, len(nem_agents)), (n,), device=DEVICE)
    evade_mask = torch.ones(n, dtype=torch.bool, device=DEVICE) if not nem_agents else (
        torch.rand(n, device=DEVICE) < args.evade_share)

    obs_buf = torch.zeros(n_steps, n, JP_OBS_DIM, device=DEVICE)
    act_buf = torch.zeros(n_steps, n, JP_ACT_DIM, device=DEVICE)
    lp_buf = torch.zeros(n_steps, n, device=DEVICE)
    rew_buf = torch.zeros(n_steps, n, device=DEVICE)
    done_buf = torch.zeros(n_steps, n, device=DEVICE)
    val_buf = torch.zeros(n_steps, n, device=DEVICE)

    t0 = time.time()
    for upd in range(start_upd + 1, start_upd + args.updates + 1):
        init_a, init_c = clone_state(jp_a_state), clone_state(jp_c_state)
        ep_wins = ep_losses = ep_n = 0
        ep_hits_landed = ep_dmg_dealt = ep_dmg_taken = 0.0

        for step in range(n_steps):
            jp_obs = jp_obs_builder.observe(env)
            obs_buf[step] = jp_obs
            done_buf[step] = jp_done

            with torch.no_grad():
                jp_act, jp_raw, jp_lp, _, jp_val, jp_a_state, jp_c_state, _, _ = jp_agent.get_action_and_value(
                    jp_obs, jp_a_state, jp_done, critic_state=jp_c_state)
                env.manual_cmd[:, 0] = jp_act[:, 0]
                env.manual_cmd[:, 1] = jp_act[:, 1]
                jp_obs_builder.prev_act = jp_act

                nem_act = _evasive_nemesis(env)
                for m, ag in enumerate(nem_agents):
                    mask = (~evade_mask) & (nem_slot == m)
                    idx = mask.nonzero(as_tuple=False).squeeze(1)
                    if idx.numel() == 0:
                        continue
                    a, ns = ag.act_deterministic(nem_obs[idx], slice_state(nem_states[m], idx), jp_done[idx])
                    scatter_state(nem_states[m], idx, ns)
                    nem_act[idx] = a

            before_tally = env.tally.clone()
            before_dist = torch.sqrt((env.ox - env.ex) ** 2 + (env.oy - env.ey) ** 2 + 1e-6)
            nem_obs, _, done_t, info = env.step(nem_act)

            # Exact pre-reset delta via info.tally
            d_tally = info.tally - before_tally
            d_hurt = d_tally[:, T_HURT]         # damage JackPot dealt to Nemesis
            d_hits = d_tally[:, T_TAKEN]        # hits JackPot landed on Nemesis
            d_dealt = d_tally[:, T_DEALT]       # damage Nemesis dealt to JackPot
            d_solid = d_tally[:, T_SOLID]       # solid hammer strikes taken by JackPot

            after_dist = torch.sqrt((env.ox - env.ex) ** 2 + (env.oy - env.ey) ** 2 + 1e-6)
            closing = torch.where(done_t, torch.zeros_like(before_dist), (before_dist - after_dist).clamp(-1.5, 1.5))
            e_wall = (torch.minimum(torch.minimum(env.ex, ARENA_FT - env.ex),
                                    torch.minimum(env.ey, ARENA_FT - env.ey)) < 2.2).float()
            term = torch.where(done_t & (info.end_reason == END_PTS_LOSS), 1.5,
                               torch.where(done_t & (info.end_reason == END_PTS_WIN), -1.5, 0.0))
            rew = 2.0 * d_hurt + 0.5 * d_hits - 1.5 * d_dealt - 0.4 * d_solid + 0.015 * closing - 0.02 * e_wall + term

            act_buf[step] = jp_raw
            lp_buf[step] = jp_lp
            val_buf[step] = jp_val.squeeze(-1)
            rew_buf[step] = rew
            jp_done = done_t.float()
            jp_obs_builder.push(env)

            done_idx = done_t.nonzero(as_tuple=False).squeeze(1)
            if done_idx.numel() > 0:
                ep_n += done_idx.numel()
                ep_wins += int((info.end_reason[done_idx] == END_PTS_LOSS).sum().item())
                ep_losses += int((info.end_reason[done_idx] == END_PTS_WIN).sum().item())
                ep_hits_landed += float(info.tally[done_idx, T_TAKEN].sum().item())
                ep_dmg_dealt += float(info.tally[done_idx, T_HURT].sum().item())
                ep_dmg_taken += float(info.tally[done_idx, T_DEALT].sum().item())
                jp_obs_builder.reset(done_idx, env)
                if nem_agents:
                    nem_slot[done_idx] = torch.randint(0, len(nem_agents), (done_idx.numel(),), device=DEVICE)
                    evade_mask[done_idx] = torch.rand(done_idx.numel(), device=DEVICE) < args.evade_share

        with torch.no_grad():
            next_val = jp_agent.get_value(jp_obs_builder.observe(env), jp_a_state, jp_done,
                                          critic_state=jp_c_state).flatten()

        ppo = ppo_update(
            jp_agent, opt_a, (obs_buf, act_buf, lp_buf, rew_buf, done_buf, val_buf),
            init_a, init_c, next_val, jp_done, n, n_steps,
            gamma=0.995, lam=0.95, epochs=2, envs_per_mb=min(256, max(64, n // 8)), target_kl=0.025,
            std_floor=0.12, critic_opt=opt_c, actor_params=actor_params, critic_params=critic_params,
            arm_ent_coef=0.0,
        )

        wr = ep_wins / max(1, ep_n)
        hits_f = ep_hits_landed / max(1, ep_n)
        dd_f = ep_dmg_dealt / max(1, ep_n)
        dt_f = ep_dmg_taken / max(1, ep_n)
        sps = int(n * n_steps * (upd - start_upd) / max(time.time() - t0, 1e-6))
        print(f"[JP-RL upd={upd:>3}] sps={sps:>7} jp_win={wr:.3f} hits={hits_f:.2f} "
              f"dealt={dd_f:.2f} taken={dt_f:.2f} kl={ppo['kl']:.4f} ev={ppo['ev']:.3f} "
              f"ret={rew_buf.sum(0).mean().item():+.2f}", flush=True)

        meta = dict(update=upd, role="jackpot_rl", react_s=[args.react_lo, args.react_hi],
                    nemesis=nem_paths)
        save_checkpoint(f"{prefix}_latest.pt", jp_agent, opt_a, critic_optimizer=opt_c, **meta)
        if upd % args.save_every == 0 or upd == start_upd + args.updates:
            save_checkpoint(f"{prefix}_upd{upd}.pt", jp_agent, opt_a, critic_optimizer=opt_c, **meta)
            print(f"[SAVE] {prefix}_upd{upd}.pt", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nemesis", required=True, help="Nemesis .pt checkpoint, run folder, or 'evade'")
    ap.add_argument("--name", default="jackpot_opp/JP", help="save prefix under ppo_models/")
    ap.add_argument("--resume", help="continue from an existing JP_*.pt checkpoint")
    ap.add_argument("--n-envs", type=int, default=4096)
    ap.add_argument("--n-steps", type=int, default=128)
    ap.add_argument("--updates", type=int, default=100)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--p-lo", type=float, default=0.75)
    ap.add_argument("--p-hi", type=float, default=0.90)
    ap.add_argument("--react-lo", type=float, default=JP_REACT_S[0])
    ap.add_argument("--react-hi", type=float, default=JP_REACT_S[1])
    ap.add_argument("--reach-ft", type=float, default=0.8)
    ap.add_argument("--evade-share", type=float, default=0.15, help="fraction of slots using scripted evader for diversity")
    ap.add_argument("--save-every", type=int, default=25)
    train_jackpot(ap.parse_args())
