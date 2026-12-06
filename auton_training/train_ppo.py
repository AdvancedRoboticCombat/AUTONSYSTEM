"""
Recurrent PPO trainer (CleanRL style). One loop, two stages, two rulesets:

    uv run python train_ppo.py --stage pretrain              # drills against unarmed targets
    uv run python train_ppo.py                               # classic combat
    uv run python train_ppo.py --rules saw --stage pretrain  # saw drills
    uv run python train_ppo.py --rules saw --name v11/SAW \\
        --n-envs 16384 --n-steps 128 --minibatch-envs 512 --epochs 2 \\
        --target-kl 0.02 --lr 1e-4 --p-range 0.4 0.85 --gate-rule body \\
        --gate-persist 4 --traves-share 1.0 --weapon-shares 0.1 0.1 0.8 \\
        --swings-3min 10 --foul 0.05 --compile --save-every 25

saw-v11 defaults (under ``--rules saw``):
    - Decoupled asymmetric actor-critic (separate MLP + GRU, 70-dim privileged state)
    - Running EMA value normalization (MAPPO ValueNorm)
    - Supervised auxiliary heads on the actor RNN (opponent heading, kinematics,
      heading bias, weapon state, randomized plant latents; --aux-coef 0.2)
    - tanh-squashed Normal on (throttle, turn, blade) + Bernoulli logit on gated arm
    - Configurable rollout length (--n-steps 128 default for saw)
    - CUDA speedups: TF32 + BF16 autocast on MLP/RNN, fused Adam, minimal syncs,
      and optional --compile on pure simulator math kernels.
"""
import argparse
import glob
import math
import random
import re
import time
from functools import partial
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam

from agent import (
    Agent, save_checkpoint, load_checkpoint, load_padded, read_meta,
    clone_state, slice_state,
)
from config import (
    DEVICE, HIDDEN, SAVE_DIR, RULES, DEFAULT_NAME, CTRL_DT,
    PRIV_DIM, AUX_DIM, AUX_CONT_DIM,
)
from environment import (
    env_class, make_env, RW_N, RW_NAMES, END_NAMES, WIN_ENDS, LOSS_ENDS, DRAW_ENDS,
)
from opponent_library import (
    N_TYPES, TYPE_NAMES, DRILL_TYPES, COMBAT_TYPES, SOFT_TYPES,
)
from opponent_selfplay import SelfPlayController
from saw_field import Scenario
from saw_env import (
    attack_in, T_BLOW, T_MISS, T_DEALT, T_HURT, T_SOLID, T_FOUL, T_TAKEN, T_REQ, T_OPEN, T_FIRE, T_READY, T_REQ_OPEN, T_BUDGET,
)

say = partial(print, flush=True)     # a log file follows the run line by line

# ── PPO hyperparameters ───────────────────────────────────────────────────
N_BATCH        = 131072
N_BATCH_SAW    = 16384   # with N_STEPS_SAW=128 -> ~2.1M transitions/update, ~4-6 GB VRAM
N_STEPS        = 64      # classic rollout length
N_STEPS_SAW    = 128     # saw rollout length (3.84 s: spans spin-up, flank, strike, retract)
MINIBATCH_SIZE = 32768   # classic minibatch transitions
MINIBATCH_SAW  = 65536   # saw minibatch transitions (512 envs x 128 steps = 32 minibatches at 16,384 envs)
N_EPOCHS       = 5
GAE_LAMBDA     = 0.95
GAE_LAMBDA_SAW = 0.97    # with gamma 0.998: a swing pays off seconds after the driving that set it up
CLIP_EPS       = 0.2
ENT_COEF       = 0.002
ARM_ENT_COEF   = 0.005   # Bernoulli arm entropy over open-gate steps (normalized per minibatch step)
VF_COEF        = 0.5
AUX_COEF_SAW   = 0.2
MAX_GRAD_NORM  = 0.5
TARGET_KL      = 0.03    # stop an update early once the policy has moved this far
LR_START       = 3e-4
LR_MIN         = 3e-5
LR_MIN_SAW     = 1e-4
CRITIC_LR_SAW  = 3e-4    # decoupled critic LR: tracks value shifts faster than conservative actor LR
VAL_NORM_BETA  = 0.95    # faster EMA return tracking across curriculum / reward shifts (20-update window)
AUTO_WARMUP    = 10      # automatic critic warmup updates when seeding combat from pretrain/--init
STD_FLOOR      = 0.25    # unsquashed exploration floor
STD_FLOOR_SQ   = 0.20    # tanh-squashed exploration floor
STD_NEW_STAGE  = 0.60    # action std when combat starts from a pretrain checkpoint
COLD_START_LR  = 0.1     # lr multiplier for the first update on trained weights with a fresh optimizer
HIDDEN_SAW     = 384     # separate actor + critic width (comparable total params to shared 512, faster per step)

SAVE_EVERY     = 10

# ── Pretrain stage ────────────────────────────────────────────────────────
PRETRAIN_MAX_UPDATES = 300
PRETRAIN_MIN_UPDATES = 15
PRETRAIN_TARGET_HIT  = 0.90
PRETRAIN_PATIENCE    = 3

# ── Combat curriculum ─────────────────────────────────────────────────────
P_STEP         = 0.02
FAST_WIN       = 0.65
GATE_WIN       = 0.45
MIN_TYPE_WIN   = 0.20
MIN_SAMPLES    = 20
SAW_GATE_HIT   = (0.25, 0.25)
SAW_GATE_WAIT  = 0
SAW_P_STEP     = 0.04


def _env_class(rules):
    if rules == "drive":
        from drive_env import DriveEnv
        return DriveEnv
    return env_class(rules)


def _make_env(rules, n, stage="combat", p=0.0, auto_reset=True, scenario=None, arm_gate=None, p_range=None):
    if rules == "drive":
        from drive_env import DriveEnv
        return DriveEnv(n, stage=stage, p=p, auto_reset=auto_reset, scenario=scenario, p_range=p_range)
    return make_env(rules, n, stage=stage, p=p, auto_reset=auto_reset, scenario=scenario,
                    arm_gate=arm_gate, p_range=p_range)


def gate(rules, p):
    if rules == "classic":
        return GATE_WIN, MIN_TYPE_WIN, True
    need = SAW_GATE_HIT[0] + (SAW_GATE_HIT[1] - SAW_GATE_HIT[0]) * p
    return need, need / 4, False


def advance(rules, p, win, loss, blocked, held, dwell=11, actual_win=None, curric_win=0.0):
    saw_like = rules in ("saw", "drive")
    if p >= 1.0 or (saw_like and held < dwell):
        return ""
    if curric_win > 0.0 and actual_win is not None and actual_win < curric_win:
        return ""
    need, _, must_lead = gate(rules, p)
    if win >= need and (win > loss or not must_lead) and not blocked:
        return "gate"
    if saw_like and SAW_GATE_WAIT and held >= SAW_GATE_WAIT:
        return "waited"
    return ""


def learning_rate(rules, pretrain, p):
    if pretrain:
        return LR_START
    return LR_START - p * (LR_START - (LR_MIN if rules == "classic" else LR_MIN_SAW))


def enable_sim_compile(env, saw_like):
    """Compile pure, stateless simulator tensor kernels with TorchInductor.
    Kernels also called on variable-sized ``reset_at(idx)`` batches use
    ``dynamic=True`` so partial resets never trigger recompilation storms."""
    import environment
    environment.integrate_robot = torch.compile(environment.integrate_robot)
    if saw_like:
        import saw_env
        import saw_gate
        import saw_walls
        saw_env.integrate_robot = environment.integrate_robot
        saw_env.body_contact = torch.compile(saw_env.body_contact, dynamic=True)
        saw_env.body_gap = torch.compile(saw_env.body_gap)
        saw_walls.ray_distances = torch.compile(saw_walls.ray_distances, dynamic=True)
        env.observer.wall_rays_fn = saw_walls.ray_distances
        saw_gate.stop_at_contact = torch.compile(saw_gate.stop_at_contact, dynamic=True)
        saw_gate.landing_class = torch.compile(saw_gate.landing_class, dynamic=True)
        saw_env.landing_class = saw_gate.landing_class
        if env.rules == "drive":
            import drive_env
            drive_env.integrate_robot = environment.integrate_robot
            drive_env.body_contact = saw_env.body_contact
            drive_env.body_gap = saw_env.body_gap
            drive_env.landing_class = saw_gate.landing_class
            env.en_observer.wall_rays_fn = saw_walls.ray_distances


# ── Self-play ─────────────────────────────────────────────────────────────
SELFPLAY_FRAC    = 0.25
SELFPLAY_MIN_P   = 0.50
SNAPSHOT_REFRESH = 50

N_ENDS = max(END_NAMES) + 1
END_ROW = torch.ones(N_ENDS, dtype=torch.long, device=DEVICE)
END_ROW[list(WIN_ENDS)] = 0
END_ROW[list(DRAW_ENDS)] = 2


class RolloutStats:
    """Episode outcomes by opponent type, mean reward terms by outcome and
    (saw rules) mean fight tallies, accumulated on the device and read once per update."""

    LENGTHS = (20, 60, 180)

    def __init__(self, tally_names=()):
        self.ends   = torch.zeros(N_TYPES * N_ENDS, device=DEVICE)
        self.rw_sum = torch.zeros(3, RW_N, device=DEVICE)
        self.rw_cnt = torch.zeros(3, device=DEVICE)
        self.tally_names = tally_names
        self.tally  = torch.zeros(len(tally_names), device=DEVICE)
        self.hits   = torch.zeros(N_TYPES, device=DEVICE)
        self.zero_hit  = torch.zeros(N_TYPES, device=DEVICE)
        self.clean_win = torch.zeros(N_TYPES, device=DEVICE)
        width = len(tally_names) + 3
        self.by_len = torch.zeros(len(self.LENGTHS), width, device=DEVICE)
        self.by_hdg = torch.zeros(3, width, device=DEVICE)
        self._lengths = torch.tensor(self.LENGTHS, device=DEVICE)

    def add(self, done, info):
        d = done.float()
        self.ends += torch.bincount(info.opp_type * N_ENDS + info.end_reason,
                                    weights=d, minlength=N_TYPES * N_ENDS)
        row = END_ROW[info.end_reason]
        self.rw_sum.index_add_(0, row, info.rw * d.unsqueeze(1))
        self.rw_cnt.index_add_(0, row, d)
        if info.tally is None:
            return
        attack = attack_in(info.tally).float()
        unscathed = (info.tally[:, T_TAKEN] < 0.5).float()
        won = (row == 0).float()
        self.tally += (info.tally * d.unsqueeze(1)).sum(0)
        self.hits += torch.bincount(info.opp_type, weights=d * attack, minlength=N_TYPES)
        self.zero_hit += torch.bincount(info.opp_type, weights=d * unscathed, minlength=N_TYPES)
        self.clean_win += torch.bincount(info.opp_type, weights=d * unscathed * won, minlength=N_TYPES)
        seconds = getattr(info, "fight_s", None)
        if seconds is None:
            return
        rows = torch.cat([info.tally, torch.stack([torch.ones_like(d), attack, seconds / CTRL_DT], dim=1)], dim=1)
        rows = rows * d.unsqueeze(1)
        eq = seconds.round().long().unsqueeze(1) == self._lengths
        bucket = eq.long().argmax(1)
        known = eq.any(1).float().unsqueeze(1)
        self.by_len.index_add_(0, bucket, rows * known)
        self.by_hdg.index_add_(0, info.hdg_mode.clamp(0, 2), rows)

    def summary(self, types):
        ends = self.ends.view(N_TYPES, N_ENDS).cpu()
        per_type = {t: (ends[t, list(WIN_ENDS)].sum().item() / ends[t].sum().item(), int(ends[t].sum()))
                    for t in range(N_TYPES) if ends[t].sum() > 0}
        sel = ends[list(types)].sum(0)
        total = max(1.0, sel.sum().item())
        hits, fought = self.hits.cpu(), ends.sum(1)
        zh, cw = self.zero_hit.cpu(), self.clean_win.cpu()
        return {
            "episodes": int(sel.sum()),
            "win":      sel[list(WIN_ENDS)].sum().item() / total,
            "loss":     sel[list(LOSS_ENDS)].sum().item() / total,
            "draw":     sel[list(DRAW_ENDS)].sum().item() / total,
            "per_type": per_type,
            "attack":   hits[list(types)].sum().item() / total,
            "zero_hit": zh[list(types)].sum().item() / total,
            "clean_win": cw[list(types)].sum().item() / total,
            "attack_per_type": {t: hits[t].item() / fought[t].item() for t in per_type},
        }

    def reward_lines(self, draw_label):
        rows = []
        for name, s, c in zip(("WIN ", "LOSS", draw_label.upper()), self.rw_sum.cpu(), self.rw_cnt.cpu()):
            if c == 0:
                rows.append(f"  rw[{name}]: n=0")
                continue
            mean = (s / c).tolist()
            rows.append(f"  rw[{name}]: n={int(c)} total={sum(mean):+.2f} "
                        + " ".join(f"{k}={v:+.2f}" for k, v in zip(RW_NAMES, mean)))
        return rows

    def tally_line(self):
        fights = self.rw_cnt.sum().item()
        if not self.tally_names or fights == 0:
            return None
        return "  fight: " + " ".join(f"{k}={v:.2f}" for k, v in zip(self.tally_names, (self.tally / fights).tolist()))

    def length_lines(self):
        if len(self.tally_names) <= T_BUDGET:
            return []
        k = len(self.tally_names)
        share = lambda a, b: f"{a / b:.2f}" if b > 0 else "-"

        def line(label, row):
            t, f, atk, cs = row[:k], row[k], row[k + 1], row[k + 2]
            used = t[T_BLOW] + t[T_FOUL] + t[T_MISS]
            return (f"  {label}: n={int(f)} solid={t[T_SOLID] / f:.2f} atk={atk / f:.2f} dealt={t[T_DEALT] / f:.2f} "
                    f"taken={t[T_HURT] / f:.2f} swings={used / f:.2f} "
                    f"land L/W/F={share(t[T_BLOW], used)}/{share(t[T_FOUL], used)}/{share(t[T_MISS], used)} "
                    f"req={t[T_REQ] / cs:.3f} open={t[T_OPEN] / cs:.3f} ready={t[T_READY] / cs:.2f} "
                    f"req|open={share(t[T_REQ_OPEN], t[T_OPEN])} fires={t[T_FIRE] / f:.2f} "
                    f"unused={(t[T_BUDGET] - t[T_FIRE]) / f:.2f}")

        by_len, by_hdg = self.by_len.cpu().tolist(), self.by_hdg.cpu().tolist()
        lines = [line(f"len{sec}", row) for sec, row in zip(self.LENGTHS, by_len) if row[k] > 0]
        if any(row[k] > 0 for row in by_hdg[1:]):
            lines += [line(f"hdg{m}", row) for m, row in enumerate(by_hdg) if row[k] > 0]
        return lines


def timeout_bootstrap(env, agent, info, reward, actor_state, gamma, priv=None, critic_state=None):
    if not env.timeout_bootstrap:
        return reward
    cut = info.timeout.nonzero(as_tuple=False).squeeze(1)
    if cut.numel() > 0:
        with torch.no_grad():
            v = agent.get_value(
                info.final_obs[cut],
                slice_state(actor_state, cut),
                torch.zeros(cut.numel(), device=DEVICE),
                priv=None if priv is None else priv[cut],
                critic_state=None if critic_state is None else slice_state(critic_state, cut),
            )
        reward[cut] += gamma * v.flatten()
    return reward


def _aux_loss_fn(pred, tgt, mask, cont_dim=AUX_CONT_DIM):
    """Smooth-L1 on continuous hidden targets + weighted BCE on binary flags."""
    c_pred, c_tgt, c_msk = pred[:, :cont_dim], tgt[:, :cont_dim], mask[:, :cont_dim]
    b_pred, b_tgt, b_msk = pred[:, cont_dim:], tgt[:, cont_dim:], mask[:, cont_dim:]
    c_loss = (F.smooth_l1_loss(c_pred, c_tgt, reduction="none") * c_msk).sum() / c_msk.sum().clamp(min=1.0)
    b_loss = (F.binary_cross_entropy_with_logits(b_pred, b_tgt, reduction="none") * b_msk).sum() / b_msk.sum().clamp(min=1.0)
    return c_loss + 0.25 * b_loss


def ppo_update(agent, optimizer, buf, init_actor, init_critic, next_value, next_done, n_envs, n_steps, *,
               gamma, lam, epochs, envs_per_mb, target_kl, std_floor, blade_std_floor=None,
               critic_only=False, priv=None, mask=None, aux_tgt=None, aux_msk=None, aux_coef=0.0,
               aux_cont_dim=AUX_CONT_DIM, critic_opt=None, actor_params=None, critic_params=None,
               arm_ent_coef=ARM_ENT_COEF):
    """GAE, ValueNorm update, then up to ``epochs`` of clipped PPO + auxiliary SysID loss.
    When decoupled with a separate ``critic_opt``, actor and critic use independent
    gradient clipping, critic finishes all epochs even if KL early-stops the actor,
    and non-finite minibatches are skipped cleanly instead of corrupting weights."""
    obs, raw_actions, logprobs, rewards, dones, values = buf
    with torch.no_grad():
        advantages = torch.zeros_like(rewards)
        lastgaelam = 0
        for t in reversed(range(n_steps)):
            nonterminal = 1.0 - (next_done if t == n_steps - 1 else dones[t + 1])
            nv = next_value if t == n_steps - 1 else values[t + 1]
            delta = rewards[t] + gamma * nv * nonterminal - values[t]
            advantages[t] = lastgaelam = delta + gamma * lam * nonterminal * lastgaelam
        returns = advantages + values
        var = returns.var().item()
        ev = 1.0 - (returns - values).var().item() / var if var > 0 else 0.0
        agent.update_value_norm(returns, beta=VAL_NORM_BETA)
        target_norm = agent.normalize_value(returns)

    b_obs         = obs.reshape(-1, obs.shape[-1])
    b_actions     = raw_actions.reshape(-1, raw_actions.shape[-1])
    b_logprobs    = logprobs.reshape(-1)
    b_dones       = dones.reshape(-1)
    b_target_norm = target_norm.reshape(-1)
    b_adv         = (advantages.reshape(-1) - advantages.mean()) / (advantages.std() + 1e-8)
    b_priv        = None if priv is None else priv.reshape(-1, priv.shape[-1])
    b_mask        = None if mask is None else mask.reshape(-1, mask.shape[-1])
    b_aux_tgt     = None if aux_tgt is None else aux_tgt.reshape(-1, aux_tgt.shape[-1])
    b_aux_msk     = None if aux_msk is None else aux_msk.reshape(-1, aux_msk.shape[-1])
    use_aux       = (b_aux_tgt is not None) and (aux_coef > 0.0) and (not critic_only) and agent.decoupled and (agent.aux_dim > 0)
    split_opt     = agent.decoupled and (critic_opt is not None)
    legacy_heads  = ("critic.", "critic_priv.")

    dirty_all_cpu = dones[1:].bool().any(0).cpu()
    envs_per_mb = max(1, min(n_envs, envs_per_mb))
    n_mb = math.ceil(n_envs / envs_per_mb)
    kl_check_every = max(1, n_mb // 4)
    steps = torch.arange(n_steps, device=DEVICE).unsqueeze(1) * n_envs

    if blade_std_floor is not None and agent.actor_logstd.numel() >= 3:
        min_logstd = torch.full_like(agent.actor_logstd, math.log(std_floor))
        min_logstd[..., -1] = math.log(blade_std_floor)
    else:
        min_logstd = None

    kl_sum = torch.zeros((), device=DEVICE)
    clip_sum = torch.zeros((), device=DEVICE)
    vloss_sum = torch.zeros((), device=DEVICE)
    aux_sum = torch.zeros((), device=DEVICE)
    arm_ent_sum = torch.zeros((), device=DEVICE)
    actor_mbs = 0
    critic_mbs = 0
    arm_mbs = 0
    epochs_run = 0.0
    actor_stopped = critic_only

    for epoch in range(epochs):
        perm_cpu = torch.randperm(n_envs)
        win_kl = torch.zeros((), device=DEVICE)
        win_n = 0
        for k, start in enumerate(range(0, n_envs, envs_per_mb)):
            env_idx_cpu = perm_cpu[start:start + envs_per_mb]
            dirty_mb = dirty_all_cpu[env_idx_cpu]
            env_idx = env_idx_cpu.to(DEVICE)
            mb = (steps + env_idx).flatten()
            c_state_mb = None if init_critic is None else slice_state(init_critic, env_idx)
            p_mb = None if b_priv is None else b_priv[mb]

            if split_opt:
                newvalue, _ = agent.critic_value(b_obs[mb], c_state_mb, b_dones[mb], priv=p_mb, dirty_cpu=dirty_mb)
                v_loss = F.smooth_l1_loss(newvalue.view(-1), b_target_norm[mb], beta=1.0)
                if torch.isfinite(v_loss):
                    critic_opt.zero_grad(set_to_none=True)
                    (VF_COEF * v_loss).backward()
                    c_norm = nn.utils.clip_grad_norm_(critic_params, MAX_GRAD_NORM)
                    if torch.isfinite(c_norm):
                        critic_opt.step()
                        vloss_sum += v_loss.detach()
                        critic_mbs += 1

                if actor_stopped:
                    continue

                a_state_mb = slice_state(init_actor, env_idx)
                m_mb = None if b_mask is None else b_mask[mb]
                _, _, newlogprob, entropy, _, _, _, aux_pred, arm_ent = agent.get_action_and_value(
                    b_obs[mb], a_state_mb, b_dones[mb],
                    raw_action=b_actions[mb], dim_mask=m_mb,
                    dirty_cpu=dirty_mb, need_aux=use_aux, need_critic=False,
                )
                logratio = newlogprob - b_logprobs[mb]
                ratio = logratio.clamp(-20.0, 20.0).exp()
                pg_loss = torch.max(-b_adv[mb] * ratio,
                                    -b_adv[mb] * torch.clamp(ratio, 1 - CLIP_EPS, 1 + CLIP_EPS)).mean()
                actor_loss = pg_loss - ENT_COEF * entropy.mean()
                if arm_ent is not None and m_mb is not None and arm_ent_coef > 0.0:
                    n_open = m_mb[:, 2].sum()
                    has_open = (n_open > 0).float()
                    # Weight per minibatch step like ENT_COEF (avoid 1/n_open ~1500x amplification)
                    arm_ent_step = arm_ent.mean()
                    arm_ent_open = (arm_ent.sum() / n_open.clamp(min=1.0)) * has_open
                    actor_loss = actor_loss - arm_ent_coef * arm_ent_step
                    arm_ent_sum += arm_ent_open.detach()
                    arm_mbs += 1
                if use_aux and aux_pred is not None:
                    a_loss = _aux_loss_fn(aux_pred, b_aux_tgt[mb], b_aux_msk[mb], cont_dim=aux_cont_dim)
                    actor_loss = actor_loss + aux_coef * a_loss
                    aux_sum += a_loss.detach()

                if torch.isfinite(actor_loss):
                    optimizer.zero_grad(set_to_none=True)
                    actor_loss.backward()
                    a_norm = nn.utils.clip_grad_norm_(actor_params, MAX_GRAD_NORM)
                    if torch.isfinite(a_norm):
                        optimizer.step()

                with torch.no_grad():
                    if min_logstd is not None:
                        agent.actor_logstd.clamp_(min=min_logstd)
                    else:
                        agent.actor_logstd.clamp_(min=math.log(std_floor))
                    mb_kl = ((ratio - 1) - logratio).mean()
                    mb_clip = ((ratio - 1).abs() > CLIP_EPS).float().mean()
                    if torch.isfinite(mb_kl):
                        kl_sum += mb_kl
                        clip_sum += mb_clip
                        win_kl += mb_kl
                        win_n += 1
                actor_mbs += 1
                epochs_run = epoch + (k + 1) / n_mb
                if (k + 1) % kl_check_every == 0 or (k + 1) == n_mb:
                    if win_n > 0 and (win_kl / win_n).item() > target_kl:
                        actor_stopped = True
                    win_kl.zero_()
                    win_n = 0
                continue

            # Legacy shared-trunk path
            a_state_mb = slice_state(init_actor, env_idx)
            m_mb = None if b_mask is None else b_mask[mb]
            _, _, newlogprob, entropy, newvalue, _, _, aux_pred, _ = agent.get_action_and_value(
                b_obs[mb], a_state_mb, b_dones[mb],
                raw_action=b_actions[mb], priv=p_mb, critic_state=c_state_mb,
                dim_mask=m_mb, dirty_cpu=dirty_mb, need_aux=use_aux,
            )
            logratio = newlogprob - b_logprobs[mb]
            ratio = logratio.clamp(-20.0, 20.0).exp()
            pg_loss = torch.max(-b_adv[mb] * ratio,
                                -b_adv[mb] * torch.clamp(ratio, 1 - CLIP_EPS, 1 + CLIP_EPS)).mean()
            v_loss = F.smooth_l1_loss(newvalue.view(-1), b_target_norm[mb], beta=1.0)
            if critic_only:
                loss = VF_COEF * v_loss
            else:
                loss = pg_loss - ENT_COEF * entropy.mean() + VF_COEF * v_loss
                if use_aux and aux_pred is not None:
                    a_loss = _aux_loss_fn(aux_pred, b_aux_tgt[mb], b_aux_msk[mb], cont_dim=aux_cont_dim)
                    loss = loss + aux_coef * a_loss
                    aux_sum += a_loss.detach()

            if torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if critic_only:
                    for name, par in agent.named_parameters():
                        if not name.startswith(legacy_heads):
                            par.grad = None
                g_norm = nn.utils.clip_grad_norm_(agent.parameters(), MAX_GRAD_NORM)
                if torch.isfinite(g_norm):
                    optimizer.step()

            with torch.no_grad():
                if min_logstd is not None:
                    agent.actor_logstd.clamp_(min=min_logstd)
                else:
                    agent.actor_logstd.clamp_(min=math.log(std_floor))
                mb_kl = ((ratio - 1) - logratio).mean()
                mb_clip = ((ratio - 1).abs() > CLIP_EPS).float().mean()
                if torch.isfinite(mb_kl):
                    kl_sum += mb_kl
                    clip_sum += mb_clip
                    win_kl += mb_kl
                    win_n += 1
                if torch.isfinite(v_loss):
                    vloss_sum += v_loss.detach()
                    critic_mbs += 1
            actor_mbs += 1
            epochs_run = epoch + (k + 1) / n_mb
            if not critic_only and ((k + 1) % kl_check_every == 0 or (k + 1) == n_mb):
                if win_n > 0 and (win_kl / win_n).item() > target_kl:
                    actor_stopped = True
                    break
                win_kl.zero_()
                win_n = 0
        if actor_stopped and not split_opt:
            break

    if critic_only:
        epochs_run = float(epochs)
    return dict(
        kl=float((kl_sum / max(1, actor_mbs)).item()),
        epochs_run=epochs_run,
        ev=ev,
        v_loss=float((vloss_sum / max(1, critic_mbs)).item()),
        clipfrac=float((clip_sum / max(1, actor_mbs)).item()),
        aux_loss=float((aux_sum / max(1, actor_mbs)).item()),
        arm_ent=float((arm_ent_sum / max(1, arm_mbs)).item()),
    )


def _run_prefix(args, rules, pretrain):
    name = getattr(args, "name", None)
    base_dir = Path(args.save_dir) if getattr(args, "save_dir", None) else SAVE_DIR
    if name and (Path(name).is_absolute() or ".." in Path(name).parts):
        raise SystemExit(f"--name {name!r}: give a name inside {base_dir}, without '..'")
    prefix = base_dir / (name or DEFAULT_NAME[rules])
    fresh = True
    if args.resume:
        res = Path(args.resume)
        own = res.parent / re.sub(r"(_pretrain)?(_latest|_upd\d+)$", "", res.stem)
        if not name:
            prefix = own
        fresh = prefix.resolve() != own.resolve()
    prefix.parent.mkdir(parents=True, exist_ok=True)
    if fresh:
        if pretrain:
            taken = [f"{prefix}_pretrain_latest.pt"] if Path(f"{prefix}_pretrain_latest.pt").exists() else []
        else:
            taken = [f for f in [f"{prefix}_latest.pt"] if Path(f).exists()] + sorted(glob.glob(f"{prefix}_upd*.pt"))
        if taken:
            raise SystemExit(f"a run already wrote {taken[0]}" + (f" and {len(taken) - 1} more" if len(taken) > 1 else "")
                             + ". Pick a new --name, or --resume it.")
    return str(prefix)


def train(args):
    stage = args.stage
    pretrain = stage == "pretrain"
    opt = lambda name: getattr(args, name, None)
    init_pad = opt("init_pad")
    if init_pad and (args.resume or args.init):
        raise SystemExit("--init-pad starts a run from padded weights: it does not go with --resume or --init")
    if init_pad and pretrain:
        raise SystemExit("--init-pad is for the combat stage")
    start = args.resume or init_pad or args.init
    start_meta = read_meta(start) if start else {}
    rules = args.rules or start_meta.get("rules", "classic")
    if start and start_meta.get("rules", "classic") != rules:
        raise SystemExit(f"{start} was trained under the {start_meta.get('rules', 'classic')} rules, not {rules}")
    saw = rules == "saw"
    drive = rules == "drive"
    saw_like = saw or drive
    if not saw_like and (opt("p_range") or opt("priv_critic") or opt("traves_share") is not None):
        raise SystemExit("--p-range, --priv-critic and --traves-share: saw/drive rules only")
    if not saw and (opt("no_gate") or opt("gate_rule") or opt("weapon_shares")):
        raise SystemExit("--no-gate, --gate-rule and --weapon-shares: saw rules only")
    prefix = _run_prefix(args, rules, pretrain)
    pretrain_path = f"{prefix}_pretrain_latest.pt"
    if args.seed is not None:
        torch.manual_seed(args.seed)
        random.seed(args.seed)

    # CUDA precision speedups (TF32 + BF16 autocast on MLP/RNN trunk)
    use_amp = (DEVICE.type == "cuda") and (not bool(opt("no_amp")))
    if use_amp:
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    was = start_meta if args.resume else {}
    n_steps     = opt("n_steps") or was.get("n_steps") or (N_STEPS_SAW if saw_like else N_STEPS)
    n           = opt("n_envs") or (N_BATCH_SAW if saw_like else N_BATCH)
    save_every  = opt("save_every") or SAVE_EVERY
    epochs      = opt("epochs") or N_EPOCHS
    target_kl   = opt("target_kl") or TARGET_KL
    default_mb  = (MINIBATCH_SAW if saw_like else MINIBATCH_SIZE) // n_steps
    envs_per_mb = opt("minibatch_envs") or max(1, default_mb)
    lam         = opt("lam") or was.get("lam") or (GAE_LAMBDA_SAW if saw_like else GAE_LAMBDA)
    warmup      = opt("critic_warmup") or 0
    p_range     = opt("p_range") or was.get("p_range")
    if p_range is None and drive and not pretrain and args.p is None:
        p_range = (0.3, 1.0)
    p_range     = tuple(float(x) for x in p_range) if p_range else None
    no_gate     = opt("no_gate")
    arm_gate    = ((not no_gate) if no_gate is not None else bool(was.get("arm_gate", True))) if saw else False
    gate_rule   = opt("gate_rule") or was.get("gate_rule") or "heading"

    # saw-v11 / drive architecture defaults (or restored from resumed / initialized / auto-pretrain checkpoint)
    auto_pretrain = (not pretrain) and (not start) and Path(pretrain_path).exists()
    arch_ref = start_meta if start else (read_meta(pretrain_path) if auto_pretrain else {})
    cls = _env_class(rules)
    cls_aux_dim = getattr(cls, "aux_dim", AUX_DIM)
    cls_aux_cont_dim = getattr(cls, "aux_cont_dim", AUX_CONT_DIM)
    decoupled     = bool(arch_ref.get("decoupled", True if saw_like else False))
    hidden        = opt("hidden") or arch_ref.get("hidden") or (HIDDEN_SAW if (saw_like and decoupled) else HIDDEN)
    rnn_type      = opt("rnn") or arch_ref.get("rnn_type") or ("gru" if (saw_like and decoupled) else "lstm")
    squashed      = (not opt("no_squash")) if opt("no_squash") is not None else bool(arch_ref.get("squashed", saw_like))
    bernoulli_arm = (not opt("no_bernoulli_arm")) if opt("no_bernoulli_arm") is not None else bool(
        arch_ref.get("bernoulli_arm", saw and arm_gate and decoupled))
    if not (saw and arm_gate):
        bernoulli_arm = False
    use_val_norm  = (not opt("no_value_norm")) if opt("no_value_norm") is not None else bool(
        arch_ref.get("use_value_norm", saw_like))
    if saw_like:
        if opt("no_priv_critic"):
            priv_dim = 0
        elif opt("priv_critic"):
            priv_dim = PRIV_DIM
        elif arch_ref and not init_pad:
            priv_dim = int(arch_ref.get("priv_dim", PRIV_DIM))
        else:
            priv_dim = PRIV_DIM
    else:
        priv_dim = 0
    aux_coef = opt("aux_coef") if opt("aux_coef") is not None else was.get("aux_coef", AUX_COEF_SAW if saw_like else 0.0)
    if arch_ref and not init_pad:
        aux_dim = int(arch_ref.get("aux_dim", 0))
    else:
        aux_dim = cls_aux_dim if (saw_like and decoupled and aux_coef > 0.0) else 0
    std_floor = opt("std_floor") or was.get("std_floor") or (STD_FLOOR_SQ if squashed else STD_FLOOR)
    blade_std_floor = opt("blade_std_floor") if opt("blade_std_floor") is not None else was.get("blade_std_floor")
    curric_win = float(opt("curric_win") if opt("curric_win") is not None else was.get("curric_win", 0.0))
    curric_dwell = opt("curric_dwell") if opt("curric_dwell") is not None else was.get("curric_dwell")
    p_step_opt = opt("p_step") if opt("p_step") is not None else was.get("p_step")

    traves_share  = opt("traves_share") if opt("traves_share") is not None else was.get("traves_share")
    if traves_share is None and drive:
        traves_share = 0.25
    jackpot_share = opt("jackpot_share") if opt("jackpot_share") is not None else was.get("jackpot_share")
    jp_rl         = opt("jp_rl") if opt("jp_rl") is not None else was.get("jp_rl")
    jp_rl_share   = opt("jp_rl_share") if opt("jp_rl_share") is not None else was.get("jp_rl_share", 0.35)
    weapon_shares = opt("weapon_shares") or was.get("weapon_shares")
    weapon_shares = tuple(float(x) for x in weapon_shares) if weapon_shares else None
    heading_mode  = opt("heading_mode") or was.get("heading_mode")
    reach_ft      = opt("reach_ft") if opt("reach_ft") is not None else was.get("reach_ft")
    gate_persist  = opt("gate_persist") or was.get("gate_persist")
    if not saw and heading_mode:
        raise SystemExit("--heading-mode: saw rules only")
    swings_3min   = opt("swings_3min") if opt("swings_3min") is not None else was.get("swings_3min")
    foul          = opt("foul") if opt("foul") is not None else was.get("foul")
    taken_share   = opt("taken_share") if opt("taken_share") is not None else was.get("taken_share")
    hit_penalty   = opt("hit_penalty") if opt("hit_penalty") is not None else was.get("hit_penalty")
    first_hit_pen = opt("first_hit_penalty") if opt("first_hit_penalty") is not None else was.get("first_hit_penalty")
    clean_bonus   = opt("clean_bonus") if opt("clean_bonus") is not None else was.get("clean_bonus")
    passive_pen   = opt("passive") if opt("passive") is not None else was.get("passive")
    slow_pen      = opt("slow_pen") if opt("slow_pen") is not None else was.get("slow_pen")
    pin_reward    = opt("pin_reward") if opt("pin_reward") is not None else was.get("pin_reward")
    pin_max_s     = opt("pin_max_s") if opt("pin_max_s") is not None else was.get("pin_max_s")
    pin_cooldown  = opt("pin_cooldown") if opt("pin_cooldown") is not None else was.get("pin_cooldown")
    pin_cooldown  = tuple(float(x) for x in pin_cooldown) if pin_cooldown else None
    axis_avoid    = opt("axis_avoid") if opt("axis_avoid") is not None else was.get("axis_avoid")
    wall_slam     = opt("wall_slam") if opt("wall_slam") is not None else was.get("wall_slam")
    no_stun_wall  = opt("no_stun_wall") if opt("no_stun_wall") else bool(was.get("no_stun_wall", False))
    blade_idle_pen = opt("blade_idle_pen") if opt("blade_idle_pen") is not None else was.get("blade_idle_pen")
    arm_ent_coef  = opt("arm_ent_coef") if opt("arm_ent_coef") is not None else was.get("arm_ent_coef", ARM_ENT_COEF)
    critic_lr_opt = opt("critic_lr") if opt("critic_lr") is not None else was.get("critic_lr")
    if not saw and (swings_3min is not None or foul is not None or taken_share is not None
                    or hit_penalty is not None or first_hit_pen is not None or clean_bonus is not None):
        raise SystemExit("--swings-3min, --foul, --taken-share, --hit-penalty, --first-hit-penalty, "
                         "--clean-bonus: saw rules only")

    agent = Agent(
        cls.obs_dim, cls.act_dim, priv_dim,
        hidden=hidden, rnn_type=rnn_type, decoupled=decoupled,
        squashed=squashed, bernoulli_arm=bernoulli_arm,
        aux_dim=aux_dim, use_value_norm=use_val_norm,
    ).to(DEVICE)
    agent.use_amp = use_amp
    adam_kw = dict(lr=LR_START, eps=1e-5)
    if DEVICE.type == "cuda":
        adam_kw["fused"] = True
    if decoupled:
        actor_params = agent.actor_parameters()
        critic_params = agent.critic_parameters()
        optimizer = Adam(actor_params, **adam_kw)
        critic_opt = Adam(critic_params, **adam_kw)
    else:
        actor_params = critic_params = None
        optimizer = Adam(agent.parameters(), **adam_kw)
        critic_opt = None

    update, p = 0, args.p or 0.0
    if p_range:
        p = 0.5 * (p_range[0] + p_range[1])
    init_from = padded_from = None

    cold_start = False
    if args.resume:
        meta = load_checkpoint(args.resume, agent, DEVICE, optimizer, critic_optimizer=critic_opt)
        cold_start = not meta.get("optimizer", False)
        if meta.get("stage", stage) == stage:
            update = meta.get("update", 0)
            if args.p is None and not opt("p_range"):
                p = meta.get("p", p)
        else:
            agent.reset_value_norm()
            agent.reset_critic_head()
            if opt("critic_warmup") is None:
                warmup = AUTO_WARMUP
        init_from, padded_from = meta.get("init_from"), meta.get("padded_from")
        say(f"[RESUME] {args.resume}  update={update}  p={p:.2f}")
    elif init_pad:
        padded_from = load_padded(init_pad, agent, DEVICE)["padded_from"]
        agent.reset_value_norm()
        agent.reset_critic_head()
        if opt("critic_warmup") is None:
            warmup = AUTO_WARMUP
        cold_start, init_from = True, str(init_pad)
        say(f"[INIT] combat starts from {init_pad}, padded from {padded_from} to {cls.obs_dim} inputs (critic_warmup={warmup})")
    elif not pretrain and Path(args.init or pretrain_path).exists():
        load_checkpoint(args.init or pretrain_path, agent, DEVICE)
        agent.reset_value_norm()
        agent.reset_critic_head()
        if opt("critic_warmup") is None:
            warmup = AUTO_WARMUP
        cold_start, init_from = True, str(args.init or pretrain_path)
        with torch.no_grad():
            agent.actor_logstd.fill_(math.log(STD_NEW_STAGE))
        say(f"[INIT] combat starts from {args.init or pretrain_path} (critic_warmup={warmup})")
    elif not pretrain:
        say(f"[INIT] no pretrain checkpoint at {pretrain_path}; combat starts from scratch. "
            "Run --stage pretrain first for a much faster start.")
    if opt("init_std") and (init_pad or args.init):
        init_std_vals = opt("init_std")
        if isinstance(init_std_vals, (int, float)):
            init_std_vals = [float(init_std_vals)]
        with torch.no_grad():
            if len(init_std_vals) == 1:
                agent.actor_logstd.fill_(math.log(init_std_vals[0]))
            elif len(init_std_vals) == agent.actor_logstd.numel():
                agent.actor_logstd.copy_(torch.tensor(init_std_vals, device=DEVICE, dtype=agent.actor_logstd.dtype).log().view_as(agent.actor_logstd))
            else:
                raise SystemExit(f"--init-std expects 1 or {agent.actor_logstd.numel()} floats, got {len(init_std_vals)}")

    pinned = saw_like and (traves_share is not None or jackpot_share is not None or weapon_shares is not None
                           or heading_mode is not None or reach_ft is not None)
    scenario = Scenario(traves_share=traves_share, jackpot_share=jackpot_share, weapon_shares=weapon_shares,
                        heading_mode=heading_mode, reach_ft=reach_ft) if pinned else None
    env = _make_env(rules, n, stage=stage, p=p, arm_gate=arm_gate if saw else None, p_range=p_range if saw_like else None,
                    scenario=scenario)
    gamma = opt("gamma") or was.get("gamma") or env.gamma
    env.gamma = gamma
    if saw:
        env.gate_rule = gate_rule
        if gate_persist:
            env.gate_persist = int(gate_persist)
        if swings_3min is not None:
            env.swings_3min = float(swings_3min)
        if foul is not None:
            env.r_foul = float(foul)
        if taken_share is not None:
            env.r_taken_share = float(taken_share)
        if hit_penalty is not None:
            env.r_hit_taken = float(hit_penalty)
        if first_hit_pen is not None:
            env.r_first_hit = float(first_hit_pen)
        if clean_bonus is not None:
            env.r_clean_bonus = float(clean_bonus)
        if passive_pen is not None:
            env.r_passive = float(passive_pen)
        if slow_pen is not None:
            env.r_slow = float(slow_pen)
        if pin_reward is not None:
            env.r_pin = float(pin_reward)
        if pin_max_s is not None:
            env.pin_max_s = float(pin_max_s)
        if pin_cooldown is not None:
            env.pin_cd_range = pin_cooldown
        if axis_avoid is not None:
            env.r_axis_avoid = float(axis_avoid)
        if wall_slam is not None:
            env.r_wall_slam = float(wall_slam)
        if no_stun_wall or (wall_slam is not None and float(wall_slam) > 0.0):
            env.no_stun_wall = True
        if blade_idle_pen is not None:
            env.r_blade_idle = float(blade_idle_pen)
        if jp_rl and not pretrain:
            from jackpot_rl import JackPotOpponent
            env.rl_opponent = JackPotOpponent(n, jp_rl, share=float(jp_rl_share))
            say(f"[JP-RL] loaded {len(env.rl_opponent.paths)} RL JackPot opponent(s) at share={jp_rl_share:.2f}")
    if opt("compile"):
        enable_sim_compile(env, saw_like)

    sp_frac = opt("selfplay_frac") if opt("selfplay_frac") is not None else (0.20 if drive else SELFPLAY_FRAC)
    selfplay = SelfPlayController(n, env.obs_dim, env.act_dim) if (not pretrain and not saw and sp_frac > 0.0) else None
    tracked = DRILL_TYPES if pretrain else tuple(t for t in COMBAT_TYPES if t not in SOFT_TYPES)
    draw_label = "tout" if rules == "classic" else "draw"
    gated = saw and env.arm_gate
    saw_gate_dwell = max(1, math.ceil(20.0 / (n_steps * CTRL_DT)))

    obs_buf      = torch.zeros((n_steps, n, env.obs_dim), device=DEVICE)
    actions_buf  = torch.zeros((n_steps, n, env.act_dim), device=DEVICE)
    logprobs_buf = torch.zeros((n_steps, n), device=DEVICE)
    rewards_buf  = torch.zeros((n_steps, n), device=DEVICE)
    dones_buf    = torch.zeros((n_steps, n), device=DEVICE)
    values_buf   = torch.zeros((n_steps, n), device=DEVICE)
    priv_buf     = torch.zeros((n_steps, n, priv_dim), device=DEVICE) if priv_dim else None
    mask_buf     = torch.ones((n_steps, n, env.act_dim), device=DEVICE) if gated else None
    aux_tgt_buf  = torch.zeros((n_steps, n, aux_dim), device=DEVICE) if (aux_dim and aux_coef > 0) else None
    aux_msk_buf  = torch.zeros((n_steps, n, aux_dim), device=DEVICE) if (aux_dim and aux_coef > 0) else None

    next_obs     = env.reset()
    next_priv    = env.privileged() if priv_dim else None
    next_aux     = env.aux_targets() if aux_tgt_buf is not None else None
    next_done    = torch.zeros(n, device=DEVICE)
    actor_state  = agent.initial_state(n, DEVICE)
    critic_state = agent.critic_initial_state(n, DEVICE)
    global_step  = update * n_steps * n
    streak = 0
    held = 0
    done_here = 0
    t_start = t_last = time.time()
    say(f"[INFO] rules={rules}  stage={stage}  envs={n}  n_steps={n_steps}  device={DEVICE}  "
        f"obs={env.obs_dim}  act={env.act_dim}  hidden={hidden}  rnn={rnn_type}  "
        f"decoupled={decoupled}  physics={env.physics_version}")
    say(f"[INFO] gamma={gamma}  lam={lam}  epochs={epochs}  envs/minibatch={envs_per_mb}  target_kl={target_kl}  "
        f"squashed={squashed}  bernoulli_arm={bernoulli_arm}  val_norm={use_val_norm}  amp={use_amp}  compile={bool(opt('compile'))}"
        + (f"  gate={'on (' + env.gate_rule + ')' if gated else 'off'}  p_range={p_range}  priv_dim={priv_dim}  "
           f"aux_coef={aux_coef}  critic_warmup={warmup}" if saw_like else "")
        + (f"  selfplay_frac={sp_frac:.0%}" if selfplay is not None else "")
        + (f"  traves_share={traves_share}  jackpot_share={jackpot_share}  weapon_shares={weapon_shares}  heading_mode={heading_mode}  reach_ft={reach_ft}" if pinned else "")
        + (f"  swings_3min={swings_3min}" if swings_3min is not None else "")
        + (f"  gate_persist={gate_persist}" if gate_persist else "")
        + (f"  foul={foul}" if foul is not None else "")
        + (f"  taken_share={env.r_taken_share}  hit_pen={env.r_hit_taken}  first_hit={env.r_first_hit}  clean_bonus={env.r_clean_bonus}"
           f"  slow={env.r_slow}  pin={env.r_pin}({env.pin_max_s}s,cd={env.pin_cd_range})  axis={env.r_axis_avoid}  wall_slam={env.r_wall_slam}"
           f"  no_stun_wall={env.no_stun_wall}  blade_idle={env.r_blade_idle}  curric_win={curric_win}" if saw else ""))

    while args.updates is None or update < args.updates:
        update += 1
        done_here += 1
        warming = done_here <= warmup

        if selfplay is not None and p >= SELFPLAY_MIN_P and (env.selfplay is None or update % SNAPSHOT_REFRESH == 0):
            pool = sorted(glob.glob(f"{prefix}_upd*.pt"))
            if pool:
                selfplay.load(random.choice(pool))
                env.selfplay, env.selfplay_frac = selfplay, sp_frac
                say(f"[SELFPLAY] snapshot {selfplay.path} on {sp_frac:.0%} of envs")

        lr = opt("lr") if opt("lr") and not pretrain else learning_rate(rules, pretrain, p)
        if cold_start and not warming:
            lr, cold_start = lr * COLD_START_LR, False
        optimizer.param_groups[0]["lr"] = lr
        if critic_opt is not None:
            c_lr = float(critic_lr_opt) if critic_lr_opt is not None else (max(lr, CRITIC_LR_SAW) if saw_like else lr)
            critic_opt.param_groups[0]["lr"] = c_lr
        init_actor = clone_state(actor_state)
        init_critic = None if critic_state is None else clone_state(critic_state)
        stats = RolloutStats(env.tally_names)
        earned = torch.zeros(n, device=DEVICE)
        blade_cmd_sum = torch.zeros((), device=DEVICE)
        blade_true_sum = torch.zeros((), device=DEVICE)

        # ── Rollout ───────────────────────────────────────────────────────
        for step in range(n_steps):
            obs_buf[step], dones_buf[step] = next_obs, next_done
            mask = None
            if gated:
                mask = mask_buf[step]
                mask[:, 2] = (next_obs[:, 32] > 0.5).float()
            if priv_dim:
                priv_buf[step] = next_priv
            if aux_tgt_buf is not None:
                aux_tgt_buf[step], aux_msk_buf[step] = next_aux
            with torch.no_grad():
                env_act, raw_act, logprob, _, v_norm, actor_state, critic_state, _, _ = agent.get_action_and_value(
                    next_obs, actor_state, next_done,
                    priv=next_priv, critic_state=critic_state, dim_mask=mask,
                )
                val = agent.denormalize_value(v_norm).flatten()
            actions_buf[step], logprobs_buf[step], values_buf[step] = raw_act, logprob, val

            next_obs, reward, done, info = env.step(env_act)
            if saw:
                blade_cmd_sum += ((env_act[:, 3].clamp(-1.0, 1.0) + 1.0) * 0.5).mean()
                blade_true_sum += env.saw_o.blade.mean()
            earned += reward
            next_priv = env.privileged() if priv_dim else None
            next_aux = env.aux_targets() if aux_tgt_buf is not None else None
            reward = timeout_bootstrap(env, agent, info, reward, actor_state, gamma,
                                       priv=next_priv, critic_state=critic_state)
            rewards_buf[step] = reward
            next_done = done.float()
            stats.add(done, info)
        global_step += n_steps * n
        t_rolled = time.time()

        with torch.no_grad():
            next_value = agent.get_value(next_obs, actor_state, next_done,
                                         priv=next_priv, critic_state=critic_state).flatten()
        ppo = ppo_update(
            agent, optimizer,
            (obs_buf, actions_buf, logprobs_buf, rewards_buf, dones_buf, values_buf),
            init_actor, init_critic, next_value, next_done, n, n_steps,
            gamma=gamma, lam=lam, epochs=epochs, envs_per_mb=envs_per_mb, target_kl=target_kl,
            std_floor=std_floor, blade_std_floor=blade_std_floor, critic_only=warming, priv=priv_buf, mask=mask_buf,
            aux_tgt=aux_tgt_buf, aux_msk=aux_msk_buf, aux_coef=aux_coef,
            aux_cont_dim=cls_aux_cont_dim,
            critic_opt=critic_opt, actor_params=actor_params, critic_params=critic_params,
            arm_ent_coef=arm_ent_coef,
        )
        kl = ppo["kl"]

        # ── Progress ──────────────────────────────────────────────────────
        s = stats.summary(tracked)
        finished = False
        if pretrain:
            streak = streak + 1 if s["win"] >= PRETRAIN_TARGET_HIT else 0
            finished = (streak >= PRETRAIN_PATIENCE and update >= PRETRAIN_MIN_UPDATES) or update >= PRETRAIN_MAX_UPDATES
        elif not p_range:
            need, type_floor, must_lead = gate(rules, p)
            record = s["attack"] if saw_like else s["win"]
            by_type = s["attack_per_type"] if saw_like else {t: wr for t, (wr, _) in s["per_type"].items()}
            blocking = [t for t in tracked
                        if t in s["per_type"] and s["per_type"][t][1] >= MIN_SAMPLES
                        and by_type[t] < type_floor]
            dwell_now = int(curric_dwell) if curric_dwell is not None else saw_gate_dwell
            why = advance(rules, p, record, s["loss"], bool(blocking), held, dwell=dwell_now,
                          actual_win=s["win"], curric_win=curric_win)
            if why:
                step_p = float(p_step_opt) if p_step_opt is not None else (SAW_P_STEP if saw_like else P_STEP)
                fast_ok = (s["win"] >= FAST_WIN) if curric_win > 0.0 else (record >= FAST_WIN)
                p = min(1.0, p + step_p * (2 if fast_ok else 1))
                env.p = p
                note = f" (not earned: {held} updates at {record:.0%})" if why == "waited" else ""
                held = 0
                say(f"  >>> CURRICULUM UP: p={p:.2f}{note} <<<")
            else:
                held += 1
                if blocking and record >= need and (s["win"] > s["loss"] or not must_lead) and p < 1.0:
                    say(f"  >>> held at p={p:.2f} by {', '.join(TYPE_NAMES[t] for t in blocking)} "
                        f"(< {type_floor:.0%}) <<<")

        now = time.time()
        sps = int(n_steps * n / max(now - t_last, 1e-6))
        roll_s, ppo_s = t_rolled - t_last, now - t_rolled
        t_last = now
        stds = torch.exp(agent.actor_logstd).flatten().tolist()
        std = sum(stds) / len(stds)
        hit = f" hit={s['attack']:.3f} 0hit={s['zero_hit']:.3f} cwin={s['clean_win']:.3f}" if saw_like else ""
        say(f"[{global_step:>13,}] upd={update:>4} sps={sps:>7} win={s['win']:.3f} loss={s['loss']:.3f} "
            f"{draw_label}={s['draw']:.3f}{hit} p={p:.2f} lr={lr:.2e} std={std:.3f} kl={kl:.4f} "
            f"ret={earned.mean().item():+.3f}")
        say("  types: " + "  ".join(f"{TYPE_NAMES[t][:5]}:{wr:.0%}" for t, (wr, _) in sorted(s["per_type"].items())))
        for line in stats.reward_lines(draw_label) + [stats.tally_line()] + stats.length_lines():
            if line:
                say(line)
        aux_str = f" aux={ppo['aux_loss']:.4f}" if aux_tgt_buf is not None else ""
        arm_str = f" armH={ppo['arm_ent']:.3f}" if (bernoulli_arm and gated) else ""
        vstd_str = f" vstd={agent.value_std():.3f}" if use_val_norm else ""
        blade_str = f" blade={blade_cmd_sum.item() / n_steps:.2f}/{blade_true_sum.item() / n_steps:.2f}" if saw else ""
        say(f"  ppo: epochs={ppo['epochs_run']:.2f}/{epochs} kl={kl:.4f} ev={ppo['ev']:.3f} vloss={ppo['v_loss']:.4f}"
            f"{aux_str}{arm_str}{vstd_str}{blade_str} clipfrac={ppo['clipfrac']:.3f} std=[{', '.join(f'{x:.3f}' for x in stds)}] "
            f"rollout={roll_s:.1f}s update={ppo_s:.1f}s" + (" crit=warmup" if warming else ""))

        # ── Checkpoints ───────────────────────────────────────────────────
        meta = dict(update=update, p=p, stage=stage, rules=rules, physics=env.physics_version,
                    arm_gate=bool(gated), gate_rule=env.gate_rule if saw else None, gamma=gamma, lam=lam,
                    n_steps=n_steps, aux_coef=aux_coef, aux_cont_dim=cls_aux_cont_dim if aux_dim else 0,
                    arm_ent_coef=arm_ent_coef, std_floor=std_floor, blade_std_floor=blade_std_floor, critic_lr=critic_lr_opt,
                    curric_win=curric_win, curric_dwell=curric_dwell, p_step=p_step_opt,
                    p_range=list(p_range) if p_range else None, priv_dim=priv_dim,
                    swings_3min=swings_3min, foul=foul, heading_mode=heading_mode, reach_ft=reach_ft,
                    gate_persist=gate_persist, traves_share=traves_share, jackpot_share=jackpot_share,
                    jp_rl=jp_rl, jp_rl_share=jp_rl_share if jp_rl else None,
                    weapon_shares=list(weapon_shares) if weapon_shares else None,
                    taken_share=taken_share, hit_penalty=hit_penalty, first_hit_penalty=first_hit_pen,
                    clean_bonus=clean_bonus, passive=passive_pen, slow_pen=slow_pen,
                    pin_reward=pin_reward, pin_max_s=pin_max_s,
                    pin_cooldown=list(pin_cooldown) if pin_cooldown else None,
                    axis_avoid=axis_avoid, wall_slam=wall_slam,
                    no_stun_wall=no_stun_wall, blade_idle_pen=blade_idle_pen,
                    init_from=init_from, padded_from=padded_from)
        if pretrain:
            if update % save_every == 0 or finished:
                save_checkpoint(pretrain_path, agent, optimizer, critic_optimizer=critic_opt, **meta)
                say(f"[SAVE] {pretrain_path}")
        else:
            save_checkpoint(f"{prefix}_latest.pt", agent, optimizer, critic_optimizer=critic_opt, **meta)
            if update % save_every == 0:
                save_checkpoint(f"{prefix}_upd{update}.pt", agent, optimizer, critic_optimizer=critic_opt, **meta)
                say(f"[SAVE] {prefix}_upd{update}.pt")
        if finished:
            name = opt("name")
            say(f"[DONE] pretrain finished after {update} updates "
                f"({(time.time() - t_start) / 60:.1f} min). Now run: uv run python train_ppo.py"
                + ("" if rules == "classic" else f" --rules {rules}") + (f" --name {name}" if name else ""))
            break


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rules", choices=RULES,
                    help="ruleset (default: the one the starting checkpoint was trained under, else classic)")
    ap.add_argument("--stage", choices=("pretrain", "combat"), default="combat")
    ap.add_argument("--resume", help="checkpoint to continue from")
    ap.add_argument("--init", help="combat only: weights to start from instead of the pretrain checkpoint")
    ap.add_argument("--init-pad", help="combat only: start from a checkpoint with fewer inputs")
    ap.add_argument("--init-std", type=float, nargs="+", help="action std (1 float or per continuous dim) after --init or --init-pad")
    ap.add_argument("--n-envs", "--num-envs", dest="n_envs", type=int,
                    help=f"parallel envs (default {N_BATCH_SAW} saw/drive, {N_BATCH} classic)")
    ap.add_argument("--n-steps", type=int, help=f"rollout length / BPTT horizon (default {N_STEPS_SAW} saw/drive, {N_STEPS} classic)")
    ap.add_argument("--updates", type=int, help="stop after this many updates (default: run until stopped)")
    ap.add_argument("--p", type=float, help="combat: curriculum level to start at")
    ap.add_argument("--p-range", type=float, nargs=2, metavar=("LO", "HI"),
                    help="saw/drive: every fight draws its opponent's level from this range; the curriculum is off")
    ap.add_argument("--name", help="checkpoint name prefix inside save dir, e.g. drive_v1/DRIVE")
    ap.add_argument("--save-dir", help="override checkpoint root directory (default auton_training/ppo_models)")
    ap.add_argument("--selfplay-frac", type=float, help="share of combat envs using self-play snapshots (default 0.20 drive, 0.25 classic)")
    ap.add_argument("--epochs", type=int, help=f"PPO epochs per update (default {N_EPOCHS})")
    ap.add_argument("--minibatch-envs", type=int, help="envs per minibatch (default scales with --n-steps)")
    ap.add_argument("--target-kl", type=float, help=f"stop an update once the policy has moved this far (default {TARGET_KL})")
    ap.add_argument("--lr", type=float, help="combat: a flat learning rate instead of the one that falls with p")
    ap.add_argument("--critic-lr", type=float, help=f"decoupled critic learning rate (default max(lr, {CRITIC_LR_SAW:g}))")
    ap.add_argument("--gamma", type=float, help="discount (default: the ruleset's)")
    ap.add_argument("--lam", type=float, help=f"GAE lambda (default {GAE_LAMBDA} classic, {GAE_LAMBDA_SAW} saw)")
    ap.add_argument("--hidden", type=int, help=f"actor/critic width (default {HIDDEN_SAW} saw, {HIDDEN} classic)")
    ap.add_argument("--rnn", choices=("gru", "lstm"), help="recurrent cell (default gru for saw, lstm for classic)")
    ap.add_argument("--std-floor", type=float, help=f"min action std (default {STD_FLOOR_SQ} squashed, {STD_FLOOR} unsquashed)")
    ap.add_argument("--blade-std-floor", type=float, help="saw: override min action std for blade dim (last continuous dim)")
    ap.add_argument("--curric-win", type=float, help="combat: minimum win rate required to advance curriculum p (default 0)")
    ap.add_argument("--curric-dwell", type=int, help="saw/drive: updates to hold each curriculum level before advancing")
    ap.add_argument("--p-step", type=float, help=f"curriculum p increment per advance (default {SAW_P_STEP} saw/drive, {P_STEP} classic)")
    ap.add_argument("--no-gate", action="store_true", default=None, help="saw: the policy drives the arm itself")
    ap.add_argument("--gate-rule", choices=("heading", "body"), help="saw: arm-gate rule with no opponent heading")
    ap.add_argument("--gate-persist", type=int, help="saw: consecutive open steps before the gate opens (default 1)")
    ap.add_argument("--reach-ft", type=float, help="saw: pin the hammer reach past our front edge")
    ap.add_argument("--heading-mode", choices=("none", "axis", "axis_nose"), help="saw: opponent heading sensing mode")
    ap.add_argument("--traves-share", type=float, help="saw: share of horizontal fights that are Traves-like")
    ap.add_argument("--jackpot-share", type=float, help="saw: share of combat fights against a JackPot-like fast vert")
    ap.add_argument("--jp-rl", help="saw: checkpoint or folder of trained JackPot RL opponent(s) (see jackpot_rl.py)")
    ap.add_argument("--jp-rl-share", type=float, help="saw: share of JackPot fights driven by --jp-rl (default 0.35)")
    ap.add_argument("--weapon-shares", type=float, nargs=3, metavar=("VERT", "DRUM", "HORIZ"), help="saw: opponent weapon mix")
    ap.add_argument("--swings-3min", type=float, help="saw: fixed swing budget per three minutes")
    ap.add_argument("--foul", type=float, help="saw: cost of a floor or weapon-side swing")
    ap.add_argument("--taken-share", type=float, help="saw: reward weight on damage taken (default 0.5)")
    ap.add_argument("--hit-penalty", type=float, help="saw: flat reward penalty per enemy spinner hit taken")
    ap.add_argument("--first-hit-penalty", type=float, help="saw: extra one-time penalty on taking the FIRST hit in a fight")
    ap.add_argument("--clean-bonus", type=float, help="saw: extra multiplier on damage dealt while 0 hits taken")
    ap.add_argument("--passive", type=float, help="saw: override R_PASSIVE_PER_S passivity penalty per second")
    ap.add_argument("--slow-pen", type=float, help="saw: override R_SLOW_PER_S idle-speed charge per second")
    ap.add_argument("--pin-reward", type=float, help="saw: secondary flank-only wall-pin reward per second (default 0)")
    ap.add_argument("--pin-max-s", type=float, help="saw: max seconds rewarded per pin before overstay penalty (default 5.0)")
    ap.add_argument("--pin-cooldown", type=float, nargs=2, metavar=("LO", "HI"), help="saw: randomized non-pin cooldown (s) before re-arming (default 5 10)")
    ap.add_argument("--axis-avoid", type=float, help="saw: charge-corridor avoidance weight (default 0)")
    ap.add_argument("--wall-slam", type=float, help="saw: quadratic v^2 self-inflicted high-speed wall-slam penalty (default 0)")
    ap.add_argument("--no-stun-wall", action="store_true", default=False, help="saw: mask RW_WALL penalties while stunned/launched (o_stun > 0)")
    ap.add_argument("--blade-idle-pen", type=float, help="saw: per-second penalty when blade command drops below 0.85 (default 0)")
    ap.add_argument("--arm-ent-coef", type=float, help=f"saw: Bernoulli arm entropy weight over open gate steps (default {ARM_ENT_COEF})")
    ap.add_argument("--critic-warmup", type=int, help="first N updates train the critic only")
    ap.add_argument("--priv-critic", action="store_true", default=None, help="saw: privileged critic (on by default in v11)")
    ap.add_argument("--no-priv-critic", action="store_true", default=False, help="saw: disable privileged critic inputs")
    ap.add_argument("--aux-coef", type=float, help=f"saw: actor RNN auxiliary SysID loss weight (default {AUX_COEF_SAW}, 0 disables)")
    ap.add_argument("--no-value-norm", action="store_true", default=None, help="disable running EMA value normalization")
    ap.add_argument("--no-squash", action="store_true", default=None, help="use unbounded Normal instead of tanh-squashed Normal")
    ap.add_argument("--no-bernoulli-arm", action="store_true", default=None, help="use continuous Gaussian arm instead of Bernoulli")
    ap.add_argument("--no-amp", action="store_true", default=False, help="disable CUDA TF32 + BF16 autocast")
    ap.add_argument("--compile", action="store_true", default=False, help="torch.compile pure simulator kernels")
    ap.add_argument("--save-every", type=int, help=f"updates between numbered checkpoints (default {SAVE_EVERY})")
    ap.add_argument("--seed", type=int, help="random seed")
    train(ap.parse_args())
