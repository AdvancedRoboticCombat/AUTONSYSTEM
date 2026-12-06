"""
The policy network and its checkpoint format. Every script (trainer,
evaluator, visualizer, self-play, deployment) imports the one Agent defined here.

saw-v11 architecture (``decoupled=True``, the default for new saw runs):
    Actor   obs -> 2 x (Linear + LayerNorm + Tanh) -> GRU/LSTM ->
            tanh-squashed Normal on continuous actions (throttle, turn, blade)
            + Bernoulli logit on gated arm request (when ``bernoulli_arm=True``)
            + training-only auxiliary heads (``actor_aux``) predicting hidden
              state and randomized plant parameters from the actor RNN
    Critic  100% separate parameters: [obs, priv] -> 2 x (Linear + LayerNorm + Tanh)
            -> GRU/LSTM -> normalized value head, paired with running EMA
            return normalization (``ValueNorm`` buffers saved in state_dict)

Legacy checkpoints (``decoupled=False``, shared 3 x Linear + LSTM + unbounded Normal)
are still detected and loaded cleanly by ``load_agent`` for side-by-side eval.
"""
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions.bernoulli import Bernoulli
from torch.distributions.normal import Normal
from torch.nn.utils.rnn import PackedSequence

from config import OBS_DIM, ACT_DIM, HIDDEN, SAW_ACT_DIM, BLADE_ON_BIAS

LSTM_CHUNK = 8192       # widest batch handed to the RNN in one rollout step
LSTM_SEQ_CHUNK = 32768  # most row-steps (columns x steps) in one sequence call
_LOG2 = math.log(2.0)


def layer_init(layer, std=math.sqrt(2), bias_const=0.0):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


def _squash_log_det(u):
    """Exact log(1 - tanh(u)^2) without atanh or log(0) overflow."""
    return 2.0 * (_LOG2 - u - F.softplus(-2.0 * u))


def _rnn_call(rnn, x, state):
    """Uniform forward call for nn.GRU (1-tuple state) and nn.LSTM (2-tuple state)."""
    if isinstance(rnn, nn.GRU):
        o, h = rnn(x, state[0])
        return o, (h,)
    return rnn(x, state)


def clone_state(state):
    return tuple(s.clone() for s in state)


def slice_state(state, idx):
    return tuple(s[:, idx].contiguous() for s in state)


def scatter_state(state, idx, new_state):
    for s, ns in zip(state, new_state):
        s[:, idx] = ns


class Agent(nn.Module):
    # Sequences longer than one step go through the RNN in packed cuDNN calls
    # instead of one per step (see _seq_fast). DODGE_SLOW_LSTM=1 restores the
    # step loop.
    fast_seq = os.environ.get("DODGE_SLOW_LSTM", "") != "1"

    def __init__(self, obs_dim=OBS_DIM, act_dim=ACT_DIM, priv_dim=0, *,
                 hidden=HIDDEN, rnn_type="lstm", decoupled=True,
                 squashed=False, bernoulli_arm=False, aux_dim=0, use_value_norm=False):
        super().__init__()
        if rnn_type not in ("gru", "lstm"):
            raise ValueError(f"rnn_type must be 'gru' or 'lstm', not {rnn_type!r}")
        if bernoulli_arm and act_dim != SAW_ACT_DIM:
            raise ValueError("bernoulli_arm requires SAW_ACT_DIM (4) actions")
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.priv_dim = priv_dim
        self.hidden = hidden
        self.rnn_type = rnn_type
        self.decoupled = bool(decoupled)
        self.squashed = bool(squashed)
        self.bernoulli_arm = bool(bernoulli_arm)
        self.aux_dim = int(aux_dim)
        self.use_value_norm = bool(use_value_norm)
        self.use_amp = False    # enabled by trainer on CUDA (BF16 autocast on MLP + RNN only)

        self.cont_idx = (0, 1, 3) if self.bernoulli_arm else tuple(range(act_dim))
        n_cont = len(self.cont_idx)
        rnn_cls = nn.GRU if rnn_type == "gru" else nn.LSTM

        if self.decoupled:
            # ── Actor (deployed on robot) ─────────────────────────────────
            self.actor_net = nn.Sequential(
                layer_init(nn.Linear(obs_dim, hidden)), nn.LayerNorm(hidden), nn.Tanh(),
                layer_init(nn.Linear(hidden, hidden)),  nn.LayerNorm(hidden), nn.Tanh(),
            )
            self.actor_rnn = rnn_cls(hidden, hidden, batch_first=False)
            self.actor_mean = layer_init(nn.Linear(hidden, n_cont), std=0.01)
            self.actor_logstd = nn.Parameter(torch.zeros(1, n_cont))
            if act_dim == SAW_ACT_DIM:
                # Start asking for the blade on (last continuous dim is always blade)
                nn.init.constant_(self.actor_mean.bias[-1:], BLADE_ON_BIAS)
            if self.bernoulli_arm:
                self.actor_arm = layer_init(nn.Linear(hidden, 1), std=0.01)
            if self.aux_dim > 0:
                self.actor_aux = nn.Sequential(
                    layer_init(nn.Linear(hidden, 256)), nn.LayerNorm(256), nn.SiLU(),
                    layer_init(nn.Linear(256, self.aux_dim), std=0.1),
                )
            # ── Critic (100% separate weights; training-only) ─────────────
            c_in = obs_dim + priv_dim
            self.critic_net = nn.Sequential(
                layer_init(nn.Linear(c_in, hidden)),   nn.LayerNorm(hidden), nn.Tanh(),
                layer_init(nn.Linear(hidden, hidden)), nn.LayerNorm(hidden), nn.Tanh(),
            )
            self.critic_rnn = rnn_cls(hidden, hidden, batch_first=False)
            self.critic_head = layer_init(nn.Linear(hidden, 1), std=1.0)
        else:
            # ── Legacy shared-trunk layout (loads pre-v11 checkpoints) ────
            self.network = nn.Sequential(
                layer_init(nn.Linear(obs_dim, hidden)), nn.Tanh(),
                layer_init(nn.Linear(hidden, hidden)),  nn.Tanh(),
                layer_init(nn.Linear(hidden, hidden)),  nn.Tanh(),
            )
            self.lstm = nn.LSTM(hidden, hidden, batch_first=False)
            self.critic = layer_init(nn.Linear(hidden, 1), std=1.0)
            self.actor_mean = layer_init(nn.Linear(hidden, n_cont), std=0.01)
            self.actor_logstd = nn.Parameter(torch.zeros(1, n_cont))
            if act_dim == SAW_ACT_DIM:
                nn.init.constant_(self.actor_mean.bias[-1:], BLADE_ON_BIAS)
            if priv_dim > 0:
                self.critic_priv = nn.Sequential(
                    layer_init(nn.Linear(hidden + priv_dim, 256)), nn.Tanh(),
                    layer_init(nn.Linear(256, 1), std=0.01),
                )

        # Running EMA return normalizer (MAPPO ValueNorm); identity until updated
        if self.use_value_norm:
            self.register_buffer("val_ema_mean", torch.zeros(1))
            self.register_buffer("val_ema_sq", torch.zeros(1))
            self.register_buffer("val_debias", torch.zeros(1))

    # ── Value normalization ───────────────────────────────────────────────

    def _val_stats(self):
        if not self.use_value_norm or float(self.val_debias.item()) < 1e-6:
            return None, None
        debias = self.val_debias.clamp(min=1e-5)
        mean = self.val_ema_mean / debias
        sq = self.val_ema_sq / debias
        std = (sq - mean * mean).clamp(min=1e-4).sqrt()
        return mean, std

    @torch.no_grad()
    def update_value_norm(self, returns, beta=0.99):
        if not self.use_value_norm:
            return
        r = returns.detach().float()
        b_mean = r.mean()
        b_sq = (r * r).mean()
        self.val_ema_mean.mul_(beta).add_(b_mean * (1.0 - beta))
        self.val_ema_sq.mul_(beta).add_(b_sq * (1.0 - beta))
        self.val_debias.mul_(beta).add_(1.0 - beta)

    def normalize_value(self, x):
        mean, std = self._val_stats()
        if mean is None:
            return x
        return (x - mean) / std

    def denormalize_value(self, v_norm):
        mean, std = self._val_stats()
        if mean is None:
            return v_norm
        return v_norm * std + mean

    def value_std(self):
        _, std = self._val_stats()
        return 1.0 if std is None else float(std.item())

    @torch.no_grad()
    def reset_value_norm(self):
        """Reset running return statistics (used when seeding a new training stage)."""
        if not self.use_value_norm:
            return
        self.val_ema_mean.zero_()
        self.val_ema_sq.zero_()
        self.val_debias.zero_()

    @torch.no_grad()
    def reset_critic_head(self):
        """Re-initialize the critic output layer (used on pretrain -> combat stage shifts)."""
        if self.decoupled:
            layer_init(self.critic_head, std=1.0)
        elif self.priv_dim > 0:
            layer_init(self.critic_priv[-1], std=0.01)
        else:
            layer_init(self.critic, std=1.0)

    def actor_parameters(self):
        """Parameters belonging to the actor (plus training-only actor_aux) when decoupled."""
        if not self.decoupled:
            return list(self.parameters())
        mods = [self.actor_net, self.actor_rnn, self.actor_mean]
        if self.bernoulli_arm:
            mods.append(self.actor_arm)
        if self.aux_dim > 0:
            mods.append(self.actor_aux)
        params = [self.actor_logstd]
        for m in mods:
            params.extend(m.parameters())
        return params

    def critic_parameters(self):
        """Parameters belonging strictly to the decoupled critic."""
        if not self.decoupled:
            return []
        params = []
        for m in (self.critic_net, self.critic_rnn, self.critic_head):
            params.extend(m.parameters())
        return params

    # ── Recurrent states ──────────────────────────────────────────────────

    def _zero_rnn_state(self, n, device):
        if self.decoupled and self.rnn_type == "gru":
            return (torch.zeros(1, n, self.hidden, device=device),)
        return (torch.zeros(1, n, self.hidden, device=device),
                torch.zeros(1, n, self.hidden, device=device))

    def initial_state(self, n, device):
        """Actor recurrent state (used by eval, deploy, viewer, self-play, trainer)."""
        return self._zero_rnn_state(n, device)

    def critic_initial_state(self, n, device):
        """Separate critic recurrent state (training only; None for legacy shared trunk)."""
        return self._zero_rnn_state(n, device) if self.decoupled else None

    def _run_rnn(self, rnn, x, state, done, dirty_cpu=None):
        """Run an MLP feature sequence ``x`` ((T*B, H)) through ``rnn`` with
        per-step episode resets ``done`` ((T*B,)). Casts both ``x`` (which
        LayerNorm promotes back to FP32 under autocast) and hidden state to the
        active autocast dtype so cuDNN PackedSequence and scatter stay dtype-matched,
        and returns the final state in FP32."""
        batch_size = state[0].shape[1]
        x = x.reshape((-1, batch_size, self.hidden))
        if x.is_cuda and torch.is_autocast_enabled("cuda"):
            x = x.to(torch.get_autocast_dtype("cuda"))
        done = done.reshape((-1, batch_size))
        state = tuple(s.to(x.dtype) for s in state)
        if self.fast_seq and x.shape[0] > 1:
            out, state = self._seq_fast(rnn, x, state, done, dirty_cpu=dirty_cpu)
            return torch.flatten(out, 0, 1), tuple(s.float() for s in state)
        out = []
        for h, d in zip(x, done):
            keep = (1.0 - d.to(h.dtype)).view(1, -1, 1)
            masked = tuple(keep * s for s in state)
            h, state = self._rnn_step(rnn, h, masked)
            out.append(h)
        return torch.flatten(torch.cat(out), 0, 1), tuple(s.float() for s in state)

    def _rnn_step(self, rnn, x, state):
        """One RNN step over a (B, H) batch, chunked to cap cuDNN workspace."""
        if x.shape[0] <= LSTM_CHUNK:
            return _rnn_call(rnn, x.unsqueeze(0), state)
        outs = []
        n_s = len(state)
        acc = [[] for _ in range(n_s)]
        for i in range(0, x.shape[0], LSTM_CHUNK):
            j = i + LSTM_CHUNK
            sub = tuple(s[:, i:j].contiguous() for s in state)
            o, ns = _rnn_call(rnn, x[i:j].unsqueeze(0), sub)
            outs.append(o)
            for k in range(n_s):
                acc[k].append(ns[k])
        return torch.cat(outs, 1), tuple(torch.cat(a, 1) for a in acc)

    def _seq_fast(self, rnn, x, state, done, dirty_cpu=None):
        """Packed multi-step cuDNN RNN call over (T, B, H). When ``dirty_cpu``
        ((B,) CPU bool tensor of columns with an episode boundary after t=0) is
        provided by the trainer, avoids per-minibatch GPU->CPU syncs."""
        T, B = done.shape
        keep = (1.0 - done[0].to(x.dtype)).view(1, -1, 1)
        s0 = tuple(keep * s for s in state)
        ends = done[1:].bool()
        if dirty_cpu is not None:
            has_any_dirty = bool(dirty_cpu.any())
            if T * B <= LSTM_SEQ_CHUNK and not has_any_dirty:
                return _rnn_call(rnn, x, s0)
            clean_cols = (~dirty_cpu).nonzero().squeeze(1).to(x.device)
            dirty_cols = dirty_cpu.nonzero().squeeze(1).to(x.device)
        else:
            dirty = ends.any(0)
            if T * B <= LSTM_SEQ_CHUNK and not bool(dirty.any()):
                return _rnn_call(rnn, x, s0)
            clean_cols = (~dirty).nonzero().squeeze(1)
            dirty_cols = dirty.nonzero().squeeze(1)
        width = max(1, LSTM_SEQ_CHUNK // T)
        out = x.new_empty(T, B, self.hidden)
        s_n = tuple(s.new_empty(1, B, self.hidden) for s in s0)
        for cols, has_ends in ((clean_cols, False), (dirty_cols, True)):
            for i in range(0, cols.numel(), width):
                j = cols[i:i + width]
                sub = tuple(s[:, j] for s in s0)
                if has_ends:
                    o, ns = self._seq_segments(rnn, x[:, j], sub, ends[:, j])
                else:
                    o, ns = _rnn_call(rnn, x[:, j], sub)
                out[:, j] = o.to(out.dtype)
                for k in range(len(s_n)):
                    s_n[k][:, j] = ns[k].to(s_n[k].dtype)
        return out, s_n

    def _seq_segments(self, rnn, x, state, ends):
        """Columns with episode boundaries: pack every segment into one cuDNN call."""
        T, n = x.shape[:2]
        dev, N = x.device, n * T
        ar = torch.arange(N, device=dev)
        starts = torch.cat([torch.ones(1, n, dtype=torch.bool, device=dev), ends], 0)
        starts = starts.t().reshape(-1)
        seg = starts.long().cumsum(0) - 1
        first = starts.nonzero().squeeze(1)
        n_seg = first.numel()
        lengths = torch.diff(first, append=first.new_tensor([N]))
        pos = ar - first[seg]
        order = torch.argsort(lengths, descending=True, stable=True)
        rank = torch.empty_like(order)
        rank[order] = torch.arange(n_seg, device=dev)
        batch = (lengths.unsqueeze(0) > torch.arange(T, device=dev).unsqueeze(1)).sum(1)
        where = (batch.cumsum(0) - batch)[pos] + rank[seg]
        src = torch.empty_like(where)
        src[where] = ar
        batch = batch.cpu()
        flat = x.transpose(0, 1).reshape(N, self.hidden)
        packed = PackedSequence(flat[src], batch[batch > 0], order, rank)

        col_first = seg[torch.arange(n, device=dev) * T]
        col_last = seg[torch.arange(n, device=dev) * T + T - 1]
        at = (torch.zeros_like(col_first), col_first)
        init_s = tuple(s.new_zeros(1, n_seg, self.hidden).index_put(at, s[0]) for s in state)
        o, end_s = _rnn_call(rnn, packed, init_s)
        out = o.data[where].reshape(n, T, self.hidden).transpose(0, 1)
        return out, tuple(s[:, col_last] for s in end_s)

    # ── Forward passes ────────────────────────────────────────────────────

    def _amp_ctx(self, x):
        return torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_amp and x.is_cuda)

    def actor_features(self, obs, actor_state, done, dirty_cpu=None):
        obs = obs[..., :self.obs_dim]
        with self._amp_ctx(obs):
            if self.decoupled:
                x = self.actor_net(obs)
                h, state = self._run_rnn(self.actor_rnn, x, actor_state, done, dirty_cpu=dirty_cpu)
            else:
                x = self.network(obs)
                h, state = self._run_rnn(self.lstm, x, actor_state, done, dirty_cpu=dirty_cpu)
        return h.float(), state

    def critic_value(self, obs, critic_state, done, priv=None, actor_hidden=None, dirty_cpu=None):
        """Normalized critic value (N, 1) in FP32 and new critic recurrent state."""
        obs = obs[..., :self.obs_dim]
        if self.decoupled:
            if self.priv_dim > 0:
                if priv is None:
                    raise ValueError("this agent has a privileged critic: pass priv")
                c_in = torch.cat([obs, priv], dim=1)
            else:
                c_in = obs
            with self._amp_ctx(c_in):
                cx = self.critic_net(c_in)
                ch, critic_state = self._run_rnn(self.critic_rnn, cx, critic_state, done, dirty_cpu=dirty_cpu)
            return self.critic_head(ch.float()), critic_state
        if actor_hidden is None:
            actor_hidden, _ = self.actor_features(obs, critic_state, done, dirty_cpu=dirty_cpu)
        if self.priv_dim > 0:
            if priv is None:
                raise ValueError("this agent has a privileged critic: pass priv")
            return self.critic_priv(torch.cat([actor_hidden.float(), priv], 1)), None
        return self.critic(actor_hidden.float()), None

    def get_value(self, obs, actor_state, done, priv=None, critic_state=None):
        """Denormalized critic value (N, 1), for GAE bootstrapping."""
        if self.decoupled:
            v_norm, _ = self.critic_value(obs, critic_state, done, priv=priv)
        else:
            hidden, _ = self.actor_features(obs, actor_state, done)
            v_norm, _ = self.critic_value(obs, None, done, priv=priv, actor_hidden=hidden)
        return self.denormalize_value(v_norm)

    def _dist_and_sample(self, hidden, raw_action=None, dim_mask=None):
        """FP32 action distributions, sampling/scoring, and entropy."""
        h = hidden.float()
        mean = self.actor_mean(h)
        std = torch.exp(self.actor_logstd.float().expand_as(mean))
        probs = Normal(mean, std)

        if raw_action is None:
            u = probs.sample()
        else:
            u = raw_action[:, list(self.cont_idx)].float()

        if self.squashed:
            lp_cont = probs.log_prob(u) - _squash_log_det(u)
            # Sample-based differential entropy of tanh(Normal): unbiased gradient and gently prevents mean blow-up
            u_ent = probs.rsample()
            ent_cont = probs.entropy() + _squash_log_det(u_ent)
            a_cont = torch.tanh(u)
        else:
            lp_cont = probs.log_prob(u)
            ent_cont = probs.entropy()
            a_cont = u

        if self.bernoulli_arm:
            # Soft-clamp logits to [-6, 6] so the arm head stays trainable instead of saturating to +-20
            arm_logit = 6.0 * torch.tanh(self.actor_arm(h).squeeze(-1) / 6.0)
            arm_dist = Bernoulli(logits=arm_logit)
            b = arm_dist.sample() if raw_action is None else raw_action[:, 2].float()
            lp_arm = arm_dist.log_prob(b)
            ent_arm = arm_dist.entropy()
            env_action = torch.stack([a_cont[:, 0], a_cont[:, 1], 2.0 * b - 1.0, a_cont[:, 2]], dim=1)
            raw_out = torch.stack([u[:, 0], u[:, 1], b, u[:, 2]], dim=1)
            lp_all = torch.stack([lp_cont[:, 0], lp_cont[:, 1], lp_arm, lp_cont[:, 2]], dim=1)
            ent_all = torch.stack([ent_cont[:, 0], ent_cont[:, 1], ent_arm, ent_cont[:, 2]], dim=1)
        else:
            env_action = a_cont
            raw_out = u
            lp_all = lp_cont
            ent_all = ent_cont
            ent_arm = None

        if dim_mask is not None:
            m = dim_mask.float()
            lp_all = lp_all * m
            ent_all = ent_all * m
            if ent_arm is not None:
                ent_arm = ent_arm * m[:, 2]
        return env_action, raw_out, lp_all.sum(1), ent_all.sum(1), ent_arm

    def get_action_and_value(self, obs, actor_state, done, *,
                             raw_action=None, priv=None, critic_state=None,
                             dim_mask=None, dirty_cpu=None, need_aux=False,
                             need_critic=True):
        """Training forward pass.

        Returns ``(env_action, raw_action, logprob, entropy, v_norm,
        actor_state, critic_state, aux_pred, arm_entropy)``.
        ``env_action`` goes to ``env.step()``; ``raw_action`` goes into the
        rollout buffer so PPO re-scores exact pre-tanh / Bernoulli draws.
        ``v_norm`` is in normalized value space (call ``denormalize_value`` for GAE).
        """
        a_hidden, actor_state = self.actor_features(obs, actor_state, done, dirty_cpu=dirty_cpu)
        env_action, raw_out, logprob, entropy, arm_ent = self._dist_and_sample(
            a_hidden, raw_action=raw_action, dim_mask=dim_mask)
        aux_pred = self.actor_aux(a_hidden).float() if (need_aux and self.decoupled and self.aux_dim > 0) else None
        if need_critic:
            v_norm, critic_state = self.critic_value(obs, critic_state, done, priv=priv,
                                                     actor_hidden=a_hidden, dirty_cpu=dirty_cpu)
        else:
            v_norm = None
        return env_action, raw_out, logprob, entropy, v_norm, actor_state, critic_state, aux_pred, arm_ent

    @torch.no_grad()
    def act_deterministic(self, obs, actor_state, done):
        """Deterministic actor output in [-1, 1] for evaluation, viewer,
        self-play and deployment. Critic and auxiliary heads are never touched.

        A row whose observation holds a NaN or infinity gets a safe stop command
        (treads 0, arm parked -1, blade stopped -1 for saw rules) and keeps its
        previous recurrent state intact.
        """
        obs = obs[..., :self.obs_dim]
        ok = torch.isfinite(obs).all(dim=1)
        obs = torch.where(ok.unsqueeze(1), obs, torch.zeros_like(obs))
        hidden, new_state = self.actor_features(obs, actor_state, done)
        h = hidden.float()
        mean = self.actor_mean(h)
        a_cont = torch.tanh(mean) if self.squashed else mean.clamp(-1.0, 1.0)
        if self.bernoulli_arm:
            arm_logit = self.actor_arm(h).squeeze(-1)
            arm_out = torch.where(arm_logit > 0.0, 1.0, -1.0)
            action = torch.stack([a_cont[:, 0], a_cont[:, 1], arm_out, a_cont[:, 2]], dim=1)
        else:
            action = a_cont
        keep = ok.view(1, -1, 1)
        new_state = tuple(torch.where(keep, ns, os) for ns, os in zip(new_state, actor_state))
        safe = torch.zeros_like(action)
        if self.act_dim == SAW_ACT_DIM:
            safe[:, 2] = -1.0   # arm parked
            safe[:, 3] = -1.0   # blade STOPPED (0.0 would spin the blade at 50%!)
        return torch.where(ok.unsqueeze(1), action, safe), new_state


# ─── Checkpoints ──────────────────────────────────────────────────────────

def save_checkpoint(path, agent, optimizer=None, critic_optimizer=None, **meta):
    """Weights plus metadata and optimizer state(s), written atomically."""
    ckpt = {
        "model": agent.state_dict(),
        "meta": {
            "obs_dim": agent.obs_dim,
            "act_dim": agent.act_dim,
            "priv_dim": agent.priv_dim,
            "hidden": agent.hidden,
            "rnn_type": agent.rnn_type,
            "decoupled": agent.decoupled,
            "squashed": agent.squashed,
            "bernoulli_arm": agent.bernoulli_arm,
            "aux_dim": agent.aux_dim,
            "use_value_norm": agent.use_value_norm,
            **meta,
        },
    }
    if optimizer is not None:
        ckpt["optimizer"] = optimizer.state_dict()
    if critic_optimizer is not None:
        ckpt["critic_optimizer"] = critic_optimizer.state_dict()
    path = str(path)
    tmp = path + ".tmp"
    torch.save(ckpt, tmp)
    for _ in range(40):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.25)
    print(f"[WARN] could not replace {path} (held open by another program); "
          f"the new checkpoint is in {tmp}", flush=True)


def _read(path, device):
    """(weights, meta, raw checkpoint) of a checkpoint file (supports v11 decoupled and legacy shared)."""
    ckpt = torch.load(path, map_location=device)
    state, meta = ckpt, {}
    if isinstance(ckpt, dict) and "model" in ckpt:
        state, meta = ckpt["model"], dict(ckpt.get("meta", {}))
    decoupled = "actor_net.0.weight" in state
    meta["decoupled"] = decoupled
    if decoupled:
        meta["obs_dim"] = state["actor_net.0.weight"].shape[1]
        meta["hidden"] = state["actor_net.0.weight"].shape[0]
        meta["bernoulli_arm"] = "actor_arm.weight" in state
        meta["act_dim"] = state["actor_mean.weight"].shape[0] + (1 if meta["bernoulli_arm"] else 0)
        meta["priv_dim"] = state["critic_net.0.weight"].shape[1] - meta["obs_dim"]
        meta["aux_dim"] = state["actor_aux.3.weight"].shape[0] if "actor_aux.3.weight" in state else 0
        meta["use_value_norm"] = "val_debias" in state
        if "rnn_type" not in meta:
            gates = state["actor_rnn.weight_ih_l0"].shape[0] // meta["hidden"]
            meta["rnn_type"] = "gru" if gates == 3 else "lstm"
        meta.setdefault("squashed", True)
    else:
        meta["obs_dim"] = state["network.0.weight"].shape[1]
        meta["hidden"] = state["network.0.weight"].shape[0]
        meta["act_dim"] = state["actor_mean.weight"].shape[0]
        meta["priv_dim"] = state["critic_priv.0.weight"].shape[1] - meta["hidden"] if "critic_priv.0.weight" in state else 0
        meta["rnn_type"] = "lstm"
        meta["bernoulli_arm"] = False
        meta["squashed"] = bool(meta.get("squashed", False))
        meta["aux_dim"] = 0
        meta["use_value_norm"] = "val_debias" in state
    meta.setdefault("rules", "classic")
    return state, meta, ckpt


def read_meta(path):
    return _read(path, "cpu")[1]


def _agent_kwargs(meta):
    return dict(
        hidden=meta["hidden"],
        rnn_type=meta["rnn_type"],
        decoupled=meta["decoupled"],
        squashed=meta["squashed"],
        bernoulli_arm=meta["bernoulli_arm"],
        aux_dim=meta["aux_dim"],
        use_value_norm=meta["use_value_norm"],
    )


def load_checkpoint(path, agent, device, optimizer=None, critic_optimizer=None):
    """Load weights into ``agent`` and return the checkpoint's meta dict."""
    state, meta, ckpt = _read(path, device)
    have = (meta["obs_dim"], meta["act_dim"], meta["priv_dim"], meta["hidden"],
            meta["rnn_type"], meta["decoupled"], meta["squashed"], meta["bernoulli_arm"],
            meta["aux_dim"], meta["use_value_norm"])
    want = (agent.obs_dim, agent.act_dim, agent.priv_dim, agent.hidden,
            agent.rnn_type, agent.decoupled, agent.squashed, agent.bernoulli_arm,
            agent.aux_dim, agent.use_value_norm)
    if have != want:
        raise ValueError(
            f"{path} architecture {have} does not match this agent {want}. "
            "Pass matching flags or train a fresh run."
        )
    has_opt = optimizer is not None and isinstance(ckpt, dict) and "optimizer" in ckpt
    if has_opt:
        try:
            optimizer.load_state_dict(ckpt["optimizer"])
        except ValueError:
            # Resuming an older single-optimizer checkpoint into decoupled actor/critic optimizers
            has_opt = False
    if has_opt and critic_optimizer is not None:
        if isinstance(ckpt, dict) and "critic_optimizer" in ckpt:
            try:
                critic_optimizer.load_state_dict(ckpt["critic_optimizer"])
            except ValueError:
                has_opt = False
        else:
            has_opt = False
    meta["optimizer"] = has_opt
    agent.load_state_dict(state)
    return meta


def load_agent(path, device):
    """Build the exact Agent a checkpoint was saved from, load weights, and switch to eval()."""
    state, meta, _ = _read(path, device)
    agent = Agent(meta["obs_dim"], meta["act_dim"], meta["priv_dim"], **_agent_kwargs(meta)).to(device)
    agent.load_state_dict(state)
    agent.eval()
    meta["optimizer"] = False
    return agent, meta


def load_padded(path, agent, device):
    """Load a checkpoint with a narrower observation into ``agent`` (matching architecture):
    new first-layer input columns start at zero."""
    state, meta, _ = _read(path, device)
    old = meta["obs_dim"]
    if meta["act_dim"] != agent.act_dim or old > agent.obs_dim or meta["decoupled"] != agent.decoupled:
        raise ValueError(f"{path} cannot be padded into this agent (obs {old}->{agent.obs_dim}, "
                         f"decoupled {meta['decoupled']}->{agent.decoupled})")
    own = agent.state_dict()
    new = dict(own)
    first_key = "actor_net.0.weight" if agent.decoupled else "network.0.weight"
    for k, v in state.items():
        if k not in own:
            continue
        if k == first_key:
            v = torch.cat([v, v.new_zeros(v.shape[0], agent.obs_dim - old)], 1)
        if v.shape != own[k].shape:
            if k.startswith(("critic", "actor_aux")):
                continue   # fresh init for resized critic/aux heads
            raise ValueError(f"{path}: {k} has shape {tuple(v.shape)}, the agent's is {tuple(own[k].shape)}")
        new[k] = v
    agent.load_state_dict(new)
    meta["padded_from"] = old
    return meta


def gate_from_meta(meta):
    """Whether the checkpoint's policy was trained with the arm gate on."""
    return meta.get("rules") == "saw" and bool(meta.get("arm_gate", False))
