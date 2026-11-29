# auton_training: Nemesis hammer-saw sim (2026-11-12)

A copy of the current working code only: the saw-v9 sim, the trainer, the
yardstick, the web viewer and two checkpoints. Old generations, logs, audits
and backups stay in the parent folder.

## Layout

    config.py              every tunable number
    environment.py         base sim and env factory
    saw_env.py             hammer-saw rules (saw-v9)
    saw_field.py           opponent mix, per-fight scenario
    saw_gate.py            arm gate
    saw_walls.py           smooth solid walls
    opponent_library.py    scripted opponent drivers
    opponent_selfplay.py   self-play opponents (classic rules)
    agent.py               policy network, checkpoint loading
    deploy.py              the robot-side code: observation, arm gate, mixer and heading estimate from real sensors
    train_ppo.py           trainer
    eval/poc180.py         yardstick: share of 3-minute fights with a solid legal strike
    eval/deploy_check.py   the same fights flown by deploy.py instead of on the simulator's own observation
    web/                   viewer: serve.py, play.py (fight the policy), export_replays.py, static/
    battlebot_models/      arena map used by the classic rules
    ppo_models/            saw_v8a_traves_hold/SAW_upd375.pt (best vs Traves-like),
                           saw_v8a_body_priv/SAW_upd950.pt (best general)

## Use

This folder uses the repository's single environment (`../.venv`, built by
`../scripts/setup_env.sh`). Activate it once per terminal:

    source ../.venv/bin/activate && export PYTHONNOUSERSITE=1

    python eval/poc180.py ppo_models/saw_v8a_traves_hold/SAW_upd375.pt --lite
    python web/serve.py                           # then open http://127.0.0.1:8765  (or ../scripts/viewer.sh)
    DODGE_PLAY_CHECKPOINT=ppo_models/my_run python web/serve.py    # "Fight the policy" against that run

Everything runs on the GPU when there is one. `DODGE_DEVICE=cpu` forces the CPU, for running a tool beside a training job.

Train (saw-v11: decoupled asymmetric actor-critic with 70-dim privileged state,
running EMA value normalization, supervised actor-GRU auxiliary heads,
tanh-squashed drive + Bernoulli gated arm, analytical wall rays, BF16/TF32 +
fused Adam; about 4-6 GB VRAM at 16,384 envs x 128 steps):

    mkdir -p logs/v9
    # Optional fast pretrain stage (drills against unarmed targets):
    python train_ppo.py --rules saw --stage pretrain --name saw_v11_run1/SAW \
        --n-envs 16384 --n-steps 128 --minibatch-envs 512 --epochs 2 \
        --gate-rule body --gate-persist 4 --compile --save-every 25 \
        > logs/v9/pretrain_v11.log 2>&1 &

    # Combat (automatically seeds from saw_v11_run1/SAW_pretrain_latest.pt if present,
    # or starts cleanly from scratch):
    python train_ppo.py --rules saw --name saw_v11_run1/SAW \
        --n-envs 16384 --n-steps 128 --minibatch-envs 512 --epochs 2 \
        --target-kl 0.02 --lr 1e-4 --p-range 0.4 0.85 \
        --gate-rule body --gate-persist 4 --traves-share 1.0 \
        --weapon-shares 0.1 0.1 0.8 --swings-3min 10 --foul 0.05 \
        --compile --save-every 25 \
        > logs/v9/train_v11_run1.log 2>&1 &

    # Longer BPTT experiment (7.68 s per rollout, same 2M transitions/update):
    #   --n-envs 8192 --n-steps 256 --minibatch-envs 256

Checkpoints land in `ppo_models/my_run/`. The viewer listens on 127.0.0.1
only; to see it from another computer, forward the port over SSH:

    ssh -L 8765:127.0.0.1:8765 user@linux-machine

Both checkpoints were trained under the earlier saw-v8 rules; the saw-v9
runs are still training in the parent folder.
