# aegis_gym

[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Licence](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit)](https://github.com/pre-commit/pre-commit)
[![prek](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/j178/prek/master/docs/assets/badge-v0.json)](https://github.com/j178/prek)

<div align="center">
The collection of <a href="https://github.com/leggedrobotics/rsl_rl">RSL-RL</a> reinforcement learning environments for the <a href="https://github.com/AGH-CEAI/pprai2026_drl_robotic_station">Aegis UR5e station</a>.<br>
Featuring real-time control of the physical robot via a <a href="https://github.com/AGH-CEAI/aegis_ros/tree/humble-devel/aegis_grpc">gRPC&lt;-&gt;ROS 2 bridge</a> and <a href="https://genesis-world.readthedocs.io/">Genesis World</a> simulator scenes.
</div>

<p align="center">
<img src="./docs/4096_units_are_ready.png" alt="Static image of 4096 parallel instances of the Aegis station in the Genesis simulator." width="768"/><br>
<i>"4096 units are ready, with a million more well on the way." ~ Lab staff</i>
</p>

> [!IMPORTANT]
> This repository is tightly coupled with the [`aegis_ros`](https://github.com/AGH-CEAI/aegis_ros) project for sim-to-real experiments.

> [!CAUTION]
> The scripts for training and evaluation ([`train.py`](./train.py), [`eval.py`](./eval.py), [`hpo.py`](./hpo.py)), as well as the entire collection of [runners](./aegis_gym/runners/) code, will be migrated to new repositories. Until the migration is complete, this repository depends on tight integration with a self-hosted [ClearML](https://clear.ml/) server!


---
## Environments catalogue

|                                                                                                 |                                                                                               |                 |
| ----------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------- | --------------- |
| [**Reacher**](./aegis_gym/envs/reacher_env.py)                                                  | [**T-Pusher**](./aegis_gym/envs/push_t_env.py)                                                | [**Peg-in-Hole**](./aegis_gym/envs/peg_in_hole_env.py) |                                              | [**Peg-in-Hole**](./aegis_gym/envs/peg_in_hole_env.py) |
| <a href="./aegis_gym/envs/reacher_env.py"><img src="./docs/aegis_reacher.png" height="128"></a> | <a href="./aegis_gym/envs/push_t_env.py"><img src="./docs/aegis_push_t.png" height="128"></a> | W.I.P.          |


---

## Containers
Check the corresponding [README.md](./container/README.md).

---

## Run

> [!TIP]
> Use the `-h` flag for `train.py` and `eval.py` scripts to print extensive information regarding all launch arguments.


### Build & install
```bash
uv build
pip3 install ./dist/aegis_gym-*.whl
# Combined command:
uv build && pip3 uninstall aegis_gym -y && pip3 install "./dist/aegis_gym-0.0.1-py3-none-any.whl[sim-genesis]"
```

### Train
```bash
# Add flag `--control=ros` for real robot control (needs the ROS stack in other container)
python3 train.py -a=rl --num-envs=5 --max-iterations=10 -e REACHER_TRAIN
python3 train.py -a=bc --num-envs=2 --max-iterations=50 --load-rl-task=<CLEARML_TASK_ID> -e REACHER_TRAIN
# Select the environment by its short name with `--env` (e.g. `reacher`, `push_t`, `peg_in_hole`)
python3 train.py -a=rl --env=push_t --num-envs=5 --max-iterations=10 -e PUSH_T_TRAIN
```

#### Resume training
Add the `--resume` flag to continue the RL or BC training from a checkpoint (model, optimizer state and iteration counter are restored). The `--max-iterations` value is the number of **additional** iterations.
```bash
# From the latest checkpoint of a ClearML task (or a specific model with `--load-rl-model-id`)
python3 train.py -a=rl --env=push_t --num-envs=5 --max-iterations=10 -e PUSH_T_TRAIN --resume --load-rl-task-id=<CLEARML_TASK_ID>
# From the latest local `model_<N>.pt` of the experiment with the same `-e` name
python3 train.py -a=rl --env=push_t --num-envs=5 --max-iterations=10 -e PUSH_T_TRAIN --resume
# BC: the student checkpoint comes from `--load-bc-task-id`/`--load-bc-model-id` (or the local `checkpoint_<N>.pt`),
# the RL teacher is still given by `--load-rl-task-id`
python3 train.py -a=bc --num-envs=2 --max-iterations=50 -e REACHER_TRAIN --resume --load-rl-task-id=<RL_TASK_ID> --load-bc-task-id=<BC_TASK_ID>
```

> [!NOTE]
> The environment configuration is taken from the current launch arguments, not from the checkpoint. Keep the same `--env` and `--env-dict` as in the resumed run.

> [!WARNING]
> The local resume reads the checkpoints from `local_log_dir` of the logger config, which defaults to `/tmp/aegis_gym_logs_<user>/<exp_name>_<rl|bc>`. The `/tmp` content is removed when the `aegis_gym_run` container exits (`podman run --rm`) and usually on a host reboot (also for the toolbx container, which shares the host's `/tmp`). Use `--load-*-task-id`/`--load-*-model-id` for a resume that doesn't depend on the local files, or set `local_log_dir` to a persistent directory.

### Evaluation
```bash
# Add flag `--control=ros` for real robot control (needs the ROS stack in other container)
python3 eval.py -a=rl --num-envs=1 --load-rl-task=<CLEARML_TASK_ID> -e EVAL_REACHER
python3 eval.py -a=bc --num-envs=10 --load-bc-task=<CLEARML_TASK_ID> -e EVAL_REACHER
python3 eval.py -a=rl --env=push_t --num-envs=1 --load-rl-task-id=<CLEARML_TASK_ID> -e EVAL_PUSH_T
```

### Policy preview video
`train.py` and `eval.py` (simulation, RL and BC) record the policy acting from the project-wide fixed initial states
`POLICY_PREVIEW_SEEDS` (`aegis_gym/config/types/logger.py`). It is disabled by default: enable it with
`enable_policy_preview: True` in the logger config, or with the `--record` launch arg (`--record`/`--no-record` always
override the config file). The 10 episodes run in the
first environments and are rendered as one grid video (WebM), reported to the ClearML task under
**Debug Samples → policy_preview**, together with its `success_rate`, `mean_return` and `mean_episode_length_s` scalars:

* series `preview`: an overview camera of each seed's scene (runs without visual observations),
* series `camera_inputs`: the cameras as the network gets them (runs with visual observations, without augmentation).

* Training records the preview at its end; set `policy_preview_interval` (logger config) to record it also every N iterations
  (the training is then run in chunks, all the envs are reset after every preview). Each preview has the checkpoint of
  its policy, `model_<iteration>.pt` (saved besides the regular `save_interval` ones), and the episodes interrupted by
  the preview are left out of the `Train/mean_reward` and `Train/mean_episode_length`.
* The videos are also saved in `<local_log_dir>/policy_preview/`.
* On a machine without a display, run with `PYOPENGL_PLATFORM=egl PYGLET_HEADLESS=1` (see [container/README.md](./container/README.md)).

---
## Interaction with ClearML

Check out the [clearml_utils repo](https://github.com/AGH-CEAI/clearml_utils).

---
## Development notes

### Varia

* This project uses the [uv](https://docs.astral.sh/uv/) package manager.
* All poses consist of position `x,y,z` and orientation in quaterion form `qx,qy,qz,qw`, i.e.: `pose=[x,y,z,qx,qy,qz,qw]` (This is the Genesis notation, **it differs from ROS 2**).
* For simplicity, the project uses Pytorch tensors instead of numpy ones.

### Automatic tests

To run automatic tests type in the main repo directory:
```bash
uv run --extra test pytest -v .
```

### pre-commit / prek

This project uses various tools for aiding the quality of the source code. Currently most of them are executed by the `pre-commit`. As a faster alternative it is suggested to use `prek`. Please make sure to enable its hooks:

```bash
# In case of pre-commit
pre-commit install
# In case of prek
prek install
```

---
## License
This repository is licensed under the Apache 2.0, see LICENSE for details.
