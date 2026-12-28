# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Push-T: the tee has to stay at the goal to be a success (`success_hold_s`, default 0: reaching it is enough), with the rewards `goal_hold` (the held share of that time, lost when the tee leaves) and `goal_action_l2` (a negative scale brakes the robot at the goal), both off by default, and the episode metric `goal_reached_rate`.
- The student's cameras (`bc.policy.cameras`, e.g. `["cam_scene"]`; empty: all of the env).
- The BC training's console log shows the progress, the elapsed time, the time left (ETA, from the last 100 whole iterations, with the evaluations and previews) and when it ends, and the student's statistics: the losses in use, the episode length, the errors against the teacher and of the tee's pose, the best model, the GPU memory.
- Goal estimator for the randomized goals (`aegis_gym/runners/goal_estimator.py`): a network reads the goal's planar pose with its uncertainty from the scene camera and a latch (a Kalman filter of a constant state) fuses the estimates over the episode, standing in for the privileged `goal_pose` input of a BC student. Trained by `scripts/goal_estimator/train.py` (ClearML artifact `goal_estimator`), evaluated with `eval.py --evaluate-checkpoints --eval-goal-estimator <task id>` (`policy_eval_final_*_goal_estimated`).
- `dr.goal_pose_error`: the BC student's `goal_pose` input off by a constant within the episode (`position_std`, `yaw_std_deg`), as a goal estimated from the camera; the teacher, the reward and the seeded evaluation episodes keep the true goal.
- Image augmentation closer to the real station (`dr.image_aug`, off by default): `energy_chain`, the black energy chain along the arm as a swinging curve between two robot links, and `glare`, uneven light constant over the episode (grooves and streaks of the aluminium background, soft bright and dark patches).
- Goal estimator with a residual network (`--architecture residual`, the default of the training script): about half the error of the plain one on the same images; the targets are centred on the training set's mean.
- Latent predictor of the BC student (`bc.policy.latent_predictor`, off by default): a small recurrent world model that predicts the features of the clean (not augmented) image from the history of the student's features and its last executed actions (`action_history`, default 3); the action head acts on the prediction. Its loss (`world_model_clean_latent`) leaves the student's encoders alone; resumed from a finished student's checkpoint it starts as that student.
- The BC resume from a memoryless student's checkpoint into the same student with a residual memory (`bc.policy.memory`: e.g. `gru` with `residual: true`): the heads' weights for the memory start at zero, so the student acts as before until the training uses the memory.
- Fine-tuning of the goal estimator on frames recorded on the robot (`scripts/goal_estimator/finetune_real.py`): the red marker is removed from the image and drawn at random known goals behind the arm and the tee, so no labels are needed; the latched error on held-out recordings is reported before and after.
- [PR-198](https://github.com/AGH-CEAI/aegis_gym/pull/198) - Configurable simulated admittance parameters in `robot.yaml` / `RobotCfg` (`admittance_mass`, `admittance_stiffness`, `admittance_damping_ratio`, `admittance_filter_coefficient`, `admittance_tracking_lag_s`, `admittance_humble_spring`, `admittance_substeps`) and per-env admittance compliance & tracking-lag domain randomization (`dr.admittance`).
- [PR-198](https://github.com/AGH-CEAI/aegis_gym/pull/198) - Dynamic F/T sensor disturbance domain randomization (`dr.ft_sensor_dynamics`: viscous drag, position-dependent cable stiffness, correlated motion noise) and per-env dynamic object friction & mass randomization (`dr.object_physics`, e.g. Push-T tee).
- [PR-197](https://github.com/AGH-CEAI/aegis_gym/pull/197) - Optional cosine learning-rate decay with positive floor in `BehaviorCloningRunner` (`bc.lr_schedule: constant | cosine`, `bc.min_learning_rate`).
- [PR-197](https://github.com/AGH-CEAI/aegis_gym/pull/197) - Optional exponential moving average (EMA) of BC student weights with warmup and `BatchNorm` buffer synchronization (`bc.ema_decay`), storing EMA weights in `model_state_dict` and raw training weights in `raw_model_state_dict` for resuming.
- [PR-194](https://github.com/AGH-CEAI/aegis_gym/pull/194) - The latent pose decoder in the goal's frame (`bc.policy.latent_pose_frame: goal`, default `world`): the target is the tee relative to the episode's goal (for the randomized goals); the experience buffer stores the goals' x, y, yaw, the training and the policy evaluation measure the errors in the same frame.
- [PR-190](https://github.com/AGH-CEAI/aegis_gym/pull/190) - BC students with a memory (`bc.policy.memory`: `frame_stack`, `gru`, `lstm`, `attention_window`, `hopfield`, optionally `residual`; `identity` is the memoryless student trained on the same chunks, their control; the default `none` keeps the memoryless student and needs no extra package): the memory of the private [`enc_mem_dec`](https://github.com/AGH-CEAI/enc_mem_dec/) package sits between the fused image features (+ `state_obs`) and the action head. The experience buffer stores the episode starts and gives chunks in time order (`sequence_length` steps after a `burn_in` without gradients); the memory state is carried through the rollouts, the preview and the policy evaluation, reset at the first step of each episode.
- [PR-190](https://github.com/AGH-CEAI/aegis_gym/pull/190) - The Push-T's `contact_force` state term of the BC student (`bc.policy.state_obs`): the tared F/T force in the world XY times the env's `force_obs_scale`, as the env's `observe_force` observation; deployable through the gRPC bridge.
- [PR-190](https://github.com/AGH-CEAI/aegis_gym/pull/190) - Optional latent pose decoder of the BC student (`bc.policy.latent_pose_loss_weight`, 0 = off): the tee's planar pose (x, y in dm, sin / cos yaw) from the action head's input, with the `Loss/latent_pose` and `BC/latent_pose_*_err_*` metrics; the policy evaluation records its episode mean errors (`latent_pose_err_cm`, `latent_pose_yaw_err_deg`).
- [PR-190](https://github.com/AGH-CEAI/aegis_gym/pull/190) - Multimodal fusion of the BC student (`bc.policy.multimodal.fusion`: `concat`, `poe`, `gpoe`; the default `none` keeps the vision encoder + fusion + concatenated `state_obs`): an encoder per camera (its `vision_encoder` CNN, pooled) and per `state_obs` entry, then their features concatenated, or Gaussian experts fused by their product or the generalized product (Bartyzel, RA-L 2024), from the private `enc_mem_dec` package; the memory, if any, follows it. The student acts on the joint's mean and trains on a sample; the experts' KL to N(0, I) enters the loss with `kl_weight` (`Loss/expert_kl`, `BC/expert_kl`, the modalities' shares of the joint and gpoe gate weights `BC/fusion_*`).
- [PR-190](https://github.com/AGH-CEAI/aegis_gym/pull/190) - The tee's visible share in a camera image (`aegis_gym/envs/utils/push_t_visibility.py`): points on the tee's top face projected into the camera and read back from its segmentation, and the steps since the tee was last visible, for the analysis of the memory students (the tee pose estimate vs the time it was hidden).
- [PR-189](https://github.com/AGH-CEAI/aegis_gym/pull/189) - Extended policy evaluation (`PolicyEvaluator`, simulation only): the BC student alone on fixed seeded initial states (`reset_seeded()`), in the nominal domain or with the configured domain randomization (scene and image augmentation) drawn reproducibly from `policy_eval_dr_seed`. During the training every `policy_eval_interval` iterations on `policy_eval_episodes` seeds, selecting `checkpoint_best` by its success rate (instead of the preview); after it, the best and the last model on `policy_eval_final_episodes` held-out seeds. Reports the success rate with its Wilson 95 % CI, the time-out and env flag rates (e.g. `tee_off_table`) and the mean episode metrics to ClearML (`policy_eval*`, the final ones also as single values), with the per-episode results as a CSV artifact for paired comparisons.
- [PR-189](https://github.com/AGH-CEAI/aegis_gym/pull/189) - Added the `--evaluate-checkpoints` launch arg of `eval.py` (with `--eval-episodes` and `--eval-dr-seed`): evaluates the best (`model_best`) and the last checkpoint of a ClearML training task that isn't published (`--load-rl-task-id`, or `--load-bc-task-id` with `-a bc`) on the held-out seeds, reported to that task as `policy_eval_final_best` / `_last`.
- [PR-191](https://github.com/AGH-CEAI/aegis_gym/pull/191) - The BC student's non-image inputs (`state_obs`) are the environment's named state terms (`BaseEnv.get_state_obs()`, extended per env) instead of the runner reading the env internals: the generic `tcp_pose` and `teacher_obs`, and the Push-T `reference_offset`, `tee_pose` and `goal_pose` (x, y, sin / cos yaw in the world frame). `state_obs: []` trains an image-only student.
- [PR-192](https://github.com/AGH-CEAI/aegis_gym/pull/192) - Changed RGB images in torch from float32 type to unit32 and added buffer allocation test to ensure enough VRAM for the whole training.
- [PR-185](https://github.com/AGH-CEAI/aegis_gym/pull/185) - Initial implementation of admittance control (sim & real).
- [PR-188](https://github.com/AGH-CEAI/aegis_gym/pull/188) - Added script for playing open loop replay from pre-recorded trajectory.

### Changed

- [PR-198](https://github.com/AGH-CEAI/aegis_gym/pull/198) -Sub-stepped coupled admittance + physics loop (`admittance_substeps: 2` by default, configurable divisor of `sim_substeps`) with substep contact aggregation (`get_contacts_with`), step-averaged F/T wrench, combined `_velocity_ik_pair()` Jacobian factorization, and clean velocity-lag tracking model (`admittance_humble_spring: False`, `admittance_tracking_lag_s: 0.055`, calibrated to ~43.9 ms on real UR5e trajectories).
- [PR-198](https://github.com/AGH-CEAI/aegis_gym/pull/198) -`_inertial_wrench_world()` scales downstream link inertia to the calibrated `ft_payload_mass` (`1.3591 kg`) and uses `_physics_step_dt` (invariant to `admittance_substeps`).

### Deprecated
### Removed
### Fixed

- The first camera image after `reset()` and `reset_seeded()` showed the previous episode (Genesis renders once per simulation step): the cameras are rendered anew.
- The simulated admittance moves like the real robot (`robot.admittance_arm_chain`): the spring is closed over the arm's response and has the controller's `joint_damping`, fitted to 67 recorded episodes. Replaying the recorded actions the TCP stays within 0.5 mm RMS (was 5.2 mm: the robot overshoots, the tracking lag model damped the motion). A config stored before keeps the old model.
- The simulated scene camera matches the real one (`env.scene_camera`: pose and field of view fitted to a photo of the arm): it was 27 px off on average in the 704 x 704 image, the objects on the table by ~25 mm. `null`, or a config stored before, keeps the nominal URDF camera.
- The simulated table is 0.90 m wide as the real one (was 0.84 m); it also moves the table edges of `tee_off_table`.
- [PR-198](https://github.com/AGH-CEAI/aegis_gym/pull/198) -`GenesisManipulator._tare_envs()` now records per-env gravity-at-bias via `BaseManipulator.note_ft_bias_pose(mask=...)`, fixing a `-13.33 N` false gravity offset in `get_ft_wrench_compensated()` after admittance activation.
- [PR-198](https://github.com/AGH-CEAI/aegis_gym/pull/198) -Fixed in-place mutation of `RobotCfg.default_arm_dof` during `GenesisManipulator._setup_config()`.
- [PR-190](https://github.com/AGH-CEAI/aegis_gym/pull/190) - `eval.py` runs a BC student through `make_visual_bc_policy()` (its configured `state_obs`, was the TCP pose only, and a memory's state), without the autograd graph, and the loaded BC student is in the eval mode (the BatchNorm running statistics, was the acting batch's).

### Security

## [v202610271553]

### Added

- [PR-171](https://github.com/AGH-CEAI/aegis_gym/pull/171) - F/T sensor calibration: measured payload in `robot.yaml`, taring, gravity-compensated reading (also in PlotJuggler), `ctrl_go_to_joints()` and the `scripts/ft_sensor/calibration.py` script for the simulation and the real robot.
- [PR-179](https://github.com/AGH-CEAI/aegis_gym/pull/179) - The `reacher.yaml` and `push_t.yaml` presets enable the robot domain randomization explicitly.
- [PR-178](https://github.com/AGH-CEAI/aegis_gym/pull/178) - Added dummy `RosGrpcMesh` and `RosGrpcURDF` objects implementation.
- [PR-170](https://github.com/AGH-CEAI/aegis_gym/pull/170) - F/T sensor domain randomization in Genesis: measurement noise and a residual bias resampled per episode, with the `scripts/ft_sensor/dr_test.py` check.
- [PR-169](https://github.com/AGH-CEAI/aegis_gym/pull/169) - Simulated F/T sensor (contact forces + weight of the links past the sensor) and joint efforts in Genesis, both logged to PlotJuggler, with the `scripts/ft_sensor/touch_test.py` sanity check.
- [PR-167](https://github.com/AGH-CEAI/aegis_gym/pull/167) - Added `ctrl_reset_to_pose()` to the `BaseManipulator` for placing the TCP at a given pose during the episode reset.
- [PR-167](https://github.com/AGH-CEAI/aegis_gym/pull/167) - The Push-T episode terminates when the T-block leaves the table top.
- [PR-167](https://github.com/AGH-CEAI/aegis_gym/pull/167) - The Push-T episode terminates on success (`terminate_on_success`), with a one-off `success_bonus`.
- [PR-167](https://github.com/AGH-CEAI/aegis_gym/pull/167) - Added the `aegis_gym/config/presets/push_t.yaml` PPO configuration for the Push-T task (more samples per update, `gamma=0.995`, observations normalization, larger networks).
- [PR-167](https://github.com/AGH-CEAI/aegis_gym/pull/167) - The Push-T logs the `success_rate` and `tee_off_table_rate` of the finished episodes.
- [PR-167](https://github.com/AGH-CEAI/aegis_gym/pull/167) - Added the `--preview-checkpoints` launch arg of `eval.py`: records the policy preview of every `model_<N>` checkpoint of the ClearML training task (`--load-rl-task-id`, or `--load-bc-task-id` with `-a bc`) and reports it with its `policy_preview/*` scalars to that task's Debug Samples, at the iterations the training would have reported them (RL: `N`, BC: `N - 1`). It fills in the previews of a completed (not published) training run without them.
- [PR-167](https://github.com/AGH-CEAI/aegis_gym/pull/167) - The ClearML checkpoints loaded by the BC teacher (`rl_teacher`), the evaluation (`<rl|bc>_policy`) and the resume (`<rl|bc>_resumed_checkpoint`) are connected as the named input models of the task.
- [PR-167](https://github.com/AGH-CEAI/aegis_gym/pull/167) - The BC task is linked to the ClearML task of its RL teacher (`--load-rl-task-id`, or the task of `--load-rl-model-id`).
- [PR-167](https://github.com/AGH-CEAI/aegis_gym/pull/167) - Added the optional per episode Push-T goal randomization (`goal_randomization`, disabled by default) and the TCP workspace limits (`tcp_workspace_x/y`) with a validation of the goal and the spawn box against them.
- [PR-167](https://github.com/AGH-CEAI/aegis_gym/pull/167) - Added the BC metrics: the student vs teacher statistics (`BC/*`: on-policy action error, action norm ratio, teacher saturation and intervention rate, pose head errors in cm/deg) and the envs' `Episode/*` metrics as in the RL.
- [PR-167](https://github.com/AGH-CEAI/aegis_gym/pull/167) - The BC records the policy preview every `policy_preview_interval` iterations and selects `checkpoint_best` by its success rate (then the mean return), instead of the mean reward.
- [PR-167](https://github.com/AGH-CEAI/aegis_gym/pull/167) - The launch args ignored under the ClearML agent (its connected config is read-only) are reported with a warning.
- [PR-164](https://github.com/AGH-CEAI/aegis_gym/pull/164) - Added the policy preview (`train.py` and `eval.py`, simulation only, disabled by default, enabled with `enable_policy_preview` in the logger config, overridden by the `--record`/`--no-record` launch arg): a grid video of the policy acting from the fixed `POLICY_PREVIEW_SEEDS` initial states, reported to the ClearML Debug Samples at the end of the training, and every `policy_preview_interval` iterations if set (each with the `model_<iteration>.pt` checkpoint of its policy; the episodes interrupted by the preview are left out of the training statistics). Runs with the visual observations record the network's camera inputs instead of the overview camera.
- [PR-164](https://github.com/AGH-CEAI/aegis_gym/pull/164) - Added the seeded reset (`BaseEnv.reset_seeded()`) for reproducible initial states, implemented by the Push-T and Reacher. The seeded values, a counter-based hash computed on the env device and bit-identical on the CPU and the GPU.
- [PR-164](https://github.com/AGH-CEAI/aegis_gym/pull/164) - Added `BaseEnv.nominal_domain()` context, suspending the domain randomization (which applies to all the envs at once) and restoring the calibrated scene parameters, used by the policy preview.
- [PR-164](https://github.com/AGH-CEAI/aegis_gym/pull/164) - Added `ctrl_reset_to_pose()` to the `BaseManipulator` for placing the TCP at a given pose during the episode reset.
- [PR-164](https://github.com/AGH-CEAI/aegis_gym/pull/164) - Added `BaseEnv.nominal_domain()` context, suspending the domain randomization (which applies to all the envs at once) and restoring the calibrated scene parameters (the max speed, the PD gains and the cameras extrinsics), used by the policy preview.
- [PR-158](https://github.com/AGH-CEAI/aegis_gym/pull/158) - Added `--resume` launch arg for continuing the RL or BC training from a checkpoint (ClearML task/model or local log dir). Resumed runs are noted in the ClearML task description and tagged `resumed` and `resumed_from:<task|model>/<ID>` (or `resumed_from:local`).
- [PR-158](https://github.com/AGH-CEAI/aegis_gym/pull/158) - [Issue-120](https://github.com/AGH-CEAI/aegis_gym/issues/120) - The evaluation loads the `env`, `rl`, `bc` and `robot` config from the ClearML task of the evaluated policy (`--load-rl/bc-task-id`, or the task of `--load-rl/bc-model-id`), so the policy is built and evaluated as it was trained. The config file and launch args still apply on top, `num_envs`, `max_steps` and the visualization flags are kept from the current run, and `--enforce-current-config` disables it.
- [PR-158](https://github.com/AGH-CEAI/aegis_gym/pull/158) - [Issue-120](https://github.com/AGH-CEAI/aegis_gym/issues/120) - The BC training loads the `env`, `rl` and `robot` config from the ClearML task of the RL teacher (`--load-rl-task-id` or the task of `--load-rl-model-id`), keeping the current `bc` config.
- [PR-154](https://github.com/AGH-CEAI/aegis_gym/pull/154) - Added validation of the `env_specific_dict` keys against the selected environment defaults, with an `--ignore-env-dict-validation` launch arg to skip it.
- [PR-154](https://github.com/AGH-CEAI/aegis_gym/pull/154) - Added `--env-dict` launch arg for injection of custom environment specific configuration.
- [PR-148](https://github.com/AGH-CEAI/aegis_gym/pull/148) - Added the Push-T task.
- [PR-148](https://github.com/AGH-CEAI/aegis_gym/pull/148) - Added a `--env` flag and an environment registry to select between the environments by name.
- [PR-148](https://github.com/AGH-CEAI/aegis_gym/pull/148) - Added `MESH` and `URDF` object types to the scene abstraction.
- [PR-137](https://github.com/AGH-CEAI/aegis_gym/pull/137) - AegisGrasp cleanup p.6: Introdcued `BaseObjectsFactory` with custom implementations for `RosGrpcObjectsFactory` and `GenesisFactory`.
- [PR-138](https://github.com/AGH-CEAI/aegis_gym/pull/138) - Added the scripts to autobuild the development toolbox.
- [PR-136](https://github.com/AGH-CEAI/aegis_gym/pull/136) - AegisGrasp cleanup p.5: introduced `BasePolicyRunner` abstraction for wrapping rsl_rl's `OnPolicyRunner` and the `BehaviorCloningRunner`.
- [PR-133](https://github.com/AGH-CEAI/aegis_gym/pull/133) - Introducing observation cache in the `BaseEnv`class, which allows to query the same observation multiple times without re-calculating the observation.
- [PR-133](https://github.com/AGH-CEAI/aegis_gym/pull/133) - Added `Modality` enum for indicating all available and default modalities in `BaseEnv` specializations.
- [PR-133](https://github.com/AGH-CEAI/aegis_gym/pull/133) - Added `RandomizationTypes` enum for flagging `BaseScene` specialization available domain randomization capabilities.
- [PR-133](https://github.com/AGH-CEAI/aegis_gym/pull/133) - AegisGrasp cleanup p.4: Added `BaseEnvWrapper` with an implementation for visual observations `VisualAugEnvWrapper` and for debugging preview & recording `ObsPreviewEnvWrapper`.
- [PR-132](https://github.com/AGH-CEAI/aegis_gym/pull/132) - AegisGrasp cleanup p.3: Added `CamerasSetup` enum in the config.
- [PR-123](https://github.com/AGH-CEAI/aegis_gym/pull/123) - AegisGrasp cleanup p.2: Added `BaseEnv`, `BaseManipulator` and `BaseScene` abstractions for use in AegisGrasp.

### Changed

- [PR-180](https://github.com/AGH-CEAI/aegis_gym/pull/180) - The reinforcement learning library is upgraded to the upstream `rsl-rl-lib` 5.5.1, replacing the internal fork 3.3.2. Logging to the experiment tracker, gradient detaching, last layer reset and best checkpoint tracking moved into this repository.
- [PR-180](https://github.com/AGH-CEAI/aegis_gym/pull/180) - The reinforcement learning config splits the former policy section into separate actor and critic sections, and renames the actor observation set. Existing configs have to be updated.
- [PR-180](https://github.com/AGH-CEAI/aegis_gym/pull/180) - Models saved by earlier runs no longer load, since the library changed the saved format.
- [PR-180](https://github.com/AGH-CEAI/aegis_gym/pull/180) - The behavior cloning best checkpoint file is renamed to match its uploaded artifact.
- [PR-181](https://github.com/AGH-CEAI/aegis_gym/pull/181) - Renamed the `robot` config entries `fts_payload_mass` and `fts_payload_com` to `ft_payload_mass` and `ft_payload_com`. Also `_FTS_OUTPUT_YAW_DEG`, `_fts_output_offset`, `_fts_link` into `_FT_OUTPUT_YAW_DEG`, `_ft_output_offset`, `_ft_link`.
- [PR-167](https://github.com/AGH-CEAI/aegis_gym/pull/167) - The `Episode/*` metrics (RL and BC) are of the episodes reset on each step only: `BaseEnv.step()` clears the `extras["episode"]` of the earlier resets, which the envs kept until their next reset and the rsl_rl logger counted again on every step without a reset (repeating the last reset's metrics, also into the next iteration).
- [PR-167](https://github.com/AGH-CEAI/aegis_gym/pull/167) - The Push-T task uses planar XY TCP velocity actions (`num_actions=2`), with the TCP held above the table at `tcp_height_ratio` of the T-block height, in a fixed downward orientation and within the `tcp_workspace_x/y` limits.
- [PR-167](https://github.com/AGH-CEAI/aegis_gym/pull/167) - The Genesis manipulator tracks the velocity action with a stiff joint position-velocity PD (like the real servo), instead of the pure velocity control, so contacts don't deflect the TCP.
- [PR-167](https://github.com/AGH-CEAI/aegis_gym/pull/167) - The Push-T task pushes the T-block with a closed gripper.
- [PR-167](https://github.com/AGH-CEAI/aegis_gym/pull/167) - The Push-T `rotation_alignment` and `position_alignment` rewards are replaced by a single pose distance of the T-block to the goal (RMS distance of the corresponding footprint points, combining the centroid and yaw errors in meters), used by the `pose_progress` (decrease of the distance, default) and `pose_alignment` (squashed distance, disabled by default) rewards.
- [PR-167](https://github.com/AGH-CEAI/aegis_gym/pull/167) - The `episode_length_s` defaults to the selected environment's `DEFAULT_EPISODE_LENGTH_S` (reacher: 5 s, push_t: 30 s) unless given in the config or with `--episode-length-s`.
- [PR-167](https://github.com/AGH-CEAI/aegis_gym/pull/167) - The Push-T observation (10 dims): the TCP XY position, the TCP-to-tee and tee-to-goal footprint centroid differences, the tee-to-goal yaw and the tee yaw (sin/cos), instead of the 3D positions and quaternions.
- [PR-164](https://github.com/AGH-CEAI/aegis_gym/pull/164) - The config file given with `-c` is now deep merged with the defaults, so it may hold only the overridden entries (previously each of its sections replaced the default section as a whole).
- [PR-164](https://github.com/AGH-CEAI/aegis_gym/pull/164) - The Push-T rewards and `extras["success"]` are computed before the reset of the terminated environments (as for the Reacher in PR-165).
- [PR-156](https://github.com/AGH-CEAI/aegis_gym/pull/156) - Moved the PlotJuggler UDP Server to `BaseScene`, so both the real and the Genesis scenes can log to it.
- [PR-165](https://github.com/AGH-CEAI/aegis_gym/pull/165) - The Reacher rewards are computed before the reset of the terminated environments, so the terminal step is no longer rewarded with the state after the reset, and the logged `Episode/rew_*` sums cover exactly their episode.
- [PR-163](https://github.com/AGH-CEAI/aegis_gym/pull/163) - Updated URDF datasets IDs to v3 (inertias fixes & LED lighting supports).
- [PR-157](https://github.com/AGH-CEAI/aegis_gym/pull/157) - Bumped `genesis-world` to `>=1.4.1,<1.5.0` and adapted the simulator options to the new API.
- [PR-154](https://github.com/AGH-CEAI/aegis_gym/pull/154) - Moved env specific config to a dict.
- [PR-155](https://github.com/AGH-CEAI/aegis_gym/pull/155) - Restructured `container/` to the `aegis_docker` architecture: a two-tier base image, a production image and a development toolbx image, installed as the `aegis_gym_build_image`, `aegis_gym_run`, `aegis_gym_toolbx` and `aegis_gym_clean` commands via `container/install_links.sh`. See [container/CHANGELOG.md](container/CHANGELOG.md).
- [PR-148](https://github.com/AGH-CEAI/aegis_gym/pull/148) - Grouped environment config fields into shared and task-specific sections for clarity.
- [PR-153](https://github.com/AGH-CEAI/aegis_gym/pull/153) - Moved Reacher's hardcoded spawn box ranges into config fields.
- [PR-147](https://github.com/AGH-CEAI/aegis_gym/pull/147) - Replace print statements with logging. Divide aux section ingo sub-packages (e.g. logging)
- [PR-145](https://github.com/AGH-CEAI/aegis_gym/pull/145) - AegisGrasp cleanup p.7: Moved files out from the `rsl` folder. Reforatted codebase according to the ruff v0.16.0. Updated main README.md.
- [PR-144](https://github.com/AGH-CEAI/aegis_gym/pull/144) - Using new strenum literals from `aegis_grpc` client.
- [PR-137](https://github.com/AGH-CEAI/aegis_gym/pull/137) - AegisGrasp cleanup p.6: `GraspEnv` was reworked into `ReacherEnv` using all previous abstractions.
- [PR-136](https://github.com/AGH-CEAI/aegis_gym/pull/136) - AegisGrasp cleanup p.5: Sliced `BehaviorCloning` into smaller files.
- [PR-133](https://github.com/AGH-CEAI/aegis_gym/pull/133) - AegisGrasp cleanup p.4: Moved all debug preview code from the `grasp_env.py` into a new env-wrapper: `ObsPreviewEnvWrapper`.
- [PR-133](https://github.com/AGH-CEAI/aegis_gym/pull/133) - AegisGrasp cleanup p.4: Moved all visual augumentation from the domain randomization (PR #116) from the `grasp_env.py` into a new env-wrapper: `VisualAugEnvWrapper`.
- [PR-133](https://github.com/AGH-CEAI/aegis_gym/pull/133) - AegisGrasp cleanup p.4: Totally makeover of the `get_observations()` and `get_observations_vis()` API into `get_modality_observations()`, `_build_agent_observations()` and `_format_rslrl_observations()`.
- [PR-132](https://github.com/AGH-CEAI/aegis_gym/pull/132) - AegisGrasp cleanup p.3: Extracted objects into `BaseObject` interface.
- [PR-129](https://github.com/AGH-CEAI/aegis_gym/pull/129) - AegisGrasp cleanup p.2: Config total makeover into `ConfigManager` and `LaunchArgs` classes. Added strcit config creation control (via frozen dataclasses).
- [PR-123](https://github.com/AGH-CEAI/aegis_gym/pull/123) - AegisGrasp cleanup p.1: Created `BaseEnv` interface and loosely used it for both of the grasp env implementations.
- [PR-123](https://github.com/AGH-CEAI/aegis_gym/pull/123) - AegisGrasp cleanup p.1: Refactored `Manipulator` interfaces into `BaseManipulator` abstraction and its `RosGrpcManipulator` and `GenesisManipualtor` implementations.


### Deprecated

- [PR-137](https://github.com/AGH-CEAI/aegis_gym/pull/137) - AegisGrasp cleanup p.6: removed the BC checkpoints sweep feature.

### Removed

- [PR-180](https://github.com/AGH-CEAI/aegis_gym/pull/180) - The container build no longer fetches the library from source, it comes from the dependency lock like every other package.
- [PR-158](https://github.com/AGH-CEAI/aegis_gym/pull/158) - Removed the non-functional ClearML config lookup (`load_cfg_from_clearml`) from `load_rl_policy()` and `load_bc_policy()`, replaced by the `ConfigManager` loading the config of the source ClearML task.
- [PR-146](https://github.com/AGH-CEAI/aegis_gym/pull/146) - Moved `utils` ClearML scripts to [clearml_utils](https://github.com/AGH-CEAI/clearml_utils).
- [PR-117](https://github.com/AGH-CEAI/aegis_gym/pull/113) - AegisGrasp cleanup p.4: Removed flag `--debug-swap-tool-cameras` for swapping RGB tool cameras sides (left <-> right). The new `Modality` module ensures the correct order of the cameras.

### Fixed

- [PR-167](https://github.com/AGH-CEAI/aegis_gym/pull/167) - The observation cameras' near clipping plane is 1 mm (`GenesisScene.CAMERA_NEAR`) instead of Genesis' default 10 cm.
- [PR-167](https://github.com/AGH-CEAI/aegis_gym/pull/167) - Genesis `ctrl_apply_vel_action()` no longer overrides the gripper position control with the arm velocity control.
- [PR-167](https://github.com/AGH-CEAI/aegis_gym/pull/167) - The Genesis manipulator uses the calibrated `action_max_linear_speed` and `action_max_angular_speed` also with the disabled speed domain randomization (was 1 m/s and 1 rad/s).
- [PR-167](https://github.com/AGH-CEAI/aegis_gym/pull/167) - The Push-T and Reacher reward scales are no longer left unscaled by the policy dt under the ClearML agent (its read-only config ignored the in-place scaling), so the rewards of the agent runs were 25x larger than of the local runs.
- [PR-167](https://github.com/AGH-CEAI/aegis_gym/pull/167) - Fixed `BaseEnvWrapper` missing `get_default_env_specific_dict()`.
- [PR-167](https://github.com/AGH-CEAI/aegis_gym/pull/167) - `RosGrpcScene` checks the `num_envs` of the env config instead of the launch args.
- [PR-166](https://github.com/AGH-CEAI/aegis_gym/pull/166) - With the ClearML logger, rsl_rl's `*/time` scalars (logged with the elapsed seconds as the step, which ClearML takes as the iteration) are dropped, so they no longer move the task's last iteration; ClearML plots the scalars against the wall time itself.
- [PR-166](https://github.com/AGH-CEAI/aegis_gym/pull/166) - The `Modality.CAMERA_TOOL_LEFT_RGB`/`CAMERA_TOOL_RIGHT_RGB` values pointed at the scene cameras names (`cam_scene_left`/`right`) instead of the tool ones (`cam_tool_left`/`right`); the observations themselves were already taken from the tool cameras.
- [PR-175](https://github.com/AGH-CEAI/aegis_gym/pull/175) - Fixed `RosGrpcManipulator.ctrl_go_to_goal()` overwriting the caller's goal tensor with an XYZW quaternion, and silently ignoring a goal rejected by the planner; it now raises `RuntimeError`.
- [PR-164](https://github.com/AGH-CEAI/aegis_gym/pull/164) - Fixed the circular import `aegis_gym.envs` -> `aegis_gym.config` -> `args_parser` -> `aegis_gym.envs`.
- [PR-158](https://github.com/AGH-CEAI/aegis_gym/pull/158) - `BehaviorCloningRunner` now stores the current iteration and the best model stats in its checkpoints and restores them on `load()` (previously the iteration was always saved as 0).
- [PR-158](https://github.com/AGH-CEAI/aegis_gym/pull/158) - [Issue-120](https://github.com/AGH-CEAI/aegis_gym/issues/120) - Fixed the evaluation and the BC teacher loading failing with `state_dict` size mismatches for the policies trained with a non-default environment or network config (e.g. Push-T with its preset).
- [PR-158](https://github.com/AGH-CEAI/aegis_gym/pull/158) - Fixed RL checkpoints saved on a GPU failing to load on a CPU-only machine: the checkpoint is mapped onto the runner's device.
- [PR-162](https://github.com/AGH-CEAI/aegis_gym/pull/162) - Fixed camera frames from the real robot reaching the policy as raw bytes instead of the normalized range used during training, so evaluation on hardware ran on observations scaled moff. The frames were also shifted by one pixel column.
- [PR-162](https://github.com/AGH-CEAI/aegis_gym/pull/162) - Fixed the tool pose rotation never being converted to the convention used by the simulator, and the joint readings returning three measurements of the first joint instead of one value per joint, which also made reading the gripper width raise.
- [PR-162](https://github.com/AGH-CEAI/aegis_gym/pull/162) - Fixed the debug observation preview rendering real camera frames as a photographic negative, and labelling the tool cameras as scene cameras.
- [PR-162](https://github.com/AGH-CEAI/aegis_gym/pull/162) - Fixed the evaluation script crashing on startup when the observation preview was enabled.
- [PR-159](https://github.com/AGH-CEAI/aegis_gym/pull/159) - Fixed the `--seed` argument being ignored: it never reached the config, and the configured seed was never applied to any RNG.
- [PR-159](https://github.com/AGH-CEAI/aegis_gym/pull/159) - Fixed ClearML reusing the previous task of the same name, which overwrote its results.
- [PR-157](https://github.com/AGH-CEAI/aegis_gym/pull/157) - Camera modalities were registered by expanding a string enum into single characters, so reading all camera images always raised.
- [PR-157](https://github.com/AGH-CEAI/aegis_gym/pull/157) - The PlotJuggler logger reported a camera frame instead of the TCP, because the end effector was resolved by link order.
- [PR-154](https://github.com/AGH-CEAI/aegis_gym/pull/154) - Fixed the setter of `num_envs=1` for ROS control.
- [PR-148](https://github.com/AGH-CEAI/aegis_gym/pull/148) - Fixed simulation-only runs crashing on startup because of an unconditional import of the real-hardware gRPC manipulator client, which fails in containers with an incompatible `protobuf` version. The import is now optional.
- [PR-150](https://github.com/AGH-CEAI/aegis_gym/pull/150) - Fixed RL training crashing on GPU resource limits at high environment counts by conditionally skipping camera and renderer setup.
- [PR-149](https://github.com/AGH-CEAI/aegis_gym/pull/149) - Fixed spawning the box with a hardcoded size instead of reading it from the config in Reacher task.
- [PR-142](https://github.com/AGH-CEAI/aegis_gym/pull/142) - Fixed `ConfigManager` silently dropping the default `max_iterations` and the `--debug-record-vis-obs` flag, which forced `--max-iterations` on every run and disabled visual observation recording.
- [PR-133](https://github.com/AGH-CEAI/aegis_gym/pull/133) - Fixed a typo in `genesis_manipulator.py` in `ctrl_gripper_X()` methods which was blocking more than 2 envs from running.

## [v202606181210]

### Added

- [PR-113](https://github.com/AGH-CEAI/aegis_gym/pull/113) - Added flag `---debug-enable-vis-preview` for showing cameras preview.
- [PR-113](https://github.com/AGH-CEAI/aegis_gym/pull/113) - Added flag `--debug-record-vis-obs` and `--debug-record-dir` arg for recording cameras preview into a given directory.
- [PR-113](https://github.com/AGH-CEAI/aegis_gym/pull/113) - Added flag `--debug-swap-tool-cameras` for swapping RGB tool cameras sides (left <-> right).
- [PR-113](https://github.com/AGH-CEAI/aegis_gym/pull/113) - Added flag `--episode-length-s` for overwriting the default episode time.
- [PR-116](https://github.com/AGH-CEAI/aegis_gym/pull/103) - Added domain randomization for Genesis environment.
- [PR-103](https://github.com/AGH-CEAI/aegis_gym/pull/103) - Added new `ConcatenatedCNNEncoder` encoder class.
- [PR-112](https://github.com/AGH-CEAI/aegis_gym/pull/112) - Added script to batch-enqueue ClearML eval tasks from training runs.
- [PR-94](https://github.com/AGH-CEAI/aegis_gym/pull/94) - Added ClearML config connection to the `grasp_cfg.py` config getters.
- [PR-104](https://github.com/AGH-CEAI/aegis_gym/pull/104) - Added best model checkpoint saving.
- [PR-106](https://github.com/AGH-CEAI/aegis_gym/pull/106) - Added rsl-rl option `detach_actor_grad` to stop propagation of policy gradients.

### Changed

- [PR-103](https://github.com/AGH-CEAI/aegis_gym/pull/103) - Parametrized the decoder builder in `AutoencoderCNNEncoder` (resolved issue #79).
- [PR-103](https://github.com/AGH-CEAI/aegis_gym/pull/103) - Tensor operation improvements in `grasp_env.py`, `grasp_env_ros.py`, `PerCameraCNNEncoder`, `SharedCNNEncoder` and `AutoencoderCNNEncoder`.
- [PR-109](https://github.com/AGH-CEAI/aegis_gym/pull/109) - Made pose head optional.
- [PR-97](https://github.com/AGH-CEAI/aegis_gym/pull/97) - Changed BC logging to every iteration (removed `log_freq` parameter from bc_config).
- [PR-96](https://github.com/AGH-CEAI/aegis_gym/pull/96) - `utils/clearml_enquee_tasks.py`: Improved information for the user.

### Fixed

- [PR-115](https://github.com/AGH-CEAI/aegis_gym/pull/115) - Fixed device mismatch in encoder shape inference.
- [PR-114](https://github.com/AGH-CEAI/aegis_gym/pull/114) - Fixed bug with config overwrite by args.
- [PR-96](https://github.com/AGH-CEAI/aegis_gym/pull/96) - Fixed bug with `matplotlib` dependency in  `utils/clearml_enquee_tasks.py`.

## [v202605061407]

### Added

- [PR-93](https://github.com/AGH-CEAI/aegis_gym/pull/93) - Added feature to reset last layers of RL/BC algorithms.
- [PR-92](https://github.com/AGH-CEAI/aegis_gym/pull/92) - Added multi-checkpoint evaluation.
- [PR-82](https://github.com/AGH-CEAI/aegis_gym/pull/82) - Added utility scripts to manage ClearML tasks: `clearml_enquee_tasks.py`, `clearml_exp_plotter.py` & `clearml_summarizer.py`.
- [PR-86](https://github.com/AGH-CEAI/aegis_gym/pull/86) - Added attention-based fusion modules.
- [PR-80](https://github.com/AGH-CEAI/aegis_gym/pull/80) - Added support for autoencoder.
- [PR-83](https://github.com/AGH-CEAI/aegis_gym/pull/83) - Added lighting.
- [PR-75](https://github.com/AGH-CEAI/aegis_gym/pull/75) - Added ability to Load trained models from ClearML via new CLI arguments: `--load-rl-task-id` or `--load-rl-model-id`.
- [PR-77](https://github.com/AGH-CEAI/aegis_gym/pull/77) - Added template script for hyperparameter optimization.

### Changed

- [PR-95](https://github.com/AGH-CEAI/aegis_gym/pull/95) - Changed URDF IDs.
- [PR-95](https://github.com/AGH-CEAI/aegis_gym/pull/95) - Changed table height and object color.
- [PR-95](https://github.com/AGH-CEAI/aegis_gym/pull/95) - Changed workbench height and scene camera offset matrix to support updated robot model.
- [PR-82](https://github.com/AGH-CEAI/aegis_gym/pull/82) - Using `uv run --script` to run utility scripts (updated `upload_urdf_to_clearml.py`).
- [PR-86](https://github.com/AGH-CEAI/aegis_gym/pull/86) - Set rasterizer and cell visualization as defaults.
- [PR-86](https://github.com/AGH-CEAI/aegis_gym/pull/86) - Moved pooling and flattening from vision encoders to fusion modules; encoders return feature maps.
- [PR-85](https://github.com/AGH-CEAI/aegis_gym/pull/85) - Made teacher action mixing optional.
- [PR-83](https://github.com/AGH-CEAI/aegis_gym/pull/83) - Changed table color.
- [PR-76](https://github.com/AGH-CEAI/aegis_gym/pull/76) - Increased genesis logging level from "warning" to "info".

### Fixed

- [PR-95](https://github.com/AGH-CEAI/aegis_gym/pull/95) - Fixed missing pool size in config and arguments.
- [PR-88](https://github.com/AGH-CEAI/aegis_gym/pull/88) - Fixed wrong model path for teacher in BC training
- [PR-88](https://github.com/AGH-CEAI/aegis_gym/pull/88) - Fixed ClearML task overwriting on repeated runs.
- [PR-88](https://github.com/AGH-CEAI/aegis_gym/pull/88) - Fixed BC evaluation not logging to ClearML.

## [v202603091815]

### Added

- [PR-72](https://github.com/AGH-CEAI/aegis_gym/pull/72) - Added flag to disable visual observations in Grasp ROS environment.
- [PR-65](https://github.com/AGH-CEAI/aegis_gym/pull/65) - Added support for both shared convolutional encoder and per-camera convolutional encoders.
- [PR-65](https://github.com/AGH-CEAI/aegis_gym/pull/65) - Introduced modular vision encoder interface for behavior cloning policies.
- [PR-67](https://github.com/AGH-CEAI/aegis_gym/pull/67) - Grasp Env: added support for new gRPC client joints enum.
- [PR-67](https://github.com/AGH-CEAI/aegis_gym/pull/67) - Grasp Env: Added `gripper_width` properties to the `manipulator` abstractions.
- [PR-67](https://github.com/AGH-CEAI/aegis_gym/pull/67) - Grasp Env: Added `--plotjuggler` flag to the eval script.
- [PR-64](https://github.com/AGH-CEAI/aegis_gym/pull/64) - Grasp Env: Added flag `--visualize-camera` to train, for preview of the simulated cameras.
- [PR-63](https://github.com/AGH-CEAI/aegis_gym/pull/63) - Added success checking for Grasp environment.
- [PR-61](https://github.com/AGH-CEAI/aegis_gym/pull/61) - Added reading visual observations from the gRPC server.
- [PR-60](https://github.com/AGH-CEAI/aegis_gym/pull/60) - Added option for calibration movement.
- [PR-56](https://github.com/AGH-CEAI/aegis_gym/pull/56) - Added Grasp Env logging to PlotJuggler (via UDP server).
- [PR-54](https://github.com/AGH-CEAI/aegis_gym/pull/53) - Added ClearML logging to behavioral cloning.
- [PR-49](https://github.com/AGH-CEAI/aegis_gym/pull/49) - Utility script for uploading the URDF assets to the ClearML server as a dataset.
- [PR-48](https://github.com/AGH-CEAI/aegis_gym/pull/48) - Added real robot control via gRPC in RSL-RL Grasp env.
- [PR-46](https://github.com/AGH-CEAI/aegis_gym/pull/46) - Added TCP-to-object Grasp environment.
- [PR-40](https://github.com/AGH-CEAI/aegis_gym/pull/40) - Added scene and tool cameras setup for Grasp environment.
- [PR-39](https://github.com/AGH-CEAI/aegis_gym/pull/39) - Added Grasp environment compatible with RSL-RL.
- [PR-32](https://github.com/AGH-CEAI/aegis_gym/pull/32) - `ROSRoboticCommander`: Added servoing (twist/jog) with MoveIt2 Servo.
- [PR-31](https://github.com/AGH-CEAI/aegis_gym/pull/31) - Introduced control frequency parameter to decouple policy updates from physics steps in Genesis.
- [PR-28](https://github.com/AGH-CEAI/aegis_gym/pull/28) - `AegisReacher`: Observation normalization for TCP and Target positions.
- [PR-26](https://github.com/AGH-CEAI/aegis_gym/pull/26) - Added support for multimodal observations in environments.
- [PR-26](https://github.com/AGH-CEAI/aegis_gym/pull/26) - Added a scene camera to Genesis simulation for visual observations.
- [PR-21](https://github.com/AGH-CEAI/aegis_gym/pull/21) - Added Cartesian control for Genesis robot commander.
- [PR-19](https://github.com/AGH-CEAI/aegis_gym/pull/19) - Added Cartesian control for ROS robot commander.
- [PR-17](https://github.com/AGH-CEAI/aegis_gym/pull/17) - Added Cartesian control for Reacher environment.
- [PR-11,12,13,14,15](https://github.com/AGH-CEAI/aegis_gym/pull/5) - Added Genesis simulator.
- [PR-2](https://github.com/AGH-CEAI/aegis_gym/pull/2) - Added reinforcement learning Reacher environment for the Aegis robot station.
- [PR-1](https://github.com/AGH-CEAI/aegis_gym/pull/1) - Initial package with boilerplate and gymnasium API.

### Changed

- [PR-72](https://github.com/AGH-CEAI/aegis_gym/pull/72) - Enforced single environment for Grasp ROS training.
- [PR-69](https://github.com/AGH-CEAI/aegis_gym/pull/69) - Migrated from `poetry` to `uv` python package manager.
- [PR-59](https://github.com/AGH-CEAI/aegis_gym/pull/59) - Changed control type in simulated GraspEnv to match the real one (velocity control).
- [PR-58](https://github.com/AGH-CEAI/aegis_gym/pull/58) - Major development towards sim2real calibration.
- [PR-49](https://github.com/AGH-CEAI/aegis_gym/pull/49) - The `AegisGrasp`'s rsl_rl robot config accepts ID to download URDF dataset from ClearML (see [aegis_ros PR-95](https://github.com/AGH-CEAI/aegis_ros/pull/95)).
- [PR-42](https://github.com/AGH-CEAI/aegis_gym/pull/42) - Extracted Grasp environment configs to a new file.
- [PR-42](https://github.com/AGH-CEAI/aegis_gym/pull/42) - Ported Grasp environment to use `rsl-rl-lib==3.3.0`.
- [PR-38](https://github.com/AGH-CEAI/aegis_gym/pull/38) - Changed `ur_base` frame to the `world` frame.
- [PR-36](https://github.com/AGH-CEAI/aegis_gym/pull/36) - Changed target spawn ranges in Reacher environment.
- [PR-31](https://github.com/AGH-CEAI/aegis_gym/pull/31) - Changed physics timesteps and substeps.
- [PR-31](https://github.com/AGH-CEAI/aegis_gym/pull/31) - Changed robot joint PD gains in Genesis.
- [PR-21](https://github.com/AGH-CEAI/aegis_gym/pull/21) - Changed robot joint PD gains in Genesis.
- [PR-21](https://github.com/AGH-CEAI/aegis_gym/pull/21) - Differentiated between synchronous and asynchronous control methods.
- [PR-11,12,13,14,15](https://github.com/AGH-CEAI/aegis_gym/pull/5) - REFACTOR: Abstract interfaces for Genesis sim and ROS control.
- [PR-4](https://github.com/AGH-CEAI/aegis_gym/pull/4) - Updated & fixed dependencies versions.

### Deprecated

- [PR-66](https://github.com/AGH-CEAI/aegis_gym/pull/66) - Grasp Env: Policy position control from Genesis.
- [PR-3](https://github.com/AGH-CEAI/aegis_gym/pull/3) - Automatic change to ROSInterfaceMock for PyTest environment.

### Removed

- [PR-66](https://github.com/AGH-CEAI/aegis_gym/pull/66) - Grasp Env: Reverted PD gains from [PR-58](https://github.com/AGH-CEAI/aegis_gym/pull/58).
- [PR-49](https://github.com/AGH-CEAI/aegis_gym/pull/49) - Removed automatic URDF generation with `xacro`.

### Fixed

- [PR-67](https://github.com/AGH-CEAI/aegis_gym/pull/67) - Grasp Env: Fixed real `grasp_and_lift_demo()`.
- [PR-67](https://github.com/AGH-CEAI/aegis_gym/pull/67) - Grasp Env: Fixed joints getters.
- [PR-63](https://github.com/AGH-CEAI/aegis_gym/pull/63) - Fixed conditional checks for action commands.
- [PR-46](https://github.com/AGH-CEAI/aegis_gym/pull/46) - Fixed model sorting and typos.
- [PR-26](https://github.com/AGH-CEAI/aegis_gym/pull/26) - Fixed pose retrieval for Genesis entities.
- [PR-21](https://github.com/AGH-CEAI/aegis_gym/pull/21) - Fixed TCP link handling in Genesis.
