"""Camera latency for the sim-to-real transfer: a real camera delivers its frame late, the simulator renders without
delay (the station's OAK-D sends its features about 105 ms = 2.6 control steps of 40 ms after the exposure)."""

import torch as th


class CameraDelay:
    """Per-env camera delay in control steps, drawn at every reset and kept for the episode.

    Every env draws ``d ~ U{min_steps, ..., max_steps}`` in ``reset()``; ``apply()`` then returns, for each env, the
    features of ``d`` control steps ago. The rows of the features are ``n_cameras * num_envs``, camera-major (as
    ``th.cat`` over the cameras), so all the cameras of an env share its delay. After a reset the history of an env
    holds the first frame of its episode. ``advance()`` marks a new control step; repeated calls of ``apply()`` within
    one step overwrite the current slot instead of shifting the history. Each ``key`` (e.g. the augmented and the
    clean maps) keeps its own history with the same delays. ``min_steps == max_steps == k`` is a fixed delay of ``k``
    steps (the latency test of a trained policy).

    Every tensor names its device: the simulator may set a different default torch device.
    """

    def __init__(
        self, num_envs: int, min_steps: int, max_steps: int, device: th.device | str
    ):
        if not 0 <= min_steps <= max_steps:
            raise ValueError(
                f"need 0 <= min_steps <= max_steps, got {min_steps}, {max_steps}"
            )
        self.num_envs = num_envs
        self.min_steps = min_steps
        self.max_steps = max_steps
        self.device = th.device(device)
        self.delays = th.full((num_envs,), min_steps, dtype=th.long, device=self.device)
        self._step = 0
        self._history: dict[str, dict] = {}

    @property
    def size(self) -> int:
        """Slots of each history: the current frame and ``max_steps`` earlier ones."""
        return self.max_steps + 1

    def reset(self, envs_idx: th.Tensor) -> None:
        envs_idx = th.as_tensor(envs_idx, device=self.device)
        self.delays[envs_idx] = th.randint(
            self.min_steps, self.max_steps + 1, (len(envs_idx),), device=self.device
        )
        for h in self._history.values():
            h["fresh"][envs_idx] = True

    def advance(self) -> None:
        self._step += 1

    @th.no_grad()
    def apply(self, z: th.Tensor, key: str = "z") -> th.Tensor:
        """The features ``z`` (``(n_cameras * num_envs, ...)``) as delayed for each env."""
        if z.shape[0] % self.num_envs:
            raise ValueError(
                f"{z.shape[0]} rows are not a multiple of {self.num_envs} envs"
            )
        h = self._history.get(key)
        if h is None or h["buf"].shape[1:] != z.shape:
            h = self._history[key] = {
                "buf": z.unsqueeze(0).repeat(self.size, *([1] * z.ndim)),
                "t": 0,
                "written": self._step,
                "fresh": th.zeros(self.num_envs, dtype=th.bool, device=self.device),
            }
        buf = h["buf"]
        if self._step != h["written"]:  # a new control step: shift the history
            h["t"] = (h["t"] + 1) % self.size
            h["written"] = self._step
        buf[h["t"]] = z
        rows = th.arange(z.shape[0], device=z.device)
        env = rows % self.num_envs
        fresh = h["fresh"].to(z.device)[env]
        if fresh.any():  # a reset: the whole history of the env is its first frame
            buf[:, fresh] = z[fresh]
            h["fresh"][:] = False
        return buf[(h["t"] - self.delays.to(z.device)[env]) % self.size, rows]

    def memory_bytes(self) -> int:
        return sum(
            h["buf"].numel() * h["buf"].element_size() for h in self._history.values()
        )
