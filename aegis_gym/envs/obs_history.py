import torch as th


class ObsHistory:
    """
    The last `length` per-step samples of an observation term, each env restarted at its episode start.
    With `ema` < 1 the samples are low-pass filtered first: ema * sample + (1 - ema) * last filtered.
    """

    def __init__(self, length: int, ema: float = 1.0, start_from_zero: bool = False):
        if length < 1 or not 0.0 < ema <= 1.0:
            raise ValueError(
                f"The history needs length >= 1 and ema in (0, 1], got {length} and {ema}."
            )
        self._length = length
        self._ema = ema
        # the window before the episode's first sample: zeros, or copies of that sample
        self._start_from_zero = start_from_zero
        self._window: th.Tensor | None = None  # [num_envs, length, D], the oldest first
        self._restarted: th.Tensor | None = None
        self._stepped = False

    def advance(self) -> None:
        """The env stepped: the next `read()` appends its sample, further ones only return the window."""
        self._stepped = True

    def restart(self, envs_idx: th.Tensor) -> None:
        if self._restarted is not None:
            restarted = self._restarted.clone()  # may be an inference-mode tensor
            restarted[envs_idx] = True
            self._restarted = restarted

    def read(self, sample: th.Tensor) -> th.Tensor:
        """[num_envs, length * D] the window ending with this step's [num_envs, D] `sample`."""
        first = th.zeros_like(sample) if self._start_from_zero else sample
        start = first.unsqueeze(1).expand(-1, self._length, -1)
        if self._window is None:
            self._window = start.clone()
        else:
            if self._stepped:
                filtered = self._ema * sample + (1.0 - self._ema) * self._window[:, -1]
                self._window = th.cat(
                    [self._window[:, 1:], filtered.unsqueeze(1)], dim=1
                )
            self._window = th.where(self._restarted[:, None, None], start, self._window)
        self._restarted = th.zeros(sample.shape[0], dtype=th.bool, device=sample.device)
        self._stepped = False
        return self._window.flatten(1)
