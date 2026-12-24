"""PPO with a constant learning rate that decays linearly at the end of the training."""

from rsl_rl.algorithms import PPO


class LRDecayPPO(PPO):
    """``lr_decay``: the learning rate is ``learning_rate`` until update ``start_iter``, then goes linearly to
    ``final_lr`` at update ``end_iter`` and stays there. For ``schedule: "fixed"`` only; the updates are counted from
    the start of the process, a resumed training starts the schedule again."""

    def __init__(self, *args, lr_decay: dict, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if self.schedule != "fixed":
            raise ValueError("LRDecayPPO needs the fixed schedule")
        self._start, self._end = lr_decay["start_iter"], lr_decay["end_iter"]
        if not 0 <= self._start < self._end:
            raise ValueError("lr_decay needs 0 <= start_iter < end_iter")
        self._initial_lr, self._final_lr = self.learning_rate, lr_decay["final_lr"]
        self._updates = 0

    def update(self) -> dict[str, float]:
        frac = (self._updates - self._start) / (self._end - self._start)
        frac = min(max(frac, 0.0), 1.0)
        self.learning_rate = self._initial_lr + frac * (
            self._final_lr - self._initial_lr
        )
        for group in self.optimizer.param_groups:
            group["lr"] = self.learning_rate
        self._updates += 1
        return super().update()
