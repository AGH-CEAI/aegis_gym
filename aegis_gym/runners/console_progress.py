"""The training's progress in the console: the elapsed time, the time left and when it ends."""

import time
from collections import deque
from collections.abc import Callable
from datetime import datetime, timedelta


def format_duration(seconds: float) -> str:
    """`1:02:03`, with the days before it from one day on (`1d 2:03:04`)."""
    total = max(0, round(seconds))
    days, rest = divmod(total, 24 * 3600)
    text = f"{rest // 3600}:{rest % 3600 // 60:02d}:{rest % 60:02d}"
    return f"{days}d {text}" if days else text


class TrainingProgress:
    """
    The time left from the mean wall-clock time of the last `window` iterations. The whole iterations are
    timed, from start to start, so the periodic evaluations, previews and checkpoints are included;
    what follows the last iteration (the final evaluation) isn't.
    """

    def __init__(
        self,
        start_iter: int,
        end_iter: int,
        window: int = 100,
        clock: Callable[[], float] = time.time,
    ):
        self.start_iter = start_iter
        self.end_iter = end_iter
        self._durations: deque[float] = deque(maxlen=window)
        self._clock = clock
        self._training_start = clock()
        self._iteration_start = self._training_start
        self._current: int | None = None

    def start_iteration(self, it: int) -> None:
        """Call first in the iteration `it` (0-based): the previous one ends here."""
        now = self._clock()
        if self._current is not None:
            self._durations.append(now - self._iteration_start)
        self._iteration_start = now
        self._current = it

    @property
    def elapsed(self) -> float:
        return self._clock() - self._training_start

    @property
    def last_iteration_time(self) -> float:
        """The last whole iteration, the running one so far in the first iteration."""
        if self._durations:
            return self._durations[-1]
        return self._clock() - self._iteration_start

    @property
    def iteration_time(self) -> float:
        """The mean over the window, the running iteration so far in the first iteration."""
        if self._durations:
            return sum(self._durations) / len(self._durations)
        return self._clock() - self._iteration_start

    @property
    def eta(self) -> float:
        """The seconds left, from the end of the running iteration's work."""
        done = 0 if self._current is None else self._current + 1
        return max(0, self.end_iter - max(done, self.start_iter)) * self.iteration_time

    def header(self) -> str:
        """`Iteration 1234/3000 (41.1%)`, of a resumed training also the progress of this run."""
        done = 0 if self._current is None else self._current + 1
        text = f"Iteration {done}/{self.end_iter}"
        text += f" ({done / max(self.end_iter, 1):.1%})"
        if self.start_iter > 0:
            run = self.end_iter - self.start_iter
            text += f", this run {done - self.start_iter}/{run}"
        return text

    def finish_time(self) -> str:
        """The local time of the end, with the date if it isn't today."""
        now = datetime.fromtimestamp(self._clock())
        end = now + timedelta(seconds=self.eta)
        return end.strftime("%H:%M" if end.date() == now.date() else "%Y-%m-%d %H:%M")


def format_report(title: str, sections: list[dict[str, str]]) -> str:
    """The `title` between two rules, then the sections' aligned `name: value` lines, a rule between them."""
    width = max((len(name) for section in sections for name in section), default=0)
    blocks = [
        "\n".join(f" | {name + ':':<{width + 1}} {value}" for name, value in s.items())
        for s in sections
        if s
    ]
    rule = "-" * 60
    return "\n".join([rule, f" {title}", rule, f"\n{rule}\n".join(blocks), rule])
