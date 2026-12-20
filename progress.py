"""Periodic flushed progress lines suitable for tmux and redirected logs."""
import time


def duration(seconds):
    seconds = int(max(seconds, 0))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f'{hours:02d}:{minutes:02d}:{seconds:02d}'


class Progress:
    def __init__(self, name, total, unit='items', initial=0):
        self.name, self.total, self.unit = name, total, unit
        self.initial = initial
        self.started = self.last = time.monotonic()
        print(f'[{name}] Starting {initial:,}/{total:,} {unit}', flush=True)

    def update(self, done):
        now = time.monotonic()
        if done != self.total and now - self.last < 10:
            return
        elapsed = now - self.started
        speed = (done - self.initial) / max(elapsed, 1e-9)
        eta = duration((self.total-done)/speed) if speed > 0 else '--:--:--'
        percent = 100*done/max(self.total, 1)
        print(f'[{self.name}] {done:,}/{self.total:,} {self.unit} ({percent:.1f}%) | '
              f'{speed:.2f} {self.unit}/s | elapsed {duration(elapsed)} | ETA {eta}', flush=True)
        self.last = now
