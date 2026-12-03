"""Bounded, nonblocking diagnostic disk writer. Never delays the planner on disk I/O."""
from queue import Queue, Empty, Full
from threading import Event, Thread
import numpy as np


class CaptureWriter:
    def __init__(self, capacity=8, on_error=None):
        self.queue = Queue(maxsize=capacity)
        self.stopping = Event()
        self.dropped = 0
        self.failed = 0
        self.on_error = on_error
        self.thread = Thread(target=self._run, daemon=True)
        self.thread.start()

    def submit(self, path, values):
        # Own host buffers: input tensors may be reused after this call returns.
        payload = {key: np.array(value, copy=True) for key, value in values.items()}
        try:
            self.queue.put_nowait((path, payload))
            return True
        except Full:
            self.dropped += 1
            return False

    def _run(self):
        while not self.stopping.is_set() or not self.queue.empty():
            try: path, values = self.queue.get(timeout=.05)
            except Empty: continue
            try: np.savez(path, **values)
            except Exception as error:
                self.failed += 1
                if self.on_error: self.on_error(error)
            finally: self.queue.task_done()

    def close(self):
        self.stopping.set()
        self.thread.join(timeout=5.)
        if self.thread.is_alive() and self.on_error:
            self.on_error(RuntimeError('capture writer did not flush within 5 seconds'))
