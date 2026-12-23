"""Bounded, process-local cache of successful analyses; never stores photos/tokens."""
from collections import OrderedDict
from copy import deepcopy
import threading
import time


class AnalysisResultCache:
    def __init__(self, ttl=300, max_entries=32, wait_timeout=110, clock=time.monotonic):
        self.ttl, self.max_entries = ttl, max_entries
        self.wait_timeout, self.clock = wait_timeout, clock
        self._values, self._pending = OrderedDict(), {}
        self._lock = threading.Lock()

    def get_or_compute(self, key, compute):
        with self._lock:
            now = self.clock()
            for old_key, (expires, _) in list(self._values.items()):
                if expires <= now:
                    del self._values[old_key]
            if key in self._values:
                self._values.move_to_end(key)
                return deepcopy(self._values[key][1]), True
            flight = self._pending.get(key)
            owner = flight is None
            if owner:
                flight = {'done': threading.Event()}
                self._pending[key] = flight
        if not owner:
            if not flight['done'].wait(self.wait_timeout):
                raise TimeoutError('Same photo analysis is still running')
            if 'error' in flight:
                raise flight['error']
            return deepcopy(flight['value']), True
        try:
            value = compute()
            with self._lock:
                self._values[key] = (self.clock() + self.ttl, deepcopy(value))
                self._values.move_to_end(key)
                while len(self._values) > self.max_entries:
                    self._values.popitem(last=False)
                flight['value'] = deepcopy(value)
            return deepcopy(value), False
        except Exception as exc:
            flight['error'] = exc
            raise
        finally:
            with self._lock:
                self._pending.pop(key, None)
                flight['done'].set()
