"""Optimization of large circuits in segments, on several processor cores."""

from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from itertools import chain

from quark_compiler.blocks import cnot_cost
from quark_compiler.circuit import Circuit
from quark_compiler.gate import Gate
from quark_compiler.optimizer import Pass

_Segment = tuple[Gate, ...]

# The pass of a worker process. It is sent once, so that its caches survive.
_worker_pass: Pass | None = None


def _start_worker(optimization_pass: Pass) -> None:
    """Prepares a worker process."""
    global _worker_pass
    _worker_pass = optimization_pass


def _run_in_worker(circuit: Circuit) -> Circuit:
    """Optimizes one segment in a worker process."""
    if _worker_pass is None:
        raise RuntimeError("The worker process was not initialized")
    return _worker_pass.optimize(circuit)


def _size(gates: Sequence[Gate]) -> tuple[int, int, int]:
    """What optimization has to reduce, most important first.

    These are the controlled phase gates, then the CNOTs and then all gates. CU1
    has no CNOT cost but CZ has, so merging two CU1 gates into a CZ only counts as
    an improvement because of the first number.
    """
    phases = sum(gate.spec.phase and bool(gate.controls) for gate in gates)
    return phases, sum(cnot_cost(gate) or 0 for gate in gates), len(gates)


class SegmentedPass:
    """Applies a pass to segments of a circuit until none of them improves.

    Gates on both sides of a cut meet in a second step, which optimizes a narrow
    seam around every cut. Both steps repeat, but parts that did not improve are
    not tried again. The result does not depend on the number of workers.

    The pass is applied once per segment, so it should find everything it can in
    one go, like a `PassManager` with `repeat`.

    Use this for local passes such as `BlockResynthesisPass`. Global passes such
    as `RotationMergingPass` find less in a segment than in the whole circuit.

    With several workers, scripts need the usual `if __name__ == "__main__":`
    guard of Python's multiprocessing.
    """

    def __init__(
        self, optimization_pass: Pass, segment_size: int = 1000, workers: int = 1
    ) -> None:
        """Initializes the pass.

        Args:
            optimization_pass: The pass to apply. It must be picklable if there
                are several workers.
            segment_size: The number of gates per segment.
            workers: The number of processes. With 1, everything runs in the
                current process.

        Raises:
            ValueError: If the segment size or number of workers is too small.
        """
        if segment_size < 2:
            raise ValueError(f"segment_size must be at least 2, got {segment_size}")
        if workers < 1:
            raise ValueError(f"workers must be at least 1, got {workers}")
        self._pass = optimization_pass
        self._segment_size = segment_size
        self._workers = workers
        # Getting this back means that nothing else changed the circuit, so a new
        # run is skipped. It would cut at other positions and rarely find more.
        self._latest_result: _Segment | None = None

    def optimize(self, circuit: Circuit) -> Circuit:
        """Applies the pass and returns a new, equivalent circuit."""
        if self._workers == 1 or len(circuit) <= self._segment_size:
            return self._run(circuit, lambda parts: map(self._pass.optimize, parts))
        num_segments = -(-len(circuit) // self._segment_size)
        with ProcessPoolExecutor(
            min(self._workers, num_segments),
            initializer=_start_worker,
            initargs=(self._pass,),
        ) as pool:
            return self._run(circuit, lambda parts: pool.map(_run_in_worker, parts))

    def _run(
        self,
        circuit: Circuit,
        optimize_all: Callable[[list[Circuit]], Iterable[Circuit]],
    ) -> Circuit:
        """Alternates between segments and seams until neither improves."""
        if circuit.gates == self._latest_result:
            return circuit.with_gates(circuit.gates)
        size = self._segment_size
        segments = [
            circuit.gates[start : start + size]
            for start in range(0, len(circuit), size)
        ]
        finished: set[_Segment] = set()

        def improve(parts: list[_Segment]) -> dict[int, _Segment]:
            """Optimizes unfinished parts and returns those that got smaller."""
            pending = [i for i, part in enumerate(parts) if part not in finished]
            results = optimize_all([circuit.with_gates(parts[i]) for i in pending])
            better = {}
            for i, result in zip(pending, results, strict=True):
                if _size(result.gates) < _size(parts[i]):
                    better[i] = result.gates
                    finished.add(result.gates)
                else:
                    finished.add(parts[i])
            return better

        while True:
            better = improve(segments)
            for i, gates in better.items():
                segments[i] = gates
            joined = self._join_small(segments)
            if len(joined) < len(segments):
                segments = joined
                continue
            # A seam takes at most half of a segment, so seams do not overlap.
            margin = max(size // 8, 1)
            heads = [min(margin, len(s) // 2) for s in segments]
            tails = [max(len(s) - margin, len(s) // 2) for s in segments]
            seams = [
                segments[i][tails[i] :] + segments[i + 1][: heads[i + 1]]
                for i in range(len(segments) - 1)
            ]
            better = improve(seams)
            if not better:
                break
            for i in range(len(segments)):
                # A segment gives up both of its ends before it gets a new one.
                start = heads[i] if i - 1 in better else 0
                stop = tails[i] if i in better else len(segments[i])
                segments[i] = segments[i][start:stop] + better.get(i, ())
        self._latest_result = tuple(chain.from_iterable(segments))
        return circuit.with_gates(self._latest_result)

    def _join_small(self, segments: list[_Segment]) -> list[_Segment]:
        """Joins neighbors that fit into one segment, so that all can shrink.

        A single gate is always joined, because it could only be in one seam.
        """
        joined: list[_Segment] = []
        for segment in segments:
            if joined and (
                len(joined[-1]) + len(segment) <= self._segment_size
                or len(joined[-1]) <= 1
                or len(segment) <= 1
            ):
                joined[-1] += segment
            else:
                joined.append(segment)
        return joined
