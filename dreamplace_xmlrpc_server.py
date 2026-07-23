#!/usr/bin/env python3
"""
DREAMPlace XML-RPC Evaluation Server

Receives evaluation requests, creates task files, calls evaluator.py,
and returns results to clients.

Two APIs are exposed:
  - evaluate():       Synchronous / blocking call (backward compatible).
  - submit_task():    Asynchronous FIFO queue API. Tasks are processed by a
                      single background worker thread (GPU-friendly, one
                      placement at a time). Use get_task_status /
                      get_task_result / wait_for_result to track progress.
"""

import json
import os
import sys
import time
import queue as queue_module
import threading
import uuid
import traceback
from xmlrpc.server import SimpleXMLRPCServer
from dataclasses import dataclass, field
from typing import Dict, Any, Optional, List

# Use current directory for imports (evaluator.py in same directory)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import evaluator


# --- Task states (plain strings for XML-RPC serialization) ---
PENDING = "PENDING"
RUNNING = "RUNNING"
COMPLETED = "COMPLETED"
FAILED = "FAILED"
CANCELLED = "CANCELLED"

_TERMINAL_STATES = (COMPLETED, FAILED, CANCELLED)
_ACTIVE_STATES = (PENDING, RUNNING)


@dataclass
class TaskRecord:
    """In-memory record of a queued / running / completed task."""

    task_id: str
    config_file: str
    params: Dict[str, Any]
    detailed: bool
    timeout: int
    sample_rate: int
    state: str = PENDING
    submitted_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    completed_at: Optional[float] = None
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "state": self.state,
            "config_file": self.config_file,
            "params": self.params,
            "submitted_at": self.submitted_at,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "error": self.error,
            "has_result": self.result is not None,
        }


class DREAMPlaceEvalService:
    """XML-RPC service for DREAMPlace evaluation"""

    def __init__(self, tmp_dir: Optional[str] = None,
                 dreamplace_path: Optional[str] = None,
                 max_results: int = 200,
                 max_queue_size: int = 3):
        """
        Initialize the evaluation service.

        Args:
            tmp_dir: Directory for task files (default: ./tmp)
            dreamplace_path: Path to DREAMPlace install/build dir containing
                             dreamplace/Placer.py with built configure.py
                             (default: install/ next to this script)
            max_results: Maximum number of completed/failed task records to
                         keep in memory (older ones are pruned FIFO).
            max_queue_size: Maximum number of PENDING tasks allowed in the
                            FIFO queue. Submissions beyond this are rejected
                            (default: 3). Does not count the RUNNING task.
        """
        self.tmp_dir = tmp_dir or os.path.join(os.path.dirname(__file__), 'tmp')
        os.makedirs(self.tmp_dir, exist_ok=True)
        if dreamplace_path is None:
            dreamplace_path = os.path.join(os.path.dirname(__file__), 'install')
        self.evaluator = evaluator.DREAMPlaceEvaluator(dreamplace_path=dreamplace_path)

        # --- Queue infrastructure ---
        self._task_queue: "queue_module.Queue[TaskRecord]" = queue_module.Queue()
        self._tasks: Dict[str, TaskRecord] = {}
        self._queue_order: List[str] = []          # pending task_ids in FIFO order
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._worker: Optional[threading.Thread] = None
        self._max_results = max_results
        self._max_queue_size = max_queue_size

    # ------------------------------------------------------------------
    # Worker lifecycle
    # ------------------------------------------------------------------
    def start_worker(self) -> None:
        """Start the background worker thread (idempotent)."""
        if self._worker is not None and self._worker.is_alive():
            return
        self._stop_event.clear()
        self._worker = threading.Thread(
            target=self._worker_loop,
            name="dreamplace-worker",
            daemon=True,
        )
        self._worker.start()

    def stop_worker(self) -> None:
        """Signal the background worker to stop after finishing the current task."""
        self._stop_event.set()

    def _worker_loop(self) -> None:
        """Main worker loop. Pulls tasks FIFO and runs them serially."""
        print("[Worker] Started, waiting for tasks...")
        while not self._stop_event.is_set():
            try:
                task = self._task_queue.get(timeout=1.0)
            except queue_module.Empty:
                continue

            with self._lock:
                if task.state == CANCELLED:
                    print(f"[Worker] Skipping cancelled task {task.task_id}")
                    self._task_queue.task_done()
                    continue
                task.state = RUNNING
                task.started_at = time.time()
                if task.task_id in self._queue_order:
                    self._queue_order.remove(task.task_id)

            print(f"[Worker] Starting task {task.task_id}")
            task_file = None
            try:
                task_file = self._create_task_file(
                    task.task_id, task.config_file, task.params
                )
                result = self.evaluator.evaluate(
                    params=task.params,
                    config_file=task.config_file,
                    return_detailed_log=task.detailed,
                    timeout=task.timeout,
                    sample_rate=task.sample_rate,
                )
                with self._lock:
                    task.result = result
                    ok = bool(result.get("success", False))
                    task.state = COMPLETED if ok else FAILED
                    if not ok and result.get("error_message"):
                        task.error = result["error_message"]
                    task.completed_at = time.time()
                print(f"[Worker] Task {task.task_id} -> {task.state}: "
                      f"HPWL={result.get('final_hpwl')}")
            except Exception as e:
                err = f"Evaluation failed: {e}"
                traceback.print_exc()
                with self._lock:
                    task.error = err
                    task.result = {
                        "success": False,
                        "error_message": err,
                        "task_id": task.task_id,
                    }
                    task.state = FAILED
                    task.completed_at = time.time()
                print(f"[Worker] Task {task.task_id} FAILED: {err}")
            finally:
                if task_file and os.path.exists(task_file):
                    try:
                        os.remove(task_file)
                    except OSError:
                        pass
                self._task_queue.task_done()
                self._prune_results()

        print("[Worker] Stopped.")

    def _prune_results(self) -> None:
        """Bound memory: drop oldest terminal records beyond max_results."""
        with self._lock:
            done = [t for t in self._tasks.values() if t.state in _TERMINAL_STATES]
            if len(done) <= self._max_results:
                return
            done.sort(key=lambda t: t.completed_at or t.submitted_at)
            excess = len(done) - self._max_results
            for t in done[:excess]:
                self._tasks.pop(t.task_id, None)

    # ------------------------------------------------------------------
    # Asynchronous queue API
    # ------------------------------------------------------------------
    def submit_task(self, task_id: Optional[str] = None,
                    config_file: Optional[str] = None,
                    params: Optional[Dict[str, Any]] = None,
                    detailed: bool = True, timeout: int = 3600,
                    sample_rate: int = 200) -> Dict[str, Any]:
        """
        Submit an evaluation task to the FIFO queue (non-blocking).

        Args:
            task_id: Unique task id. Auto-generated if omitted/empty.
            config_file: Path to base configuration file (required).
            params: Parameter overrides (flattened). Defaults to {}.
            detailed: Return detailed analysis log.
            timeout: Per-task evaluator timeout in seconds.
            sample_rate: Sampling rate for optimization trace.

        Returns:
            {"success": bool, "task_id": str, "state": "PENDING"}
        """
        if not config_file:
            return {"success": False, "error_message": "config_file is required"}
        if params is None:
            params = {}
        if not task_id:
            task_id = f"task_{uuid.uuid4().hex[:12]}"

        with self._lock:
            existing = self._tasks.get(task_id)
            if existing and existing.state in _ACTIVE_STATES:
                return {
                    "success": False,
                    "error_message": f"task_id '{task_id}' already active",
                    "task_id": task_id,
                    "state": existing.state,
                }
            if len(self._queue_order) >= self._max_queue_size:
                return {
                    "success": False,
                    "error_message": (
                        f"FIFO queue full ({len(self._queue_order)}/"
                        f"{self._max_queue_size}); retry later"
                    ),
                    "task_id": task_id,
                    "state": "REJECTED",
                    "queue_depth": len(self._queue_order),
                    "max_queue_size": self._max_queue_size,
                }
            record = TaskRecord(
                task_id=task_id,
                config_file=config_file,
                params=params,
                detailed=detailed,
                timeout=timeout,
                sample_rate=sample_rate,
            )
            self._tasks[task_id] = record
            self._queue_order.append(task_id)
            self._task_queue.put(record)

        stats = self.queue_stats()
        print(f"[Task {task_id}] Submitted. Queue depth: {stats['queue_depth']}, "
              f"running: {stats['running']}")
        return {"success": True, "task_id": task_id, "state": PENDING}

    def get_task_status(self, task_id: str) -> Dict[str, Any]:
        """Return current status of a task (or error if unknown)."""
        with self._lock:
            t = self._tasks.get(task_id)
            if t is None:
                return {"success": False,
                        "error_message": f"Unknown task_id: {task_id}"}
            info = t.to_dict()
            if t.state == PENDING and t.task_id in self._queue_order:
                info["queue_position"] = self._queue_order.index(t.task_id) + 1
            else:
                info["queue_position"] = 0
            return info

    def get_task_result(self, task_id: str) -> Dict[str, Any]:
        """
        Return final result of a task. Use only after task reaches a
        terminal state (COMPLETED / FAILED / CANCELLED).
        """
        with self._lock:
            t = self._tasks.get(task_id)
            if t is None:
                return {"success": False,
                        "error_message": f"Unknown task_id: {task_id}"}
            if t.state in _ACTIVE_STATES:
                return {"success": False,
                        "error_message": f"Task is {t.state}, not done yet",
                        "task_id": task_id,
                        "state": t.state}
            return {
                "success": t.state == COMPLETED,
                "task_id": task_id,
                "state": t.state,
                "result": t.result,
                "error": t.error,
            }

    def wait_for_result(self, task_id: str, poll_interval: float = 2.0,
                        timeout: float = 3600) -> Dict[str, Any]:
        """
        Block (server-side) until the task reaches a terminal state or
        `timeout` seconds elapse. Returns the final result dict.
        """
        start = time.time()
        last_state = None
        while True:
            with self._lock:
                t = self._tasks.get(task_id)
                if t is None:
                    return {"success": False,
                            "error_message": f"Unknown task_id: {task_id}"}
                last_state = t.state
                if t.state in _TERMINAL_STATES:
                    return {
                        "success": t.state == COMPLETED,
                        "task_id": task_id,
                        "state": t.state,
                        "result": t.result,
                        "error": t.error,
                    }
            if time.time() - start > timeout:
                return {"success": False,
                        "error_message": "wait timeout",
                        "task_id": task_id,
                        "state": last_state}
            time.sleep(poll_interval)

    def list_tasks(self, state_filter: Optional[str] = None) -> List[Dict[str, Any]]:
        """List tracked tasks (optionally filtered by state)."""
        with self._lock:
            items = []
            for tid, t in self._tasks.items():
                if state_filter and t.state != state_filter:
                    continue
                d = t.to_dict()
                if t.state == PENDING and tid in self._queue_order:
                    d["queue_position"] = self._queue_order.index(tid) + 1
                items.append(d)
            return items

    def cancel_task(self, task_id: str) -> Dict[str, Any]:
        """
        Cancel a PENDING task. Running tasks cannot be cancelled
        (no preemption support for the underlying placer).
        """
        with self._lock:
            t = self._tasks.get(task_id)
            if t is None:
                return {"success": False,
                        "error_message": f"Unknown task_id: {task_id}"}
            if t.state in _TERMINAL_STATES:
                return {"success": False,
                        "error_message": f"Cannot cancel task in state {t.state}",
                        "task_id": task_id,
                        "state": t.state}
            if t.state == RUNNING:
                return {"success": False,
                        "error_message": "Cannot cancel RUNNING task (no preemption)",
                        "task_id": task_id,
                        "state": t.state}
            t.state = CANCELLED
            t.completed_at = time.time()
            if task_id in self._queue_order:
                self._queue_order.remove(task_id)
            print(f"[Task {task_id}] Cancelled by client request")
            return {"success": True, "task_id": task_id, "state": CANCELLED}

    def clear_task(self, task_id: str) -> Dict[str, Any]:
        """Remove a terminal task record from memory."""
        with self._lock:
            t = self._tasks.get(task_id)
            if t is None:
                return {"success": False,
                        "error_message": f"Unknown task_id: {task_id}"}
            if t.state in _ACTIVE_STATES:
                return {"success": False,
                        "error_message": f"Cannot clear active task in state {t.state}",
                        "task_id": task_id,
                        "state": t.state}
            self._tasks.pop(task_id, None)
            return {"success": True, "task_id": task_id}

    def queue_stats(self) -> Dict[str, Any]:
        """Return aggregate queue statistics."""
        with self._lock:
            counts = {s: 0 for s in (PENDING, RUNNING, COMPLETED, FAILED, CANCELLED)}
            for t in self._tasks.values():
                counts[t.state] = counts.get(t.state, 0) + 1
            return {
                "queue_depth": counts[PENDING],
                "running": counts[RUNNING],
                "completed": counts[COMPLETED],
                "failed": counts[FAILED],
                "cancelled": counts[CANCELLED],
                "total_tracked": len(self._tasks),
                "max_queue_size": self._max_queue_size,
                "queue_full": counts[PENDING] >= self._max_queue_size,
                "worker_alive": bool(self._worker and self._worker.is_alive()),
            }

    # ------------------------------------------------------------------
    # Synchronous API (backward compatible)
    # ------------------------------------------------------------------
    def evaluate(self, task_id: str, config_file: str, params: Dict[str, Any],
                 detailed: bool = True, timeout: int = 3600,
                 sample_rate: int = 200) -> Dict[str, Any]:
        """
        Evaluate DREAMPlace synchronously (blocking). Kept for backward
        compatibility with existing clients. For non-blocking behavior use
        submit_task() + get_task_result().

        Args:
            task_id: Unique task identifier.
            config_file: Path to base configuration file.
            params: Parameter overrides (flattened format).
            detailed: Return detailed analysis log.
            timeout: Timeout in seconds.
            sample_rate: Sampling rate for optimization trace.

        Returns:
            Dictionary with evaluation results.
        """
        print(f"[Task {task_id}] Received (sync) evaluation request")
        print(f"[Task {task_id}] Params: {params}")

        task_file = self._create_task_file(task_id, config_file, params)

        try:
            print(f"[Task {task_id}] Running evaluator...")
            result = self.evaluator.evaluate(
                params=params,
                config_file=config_file,
                return_detailed_log=detailed,
                timeout=timeout,
                sample_rate=sample_rate,
            )
            print(f"[Task {task_id}] Evaluation completed: "
                  f"HPWL={result.get('final_hpwl')}")

            if os.path.exists(task_file):
                os.remove(task_file)
            return result

        except Exception as e:
            error_msg = f"Evaluation failed: {str(e)}"
            print(f"[Task {task_id}] {error_msg}")
            traceback.print_exc()
            if os.path.exists(task_file):
                os.remove(task_file)
            return {
                "success": False,
                "error_message": error_msg,
                "task_id": task_id,
            }

    # ------------------------------------------------------------------
    # Shared helpers
    # ------------------------------------------------------------------
    def _create_task_file(self, task_id: str, config_file: str,
                          params: Dict[str, Any]) -> str:
        """Create a task JSON file for logging / debugging."""
        task_data = {
            "task_id": task_id,
            "config_file": config_file,
            "params": params,
            "timestamp": time.time(),
        }
        task_file = os.path.join(self.tmp_dir, f"task_{task_id}.json")
        with open(task_file, 'w') as f:
            json.dump(task_data, f, indent=2)
        print(f"[Task {task_id}] Task file created: {task_file}")
        return task_file

    def ping(self) -> str:
        """Health check endpoint."""
        return "DREAMPlace XML-RPC Server is running"

    def get_supported_params(self) -> Dict[str, Any]:
        """Get information about supported parameters."""
        return {
            "num_bins_x": {"type": "choice", "values": [256, 512, 1024, 2048]},
            "num_bins_y": {"type": "choice", "values": [256, 512, 1024, 2048]},
            "optimizer": {"type": "choice", "values": ["adam", "nesterov"]},
            "wirelength": {"type": "choice", "values": ["weighted_average", "logsumexp"]},
            "learning_rate": {"type": "uniform", "min": 0.0001, "max": 0.01},
            "learning_rate_decay": {"type": "uniform", "min": 0.99, "max": 1.0},
            "density_weight": {"type": "uniform", "min": 0.000001, "max": 1.0},
            "target_density": {"type": "uniform", "min": 0.8, "max": 1.0},
            "gamma": {"type": "uniform", "min": 1.5, "max": 6.5},
            "gp_noise_ratio": {"type": "uniform", "min": 0.005, "max": 0.1},
        }


def main():
    """Start the XML-RPC server."""
    import argparse

    parser = argparse.ArgumentParser(description="DREAMPlace XML-RPC Evaluation Server")
    parser.add_argument("--host", default="0.0.0.0",
                        help="Server host (0.0.0.0 for all interfaces)")
    parser.add_argument("--port", type=int, default=8000, help="Server port")
    parser.add_argument("--tmp-dir", help="Directory for task files")
    parser.add_argument("--dreamplace-path",
                        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'install'),
                        help="Path to DREAMPlace install/build dir with built dreamplace/configure.py")
    parser.add_argument("--max-results", type=int, default=200,
                        help="Max number of completed/failed task records to keep in memory")
    parser.add_argument("--max-queue-size", type=int, default=3,
                        help="Max number of PENDING tasks in the FIFO queue (default: 3)")
    parser.add_argument("--no-worker", action="store_true",
                        help="Do not start the background queue worker")
    args = parser.parse_args()

    service = DREAMPlaceEvalService(
        tmp_dir=args.tmp_dir,
        dreamplace_path=args.dreamplace_path,
        max_results=args.max_results,
        max_queue_size=args.max_queue_size,
    )

    server = SimpleXMLRPCServer((args.host, args.port), allow_none=True)
    server.register_introspection_functions()
    server.register_instance(service)

    if not args.no_worker:
        service.start_worker()

    print(f"Starting DREAMPlace XML-RPC Server on {args.host}:{args.port}")
    print(f"Task files will be stored in: {service.tmp_dir}")
    print(f"Queue worker: {'OFF' if args.no_worker else 'ON (single worker, FIFO)'}")
    print(f"Max FIFO queue size: {args.max_queue_size} pending tasks")
    print("Press Ctrl+C to stop")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopping...")
        service.stop_worker()
        print("Server stopped")


if __name__ == "__main__":
    main()
