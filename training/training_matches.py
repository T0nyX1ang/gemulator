"""Resumable, real-rule offline games and bounded owned subprocesses.

The game cache key contains the actual two seat policies, not training roles.
Changing only the first-seat policy can therefore reuse second-seat matches.
"""

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import ctypes
import json
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
from threading import Event
from time import monotonic, sleep

from gemulator import ai, engine
from gemulator.ai.params import normalize_params
from .training_common import canonical, identity, read_json, tuples, write_json


class TrainingStopped(Exception):
    pass


def game_spec(source_id, seed=None, players=None, max_turns=300):
    seed = secrets.randbits(256) if seed is None else seed
    if type(seed) is not int or not isinstance(players, (list, tuple)) or len(players) != 2 or type(max_turns) is not int or max_turns < 1:
        raise ValueError("Invalid training match specification")
    policies = [{"level": player["level"], "params": normalize_params(player["params"]).to_dict()} for player in players]
    for player in policies:
        settings = ai.level_settings(player["level"], player["params"])
        if settings["seconds"] is not None or settings["beam"] is not None or settings["roots"] is not None or player["params"]["max_nodes"] is not None:
            raise ValueError("Training matches require full-width search without time or node limits")
    payload = {"source_id": source_id, "seed": seed, "players": policies, "max_turns": max_turns}
    return {"id": identity(payload), **payload}


def apply_turn(game, plan):
    """Apply every planned return/noble through the real rules, in order."""
    actor = game["current_player"]
    commands = [{key: value for key, value in plan.items() if key != "followups"}, *plan.get("followups", [])]
    transitions = []
    for index, command in enumerate(commands):
        if game["current_player"] != actor or (index and game["phase"] not in ("return_tokens", "choose_noble")):
            raise ValueError("Training plan contains a followup outside the actor's turn")
        game = engine.apply_action(game, command, simulate=True, record_log=False)
        transitions.append(game)
    if game["phase"] != "finished" and game["current_player"] == actor:
        raise ValueError("Training search did not finish its mandatory choices")
    return game, transitions


def _history_entry(game):
    return {"actor": game["current_player"], "phase": game["phase"], "key": ai.public_position_key(game)}


def play_game(spec, directory, cancelled=lambda: False, *, chooser=None, initial_game=None):
    """Return only a finished/turn-limited game; cancellation keeps progress."""
    directory = Path(directory)
    progress_path = directory / (spec["id"] + ".progress.json")
    policies = [normalize_params(player["params"]) for player in spec["players"]]
    history_size = max(policy.recent_history_window for policy in policies)
    chooser = ai.choose_action if chooser is None else chooser
    if progress_path.exists():
        progress = read_json(progress_path)
        if progress["match_id"] != spec["id"] or progress["spec"] != spec:
            raise ValueError("Training progress does not belong to this match")
        game, history = progress["game"], progress["history"]
        turns, elapsed, stats = progress["turns"], progress["seconds"], progress["stats"]
    else:
        game = engine.new_game(seed=spec["seed"]) if initial_game is None else initial_game
        game = {**game, "id": "training-" + spec["id"], "log": []}
        history, turns, elapsed = [_history_entry(game)], 0, 0.0
        stats = [{"decisions": 0, "nodes": 0, "search_ms": 0, "depths": {}} for _ in range(2)]
    started = monotonic()

    def save_progress():
        write_json(progress_path, {"match_id": spec["id"], "spec": spec, "game": game, "history": history,
                                  "turns": turns, "seconds": elapsed + monotonic() - started, "stats": stats})

    save_progress()
    while game["phase"] != "finished" and turns < spec["max_turns"]:
        if cancelled():
            raise TrainingStopped()
        actor = game["current_player"]
        policy, player = policies[actor], spec["players"][actor]
        recent = [(entry["actor"], tuples(entry["key"])) for entry in history[-policy.recent_history_window:]
                  if entry["phase"] == "action"][-policy.recent_position_limit:]
        try:
            decision = chooser(engine.snapshot(game, actor), player["level"], params=policy,
                               recent_positions=recent, cancelled=cancelled)
        except ai.SearchStopped:
            if cancelled():
                raise TrainingStopped() from None
            raise
        if decision.stats.get("params_id") != policy.fingerprint or not decision.stats.get("full_width") or decision.stats.get("budget_seconds") is not None:
            raise ValueError("Training decision used a different policy or a limited search")
        settings = ai.level_settings(player["level"], policy)
        if decision.stats["samples"] != settings["worlds"] or decision.stats["depth"] not in (1, settings["depth"]):
            raise ValueError("Training decision did not complete its configured search")
        game, transitions = apply_turn(game, decision.action)
        history = (history + [_history_entry(board) for board in transitions])[-history_size:]
        turns += 1
        stats[actor]["decisions"] += 1
        stats[actor]["nodes"] += decision.stats["nodes"]
        stats[actor]["search_ms"] += decision.stats["elapsed_ms"]
        depth_key = str(decision.stats["depth"])
        stats[actor]["depths"][depth_key] = stats[actor]["depths"].get(depth_key, 0) + 1
        # The progress file is authoritative. Repeated journal turns after a
        # crash can be deduplicated by turn; they never apply an action twice.
        with (directory / (spec["id"] + ".turns.jsonl")).open("a", encoding="utf-8") as stream:
            stream.write(canonical({"turn": turns, "actor": actor, "action": decision.action,
                                    "stats": decision.stats, "scores": [engine.score(p) for p in game["players"]]}) + "\n")
        save_progress()
    finished = game["phase"] == "finished"
    result = {"match_id": spec["id"], "source_id": spec["source_id"], "seed": spec["seed"],
              "status": "finished" if finished else "unfinished", "reason": None if finished else "turn_limit",
              "winners": list(game["winners"]) if finished else [], "scores": [engine.score(p) for p in game["players"]],
              "card_counts": [len(p["cards"]) for p in game["players"]], "turns": turns,
              "seconds": round(elapsed + monotonic() - started, 3), "stats": stats,
              "policy_ids": [policy.fingerprint for policy in policies]}
    write_json(directory / (spec["id"] + ".json"), result)
    return result


class OwnedProcess:
    """Own only this worker and descendants; never stop an existing table."""
    def __init__(self, process):
        self.process, self.job = process, None
        if sys.platform == "win32":
            from ctypes import wintypes

            class BasicLimits(ctypes.Structure):
                _fields_ = [("process_time", ctypes.c_longlong), ("job_time", ctypes.c_longlong),
                            ("flags", wintypes.DWORD), ("min_working_set", ctypes.c_size_t),
                            ("max_working_set", ctypes.c_size_t), ("active_processes", wintypes.DWORD),
                            ("affinity", ctypes.c_size_t), ("priority", wintypes.DWORD), ("scheduling", wintypes.DWORD)]

            class ExtendedLimits(ctypes.Structure):
                _fields_ = [("basic", BasicLimits), ("io", ctypes.c_ulonglong * 6),
                            ("process_memory", ctypes.c_size_t), ("job_memory", ctypes.c_size_t),
                            ("peak_process_memory", ctypes.c_size_t), ("peak_job_memory", ctypes.c_size_t)]

            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
            kernel.CreateJobObjectW.restype = wintypes.HANDLE
            kernel.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
            kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
            kernel.CloseHandle.argtypes = [wintypes.HANDLE]
            self.kernel = kernel
            job = kernel.CreateJobObjectW(None, None)
            limits = ExtendedLimits()
            limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            if not job:
                raise ctypes.WinError(ctypes.get_last_error())
            try:
                if not kernel.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
                    raise ctypes.WinError(ctypes.get_last_error())
                if not kernel.AssignProcessToJobObject(job, int(process._handle)):
                    raise ctypes.WinError(ctypes.get_last_error())
            except BaseException:
                kernel.CloseHandle(job)
                raise
            self.job = job

    def close(self):
        if self.job is not None:
            self.kernel.CloseHandle(self.job)
            self.job = None
        elif sys.platform != "win32":
            try:
                os.killpg(self.process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        elif self.process.poll() is None:
            self.process.terminate()
        try:
            self.process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            if sys.platform != "win32":
                os.killpg(self.process.pid, signal.SIGKILL)
            else:
                self.process.kill()
            self.process.wait(timeout=3)


class MatchBatch:
    def __init__(self, run, source_id, *, jobs=1, workers=4):
        if type(jobs) is not int or type(workers) is not int or jobs < 1 or not 1 <= workers <= 8:
            raise ValueError("jobs must be positive and workers must be in 1..8")
        if jobs * workers > (os.cpu_count() or 1):
            raise ValueError("jobs * workers exceeds the available logical CPUs")
        self.run, self.source_id = Path(run).resolve(), source_id
        self.jobs, self.workers = jobs, workers
        self.directory = self.run / "games"
        self.directory.mkdir(exist_ok=True)
        self.stop = self.run / "STOP"

    def _one(self, spec, cancel):
        result_path = self.directory / (spec["id"] + ".json")
        if result_path.exists():
            result = read_json(result_path)
            if result["match_id"] != spec["id"] or result["source_id"] != self.source_id:
                raise ValueError("Cached game belongs to a different training run")
            return result
        if cancel.is_set() or self.stop.exists():
            raise TrainingStopped()
        write_json(self.directory / (spec["id"] + ".request.json"), spec)
        frozen = self.run / "frozen"
        environment = {**os.environ, "gemulator_ai_workers": str(self.workers), "PYTHONIOENCODING": "utf-8",
                       "PYTHONPATH": str(frozen)}
        process, owned = None, None
        try:
            with (self.directory / (spec["id"] + ".log")).open("a", encoding="utf-8") as log:
                process = subprocess.Popen([sys.executable, "-S", "-m", "training.training_matches"], cwd=frozen,
                                           env=environment, stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT,
                                           text=True, encoding="utf-8", start_new_session=sys.platform != "win32",
                                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                owned = OwnedProcess(process)
                # A worker cannot spawn searches until ownership is established.
                process.stdin.write(canonical({"spec": spec, "directory": str(self.directory), "stop": str(self.stop)}) + "\n")
                process.stdin.close()
                stopping = None
                while process.poll() is None:
                    if cancel.is_set() or self.stop.exists():
                        self.stop.touch(exist_ok=True)
                        stopping = monotonic() if stopping is None else stopping
                        if monotonic() - stopping > 10:
                            raise TrainingStopped()
                    sleep(0.1)
                if cancel.is_set() or self.stop.exists():
                    raise TrainingStopped()
                if process.returncode or not result_path.exists():
                    raise RuntimeError(f"Training game failed; inspect {spec['id']}.log")
                return read_json(result_path)
        finally:
            if owned is not None:
                owned.close()
            elif process is not None:
                process.terminate()
                process.wait(timeout=3)
            if process is not None and process.stdin is not None and not process.stdin.closed:
                process.stdin.close()

    def evaluate(self, requests):
        unique = {request["spec"]["id"]: request["spec"] for request in requests}
        if any(spec["source_id"] != self.source_id for spec in unique.values()):
            raise ValueError("Match source does not match the frozen training source")
        results, cancel = {}, Event()
        with ThreadPoolExecutor(max_workers=self.jobs, thread_name_prefix="training-game") as pool:
            pending = {pool.submit(self._one, spec, cancel): match_id for match_id, spec in unique.items()}
            try:
                while pending:
                    done, _ = wait(pending, timeout=0.2, return_when=FIRST_COMPLETED)
                    for future in done:
                        match_id = pending.pop(future)
                        results[match_id] = future.result()
            except BaseException:
                cancel.set()
                self.stop.touch(exist_ok=True)
                raise
        return [{**results[request["spec"]["id"]], "candidate_seat": request["candidate_seat"]} for request in requests]


def worker_main():
    payload = json.loads(sys.stdin.readline())
    stop = Path(payload["stop"])
    try:
        play_game(payload["spec"], payload["directory"], cancelled=stop.exists)
    except TrainingStopped:
        return


if __name__ == "__main__":
    worker_main()
