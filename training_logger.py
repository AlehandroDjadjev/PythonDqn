"""Console progress, training statistics and evaluation JSON logs."""

import json
import hashlib
import math
import time
from collections import deque
from pathlib import Path

import torch


class TrainingLogger:
    def __init__(self, rundir, initial_step, fire_action, reward_print_interval=1):
        self.logdir = Path(rundir) / "logs"
        (self.logdir / "evals").mkdir(parents=True, exist_ok=True)
        self.fire_action = fire_action
        self.reward_print_interval = reward_print_interval
        self.episode_scores = {}
        self.episode_rewards = {}
        self.recent_episode_scores = deque(maxlen=100)
        self.recent_episode_rewards = deque(maxlen=100)
        self.completed_episodes = []
        self.last_loss = None
        self.update_events = []
        self._reset_window(initial_step)

    def _reset_window(self, step):
        self.window_start = time.perf_counter()
        self.window_step = step
        self.collection_seconds = 0.0
        self.evaluation_seconds = 0.0
        self.window_reward = 0.0
        self.window_fire_actions = 0
        self.window_serve_waits = 0
        self.update_events.clear()

    def start_collection(self):
        self.collection_start = time.perf_counter()

    def _record_transition(self, action, reward, episode_done, game_reward, env_index, step=None):
        if game_reward is None:
            game_reward = reward
        self.window_reward += reward
        self.window_fire_actions += int(action == self.fire_action)
        self.window_serve_waits += int(reward < game_reward)
        score = self.episode_scores.get(env_index, 0.0) + game_reward
        episode_reward = self.episode_rewards.get(env_index, 0.0) + reward
        if episode_done:
            self.recent_episode_scores.append(score)
            self.recent_episode_rewards.append(episode_reward)
            self.completed_episodes.append({
                "step": self.window_step if step is None else step,
                "env": env_index,
                "reward": episode_reward,
                "mean_reward": sum(self.recent_episode_rewards) / len(self.recent_episode_rewards),
                "score": score,
                "mean_score": sum(self.recent_episode_scores) / len(self.recent_episode_scores),
            })
            score = 0.0
            episode_reward = 0.0
        self.episode_scores[env_index] = score
        self.episode_rewards[env_index] = episode_reward

    def record_transition(self, action, reward, episode_done, game_reward=None):
        self.collection_seconds += time.perf_counter() - self.collection_start
        self._record_transition(action, reward, episode_done, game_reward, 0)

    def record_batch(self, actions, rewards, terminated, truncated, game_rewards, step=None):
        # Collection was timed once for the whole batch. Episode scores must
        # remain separate even though rewards and action counts are aggregated.
        self.collection_seconds += time.perf_counter() - self.collection_start
        for i, (action, reward, term, trunc, raw) in enumerate(
                zip(actions, rewards, terminated, truncated, game_rewards)):
            self._record_transition(action, reward, term or trunc, raw, i, step)

    def start_update(self):
        self.update_start = torch.cuda.Event(enable_timing=True)
        self.update_end = torch.cuda.Event(enable_timing=True)
        self.update_start.record()

    def record_update(self, loss):
        self.update_end.record()
        self.update_events.append((self.update_start, self.update_end))
        self.last_loss = loss.detach()

    def start_evaluation(self):
        torch.cuda.synchronize()
        self.evaluation_start = time.perf_counter()

    def end_evaluation(self):
        self.evaluation_seconds += time.perf_counter() - self.evaluation_start

    def log_step(self, step, trainingsteps, epsilon):
        steps = step - self.window_step
        avg_reward = self.window_reward / steps
        if step // 1000 > self.window_step // 1000 or step >= trainingsteps:
            self._report(step, steps, avg_reward, epsilon)
            if step == 1000 or step >= trainingsteps:
                self.refresh_graphs()
        elif self.reward_print_interval > 0 and step % self.reward_print_interval == 0:
            print(f"\rstep: {step} | avg reward: {avg_reward:.5f} | "
                  f"FIRE: {self.window_fire_actions} | serve waits: {self.window_serve_waits}", end="", flush=True)

    def _report(self, step, steps, avg_reward, epsilon):
        # CUDA work is asynchronous. Wait once per reporting window.
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - self.window_start
        metrics = {
            "step": step,
            "steps_per_second": steps / elapsed if elapsed else 0.0,
            "wall_seconds": elapsed,
            "collection_seconds": self.collection_seconds,
            "evaluation_seconds": self.evaluation_seconds,
            "cuda_update_seconds": sum(a.elapsed_time(b) for a, b in self.update_events) / 1000,
            "updates": len(self.update_events),
            "epsilon": epsilon,
            "loss": self.last_loss.item() if self.last_loss is not None else None,
            "mean_reward": avg_reward,
            "mean_episode_score": (sum(self.recent_episode_scores) / len(self.recent_episode_scores)
                                   if self.recent_episode_scores else None),
            "fire_actions": self.window_fire_actions,
            "serve_waits": self.window_serve_waits,
        }
        print(f"\rstep: {step} | {metrics['steps_per_second']:.1f} steps/s | "
              f"collect: {metrics['collection_seconds']:.2f}s | "
              f"CUDA updates: {metrics['cuda_update_seconds']:.2f}s | "
              f"eval: {metrics['evaluation_seconds']:.2f}s | epsilon: {epsilon:.4f} | "
              f"loss: {metrics['loss']} | avg reward: {avg_reward:.5f} | "
              f"mean episode score: {metrics['mean_episode_score']} | "
              f"FIRE: {self.window_fire_actions} | serve waits: {metrics['serve_waits']}")
        with (self.logdir / "training.jsonl").open("a") as f:
            f.write(json.dumps(metrics) + "\n")
        if self.completed_episodes:
            with (self.logdir / "episodes.jsonl").open("a") as f:
                f.writelines(json.dumps(episode) + "\n" for episode in self.completed_episodes)
            self.completed_episodes.clear()
        self._reset_window(step)

    def refresh_graphs(self):
        # Plotting is infrequent and must not interrupt training if it fails.
        try:
            from training_plots import save_training_graphs
            save_training_graphs(self.logdir.parent)
        except Exception as exc:
            print(f"Could not update training graphs: {exc}", flush=True)


def log_evaluation(jsonlogsdir, evalnum, score, steps, finished, video_path,
                   max_steps=None, end_reason=None, training_step=None):
    logdir = Path(jsonlogsdir)
    logdir.mkdir(parents=True, exist_ok=True)
    print(f"Evaluation score: {score} | {steps} steps | {end_reason or 'finished'} | Video: {video_path}")
    with (logdir / f"log{evalnum}.json").open("w") as f:
        json.dump({"rewards": [score], "mean reward": score,
                   "steps": steps, "episode_finished": finished,
                   "max_steps": max_steps, "end_reason": end_reason,
                   "training_step": training_step}, f)


def load_checkpoint_score(checkpoint, runsdir, max_steps=None):
    """Recover the score belonging to these exact saved weights."""
    checkpoint = Path(checkpoint)
    fingerprint = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    metadata = checkpoint.with_suffix(".json")
    try:
        data = json.loads(metadata.read_text())
        score = float(data["mean reward"])
        if data["checkpoint_sha256"] == fingerprint and math.isfinite(score):
            if max_steps is not None and data.get("max_steps") != max_steps:
                # This exact checkpoint was scored under a different protocol.
                # Do not infer a replacement from nearby evaluation timestamps.
                return None
            return score
    except (OSError, ValueError, KeyError, TypeError):
        pass

    # Older checkpoints predate the sidecar. Evaluations are logged immediately
    # before the corresponding best weights are saved. Recover the closest one.
    saved_at = checkpoint.stat().st_mtime
    matches = []
    for path in Path(runsdir).glob("run*/logs/evals/log*.json"):
        try:
            delta = saved_at - path.stat().st_mtime
            if not 0 <= delta <= 10:
                continue
            data = json.loads(path.read_text())
            if max_steps is not None and data.get("max_steps") != max_steps:
                continue
            score = float(data["mean reward"])
            if math.isfinite(score):
                matches.append((delta, score))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return min(matches)[1] if matches else None


def save_checkpoint_score(checkpoint, score, max_steps=None):
    checkpoint = Path(checkpoint)
    metadata = checkpoint.with_suffix(".json")
    temporary = metadata.with_suffix(".json.tmp")
    temporary.write_text(json.dumps({
        "mean reward": float(score),
        "max_steps": max_steps,
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
    }, indent=2))
    temporary.replace(metadata)


