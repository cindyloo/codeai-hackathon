"""Real trainer: cross-entropy method (CEM) over per-joint rotations.

Unlike the mock's (1+1) hill-climb — one random jitter, kept if it helps — this
samples a whole population of candidate poses each generation from a Gaussian
per articulated joint, scores them all with rewards.reward(), and refits the
Gaussian to the best-scoring fraction (the "elites"). That refit is what makes
this "systematic": every generation's mean is a fit to genuine evidence about
what worked, not a single lucky guess, so the search reliably converges rather
than wandering. cfg.learning_rate controls how fast the mean/spread move
toward that new fit (0 = never update, 1 = jump straight to it) and
cfg.exploration sets the initial spread — the same two knobs the mock uses,
now driving a population search instead of a single random walk.

One Episode is yielded per candidate evaluated, in the order it was tried
(so the reward trace still looks like honest, noisy attempts), showing the
pose as the *current* generation's fitted mean — the population's individual
tries are what the reward curve reports, the displayed avatar is always the
agent's best current guess.
"""

from __future__ import annotations

import random
import threading
from typing import Iterator

from providers.base import Trainer
from rewards import (
    characteristic_frame,
    euler_from_quat,
    match_to,
    per_joint_error,
    quat_from_euler,
    reward,
)
from schemas import (
    ARTICULATED_BONES,
    Clip,
    Episode,
    IDENTITY_QUAT,
    MAX_STRETCH,
    REST_POSE,
    Rig,
    TrainConfig,
)

#: Candidates sampled per generation, and the fraction of them kept as elites
#: to refit the search distribution. 10/0.3 -> 3 elites, a population small
#: enough to stay cheap at 5000 episodes and large enough for the elite mean
#: to be a real signal rather than one lucky sample.
POPULATION = 10
ELITE_FRACTION = 0.3

#: Degrees. The Gaussian's spread never shrinks below this, so late in
#: training the search can still correct a joint it settled wrong on instead
#: of freezing — the same reason the mock never lets its exploration hit zero.
MIN_SIGMA_DEG = 4.0


#: Squash/stretch is searched as one more gene, in percent so its spread is
#: on the same scale as the joints' degrees.
STRETCH_GENE = "stretch"


def characteristic_pose(clip: Clip) -> dict[str, list[float]]:
    """The keyframe that best represents a clip; see rewards.characteristic_frame."""
    return characteristic_frame(clip)[0]


def _stretch_of(angles: dict[str, list[float]]) -> float:
    """The stretch gene (percent), clamped -> a Keyframe.stretch; 0 if none."""
    if STRETCH_GENE not in angles:
        return 0.0
    return max(-MAX_STRETCH, min(MAX_STRETCH, angles[STRETCH_GENE][0] / 100.0))


def _decode(angles: dict[str, list[float]],
            base: dict[str, list[float]] = REST_POSE) -> dict[str, list[float]]:
    """Per-joint Euler degrees -> a full pose, `base` for the rest."""
    pose = dict(base)
    for bone in ARTICULATED_BONES:
        pose[bone] = list(quat_from_euler(*angles[bone]))
    return pose


class RealTrainer(Trainer):
    def train(self, rig: Rig, target: Clip, cfg: TrainConfig,
              stop: threading.Event) -> Iterator[Episode]:
        rng = random.Random(cfg.seed or None)
        # One search per key pose of the target; see each_key_pose.
        yield from self.each_key_pose(
            target, cfg, stop,
            lambda *args: self._train_pose(cfg, rng, *args))

    def _train_pose(self, cfg: TrainConfig, rng: random.Random,
                    goal: dict[str, list[float]], goal_stretch: float,
                    episodes: int, start_pose: dict[str, list[float]],
                    start_stretch: float,
                    stop: threading.Event) -> Iterator[Episode]:

        # The search starts where the learner does: the resting pose, or
        # where an earlier round ended.
        mu = {b: list(euler_from_quat(start_pose.get(b, IDENTITY_QUAT)))
              for b in ARTICULATED_BONES}
        base = dict(start_pose)
        init_sigma = 15.0 + cfg.exploration * 45.0
        sigma = {b: [init_sigma] * 3 for b in ARTICULATED_BONES}
        # Only search squash/stretch when the target does; with nothing
        # rewarding it, its mean would just wander.
        if goal_stretch or start_stretch:
            mu[STRETCH_GENE] = [start_stretch * 100.0]
            sigma[STRETCH_GENE] = [init_sigma * 0.5]

        def score(pose, stretch, previous, previous_stretch):
            return reward(pose, goal, cfg.reward_weights, previous=previous,
                          stretch=stretch, target_stretch=goal_stretch,
                          previous_stretch=previous_stretch)

        current_pose = _decode(mu, base)
        current_stretch = _stretch_of(mu)
        best_reward, _ = score(current_pose, current_stretch, None, None)
        previous_pose: dict[str, list[float]] | None = None
        previous_stretch: float | None = None

        def match_of(pose: dict[str, list[float]], stretch: float) -> float:
            return match_to(pose, stretch, goal, goal_stretch, cfg.rest_pose)

        episode = 0
        while episode < episodes:
            batch = min(POPULATION, episodes - episode)
            tried: list[tuple[dict[str, list[float]], dict[str, list[float]], float]] = []
            for _ in range(batch):
                if stop.is_set():
                    break
                angles = {b: [rng.gauss(m, sd) for m, sd in zip(mu[b], sigma[b])]
                          for b in mu}
                pose = _decode(angles, base)
                r, _ = score(pose, _stretch_of(angles),
                             previous_pose, previous_stretch)
                tried.append((angles, pose, r))

            if not tried:
                break  # stop was set before this generation could start

            # Refit the search distribution to the elites: this is the whole
            # method — everything else is bookkeeping for the live UI.
            elite_n = max(1, round(len(tried) * ELITE_FRACTION))
            elites = sorted(tried, key=lambda t: t[2], reverse=True)[:elite_n]
            for bone in mu:
                for i in range(len(mu[bone])):
                    values = [e[0][bone][i] for e in elites]
                    elite_mean = sum(values) / len(values)
                    elite_std = (sum((v - elite_mean) ** 2 for v in values)
                                 / len(values)) ** 0.5
                    mu[bone][i] += cfg.learning_rate * (elite_mean - mu[bone][i])
                    sigma[bone][i] += cfg.learning_rate * (
                        max(MIN_SIGMA_DEG, elite_std) - sigma[bone][i])

            current_pose = _decode(mu, base)
            current_stretch = _stretch_of(mu)
            mean_reward, _ = score(current_pose, current_stretch,
                                   previous_pose, previous_stretch)
            best_reward = max(best_reward, mean_reward)
            avg_sigma = sum(sigma[b][i] for b in ARTICULATED_BONES for i in range(3)) \
                / (len(ARTICULATED_BONES) * 3)
            per_joint = per_joint_error(current_pose, goal)
            match = match_of(current_pose, current_stretch)

            stopped_early = len(tried) < batch
            for angles, pose, r in tried:
                episode += 1
                note = ""
                if r > best_reward:
                    best_reward = r
                    note = "New best!"
                yield Episode(
                    episode=episode,
                    reward=r,
                    best_reward=best_reward,
                    pose=current_pose,
                    per_joint_error=per_joint,
                    exploration=round(avg_sigma / 36.0, 3),
                    done=(episode == episodes) and not stopped_early,
                    note=note,
                    match=match,
                    stretch=round(current_stretch, 4),
                )

            if stopped_early:
                yield Episode(episode=episode, reward=mean_reward,
                              best_reward=best_reward, pose=current_pose,
                              per_joint_error=per_joint, exploration=0.0,
                              done=True, note="Stopped", match=match,
                              stretch=round(current_stretch, 4))
                return

            previous_pose = current_pose
            previous_stretch = current_stretch
