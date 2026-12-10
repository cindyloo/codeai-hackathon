"""Mock trainer: a (1+1) hill-climber with decaying exploration.

This is a real (if very simple) learning algorithm, not a scripted fake. It
keeps a current best pose, jitters it, keeps the jitter if the reward improved,
and shrinks the jitter over time. That produces an honest noisy-but-rising
learning curve, and — importantly for the lesson — it genuinely responds to the
reward sliders: turn `pose_match` down and `arm_height` up and it will learn to
reach for the sky instead of copying the target.

TODO(real): implement providers/real/training.py with a class `RealTrainer`
subclassing providers.base.Trainer, satisfying `Trainer.train()`. Keep scoring
with rewards.reward() so the sliders keep meaning what the UI says.

NOTE: do not sleep in your trainer. Yield episodes as fast as you can compute
them; the server paces the stream so the child's speed control works.
"""

from __future__ import annotations

import random
import threading
from typing import Iterator

from providers.base import Trainer
from rewards import (
    characteristic_frame,
    match_to,
    per_joint_error,
    quat_from_euler,
    quat_mul,
    quat_slerp,
    reward,
)
from schemas import (
    ARTICULATED_BONES,
    Clip,
    Episode,
    IDENTITY_QUAT,
    MAX_STRETCH,
    Rig,
    TrainConfig,
)


def characteristic_pose(clip: Clip) -> dict[str, list[float]]:
    """The keyframe that best represents a clip; see rewards.characteristic_frame."""
    return characteristic_frame(clip)[0]


def _jitter(pose: dict[str, list[float]], sigma_deg: float,
            rng: random.Random) -> dict[str, list[float]]:
    """Perturb a couple of random joints by a small random rotation.

    A couple, rather than all eleven articulated bones at once: most of the body
    is already correct at any given moment, so a whole-body jitter makes almost
    every candidate worse than what we have and the climb stalls at its starting
    score. Moving one or two joints is both far more effective and a much better
    story for a child — it tries a small change and keeps it if that helped.
    """
    out = dict(pose)
    for bone in rng.sample(ARTICULATED_BONES, k=rng.randint(1, 3)):
        noise = quat_from_euler(rng.gauss(0, sigma_deg),
                                rng.gauss(0, sigma_deg * 0.4),
                                rng.gauss(0, sigma_deg))
        out[bone] = list(quat_mul(pose.get(bone, IDENTITY_QUAT), noise))
    return out


class MockTrainer(Trainer):
    def train(self, rig: Rig, target: Clip, cfg: TrainConfig,
              stop: threading.Event) -> Iterator[Episode]:
        rng = random.Random(cfg.seed or None)
        # One hill-climb per key pose of the target; see each_key_pose.
        yield from self.each_key_pose(
            target, cfg, stop,
            lambda *args: self._train_pose(cfg, rng, *args))

    def _train_pose(self, cfg: TrainConfig, rng: random.Random,
                    goal: dict[str, list[float]], goal_stretch: float,
                    episodes: int, start_pose: dict[str, list[float]],
                    start_stretch: float,
                    stop: threading.Event) -> Iterator[Episode]:
        # Only try squashing and stretching when the target does; otherwise
        # it would just drift along with whatever joint change got accepted.
        learn_stretch = bool(goal_stretch or start_stretch)

        def score(pose, stretch, previous, previous_stretch):
            return reward(pose, goal, cfg.reward_weights, previous=previous,
                          stretch=stretch, target_stretch=goal_stretch,
                          previous_stretch=previous_stretch)

        # A later round carries on from where an earlier one ended.
        current = dict(start_pose)
        current_stretch = start_stretch
        current_reward, _ = score(current, current_stretch,
                                  current, current_stretch)
        best_reward = current_reward

        # "0% = the T-pose, 100% = the target", the same scale every round.
        def match_of(pose, stretch) -> float:
            return match_to(pose, stretch, goal, goal_stretch, cfg.rest_pose)

        for episode in range(1, episodes + 1):
            if stop.is_set():
                # The child pressed stop. Report where we got to and return.
                yield Episode(episode=episode - 1, reward=current_reward,
                              best_reward=best_reward, pose=current,
                              per_joint_error=per_joint_error(current, goal),
                              exploration=0.0, done=True, note="Stopped",
                              match=match_of(current, current_stretch),
                              stretch=round(current_stretch, 4))
                return

            # Exploration decays from cfg.exploration to near zero: big wild
            # guesses early, small careful adjustments later. This shape is the
            # thing we want a child to notice.
            # The floor matters: decaying exploration all the way to zero leaves
            # the learner unable to fix whatever it still has wrong, and it
            # plateaus visibly short of the target.
            progress_fraction = episode / episodes
            sigma = cfg.exploration * 40.0 * (1.0 - progress_fraction) + 4.0

            # Stretch is tried on its own, like a joint: a try that also
            # moved joints would mostly be judged on those.
            candidate, candidate_stretch = current, current_stretch
            if learn_stretch and rng.random() < 0.3:
                # sigma is in degrees; 40 degrees of jitter ~ a 30% stretch.
                candidate_stretch = max(-MAX_STRETCH, min(MAX_STRETCH,
                    current_stretch + rng.gauss(0, sigma / 40.0 * 0.3)))
            else:
                candidate = _jitter(current, sigma, rng)
            candidate_reward, breakdown = score(
                candidate, candidate_stretch, current, current_stretch)

            note = ""
            if candidate_reward > current_reward:
                # Accept, but move only part of the way — that's the learning rate.
                blend = cfg.learning_rate
                current = {
                    bone: list(quat_slerp(current.get(bone, IDENTITY_QUAT),
                                          candidate.get(bone, IDENTITY_QUAT),
                                          blend))
                    for bone in current
                }
                current_stretch += blend * (candidate_stretch - current_stretch)
                # Scored as staying put, the same way the next candidate's
                # step will be judged against it. Scoring it against the pose
                # before (or, at the start, against nothing) mixed two
                # different questions and could freeze "Move smoothly".
                current_reward, breakdown = score(
                    current, current_stretch, current, current_stretch)
                if current_reward > best_reward:
                    best_reward = current_reward
                    if episode > 1:
                        note = "New best!"

            yield Episode(
                episode=episode,
                # The score of what it TRIED this episode, not the score it kept.
                # Reporting the kept score would make `reward` a monotonic line
                # identical to best_reward, and the chart's "score each try"
                # would be a lie — the whole point of showing it is that trying
                # things out is noisy.
                reward=candidate_reward,
                best_reward=best_reward,
                pose=current,
                per_joint_error=per_joint_error(current, goal),
                exploration=round(sigma / 36.0, 3),
                done=episode == episodes,
                note=note,
                match=match_of(current, current_stretch),
                stretch=round(current_stretch, 4),
            )
