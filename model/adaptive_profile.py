"""
Adaptive difficulty prototype for ECHOLANE.

The idea: instead of just raising speed over time, the game should learn
which lane a given player drifts toward and start taking that lane away.
This script prototypes the learning rule in isolation (no rendering, no
game loop) so the update math can be tuned and sanity-checked before it
gets ported into the browser runtime in index.html.

Model: an exponential moving average over which lane the player ends up
in after each wave. `alpha` controls how fast the belief updates; `sync`
is a 0..1 confidence score that ramps up the longer a run lasts and is
used in-game to decide how aggressively to exploit the belief.
"""

import random


class LanePreferenceModel:
    def __init__(self, lanes=3, alpha=0.18):
        self.lanes = lanes
        self.alpha = alpha
        self.pref = [1.0 / lanes] * lanes  # uniform prior
        self.waves_seen = 0

    def observe(self, chosen_lane):
        for l in range(self.lanes):
            target = 1.0 if l == chosen_lane else 0.0
            self.pref[l] = (1 - self.alpha) * self.pref[l] + self.alpha * target
        self.waves_seen += 1

    def sync(self, cap=0.85, ramp_waves=40):
        return min(cap, self.waves_seen / ramp_waves)

    def predicted_lane(self):
        return max(range(self.lanes), key=lambda l: self.pref[l])

    def biased_open_lane_weights(self):
        """
        Returns per-lane weight for "leave this lane open" decisions.
        As sync rises, the predicted (favorite) lane gets less likely
        to be left open, forcing the player off their habit.
        """
        s = self.sync()
        weights = []
        for l in range(self.lanes):
            weights.append(max(0.05, 1.0 - s * self.pref[l]))
        total = sum(weights)
        return [w / total for w in weights]


def simulate_player(bias_lane, lanes=3, waves=120, noise=0.25):
    """A synthetic player who prefers `bias_lane` but sometimes deviates."""
    model = LanePreferenceModel(lanes=lanes)
    correct_predictions = 0
    for i in range(waves):
        if random.random() < noise:
            actual = random.randrange(lanes)
        else:
            actual = bias_lane
        if i > 10 and model.predicted_lane() == actual:
            correct_predictions += 1
        model.observe(actual)
    accuracy = correct_predictions / max(1, waves - 10)
    return model, accuracy


if __name__ == "__main__":
    random.seed(7)
    print("Simulating synthetic players with a fixed lane habit...\n")
    for bias in range(3):
        model, acc = simulate_player(bias_lane=bias)
        print(f"player biased toward lane {bias}:")
        print(f"  learned preference  = {[round(p, 2) for p in model.pref]}")
        print(f"  predicted lane       = {model.predicted_lane()}")
        print(f"  prediction accuracy  = {acc:.0%}")
        print(f"  final sync           = {model.sync():.0%}")
        print(f"  open-lane weights    = {[round(w, 2) for w in model.biased_open_lane_weights()]}")
        print()
