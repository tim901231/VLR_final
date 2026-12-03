"""Slide 3: what the policy's vision encoder learns during BC and PPO (report/slides/rl_probe_curve.png)."""
import os
from make_slide_assets import OUT, layout

TITLE = "The policy's vision learns the state during imitation, not RL"
SUB = "Linear state probe on the policy CNN at every checkpoint: BC on 100 expert games, then PPO (soup_rush, follow camera)"
BULLETS = ["BC builds the state into the CNN: probe 0.20 → 0.63. Chef location is learned first.",
           "PPO raises the game score 5× (72 → 357, the expert's level) while the probe stays flat at 0.60.",
           "PPO barely changes the features: 95% similar to the end of BC.",
           "Far below a CNN trained to read the state (0.98): the policy keeps only what it needs to act."]

if __name__ == "__main__":
    layout(os.path.join(OUT, "slide3_layout.png"), TITLE, SUB,
           [("rl_probe_curve.png", (40, 145, 1330, 1040), "rl_probe_curve.png")],
           "Takeaways", BULLETS, (1370, 175), 34)
