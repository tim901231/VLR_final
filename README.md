![MDP python tests](https://github.com/HumanCompatibleAI/overcooked_ai/workflows/.github/workflows/pythontests.yml/badge.svg) ![overcooked-ai codecov](https://codecov.io/gh/HumanCompatibleAI/overcooked_ai/branch/master/graph/badge.svg) [![PyPI version](https://badge.fury.io/py/overcooked-ai.svg)](https://badge.fury.io/py/overcooked-ai) [!["Open Issues"](https://img.shields.io/github/issues-raw/HumanCompatibleAI/overcooked_ai.svg)](https://github.com/HumanCompatibleAI/minerl/overcooked_ai) [![GitHub issues by-label](https://img.shields.io/github/issues-raw/HumanCompatibleAI/overcooked_ai/bug.svg?color=red)](https://github.com/HumanCompatibleAI/overcooked_ai/issues?utf8=%E2%9C%93&q=is%3Aissue+is%3Aopen+label%3Abug) [![Downloads](https://pepy.tech/badge/overcooked-ai)](https://pepy.tech/project/overcooked-ai)
[![arXiv](https://img.shields.io/badge/arXiv-1910.05789-bbbbbb.svg)](https://arxiv.org/abs/1910.05789)

# Overcooked-AI 🧑‍🍳🤖

<p align="center">
  <!-- <img src="overcooked_ai_js/images/screenshot.png" width="350"> -->
  <img src="./images/layouts.gif" width="100%"> 
  <i>5 of the available layouts. New layouts are easy to hardcode or generate programmatically.</i>
</p>

## Introduction 🥘

Overcooked-AI is a benchmark environment for fully cooperative human-AI task performance, based on the wildly popular video game [Overcooked](http://www.ghosttowngames.com/overcooked/).

The goal of the game is to deliver soups as fast as possible. Each soup requires placing up to 3 ingredients in a pot, waiting for the soup to cook, and then having an agent pick up the soup and delivering it. The agents should split up tasks on the fly and coordinate effectively in order to achieve high reward.

You can **try out the game [here](https://humancompatibleai.github.io/overcooked-demo/)** (playing with some previously trained DRL agents). To play with your own trained agents using this interface, or to collect more human-AI or human-human data, you can use the code [here](https://github.com/HumanCompatibleAI/overcooked_ai/tree/master/src/overcooked_demo). You can find some human-human and human-AI gameplay data already collected [here](https://github.com/HumanCompatibleAI/overcooked_ai/tree/master/src/human_aware_rl/static/human_data).

**NOTE + LOOKING FOR CONTRIBUTORS:** DRL and BC implementations are now deprecated. We used to include code for training BC and PPO agents in the `human_aware_rl` directory. See [this issue](https://github.com/HumanCompatibleAI/overcooked_ai/issues/162) for more details.

This benchmark was build in the context of a 2019 paper: *[On the Utility of Learning about Humans for Human-AI Coordination](https://arxiv.org/abs/1910.05789)*. Also see our [blog post](https://bair.berkeley.edu/blog/2019/10/21/coordination/).

## Research Papers using Overcooked-AI 📑


- Carroll, Micah, Rohin Shah, Mark K. Ho, Thomas L. Griffiths, Sanjit A. Seshia, Pieter Abbeel, and Anca Dragan. ["On the utility of learning about humans for human-ai coordination."](https://arxiv.org/abs/1910.05789) NeurIPS 2019.
- Charakorn, Rujikorn, Poramate Manoonpong, and Nat Dilokthanakul. [“Investigating Partner Diversification Methods in Cooperative Multi-Agent Deep Reinforcement Learning.”](https://www.rujikorn.com/files/papers/diversity_ICONIP2020.pdf) Neural Information Processing. ICONIP 2020.
- Knott, Paul, Micah Carroll, Sam Devlin, Kamil Ciosek, Katja Hofmann, Anca D. Dragan, and Rohin Shah. ["Evaluating the Robustness of Collaborative Agents."](https://arxiv.org/abs/2101.05507) AAMAS 2021.
- Nalepka, Patrick, Jordan P. Gregory-Dunsmore, James Simpson, Gaurav Patil, and Michael J. Richardson. ["Interaction Flexibility in Artificial Agents Teaming with Humans."](https://www.researchgate.net/publication/351533529_Interaction_Flexibility_in_Artificial_Agents_Teaming_with_Humans) Cogsci 2021.
- Fontaine, Matthew C., Ya-Chuan Hsu, Yulun Zhang, Bryon Tjanaka, and Stefanos Nikolaidis. [“On the Importance of Environments in Human-Robot Coordination”](http://arxiv.org/abs/2106.10853) RSS 2021.
- Zhao, Rui, Jinming Song, Hu Haifeng, Yang Gao, Yi Wu, Zhongqian Sun, Yang Wei. ["Maximum Entropy Population Based Training for Zero-Shot Human-AI Coordination"](https://arxiv.org/abs/2112.11701). NeurIPS Cooperative AI Workshop, 2021.
- Sarkar, Bidipta, Aditi Talati, Andy Shih, and Dorsa Sadigh. [“PantheonRL: A MARL Library for Dynamic Training Interactions”](https://iliad.stanford.edu/pdfs/publications/sarkar2022pantheonrl.pdf). AAAI 2022.
- Ribeiro, João G., Cassandro Martinho, Alberto Sardinha, Francisco S. Melo. ["Assisting Unknown Teammates in Unknown Tasks: Ad Hoc Teamwork under Partial Observability"](https://arxiv.org/abs/2201.03538).
- Xihuai Wang, Shao Zhang, Wenhao Zhang, Wentao Dong, Jingxiao Chen, Ying Wen and Weinan Zhang. NeurIPS 2024. [“ZSC-Eval: An Evaluation Toolkit and Benchmark for Multi-agent Zero-shot Coordination”](https://arxiv.org/abs/2310.05208v2).


## Installation ☑️

### Installing from PyPI 🗜

You can install the pre-compiled wheel file using pip.
```
pip install overcooked-ai
```
Note that PyPI releases are stable but infrequent. For the most up-to-date development features, build from source. We recommend using [uv](https://docs.astral.sh/uv/getting-started/installation/) to install the package, so that you can use the provided lockfile to ensure no minimal package version issues.


### Building from source 🔧

Clone the repo 
```
git clone https://github.com/HumanCompatibleAI/overcooked_ai.git
```

Using uv (recommended):
```
uv venv
uv sync
```


### Verifying Installation 📈

When building from source, you can verify the installation by running the Overcooked unit test suite. The following commands should all be run from the `overcooked_ai` project root directory:

```
python testing/overcooked_test.py
```




If you're thinking of using the planning code extensively, you should run the full testing suite that verifies all of the Overcooked accessory tools (this can take 5-10 mins): 
```
python -m unittest discover -s testing/ -p "*_test.py"
```

See this [notebook](Overcooked%20Tutorial.ipynb) for a quick guide on getting started using the environment.

## 3D Renderer (pixel observations) 🎥

`overcooked_ai_py/visualization/renderer_3d.py` renders game states as stylised 3D images for vision-based agents. The game logic is unchanged (still the grid MDP); only the observation is rendered. It runs headless on the GPU (moderngl + EGL).

<p align="center">
  <img src="./images/renderer_3d/cramped_room_hud.png" width="49%">
  <img src="./images/renderer_3d/follow_camera.png" width="49%">
</p>

```python
from overcooked_ai_py.visualization.renderer_3d import Renderer3D

r = Renderer3D(mdp, width=128, height=128)            # camera follows the players' midpoint
img = r.render(state)                                 # (H, W, 3) uint8
img = r.render(state, prev_state, alpha=0.5)          # smooth interpolation between grid ticks
frames = r.render_transition(prev_state, state, substeps=4)
img = r.render(state, hud={"score": 40, "time_left": 87})  # optional HUD (demo only)

r = Renderer3D(mdp, 128, 128, device="cpu")           # software rendering (Mesa llvmpipe), no GPU
```

Useful options: `ss` (supersampling), `ao`, `outline`, `pitch_deg`, `scenery`, `camera` (`"follow"` default, `"fixed"` = whole kitchen), `min_view`, `follow_smooth` (0 = memoryless; call `reset_camera()` per episode otherwise), `device` (`"gpu"` default, `"cpu"`; or set `OVERCOOKED_RENDER_DEVICE`).

Legibility aids for vision models (off by default): `grid_lines=True` outlines each floor cell,
`facing_marker=True` floats an arrow in the chef's colour above the head pointing where it faces,
`held_icon=True` repeats the held item, enlarged, above the head. `pitch_deg=90` gives a straight
top-down view (cell positions are unambiguous); the combination is the easiest to read:
`Renderer3D(mdp, camera="fixed", pitch_deg=90, grid_lines=True, facing_marker=True, held_icon=True)`.

All renderers in a process share one headless EGL context, so several envs per process are fine. Use the `spawn` (or `forkserver`) start method for subprocess vector envs, or create renderers only inside the workers.

Demo video + FPS benchmark (needs `pip install moderngl imageio-ffmpeg`):
```
cd scripts && python render3d_demo.py --layout cramped_room --camera follow
```
Outputs go to `renders/`.

Parallel throughput (env step + 128x128 render, `ss=2`, follow camera, Ryzen 9 7950X + RTX 5090):

| device | 1 worker | 16 workers (total) |
|---|---|---|
| GPU (EGL) | ~2.8k fps | ~9k fps (plateaus from ~4 workers) |
| CPU (llvmpipe, 1 thread/worker) | ~35 fps | ~290 fps (~410 with `ss=1`) |

```
python scripts/bench_parallel.py --workers 1 4 8 16            # GPU
python scripts/bench_parallel.py --device cpu --lp-threads 1    # CPU
```

## RL training + demonstration data (`overcooked_rl`) 🏋️

`src/overcooked_rl` adds a PyTorch PPO self-play trainer, a scripted expert, a turn-based play tool and a trajectory format. Install with the `rl` extra (torch 2.7; conflicts with the TF-based `harl` extra):

```
uv sync --extra rl
uv run python -m pytest testing/overcooked_rl_test.py -q
```

The env wrapper (`envs.py`) exposes both chefs at once: one shared policy acts for both from egocentric observations: `featurized` (96-d vector, MLP), `lossless` (W×H×26 grid, small CNN) or `pixels` (64×64 RGB from the 3D renderer, Nature-CNN). For pixels, chef *i*'s image is rendered with chef *i* drawn as player 0, so "me" is always the blue chef (2 renders per step, ~1.8k env steps/s on 8 CPUs). By default it uses `old_dynamics=True` (soup auto-cooks at 3 onions, as in the 2019 benchmark); pass `--old-dynamics false` / `--new-dynamics` for the INTERACT-to-cook variant.

**PPO (sparse team reward by default)**
```
uv run python -m overcooked_rl.ppo --layout cramped_room --reward sparse --total-timesteps 5000000
uv run python -m overcooked_rl.ppo --layout cramped_room --reward sparse --obs-type lossless          # grid CNN
uv run python -m overcooked_rl.ppo --layout cramped_room --reward sparse --obs-type pixels            # visual
uv run python -m overcooked_rl.ppo --layout counter_circuit_o_1order --reward shaped        # annealed shaping
uv run python -m overcooked_rl.ppo --layout ... --init-from runs/bc_x/bc.pt                # warm start from BC
uv run python -m overcooked_rl.evaluate --policy runs/<run>/best.pt --episodes 20 --video eval.mp4
```
Runs log to `runs/<name>/` (tensorboard, `metrics.jsonl`, `best.pt`, `latest.pt`, 3D eval video). Sparse PPO solves cramped_room (240 = 12 soups/episode) in ~1.5M env steps (~3 min on 8 CPUs).

**Division of labour: macro actions, MAPPO, idle penalty**
```
# the policy picks one of 7 sub-tasks per chef (get onion/dish, put onion, get soup, serve, place, wait);
# the scripted planner's motion code walks there; a chef decides again when its sub-task ends (semi-MDP)
uv run python -m overcooked_rl.ppo --layout coordination_ring --level subtask --num-steps 256 --total-timesteps 3000000
uv run python -m overcooked_rl.ppo --layout coordination_ring --level subtask --critic central   # MAPPO critic
uv run python -m overcooked_rl.ppo --layout coordination_ring --level subtask --idle-penalty 0.05
# less hand-written structure: each chef plans its own path, no action masks, or "walk to tile k and interact"
uv run python -m overcooked_rl.ppo --layout coordination_ring --level subtask --planner decentral --subtask-mask false
uv run python -m overcooked_rl.ppo --layout coordination_ring --level tile --planner decentral --subtask-mask false
```
With the sparse reward and one seed, sub-task PPO beat the scripted planner (same motion code) on forced_coordination (314 vs 211), coordination_ring (326 vs 220), counter_circuit (234 vs 170) and asymmetric_advantages (480 vs 380), and tied it on cramped_room (240 vs 237). The MAPPO critic and the idle penalty did not raise scores at either level, and the penalty stopped primitive-level sparse PPO from learning at all. Removing the shared planner or the masks cost at most about 3 soups; the tile level needed 0.4–2.3M steps to its first soups instead of 0.02–0.2M, and primitive moves never served a soup on counter_circuit in 15M steps.

**Trained checkpoints** are in [`checkpoints/`](checkpoints/README.md) (best policy per kitchen, plus the best state and pixel policies), e.g.
```
uv run python -m overcooked_rl.evaluate --policy checkpoints/subtask_coordination_ring.pt --episodes 10 --video ring.mp4
```

**Scripted policy + data collection**
```
uv run python -m overcooked_rl.evaluate --policy scripted --layout cramped_room
uv run python -m overcooked_rl.collect --policy scripted --layout cramped_room --episodes 100 \
    --epsilon 0 0.05 0.1 0.2 --out data/trajectories/cramped_room/claude_scripted
uv run python -m overcooked_rl.trajectory data/trajectories          # dataset summary
uv run python -m overcooked_rl.bc --data data/trajectories/cramped_room/claude_scripted --out runs/bc_cramped
uv run python -m overcooked_rl.bc --obs-type pixels --data data/trajectories/forced_coordination/claude_scripted \
    --out runs/bc_fc_pixels                                         # visual BC (ego views re-rendered from states)
```
Each episode is an `.npz` with `actions (T,2)`, `rewards`, `shaped_rewards`, `obs_featurized (T,2,96)`, `obs_lossless (T,2,W,H,26)`, plus the full JSON state sequence. `trajectory.render_pixels(path, 64, 64)` re-renders any episode with the 3D renderer, so pixel observations for a visual policy can be generated from existing data.

**Playing by hand / with macros** (session persists between calls; `repl` is interactive)
```
uv run python -m overcooked_rl.play new --layout cramped_room
uv run python -m overcooked_rl.play act --p0 "rri" --p1 "u.i"                # u d l r . i per step
uv run python -m overcooked_rl.play macro --p0 "onion pot dish soup serve" --p1 "onion pot onion pot"
uv run python -m overcooked_rl.play undo 3
uv run python -m overcooked_rl.play save --out data/trajectories/cramped_room/human_play
uv run python -m overcooked_rl.play repl --layout cramped_room
```

## Code Structure Overview 🗺

`overcooked_ai_py` contains:

`mdp/`:
- `overcooked_mdp.py`: main Overcooked game logic
- `overcooked_env.py`: environment classes built on top of the Overcooked mdp
- `layout_generator.py`: functions to generate random layouts programmatically

`agents/`:
- `agent.py`: location of agent classes
- `benchmarking.py`: sample trajectories of agents (both trained and planners) and load various models

`planning/`:
- `planners.py`: near-optimal agent planning logic
- `search.py`: A* search and shortest path logic

`overcooked_demo` contains:

`server/`:
- `app.py`: The Flask app 
- `game.py`: The main logic of the game. State transitions are handled by overcooked.Gridworld object embedded in the game environment
- `move_agents.py`: A script that simplifies copying checkpoints to [agents](src/overcooked_demo/server/static/assets/agents/) directory. Instruction of how to use can be found inside the file or by running `python move_agents.py -h`

`up.sh`: Shell script to spin up the Docker server that hosts the game 

`human_aware_rl` contains (NOTE: this is not supported anymore, see bottom of the README for more info):

`ppo/`:
- `ppo_rllib.py`: Primary module where code for training a PPO agent resides. This includes an rllib compatible wrapper on `OvercookedEnv`, utilities for converting rllib `Policy` classes to Overcooked `Agent`s, as well as utility functions and callbacks
- `ppo_rllib_client.py` Driver code for configuing and launching the training of an agent. More details about usage below
- `ppo_rllib_from_params_client.py`: train one agent with PPO in Overcooked with variable-MDPs 
- `ppo_rllib_test.py` Reproducibility tests for local sanity checks
- `run_experiments.sh` Script for training agents on 5 classical layouts
- `trained_example/` Pretrained model for testing purposes

`rllib/`:
- `rllib.py`: rllib agent and training utils that utilize Overcooked APIs
- `utils.py`: utils for the above
- `tests.py`: preliminary tests for the above

`imitation/`:
- `behavior_cloning_tf2.py`:  Module for training, saving, and loading a BC model
- `behavior_cloning_tf2_test.py`: Contains basic reproducibility tests as well as unit tests for the various components of the bc module.

`human/`:
- `process_data.py` script to process human data in specific formats to be used by DRL algorithms
- `data_processing_utils.py` utils for the above

`utils.py`: utils for the repo


## Raw Data :ledger:

The raw data used during BC training is >100 MB, which makes it inconvenient to distribute via git. The code uses pickled dataframes for training and testing, but in case one needs to original data it can be found [here](https://drive.google.com/drive/folders/1aGV8eqWeOG5BMFdUcVoP2NHU_GFPqi57?usp=share_link) 

## Deprecated: Behavior Cloning and Reinforcement Learning 





## Further Issues and questions ❓

If you have issues or questions, you can contact [Micah Carroll](https://micahcarroll.github.io) at mdc@berkeley.edu.