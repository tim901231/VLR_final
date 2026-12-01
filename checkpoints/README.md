# Trained checkpoints

The best PPO policies from `src/overcooked_rl`, one seed each. Every file is the run's final `latest.pt`, the one its score was measured on. Each checkpoint stores its network and env config (layout, observation type, action level), so it needs no other flags:

```
uv run python -m overcooked_rl.evaluate --policy checkpoints/<file>.pt --episodes 10 [--video out.mp4]
```

Score is the mean sparse return over the 10 evaluation games run at the end of training, with sampled actions (20 points per soup, 400-step games, old dynamics). Re-check is the same 10-game evaluation of the file in this folder with the command above (seed 0); the two differ only through action sampling. One shared network plays both chefs.

| File | Kitchen | Actions | Input · network | Training | Score | Re-check |
|---|---|---|---|---|---|---|
| `subtask_forced_coordination.pt` | forced_coordination | 7 sub-tasks, planner walks | 96 features + sub-task state · MLP | PPO, sparse, 5M steps | 314 ± 9 | 316 ± 8 |
| `subtask_coordination_ring.pt` | coordination_ring | 7 sub-tasks, planner walks | 96 features + sub-task state · MLP | PPO, sparse, 3M | 326 ± 9 | 326 ± 18 |
| `subtask_counter_circuit.pt` | counter_circuit_o_1order | 7 sub-tasks, planner walks | 96 features + sub-task state · MLP | PPO, sparse, 3M | 234 ± 9 | 236 ± 8 |
| `subtask_cramped_room.pt` | cramped_room | 7 sub-tasks, planner walks | 96 features + sub-task state · MLP | PPO, sparse, 3M | 240 ± 0 | 240 ± 0 |
| `subtask_asymmetric_advantages.pt` | asymmetric_advantages | 7 sub-tasks, planner walks | 96 features + sub-task state · MLP | PPO, sparse, 3M | 480 ± 0 | 480 ± 0 |
| `tile_coordination_ring.pt` | coordination_ring | walk to 1 of 13 tiles + interact, each chef plans alone | 96 features + option state · MLP | PPO, sparse, 5M | 300 ± 0 | 300 ± 0 |
| `grid_shaped_forced_coordination.pt` | forced_coordination | 6 primitive moves | 5×5×26 grid · CNN | PPO, shaped reward annealed to sparse, 15M | 280 ± 0 | 280 ± 0 |
| `mlp_sparse_forced_coordination.pt` | forced_coordination | 6 primitive moves | 96 features · MLP | PPO, sparse, 10M | 260 ± 0 | 260 ± 0 |
| `mlp_sparse_coordination_ring.pt` | coordination_ring | 6 primitive moves | 96 features · MLP | PPO, sparse, 6.3M | 200 ± 0 | 200 ± 0 |
| `mlp_sparse_cramped_room.pt` | cramped_room | 6 primitive moves | 96 features · MLP | PPO, sparse, 4.6M | 239 ± 4 | 240 ± 0 |
| `mlp_bcppo_counter_circuit.pt` | counter_circuit_o_1order | 6 primitive moves | 96 features · MLP | BC on scripted games, then PPO sparse, 5M | 180 ± 0 | 180 ± 0 |
| `resnet_bcppo_forced_coordination.pt` | forced_coordination | 6 primitive moves | 64×64 pixels · ResNet (IMPALA) | BC on 61 games, then PPO sparse, 5M | 260 ± 0 | 260 ± 0 |
| `nature_sparse_cramped_room.pt` | cramped_room | 6 primitive moves | 64×64 pixels · Nature CNN | PPO, sparse, 4.4M | 240 ± 0 | 230 ± 30 |

For comparison, the hand-written scripted planner (`--policy scripted`) scores 211 on forced_coordination, 220 on coordination_ring, 170 on counter_circuit, 237 on cramped_room and 380 on asymmetric_advantages. The sub-task and tile policies use the same motion code as that planner.

Pixel policies need the 3D renderer (`overcooked_ai_py/visualization/renderer_3d.py`); `evaluate` runs every policy on CPU.
