"""Tests for src/overcooked_rl (env wrapper, models, scripted policy, play tool, trajectories, PPO).

Run:  uv run python -m pytest testing/overcooked_rl_test.py -q
"""

import json
import os
import tempfile
import unittest

import numpy as np
import torch

from overcooked_rl.envs import NUM_ACTIONS, EnvConfig, OvercookedSelfPlayEnv, SubprocVecEnv
from overcooked_rl.evaluate import RandomJointPolicy, run_episode
from overcooked_rl.models import ActorCritic
from overcooked_rl.play import PlaySession, dump, load
from overcooked_rl.scripted import ScriptedJointPolicy
from overcooked_rl.trajectory import episode_from_states, load_bc_dataset, load_episode, save_episode


class EnvTest(unittest.TestCase):
    def test_featurized_and_lossless_shapes(self):
        for obs_type, shape in [("featurized", (96,)), ("lossless", (5, 4, 26))]:
            env = OvercookedSelfPlayEnv(EnvConfig("cramped_room", horizon=10, obs_type=obs_type))
            obs = env.reset()
            self.assertEqual(obs.shape, (2, *shape))
            for t in range(10):
                obs, r, shaped, done, info = env.step([4, 4])
                self.assertEqual(shaped.shape, (2,))
            self.assertTrue(done)
            self.assertTrue(info["truncated"])
            self.assertEqual(info["episode"]["length"], 10)

    def test_idle_flags(self):
        env = OvercookedSelfPlayEnv(EnvConfig("cramped_room", horizon=3))
        env.reset()
        _, _, _, _, info = env.step([4, 4])  # both STAY
        np.testing.assert_array_equal(info["idle"], [1, 1])
        _, _, _, _, info = env.step([2, 4])  # chef 0 (1,2) moves east, chef 1 stays
        np.testing.assert_array_equal(info["idle"], [0, 1])
        _, _, _, done, info = env.step([4, 4])
        self.assertAlmostEqual(info["episode"]["idle_frac"], 5 / 6)

    def test_pixel_obs_ego_swap(self):
        env = OvercookedSelfPlayEnv(EnvConfig("cramped_room", obs_type="pixels", pixel_size=48))
        obs = env.reset()
        self.assertEqual(obs.shape, (2, 48, 48, 3))
        self.assertEqual(obs.dtype, np.uint8)
        # the two views show the same kitchen and differ only where the chefs are recoloured
        frac = (obs[0] != obs[1]).any(-1).mean()
        self.assertTrue(0 < frac < 0.1, frac)
        self.assertEqual([p.position for p in env.state.players], [(1, 2), (3, 1)])  # state untouched

    def test_egocentric_views_differ(self):
        env = OvercookedSelfPlayEnv(EnvConfig("cramped_room"))
        obs = env.reset()
        self.assertFalse(np.allclose(obs[0], obs[1]))

    def test_vec_env_autoreset(self):
        venv = SubprocVecEnv(EnvConfig("cramped_room", horizon=5), num_envs=2, num_workers=2)
        try:
            obs = venv.reset()
            self.assertEqual(obs.shape, (2, 2, 96))
            for t in range(5):
                obs, rew, shaped, dones, infos = venv.step(np.full((2, 2), 4))
            self.assertTrue(dones.all())
            self.assertIn("terminal_obs", infos[0])
            self.assertEqual([s.timestep for s in venv.get_states()], [0, 0])
        finally:
            venv.close()


class SubtaskTest(unittest.TestCase):
    @staticmethod
    def greedy(env, prefs):
        """First valid sub-task from each chef's preference list."""
        return [next(k for k in prefs[i] if env.mask[i][k]) for i in range(2)]

    def test_masks_and_division_of_labour(self):
        from overcooked_rl.subtasks import (GET_DISH, GET_ONION, GET_SOUP, PUT_ONION, SERVE, WAIT,
                                            SubtaskSelfPlayEnv)

        env = SubtaskSelfPlayEnv(EnvConfig("cramped_room", horizon=200, level="subtask"))
        self.assertEqual(env.mask.shape, (2, 7))
        self.assertTrue(env.decide.all())
        for i in range(2):  # empty-handed at the start: only fetching / waiting is possible
            self.assertEqual(set(np.flatnonzero(env.mask[i])), {GET_ONION, GET_DISH, WAIT})
        prefs = [[PUT_ONION, GET_ONION, WAIT], [SERVE, GET_SOUP, GET_DISH, WAIT]]
        done, durations = False, []
        while not done:
            obs, r, shaped, done, info = env.step(self.greedy(env, prefs))
            durations.append(info["duration"])
            self.assertTrue(info["decide"].any() or done)
        self.assertEqual(sum(durations), 200)
        self.assertGreaterEqual(info["episode"]["sparse_return"], 60)

    def test_split_kitchen_reachability(self):
        from overcooked_rl.subtasks import PLACE, PUT_ONION, SubtaskSelfPlayEnv

        env = SubtaskSelfPlayEnv(EnvConfig("forced_coordination", level="subtask"))
        # chef 1 (left room) fetches an onion; it can never reach a pot, only a hand-off counter
        while env.state.players[1].held_object is None:
            env.step([6, 0])
        if env.decide[1]:
            self.assertFalse(env.mask[1][PUT_ONION])
            self.assertTrue(env.mask[1][PLACE])

    def test_unmasked_invalid_choice_wastes_one_step(self):
        from overcooked_rl.subtasks import GET_ONION, SERVE, WAIT, SubtaskSelfPlayEnv

        env = SubtaskSelfPlayEnv(EnvConfig("coordination_ring", level="subtask", planner="decentral",
                                           subtask_mask=False))
        self.assertTrue(env.mask.all())
        _, _, _, _, info = env.step([SERVE, WAIT])  # chef 0 holds no soup
        self.assertEqual(info["duration"], 1)
        self.assertTrue(info["decide"][0])
        self.assertEqual(env.exec.history[-1][:2], (0, SERVE))
        self.assertFalse(env.exec.history[-1][4])
        env.step([GET_ONION, WAIT])

    def test_tile_level_walk_and_interact(self):
        from overcooked_rl.subtasks import SubtaskSelfPlayEnv

        env = SubtaskSelfPlayEnv(EnvConfig("cramped_room", level="tile", planner="decentral", subtask_mask=False))
        ex = env.exec
        self.assertEqual(ex.n, len(ex.tiles) + 1)
        onion = ex.tiles.index(ex.km.onion_disp[0])
        pot = ex.tiles.index(ex.km.pots[0])

        def run(option):  # chef 0 does `option`, chef 1 waits
            while True:
                _, _, _, _, info = env.step([option, ex.WAIT])
                if info["decide"][0]:
                    return

        run(onion)
        self.assertEqual(env.state.players[0].held_object.name, "onion")
        run(pot)
        self.assertIsNone(env.state.players[0].held_object)
        self.assertEqual(len(env.state.objects[ex.km.pots[0]].ingredients), 1)

    def test_subtask_policy_runs_as_joint_policy(self):
        from overcooked_rl.subtasks import NUM_SUBTASKS, SubtaskJointPolicy

        cfg = EnvConfig("coordination_ring", horizon=50, level="subtask")
        m = ActorCritic((120,), NUM_SUBTASKS, "mlp", critic_obs_shape=(240,))
        stats, ro = run_episode(OvercookedSelfPlayEnv(cfg), SubtaskJointPolicy(m, cfg, seed=0))
        self.assertEqual(len(ro["actions"]), 50)


class ModelTest(unittest.TestCase):
    def test_central_critic_and_mask(self):
        m = ActorCritic((96,), NUM_ACTIONS, "mlp", critic_obs_shape=(192,))
        x, cx = torch.randn(8, 96), torch.randn(8, 192)
        mask = torch.zeros(8, NUM_ACTIONS, dtype=torch.bool)
        mask[:, 2] = True
        a, logp, ent, v = m.act(x, mask=mask, critic_obs=cx)
        self.assertTrue((a == 2).all())
        self.assertEqual(v.shape, (8,))
        self.assertIsNone(m.act(x)[3])  # no critic obs -> no value (evaluation)

    def test_mlp_and_cnn(self):
        for arch, shape in [("mlp", (96,)), ("cnn", (5, 4, 26)), ("pixel", (64, 64, 3)), ("impala", (64, 64, 3))]:
            pix = arch in ("pixel", "impala")
            m = ActorCritic(shape, NUM_ACTIONS, arch, share_encoder=pix)
            x = torch.randint(0, 255, (8, *shape), dtype=torch.uint8) if pix else torch.randn(8, *shape)
            m.obs_norm.update(x)
            a, logp, ent, v = m.act(x)
            self.assertEqual(a.shape, (8,))
            self.assertEqual(v.shape, (8,))
            self.assertTrue(torch.isfinite(logp).all())


class ScriptedPolicyTest(unittest.TestCase):
    def test_scores_on_layouts(self):
        for layout, min_score in [("cramped_room", 200), ("coordination_ring", 160),
                                  ("asymmetric_advantages", 300), ("counter_circuit_o_1order", 120),
                                  ("forced_coordination", 160)]:  # needs counter hand-offs
            env = OvercookedSelfPlayEnv(EnvConfig(layout))
            stats, _ = run_episode(env, ScriptedJointPolicy(seed=0))
            self.assertGreaterEqual(stats["sparse_return"], min_score, layout)

    def test_new_dynamics(self):
        env = OvercookedSelfPlayEnv(EnvConfig("cramped_room", old_dynamics=False))
        stats, _ = run_episode(env, ScriptedJointPolicy(seed=0))
        self.assertGreaterEqual(stats["sparse_return"], 180)

    def test_random_policy_baseline(self):
        env = OvercookedSelfPlayEnv(EnvConfig("cramped_room", horizon=50))
        stats, ro = run_episode(env, RandomJointPolicy(0))
        self.assertEqual(len(ro["states"]), 51)
        self.assertEqual(len(ro["actions"]), 50)


class PlayAndTrajectoryTest(unittest.TestCase):
    def test_macros_deliver_undo_and_persist(self):
        sess = PlaySession(EnvConfig("cramped_room"))
        events, left = sess.run_macros("onion pot onion pot".split(), "onion pot dish soup serve".split(),
                                       until="all")
        self.assertEqual(sess.score, 20, "\n".join(events))
        t = sess.t
        sess.act("ur", "i.")
        self.assertEqual(sess.t, t + 2)
        sess.undo(2)
        self.assertEqual(sess.t, t)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "s.json")
            dump(sess, path)
            sess2 = load(path)
            self.assertEqual(sess2.state, sess.state)
            self.assertEqual(sess2.score, sess.score)

    def test_episode_roundtrip_and_bc_dataset(self):
        cfg = EnvConfig("cramped_room", horizon=40)
        env = OvercookedSelfPlayEnv(cfg)
        stats, ro = run_episode(env, ScriptedJointPolicy(seed=0))
        ep = episode_from_states(cfg, ro["states"], ro["actions"], ro["rewards"], ro["shaped"],
                                 {"source": "test"})
        with tempfile.TemporaryDirectory() as d:
            path = save_episode(os.path.join(d, "ep_00000.npz"), ep)
            back = load_episode(path, with_states=True)
            self.assertEqual(back["obs_featurized"].shape, (40, 2, 96))
            self.assertEqual(back["obs_lossless"].shape, (40, 2, 5, 4, 26))
            self.assertEqual(back["states"][-1], ro["states"][-1])
            self.assertEqual(back["meta"]["sparse_return"], stats["sparse_return"])
            np.testing.assert_array_equal(back["actions"], np.asarray(ro["actions"]))
            # stored obs must equal obs recomputed from the stored states
            np.testing.assert_allclose(back["obs_featurized"][7], env.observe(back["states"][7]))
            X, y, ids = load_bc_dataset(d)
            self.assertEqual(X.shape, (80, 96))
            self.assertEqual(y.shape, (80,))


class PPOSmokeTest(unittest.TestCase):
    def test_tiny_training_run(self):
        from overcooked_rl.ppo import PPOArgs, train

        with tempfile.TemporaryDirectory() as d:
            args = PPOArgs(horizon=20, num_envs=2, num_workers=2, num_steps=20, total_timesteps=80,
                           num_minibatches=2, update_epochs=1, out_dir=d, run_name="t", video=False,
                           device="cpu", reward="shaped")
            run_dir = train(args)
            self.assertTrue(os.path.exists(os.path.join(run_dir, "latest.pt")))
            lines = open(os.path.join(run_dir, "metrics.jsonl")).read().strip().splitlines()
            self.assertEqual(len(lines), 2)
            self.assertIn("ep_sparse_return", json.loads(lines[-1]))
            model, ckpt = ActorCritic.from_checkpoint(os.path.join(run_dir, "latest.pt"))
            self.assertEqual(ckpt["env_config"]["layout"], "cramped_room")

    def test_tiny_subtask_mappo_run(self):
        from overcooked_rl.evaluate import evaluate_checkpoint
        from overcooked_rl.ppo import PPOArgs, train

        with tempfile.TemporaryDirectory() as d:
            args = PPOArgs(horizon=30, num_envs=2, num_workers=2, num_steps=10, total_timesteps=60,
                           num_minibatches=2, update_epochs=1, out_dir=d, run_name="t", video=False,
                           device="cpu", level="subtask", critic="central")
            run_dir = train(args)
            m = json.loads(open(os.path.join(run_dir, "metrics.jsonl")).read().strip().splitlines()[-1])
            self.assertGreaterEqual(m["global_step"], 60)
            self.assertLess(m["decision_frac"], 1.0)  # chefs mid-sub-task are masked out
            res = evaluate_checkpoint(os.path.join(run_dir, "latest.pt"), episodes=1)
            self.assertIn("mean_sparse_return", res)


if __name__ == "__main__":
    unittest.main()
