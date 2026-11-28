import os
import time
import random
import logging
import importlib

import numpy as np

from resco_benchmark.config.config import config as cfg
from resco_benchmark.utils.logs import parse_logs
from resco_benchmark.utils.utils import cleanup_log_dir
import resco_benchmark.utils.checkpoint as checkpoint
from resco_benchmark.multi_signal import MultiSignal
import resco_benchmark.mdp_options.states as states
import resco_benchmark.mdp_options.rewards as rewards
import resco_benchmark.config.optuna_objectives as objectives
from resco_benchmark.mdp_options.state_builder import StateBuilder, RewardBuilder

logger = logging.getLogger(__name__)


def main():
    if cfg.optuna_objective is not None:
        # TODO add DB setup instructions to docs (see optuna docs for now)
        import optuna

        if cfg.optuna_trials is not None:
            callbacks = [
                optuna.study.MaxTrialsCallback(
                    int(cfg.optuna_trials), states=(optuna.trial.TrialState.COMPLETE,)
                )
            ]
        else:
            callbacks = None

        study = optuna.create_study(
            study_name=cfg.run_name,
            storage="mysql+pymysql://root@localhost/optuna",  # TODO not root
            load_if_exists=True,
            sampler=optuna.samplers.CmaEsSampler(),
        )

        obj = getattr(objectives, cfg.optuna_objective)
        study.optimize(lambda trial: obj(trial, run_trial), callbacks=callbacks)
    else:
        start = time.time()
        run_trial()
        print("Time taken:", time.time() - start)


def resolve_mdp_option(module, name):
    """State or reward function by name. Optional hook: a dotted name "package.module.function" is imported from
    outside RESCO (e.g. a project package on PYTHONPATH); a plain name is looked up in RESCO's own module (upstream
    behaviour, unchanged)."""
    name = str(name)
    if "." in name:
        module_name, fn_name = name.rsplit(".", 1)
        return getattr(importlib.import_module(module_name), fn_name)
    return getattr(module, name)


def seed_everything(seed):
    """Seed Python, numpy and (if installed) torch, and make torch deterministic.
    SUMO is seeded per episode in MultiSignal."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    # Required by deterministic cuBLAS on CUDA >= 10.2; must be set before CUDA initialises
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def run_trial():
    print(f"cfg.run_name: {cfg.run_name}")
    if "torch_threads" in cfg and cfg.torch_threads:
        # Limit torch's intra-op threads (many runs share one machine); set OMP_NUM_THREADS in the environment too
        import torch

        torch.set_num_threads(int(cfg.torch_threads))
        logger.info(f"torch threads: {torch.get_num_threads()}")
    if cfg.seed is not None:
        seed_everything(int(cfg.seed))
        logger.info(f"Seeded python/numpy/torch with {cfg.seed}")
    if cfg.route is not None:
        cfg.route = str(os.path.join(os.path.dirname(__file__), cfg.route))

    if cfg == "grid4x4" or cfg == "arterial4x4":
        if not os.path.exists(cfg.route):
            raise EnvironmentError(
                "You must decompress environment files defining traffic flow"
            )

    alg = getattr(importlib.import_module("resco_benchmark.agents."+cfg.module), cfg.algorithm)
    state_fn = resolve_mdp_option(states, cfg.state)
    reward_fn = resolve_mdp_option(rewards, cfg.reward)

    if cfg.state == "state_builder":
        cfg.state_builder = StateBuilder(cfg.state_builder)
    if cfg.reward == "reward_builder":
        cfg.reward_builder = RewardBuilder(cfg.reward_builder)

    env = MultiSignal(state_fn, reward_fn)

    # Get agent id's, observation shapes, and action sizes from env
    agent = alg(env.obs_act)
    if cfg.load_model is not None:
        try:
            agent.load()
        except Exception as e:
            logger.error("Could not load model, are the RESCO parameters the same?", e)
            raise e

    if cfg.curriculum is None:
        adj_len = 1
    else:
        adj_len = len(cfg.curriculum)

    minimum_length = (
        cfg.episodes * adj_len
    )  # TODO test if cfg.testing is ok for curriculum

    # Evaluation of a frozen policy (eval_policy: folder written by policy_every; relative to RESCO's root)
    if "eval_policy" in cfg and cfg.eval_policy:
        if cfg.training or ("checkpoint" in cfg and cfg.checkpoint):
            raise ValueError("eval_policy needs training:False and no checkpoint")
        policy_path = cfg.eval_policy
        if not os.path.isabs(policy_path):
            policy_path = os.path.join(cfg.benchmark_path, policy_path)
        n = checkpoint.load_policy(policy_path, agent)
        agent.testing()
        logger.info(f"Evaluating frozen policy {policy_path} ({n} DQN(s)): greedy, no learning")
    policy_every = int(cfg.policy_every) if "policy_every" in cfg and cfg.policy_every else 0

    checkpointing = "checkpoint" in cfg and cfg.checkpoint
    start_episode = 0
    if checkpointing:
        start_episode = checkpoint.load_latest_checkpoint(cfg.run_path, agent, env)
        if start_episode:
            logger.info(f"Resumed from checkpoint after episode {start_episode}")

    terminated = False
    for episode in range(start_episode, minimum_length):
        episode_start = time.time()
        obs, info = env.reset()
        if terminated and cfg.delete_episode_logs:
            parse_logs()
        terminated = False
        while not terminated:
            act = agent.act(obs)
            obs, rew, terminated, truncated, info = env.step(act)
            agent.observe(obs, rew, terminated, info)

            if "init_ender" in cfg and cfg.init_ender:
                break

            if (
                terminated
                and env.cumulative_episode % cfg.save_frequency == 0
                and cfg.save_model
            ):
                agent.save()

        if "init_ender" in cfg and cfg.init_ender:
            break
        # Frozen policy for evaluation, written before the checkpoint so a resume after a crash rewrites it
        if policy_every and ((episode + 1) % policy_every == 0 or episode + 1 == minimum_length):
            checkpoint.save_policy(cfg.run_path, episode + 1, agent)
        if checkpointing:
            env.sumo_close()  # flush this episode's tripinfo/metrics before the checkpoint covers it
            checkpoint.save_checkpoint(cfg.run_path, episode + 1, agent, env, time.time() - episode_start)

    agent.testing()
    terminated = False
    for __ in range(cfg.testing):
        obs, info = env.reset()
        if terminated and cfg.delete_episode_logs:
            parse_logs()
        terminated = False
        while not terminated:
            act = agent.act(obs)
            obs, rew, terminated, truncated, info = env.step(act)
            agent.observe(obs, rew, terminated, info)

    if cfg.save_model:
        agent.save()
    if checkpointing:
        checkpoint.finalize(cfg.run_path, agent)
    env.close()
    if cfg.delete_episode_logs:
        cleanup_log_dir()
    return (
        parse_logs()
    )  # TODO scan json file for full results and return them for optuna objective evaluation


if __name__ == "__main__":
    main()
