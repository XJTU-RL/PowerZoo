"""各交互接口只负责复位与推进，统一按场景收集已结算的状态。"""

import numpy as np

from evaluation.baselines import check_vvc_reference, sequential_actions
from evaluation.metrics import EpisodeMetrics


def _collect(core, seeds, reset, advance, on_step=None):
    rows = []
    for index, seed in enumerate(seeds):
        observation = reset(index, seed)
        metrics = EpisodeMetrics(core, index, seed)
        for step in range(core.horizon):
            observation, reward, done, info = advance(observation, step == 0)
            metrics.record(core, info, reward)
            if on_step is not None:
                on_step(core, info, reward)
            if done:
                break
        rows.append(metrics.finish())
    return rows


def marl(wrapper, policy, seeds, on_step=None):
    def reset(index, seed):
        obs, _, avail = wrapper.reset(load_profile_idx=index, seed=seed)
        return obs, avail

    def advance(observation, first):
        obs, avail = observation
        obs, _, rewards, dones, infos, avail = wrapper.step(policy(obs, avail, first))
        return (obs, avail), float(rewards[0][0]), all(dones), infos[0]

    return _collect(wrapper.env, seeds, reset, advance, on_step)


def native(core, seeds):
    check_vvc_reference(core)

    def advance(observation, first):
        info = core.step_native_reference()
        return None, None, info.get("physical_failure", False), info

    return _collect(core, seeds, lambda i, s: core.reset(load_profile_idx=i, seed=s), advance)


def centralized(adapter, model, seeds, on_step=None):
    def reset(index, seed):
        return adapter.reset(seed=seed, options={"scenario_index": index})[0]

    def advance(obs, first):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = adapter.step(action)
        return obs, reward, terminated or truncated, info

    return _collect(adapter.core, seeds, reset, advance, on_step)


def sequential(env, seeds, *, baseline=None, predict=None):
    def advance(obs, first):
        if predict:
            leader = predict(0, obs)
            states = env.publish_price(leader)
            followers = [predict(i, state) for i, state in enumerate(states, 1)]
        else:
            leader, followers = sequential_actions(baseline, env.action_spaces)
            env.publish_price(leader)
        obs, utilities, done, info = env.respond(followers)
        return obs, float(np.sum(utilities)), done, info

    return _collect(env, seeds, lambda i, s: env.reset(load_profile_idx=i, seed=s), advance)
