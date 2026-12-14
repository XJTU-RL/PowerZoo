"""仅从启动参数加载受信任的本地 VVC 权重，在线端不接受模型路径。"""

from copy import copy
import numpy as np

from evaluation.policies import load_policy, parameter_digest
from utils.centralized_cli import SingleAgentAdapter, load_model
from utils.config_pipeline import ConfigLoader
from utils.envs_tools import make_power_env
from utils.training_setup import prepare_run


class Controller:
    def __init__(self, mode, checkpoint, network="13Bus"):
        config = (
            checkpoint.with_suffix(".environment.yaml")
            if mode == "ppo"
            else checkpoint.parents[1] / "config.resolved.yaml"
        )
        cfg = ConfigLoader().load(experiment=str(config))
        prepare_run(cfg)
        if cfg.main_args["env"] != "vvc" or cfg.env_args["system_name"] != network:
            raise ValueError("在线策略与目标 VVC 网络不匹配")
        self.network = network
        model_cfg = cfg.algo_args["model"]
        if mode == "happo" and (
            cfg.main_args["algo"] != mode
            or any(
                model_cfg[k]
                for k in ("use_naive_recurrent_policy", "use_recurrent_policy")
            )
        ):
            raise ValueError("需要前馈 HAPPO 检查点")
        self.env = make_power_env("vvc", cfg.env_args, rank=0, seed=0)
        try:
            self._bind(mode, checkpoint, cfg)
        except Exception:
            self.close()
            raise

    def _bind(self, mode, checkpoint, cfg):
        env = self.env
        core = env.env
        env.reset()
        self.network_sha = core.circuit.model_sha256
        if (
            env.observation_mode != "global"
            or core.voltage_basis != "phase_to_neutral"
            or core.reg_act_num != 33
            or core.bat_act_num != 33
            or core.horizon != 24
            or core.circuit.step_seconds != 3600
            or core.component_names
            or core.pv_control_list
            or core.svg_names
            or core._obs_buses is not None
        ):
            raise ValueError("不兼容的 VVC 观测、时标或控制空间")
        kind, path, self.actor, modules = load_policy(
            checkpoint,
            cfg.main_args["algo"],
            cfg.algo_args,
            env,
            env.get_physics_manifest(),
        )
        self.central = mode == "ppo"
        if self.central:
            if kind != "centralized":
                raise ValueError("需要集中式 PPO 权重")
            self.adapter = SingleAgentAdapter(core, action_space_type="continuous")
            self.model = load_model(path, self.adapter, backend="sb3_ppo", cfg=cfg)
            modules = [self.model.policy]
        elif kind != "on_policy":
            raise ValueError("需要 HAPPO 权重")
        for module in modules:
            module.eval()
        self.digest = parameter_digest(modules)
        self._verify_encoding(core)

    def _verify_encoding(self, core):
        """从训练物理帧重建观测，拒绝字段顺序、符号或精度漂移。"""
        from .mapping import capture_state, catalog

        circuit = core.circuit
        frame = capture_state(
            circuit,
            catalog(circuit),
            (core.config.voltage_min, core.config.voltage_max),
            core.physical_state,
        )
        frame.update(
            trace=circuit.trace,
            weather=dict(sun=core.current_row[4] * 1000, panel=core.current_row[5]),
        )
        copy_core = self._context(frame)
        if not np.array_equal(core.get_obs(), copy_core.wrap_obs(copy_core.obs)):
            raise ValueError("在线观测与训练编码不一致")

    def close(self):
        self.env.close()

    def _context(self, frame):
        # 复用训练端编码器和设备顺序。只替换副本的观测，不推进训练环境。
        core = copy(self.env.env)
        circuit = core.circuit
        rows = frame["readings"]
        core.obs = dict(
            bus_voltages={
                name: [rows["Bus." + name]["voltage"][n] for n in phases]
                for name, phases in core.physical_state.voltages_pu.items()
            },
            cap_statuses={n: rows["Capacitor." + n]["state"] for n in core.cap_names},
            reg_statuses={
                n: (rows["RegControl." + n]["tap"] - r.mintap) / (r.maxtap - r.mintap)
                for n, r in circuit.regulators.items()
            },
            bat_statuses={
                n: [
                    rows["Storage." + n]["soc"],
                    -rows["Storage." + n]["powers"][0][0] / b.max_kw,
                ]
                for n, b in circuit.batteries.items()
            },
            pv_statuses={},
            svg_statuses={},
            power_loss_ratio=frame["losses"][0] / core.base_load_kw,
        )
        total, demand = np.zeros(3), np.zeros(3)
        for name, load in circuit.loads.items():
            i = core.dataset.group_for(name, core.config.data.load_groups)
            total[i] += load.kw
            demand[i] += frame["trace"]["Load." + name]["requested"]["kw"]
        w = frame["weather"] or {}
        core.current_row = [
            frame["seconds"],
            *(demand / total),
            w.get("sun", 0) / 1000,
            w.get("panel", 25),
        ]
        core.t = int(frame["seconds"] // circuit.step_seconds) % core.horizon
        return core

    def decide(self, frame):
        core = self._context(frame)
        obs = core.wrap_obs(core.obs)
        if self.central:
            raw = self.model.predict(obs, deterministic=True)[0]
            actions = self.adapter.device_actions(raw)
        else:
            raw = self.actor(
                [obs] * self.env.n_agents, self.env.get_avail_actions(), True
            )
            actions = np.asarray(raw).flatten().tolist()
        parts = iter(core._actions(actions))
        values = {"Capacitor." + n: int(next(parts)[0]) for n in core.controlled_caps}
        values.update(
            {"RegControl." + n: int(next(parts)[0]) for n in core.controlled_regs}
        )
        for name in core.bat_names:
            values["Storage." + name] = core._storage_action(name, next(parts))["kw"]
        return dict(
            weights=self.digest,
            prior_status={
                key: core.obs[key] for key in ("cap_statuses", "reg_statuses")
            },
            observation=obs.tolist(),
            outputs=np.ravel(raw).tolist(),
            buses=list(core.obs["bus_voltages"]),
            commands=values,
            centralized=self.central,
        )

    def score(self, before, after, *, settled_soc=None):
        core = self._context(after)
        previous = self._context(before).obs if "readings" in before else before
        if settled_soc is not None:
            core.t += 1
            for name, soc in settled_soc.items():
                core.obs["bat_statuses"][name][0] = soc

        def diff(field):
            return [
                abs(value - previous[field][n]) for n, value in core.obs[field].items()
            ]

        batteries = core.obs["bat_statuses"]
        total, terms = core._reward(
            diff("cap_statuses"),
            diff("reg_statuses"),
            [
                abs(soc - core.circuit.batteries[n].initial_soc)
                for n, (soc, _) in batteries.items()
            ],
            [max(0, p) for _, p in batteries.values()],
            [],
        )
        return dict(total=float(total), **terms)
