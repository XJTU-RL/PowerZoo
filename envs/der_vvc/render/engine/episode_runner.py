"""DerVVC回放仅补充CMDP快照，物理和动作适配复用公共运行器。"""

from envs.grid_common.episode_runner import DeviceEpisodeRunner
from envs.der_vvc.render.data.snapshot_assembler import assemble_snapshot


class DerVVCEpisodeRunner(DeviceEpisodeRunner):
    def _make_core(self):
        from envs.der_vvc.base_env.runtime_env import Env
        from envs.der_vvc.base_env.env_config import DerVVCConfig

        cfg = (
            self.config
            if isinstance(self.config, DerVVCConfig)
            else DerVVCConfig.from_dict(self.config)
        )
        return Env(self.project_root, cfg)

    def _snapshot(self, env, step, actions, rewards, infos):
        return assemble_snapshot(env, step, actions, rewards, infos)
