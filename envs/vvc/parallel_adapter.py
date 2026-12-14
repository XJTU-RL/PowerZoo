"""VVC 同步设备环境的 PettingZoo Parallel 协议边界（基于通用 GridCommonParallelAdapter）。"""

from envs.grid_common.parallel_adapter import GridCommonParallelAdapter


class VVCParallelAdapter(GridCommonParallelAdapter):
    """接收一个 VVCEnv，由该适配器独占并关闭该环境。"""

    metadata = {"name": "powerzoo_vvc_parallel_v0", "render_modes": []}

    def __init__(self, wrapper):
        super().__init__(wrapper, strict_device_layout=True)
