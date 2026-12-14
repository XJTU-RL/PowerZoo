# LFC（OHASAC 论文算例）

- OpenDSS 配电网 + MATLAB/Simulink 输电网联合仿真，忠实移植自 OHASAC 论文实现；算例 `13Bus`（10 智能体）/ `34Bus`（20 智能体）。
- 联合仿真层需要本机 MATLAB R2024a~R2025b（含 Simscape Electrical / Specialized Power Systems）、对应版本的 `matlabengine` 和显示服务（Xvfb 即可）。无 MATLAB 的环境（CI）可正常 import 做配置与数据校验；物理联合仿真经 `python scripts/checks/check_lfc.py --matlab` 分层验收。
- 环境防御：worker 起引擎前复原 `LD_LIBRARY_PATH` 并剥离 cv2 注入的 `QT_*`/`SDL_*`（见 `lfc_env.py`）；LFC worker 强制 spawn，每个进程独立的 MATLAB 引擎与 DSS 会话。
- 数据只读：worker 构造时把 `IEEE9BusSystem/systems/<Bus>` 复制到临时工作区，生成物不落源目录。
- 算法 `ohasac`（`runners/ohasac_runner.py`）：HASAC + 次序网络（`algorithms/actors/order_agent.py`），次序决策经基类 `_agent_order` 钩子注入；次序缓冲与 `train.eval_interval` 的耦合关系见 `configs/algos_cfgs/ohasac.yaml`。
