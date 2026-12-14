# 配置使用与扩展

训练命令和 Python 接口都使用 [ConfigLoader](../utils/config_pipeline.py)。日常实验先检查最终值，再保存快照。不同控制方式的命令与适用范围见[训练入口](training-entrypoints.md)。

## 预览一个实验

从仓库根目录运行。以下命令不会启动训练。

```bash
python scripts/train.py --config configs/experiments/vvc_13bus_smoke.yaml --print-config
python scripts/train.py --config configs/experiments/vvc_13bus_smoke.yaml --explain env.voltage_min
python scripts/train.py --config configs/experiments/vvc_13bus_smoke.yaml --set seed.seed=0 --set env.voltage_min=0.94 --save-config results/preview.yaml --validate-config
```

`--print-config` 显示最终参数，`--explain` 追踪单个字段的来源，`--validate-config` 检查类型和参数组合。单独使用 `--save-config` 会保存后继续训练。选择已登记的 VVC 多智能体算法时，入口还会核对静态兼容性。要核验电路求解和设备响应，须另跑物理检查。

用 Python 读取同一组参数时，可将点分路径传给 `overrides`。

```python
from utils.config_pipeline import ConfigLoader

cfg = ConfigLoader().load(
    experiment="configs/experiments/vvc_13bus_smoke.yaml",
    overrides={"seed.seed": 0, "env.voltage_min": 0.94},
)
print(cfg.explain("env.voltage_min"))
```

## 实验文件与覆盖顺序

为同一环境新建实验，在 `configs/experiments/` 添加只写差异的 YAML。例如下列配置选择 IEEE13、HAPPO 和共享短训练预设。

```yaml
run: {algo: happo, env: vvc, exp_name: voltage_trial}
system_ref: 13Bus
training_ref: smoke
env:
  max_episode_steps: 24
  voltage_min: 0.94
```

`--algo`、`--env`、`--exp-name` 优先于实验文件的 `run`。使用这些选项选择任务，`--set run.*` 会被拒绝。加载器先确定最终引用，再按下表顺序合并，后面的同名值优先。

| 顺序 | 来源 | 用途 |
| --- | --- | --- |
| 1 | `configs/algos_cfgs/` 或插件默认配置、环境 dataclass | 算法默认值、环境字段和类型 |
| 2 | `--algo-config` | 可选算法覆盖 |
| 3 | `system_ref` 对应的 `configs/systems/` | 模型路径、设备动作分辨率、约束和基准权重 |
| 4 | `configs/envs_cfgs/` | 环境或预设，可包含推荐训练参数 |
| 5 | `training_ref` 对应的 `configs/training/` | 共享训练设置，只接受算法参数节 |
| 6 | `--env-config` | 可选环境覆盖 |
| 7 | `--config`，随后是 Python 的 `values` | 当前实验的差异 |
| 8 | `--set` 或 Python 的 `overrides` | 单次运行的显式字段覆盖 |

`--system` 优先选择系统引用，后续环境与实验中显式指定的值仍可覆盖系统配置。切换系统后检查 `system_name`、`dss_folder` 和 `dss_file` 的最终组合。相对配置路径从项目根目录解析，输出路径从启动目录解析。

映射逐键合并，列表和标量整体替换。空映射不会清除已有子项。完整列表可由命令行覆盖，不能通过数字下标逐项修改。重复键、未知字段、缺失引用和非法 `null` 都会报错。值按安全 YAML 语法解析，无穷大写成 `.inf`。旧 JSON 和旧界面快照只转换已知格式；重放报错时，核对原代码版本、字段和配置来源。

## 采样、时长与种子

| 参数 | 作用 |
| --- | --- |
| `train.episode_length` | 同步 MARL 每个训练环境每次采样步数，可跨多个回合 |
| `env.max_episode_steps` | 单个回合的步数上限 |
| `model.data_chunk_length` | 启用循环策略时，采样长度须为分块长度的整数倍 |
| `train.n_rollout_threads`、`eval.n_eval_rollout_threads` | 训练与评估环境数 |
| `seed.seed` | 全局基础种子，接受 0。不要用 `--set env.seed` 单独覆盖 |
| `device.cuda` | 选择 CUDA，用 `python scripts/check_runtime.py --train --require-cuda` 核验设备 |
| `render.use_render` | 进入渲染模式 |

同步环境在各自的 worker 中初始化。训练、评估和渲染种子分别按 `seed + rank*1000`、`seed*50000 + rank*10000` 和 `seed*60000` 计算，均对 `2**32` 取模。需要固定 Python 的哈希种子时，在启动解释器前设置 `PYTHONHASHSEED`。

## 环境参数如何影响物理行为

- [VVC](vvc-physics.md) 根据 `voltage_basis` 选择相电压或线间电压，`voltage_min`、`voltage_max` 指定范围。调压器与储能的动作分辨率由 `reg_act_num` 和 `bat_act_num` 决定。设备数量、容量和相别以 DSS 为准。
- [DerVVC](der-vvc-data-runtime.md) 通过 `pv_control_enabled` 和 `pv_act_num` 选择光伏动作。越限报告使用电压上下限，CMDP 电压成本使用区间中心与 `voltage_threshold`。奖励权重、控制成本、平滑项与拉格朗日开关见 [DerVVCConfig](../envs/der_vvc/base_env/env_config.py)。
- [DSR](dsr-physics.md) 通过 `data` 选择故障清单、划分和摘要，`control_groups` 绑定线路或负荷，`priorities` 绑定负荷权重。区分实际交付电量与满足约束的合格服务量。
- [District](district-physics.md) 通过 `regions` 绑定设备与母线，`market` 和 `costs` 定义分时电价与控制代价。改变拓扑需要同步核对 DSS。
- [CBESS](../utils/single_agent/README.md) 通过集中控制入口选择后端，`env.data_dir` 指定剖面目录。验证时核对 `env.split` 和数据摘要。
- [单配网 LFC](../envs/lfc/README.md) 用 `system` 选择 13Bus 或 34Bus，`dss_file` 选择模型，`f1` 至 `f7` 设定奖励权重。三馈线调频改用 [Research API](research-api.md)，在独立研究仓设置调度策略和实验协议。

## 快照与重放

`--save-config results/preview.yaml` 同时生成 `results/preview.sources.yaml`。前者带有 `config_kind: resolved`，后者记录字段来源和文件 SHA-256。普通训练在结果目录保存 `config.resolved.yaml`、`config.resolved.sources.yaml` 与兼容的 `config.json`。

若 `seed.seed_specify=false`，[启动准备](../utils/training_setup.py)会在训练前选择实际种子并在运行快照中固定。复跑时优先使用实际训练目录的快照。以下命令以预览快照为例，只验证重新加载与覆盖。

```bash
python scripts/train.py --config results/preview.yaml --set train.num_env_steps=480 --validate-config
```

解析快照时跳过系统引用、环境预设和共享训练预设，算法默认文件仍提供字段与类型。不能用 `--algo-config` 或 `--env-config` 重新选配置。快照只固定配置，复现仍需核对代码版本、DSS 模型、数据划分、输入摘要和权重。

## 扩展参数

新增环境预设放入 `configs/envs_cfgs/`。新增字段在实际消费方的 dataclass 中声明，通用解析器负责合并。新环境在[注册表](../utils/environment_registry.py)声明配置类与包装器，并登记对应日志器。公共训练入口要求算法提供 `seed`、`device`、`train`、`eval`、`render`、`model`、`algo` 和 `logger` 八个参数节。

核对参数来源后，再检查设备动作、观测或成本是否随字段变化。参见[参数行为测试](../tests/test_configuration_effects.py)和[脚本索引](../scripts/README.md)。
