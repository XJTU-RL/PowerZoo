# 多配网调频回放 · LFC Credit R5.2

渲染器从 [display-v1.json](../scenarios/lfc/multifeeder/display-v1.json) 读取本版本约定。研究仓导出器随每条 JSONL 的首行 manifest 提供同样的字段和数据来源。数据采用 UTF-8，可 gzip 压缩。旧版没有此 schema，仍按旧的 60 Hz、1 秒执行段读取。未知版本应提示不兼容。

| 内容 | 解释 |
|---|---|
| manifest | schema、时钟、单位、控制方法 arm、事件增量 step_mw、频率来源、站号到主网母线的映射 |
| frequency_trace | samples 为完整的 [秒,Hz] 数组，0 到 100 秒闭区间，每 20 ms 一点，共 5001 点。频率最低值应从这里求 |
| hold | slot 从 0 到 999。主网接收的功率保持在 [write_s,end_s)，长度 0.1 秒。第一段是起始工作点。issued_s 表示控制指令来源时刻，device_s 表示执行起点，缺失为 null |
| complete | holds 和 frequency_samples 是最终计数，缺失或不一致须拒绝 |

- 频率图与功率图共用以秒计的横轴。hold.frequency 仅为该段起点的频率快照。独立下垂使用快层本地频率，不应把观察用慢层记录画成实际派单。主网最后 100 s 的测量仍在频率序列中，终点新算出的功率未进入任何保持段。
- 研究侧原值为 MW。导出时 request、delivered、actual 的 battery_kw、pv_kw、pv_delta_kw 统一换算为 kW，前端不再乘 1000。battery_kw 为站内合计，pv_kw 含基线，pv_delta_kw 是增发量。缺少单机量测就保留缺测。正值支援表示减少进口。下调时缺口用 max(0, |请求| − sign(请求) × 实交)，无请求时另计残余出力。
- 用站名做键。研究数组顺序为 IEEE13、IEEE37、IEEE34，旧界面为 IEEE34、IEEE13、IEEE37。速率按 hold_s × 1000 / 倍速计算，跳帧和图表索引按时间戳定位。内部求解步长与画面刷新周期互相独立。
- 策略显示用 manifest.arm。none 无支援，fixed 固定比例，droop 本地下垂，adaptive 按能力重新分配。频率来源 bus8 为原生主网测点，coi 为三机等值惯量中心。R5.2 时钟诊断沿用固定波形，不应展示成重新训练的 PPO。
