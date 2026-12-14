# 交互式配电网沙盘

从仓库根目录执行 `python -m envs.distribution_sandbox`，打开 [本机沙盘](http://127.0.0.1:8765/)。沙盘使用独立的 OpenDSS 工作副本，不修改原始电路文件。

## 手动推演

1. 选择 13Bus 或 34Bus。可直接使用原生网络，或选择[风光天气示例](../../docs/assets/distribution-sandbox/hybrid34.jpg)。天气与分类负荷用于构造可控工况，不能解释为实测值。
2. 在设备清单搜索母线、线路或设备，查看端口功率和分相电压。修改负荷倍率后预览，固定参考帧可以比较两次求解。
3. 在 13Bus 中选择 [Storage.batt1](../../docs/assets/distribution-sandbox/battery.jpg)，设定放电请求。预览不会推进时间，单步才结算电量。核对实测功率与 SOC，接近储能保留线时实交可能低于请求。

## 模型回放

点击[模型回放](../../docs/assets/distribution-sandbox/replay.jpg)，切换同一时刻的模型策略与保持策略。默认提供内置示例。使用自己的可信 VVC 检查点时，将 `MODELS` 指向对应权重目录，输出到新目录。

```bash
python scripts/eval.py --config configs/experiments/vvc_13bus_smoke.yaml --checkpoint "$MODELS" --split validation --episodes 1 --compare-baseline hold --sandbox --output results/sandbox_eval
python -m envs.distribution_sandbox --port 8767 --replay results/sandbox_eval/sandbox.json.gz
```

打开 [8767 端口的回放](http://127.0.0.1:8767/)。录制文件必须与检查点和分片匹配。该格式适用于 VVC 沙盘，多配网调频案例使用 [Research API](../../docs/research-api.md) 读取。

在默认服务运行期间，可另开终端执行 `python scripts/checks/check_distribution_sandbox_browser.py --output results/sandbox-check` 验证交互。需要 Playwright 和 Chrome。
