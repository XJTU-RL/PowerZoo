# PowerZoo Assets · Microcity 1.0.0

这是可单独复制或拆仓的纯数据包工程。Python 3.10+ 标准库即可构建，构建过程只读取显式目录文件。开发演示使用原创配色和假设设备参数。禁止收录权重、实验结果、未获授权的真实量测、研究目录、论文或外部脚本。

在本目录运行：

```powershell
python -S pack.py
python -S pack.py --output dist/microcity-1.0.0.json
python -S -m unittest discover -s checks -p "check_*.py"
```

将输出的 JSON 及同名 .sha256 一起交给消费者。Studio 接收本机命令行参数 `--assets <JSON>`，无需 Assets 的 Python 代码。SHA-256 用于检测传输损坏，不代替来源审核。只加载可信包。移除参数即回到内置默认资源。

## v1 数据契约

| 字段 | 约定 |
|---|---|
| schema | 整数 1，结构发生不兼容变化时升级 |
| id / version / source | 稳定包标识、三段版本、来源与假设 |
| palettes | 每项含唯一 name 及 roofs、offices 两组颜色，1–16 个 #RRGGBB 值，只改变建筑外观 |
| presets | 每项含唯一 name、原生类别 kind 和 values 数值映射。当前模板为 Load、Storage、Capacitor |
| values | 设备原生量。kW、kvar、kVA、kWhRated 和百分比等按模型属性定义。禁止输入路径、表达式、DSS 命令和控制脚本 |

同版本内容应可重复构建。当前消费方接受不超过 256 KiB 的文件。此上限适合小型声明包。以后添加大型网格、材质和回放时需定义独立版本、分发校验与来源许可，不把二进制嵌入 catalog.json。

## 接手流程

只改资源时修改 catalog.json、更新来源和版本，运行独立检查，并用消费方做一次接入验证。新增物理类型由求解适配器先定义能力，然后在资源包登记参数。目录中不实现任何潮流规则，不推断接入母线或接线。消费者负责相别、单位、可写字段、额定值校验、隔离重编译及失败回退。一个预设展开成一条原子模型修改，导出方案保留展开值，重新导入不需要再次查找该包。
