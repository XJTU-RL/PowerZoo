"""在临时目录中重建固定版本 IEEE13 的电气输入，不执行外部脚本。"""

from hashlib import sha256
import re

UPSTREAM = "9767d88cf8e7092e7d4132c8e93f15dfa5535f54"
RESEARCH = "8f90a7157683796a3bd47a033262bc1a4010ac238b73a1c811e867f79a106164"


def reference_input(path):
    text = path.read_text(encoding="utf-8")
    if sha256(text.encode()).hexdigest() != RESEARCH:
        raise ValueError("13Bus 输入已变化，请重新核对参考版差异")
    text = text.replace("Clear\n", "Clear\nSet DefaultBaseFrequency=60\n")
    text = re.sub(r"(?m)^New Storage\.batt1 .*?$", "", text)
    text = re.sub(r"(?m) +X[HL]T=[14]$", "", text)
    text = re.sub(r"(?m)^(New Transformer\.Reg[123]) ", r"\1 bank=reg1 ", text)
    for name, model in (("646", 2), ("652", 2), ("692", 5), ("611", 5)):
        text = re.sub(rf"(?m)^(New Load\.{name} .*?Model=)1 ", rf"\g<1>{model} ", text)
    path.write_text(text, encoding="utf-8", newline="\n")


def ratings(devices, network, changes):
    from powerzoo.core.operations import evidence

    custom = {}
    for edit in changes:
        if edit.get("kind") == "Line":
            custom["Line." + edit["name"]] = evidence(edit)
        if "NormAmps" in edit.get("values", {}):
            custom[edit.get("id") or "Line." + edit["name"]] = evidence(edit)
    for key, dev in devices.items():
        if dev["kind"] != "Line":
            continue
        grade, source = "未知", "模型来源待核"
        if key in custom:
            item = custom[key]
            grade, source = item["grade"], item["document"] + " · " + item["reviewer"]
        elif network == "13Bus" and dev["normal_a"] == 400:
            grade, source = "D", "OpenDSS 默认值"
        dev.update(
            rating_grade=grade,
            rating_source=f"{source} · {grade}"
            + (" · 用户核验声明" if grade in ("A", "B") else "，铭牌未核实"),
            rating_verified=grade == "A",
        )
