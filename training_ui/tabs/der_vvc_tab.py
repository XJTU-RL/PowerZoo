"""DerVVC 配置页，直接复用公共 YAML 配置。"""

from training_ui.tabs.base_tab import BaseEnvironmentTab


class DerVVCTab(BaseEnvironmentTab):
    env_name = "der_vvc"
    tab_label = "DerVVC"
