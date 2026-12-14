"""已有 OpenDSS 调用者兼容入口。新调用者通过 open_distribution 装配后端。"""

from powerzoo.backends.opendss.factory import NETWORKS, create
from powerzoo.backends.opendss.diagnosis import diagnose
from powerzoo.backends.opendss.experiment import experiment
from powerzoo.backends.opendss.modeling import FIELDS
from powerzoo.backends.opendss.equipment import read_curve
from powerzoo.backends.opendss.record import PairedRecording
from powerzoo.contracts.replay import validate

__all__ = [
    "NETWORKS",
    "create",
    "diagnose",
    "experiment",
    "FIELDS",
    "read_curve",
    "PairedRecording",
    "validate",
]
