"""Native three-feeder resources, each with its own OpenDSS context and working files."""

from contextlib import ExitStack, contextmanager
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from envs.lfc.diagnostics.ieee34_bus8 import ObservedReference
from scripts.check_lfc34_flexible_load import ROOT, native as _collector

from .ieee34 import Feeder, feeder
from .ieee37_voltage import read_ieee37_line_line
from .measurements import device_observations, thermal_evidence, topology
from .native import NativePlant, voltage

__all__ = [
    "Feeder",
    "NativePlant",
    "PINS37",
    "device_observations",
    "feeder",
    "local_plant",
    "open_plants",
    "read_ieee37_line_line",
    "thermal_evidence",
    "topology",
    "voltage",
]

# Pin the files actually read by each DSS master, including bus coordinates.
_PINS13 = {
    "IEEE13Nodeckt.dss": "b77332324135ae56e2b1d8500edb620243cfae6fabeecc73c4ad52d8ca6d49c0",
    "IEEELineCodes.dss": "cc1c17c16a3987e5bd1b470a0a2a9e2f5568f09675740a286e70db086865a56c",
    "IEEE13Node_BusXY.csv": "595a740312ebcdd376cc55aecdfbc6a91686c3378e1b98ce7efd38c93d75aed0",
}
PINS37 = {
    "ieee37.dss": "97c2571c1698be56c164d3b4c3a1c7a536df976631d3dba4d5108b8b44498b81",
    "IEEELineCodes.DSS": "4bc8e3a0b24ad7b1cb4321f1c3b6c8458b646dd3a83b3cd11cccc02444624cb2",
    "IEEE37_BusXY.csv": "e1af4a2e8667938db07ad8bd5704605d77bfea70678ecf89b255b2405f65afce",
}
_DECKS = {
    "IEEE13": ("IEEE13Nodeckt.dss", _PINS13),
    "IEEE37": ("ieee37.dss", PINS37),
}


@contextmanager
def local_plant(path, cfg, site):
    """Validate and copy the consumed IEEE13 or external IEEE37 deck before compiling."""
    import dss

    if site not in _DECKS:
        raise ValueError(f"unsupported local feeder {site}")
    master, fingerprints = _DECKS[site]
    path = Path(path)
    if path.name != master:
        raise ValueError(f"{site} master must be {master}")
    with TemporaryDirectory() as scratch:
        for name, expected in fingerprints.items():
            content = (path.parent / name).read_bytes()
            if sha256(content).hexdigest() != expected:
                raise ValueError(f"{site} source checksum mismatch: {name}")
            (Path(scratch) / name).write_bytes(content)
        ctx = dss.DSS.NewContext()
        ctx.AllowChangeDir = False
        try:
            yield NativePlant(ctx, Path(scratch) / master, cfg, site)
        finally:
            ctx.ClearAll()


@contextmanager
def open_plants(cfg, reference, ieee37):
    """Open the calibrated IEEE34, IEEE13 and IEEE37 feeders or close all on error."""
    sites = ("IEEE34", "IEEE13", "IEEE37")
    if tuple(cfg["sites"]) != sites or cfg["fast_s"] != 1:
        raise ValueError("expected IEEE34/13/37 with one-second device steps")
    observed = ObservedReference.read_report(Path(reference).read_bytes())
    with TemporaryDirectory() as scratch, ExitStack() as stack:
        deck = _collector.archived_deck(ROOT, Path(scratch))
        yield {
            "IEEE34": stack.enter_context(feeder(deck, observed, cfg, "IEEE34")),
            "IEEE13": stack.enter_context(
                local_plant(ROOT / "node_systems/13Bus/IEEE13Nodeckt.dss", cfg, "IEEE13")
            ),
            "IEEE37": stack.enter_context(local_plant(ieee37, cfg, "IEEE37")),
        }
