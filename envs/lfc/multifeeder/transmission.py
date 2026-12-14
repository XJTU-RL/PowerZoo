"""One private MATLAB session and one clock for the three IEEE9 branches."""

from contextlib import contextmanager
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from envs.lfc.native_feeder_123 import PQ
from scripts.check_lfc_123_coupling import _check_measurement, _copy_model, _poll
from scripts.lfc_bus8_receiver import _advance, _instrument, _native_frequency, _physical_sensor

from .scenario import _source


def _meter_bus5(engine, model):
    # Copy the calibrated Bus8 sensor onto the single Bus5 load edge in memory.
    engine.eval(
        f"""
        bus5 = get_param(Simulink.ID.getHandle('{model}:1891'),'PortHandles');
        load5 = get_param(Simulink.ID.getHandle('{model}:3686'),'PortHandles');
        sourceMeter = getfullname(Simulink.ID.getHandle('{model}:3652'));
        line5 = get_param(bus5.RConn(2),'Line');
        assert(line5 == get_param(load5.LConn(1),'Line'));
        meter5 = add_block(sourceMeter,'{model}/LFC37 branch meter','Position',[2600 680 2640 730]);
        ph5 = get_param(meter5,'PortHandles');
        delete_line(line5);
        add_line('{model}',bus5.RConn(2),ph5.LConn(1),'autorouting','on');
        add_line('{model}',ph5.RConn(1),load5.LConn(1),'autorouting','on');
        assert(get_param(bus5.RConn(2),'Line') == get_param(ph5.LConn(1),'Line'));
        assert(get_param(load5.LConn(1),'Line') == get_param(ph5.RConn(1),'Line'));
    """,
        nargout=0,
    )


class _Grid:
    def __init__(self, engine, model, source, ports, clock):
        self.engine = engine
        self.model = model
        self.source = source
        self.ports = ports
        self.clock = clock

    def _write(self, targets):
        commands = [
            (f"{self.model}/{block}", 1000 * value)
            for site, spec in self.ports.items()
            for block, value in zip(spec["blocks"], targets[site], strict=True)
        ]
        if not all(math.isfinite(value) for _, value in commands):
            raise ValueError("nonfinite transmission target")
        for block, value in commands:
            self.engine.set_param(block, "Value", f"{value:.17g}", nargout=0)
        for block, value in commands:
            actual = float(self.engine.get_param(block, "Value"))
            if not math.isclose(actual, value, rel_tol=0, abs_tol=1e-6):
                raise RuntimeError(f"{block}: target readback mismatch")

    def start(self):
        eng, name = self.engine, self.model
        eng.load_system(name, nargout=0)
        _instrument(eng, name, self.source["sensor"])
        _meter_bus5(eng, name)
        if not math.isclose(float(eng.eval("Ts", nargout=1)), 1 / 60, rel_tol=0, abs_tol=1e-7):
            raise ValueError("unexpected master time base")
        eng.set_param(name, "StopTime", str(self.clock["stop_s"] + 1), nargout=0)
        eng.set_param(f"{name}/pause_time", "Value", str(self.clock["first_hold_s"]), nargout=0)
        self._write({site: spec["anchor_kw_kvar"] for site, spec in self.ports.items()})
        eng.set_param(name, "SimulationCommand", "start", nargout=0)
        _poll(eng, name, "paused", timeout_s=160)
        return float(eng.get_param(name, "SimulationTime"))

    def frequency(self):
        return _native_frequency(self.engine)

    def advance(self, start, until, targets):
        self._write(targets)
        if (
            self.engine.get_param(self.model, "SimulationStatus") != "paused"
            or float(self.engine.get_param(self.model, "SimulationTime")) != start
        ):
            raise RuntimeError("transmission clock advanced during PCC write")
        return _advance(self.engine, self.model, start, until, self.clock)

    def stop(self):
        self.engine.set_param(self.model, "SimulationCommand", "stop", nargout=0)
        _poll(self.engine, self.model, "stopped")
        return self.frequency()

    def measure(self, frames, trace, emit):
        """Read actual Simscape signals independently from commanded PCC values."""
        sensors = {}
        gaps = {"power": 1 / 60 + 1e-7, "frequency": 0.2 + 1e-7}
        for site, spec in self.ports.items():
            channel = dict(self.source["sensor"], block=spec["sensor"])
            signals = _physical_sensor(self.engine, self.model, channel)
            emit(dict(phase="physical_native", port=site, **signals))
            signals["frequency_hz"] = trace
            policy = self.source["warmup"].copy()
            anchor = spec["anchor_kw_kvar"]
            for key, value in zip(("p_abs_tol_kw", "q_abs_tol_kvar"), anchor, strict=True):
                policy[key] = max(100.0, 0.01 * abs(value))
            _check_measurement(
                PQ(*anchor),
                signals,
                policy,
                self.clock["first_hold_s"],
                3,
                dict(gaps, power=2 / 60 + 1e-7),
                settled=True,
            )
            sensors[site] = []
            for frame in frames:
                result = _check_measurement(
                    PQ(*frame["target"][site]),
                    signals,
                    policy,
                    frame["end_s"],
                    0.2,
                    gaps,
                    settled=False,
                    hold=(frame["write_s"], frame["end_s"]),
                )
                sensors[site].append([result["mean_p_kw"], result["mean_q_kvar"]])
            emit(dict(phase="sensor_means", port=site, means=sensors[site]))
        return sensors


@contextmanager
def open_grid(ports, clock):
    import matlab.engine

    source = _source()
    with TemporaryDirectory(prefix="pz-lfc-") as tmp:
        model = _copy_model(source, Path(tmp))
        engine = matlab.engine.start_matlab()
        try:
            engine.cd(tmp, nargout=0)
            yield _Grid(engine, model, source, ports, clock)
        finally:
            engine.quit()
