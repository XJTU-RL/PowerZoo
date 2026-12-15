"""Small-signal three-machine IEEE9 cross-check, SI seconds, MW and electrical rad.

The frequency used for feedback is the inertial centre. This is not an AC
Simscape solver. Q balances are recorded at the boundary, not fed into DC flow.
"""

from dataclasses import dataclass
import math
import numpy as np

# IEEE9BusSystem.slx: mechanical powers 3169/3237/3311, governors 3170/3238/3312.
RATINGS = np.array([247.5, 192.0, 128.0])
INERTIA = RATINGS * np.array([9.5515, 3.3333, 2.3516])
NOMINAL = 50.0
# Positive-sequence L-M (mH/km) and length from the six line blocks.
LINES = (
    (4, 5, 50, 2.9658, 0.5803),
    (4, 6, 50, 3.0967, 0.5148),
    (5, 7, 100, 2.8816, 0.6224),
    (6, 9, 100, 2.9658, 0.5803),
    (7, 8, 50, 2.7226, 0.7019),
    (8, 9, 100, 2.3184, 0.9040),
)
TRANSFORMERS = ((1, 4, 0.0576), (2, 7, 0.0625), (3, 9, 0.0586))


def network():
    """Kron reduction and load sharing, port order Bus6, Bus5, Bus8."""
    lap = np.zeros((9, 9))
    edges = [(a, b, 100.0 / x) for a, b, x in TRANSFORMERS]
    for a, b, km, ind, mutual in LINES:
        reactance = 2 * math.pi * NOMINAL * km * (ind - mutual) * 1e-3
        edges.append((a, b, 230.0**2 / reactance))
    for a, b, weight in edges:
        u = np.eye(9)[a - 1] - np.eye(9)[b - 1]
        lap += weight * np.outer(u, u)
    share = -np.linalg.solve(lap[3:, 3:], lap[3:, :3]).T
    return lap[:3, :3] + share @ lap[3:, :3], share[:, [2, 1, 4]]


@dataclass(frozen=True)
class GridReading:
    coi_hz: float
    machines_hz: tuple[float, ...]
    mechanical_mw: tuple[float, ...]


class Swing50:
    """Linearized electromechanics, governor droop 5%, damping 2 pu by assumption."""

    buses = (6, 5, 8)

    def __init__(self, step_s=0.005):
        if not math.isfinite(step_s) or not 0 < step_s <= 0.01:
            raise ValueError("invalid RK4 step")
        self.step_s = step_s
        stiffness, participation = network()
        # States [angle, frequency deviation, valve, turbine power], three of each.
        a = np.zeros((12, 12))
        b = np.zeros((12, 3))
        eye = np.eye(3)
        gain = np.diag(NOMINAL / (2 * INERTIA))
        a[:3, 3:6] = 2 * math.pi * eye
        a[3:6, :3] = -gain @ stiffness
        a[3:6, 3:6] = -gain @ np.diag(2 * RATINGS / NOMINAL)
        a[3:6, 9:] = gain
        b[3:6] = -gain @ participation
        a[6:9, 3:6] = -np.diag(RATINGS / (0.05 * NOMINAL)) / 0.15
        a[6:9, 6:9] = -eye / 0.15
        a[9:, 6:9] = eye / 0.3
        a[9:, 9:] = -eye / 0.3
        # One RK4 transition for an augmented linear system with held inputs.
        z = np.zeros((15, 15))
        z[:12, :12], z[:12, 12:] = a * step_s, b * step_s
        transfer = np.eye(15)
        for order in (4, 3, 2, 1):
            transfer = np.eye(15) + z @ transfer / order
        self.transition, self.forcing = transfer[:12, :12], transfer[:12, 12:]
        self.state = np.zeros(12)

    def read(self):
        speeds = NOMINAL + self.state[3:6]
        return GridReading(
            float(INERTIA @ speeds / INERTIA.sum()),
            tuple(speeds),
            tuple(self.state[9:]),
        )

    def advance(self, net_load_increment_mw, seconds=0.02):
        loads = np.asarray(net_load_increment_mw, dtype=float)
        if loads.shape != (3,) or not np.all(np.isfinite(loads)):
            raise ValueError("expected three finite incremental loads in MW")
        ticks = round(seconds / self.step_s)
        if ticks < 1 or abs(ticks * self.step_s - seconds) > 1e-12:
            raise ValueError("duration must span complete integration steps")
        constant = self.forcing @ loads
        for _ in range(ticks):
            self.state = self.transition @ self.state + constant
        if not np.isfinite(self.state).all():
            raise ArithmeticError("nonfinite swing state")
        return self.read()
