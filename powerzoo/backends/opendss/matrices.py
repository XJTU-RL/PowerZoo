"""原生线路阻抗/电容矩阵。存储顺序为沿导体序的下三角，不假设三相齐全。"""

import math

import numpy as np

MATRICES = {"Rmatrix": "Ω", "Xmatrix": "Ω", "Cmatrix": "nF"}


def read_matrices(session, key, n):
    result = {}
    for name in MATRICES:
        raw = session.read_property(key, name).strip("[] ")
        values = [float(v) for v in raw.replace("|", " ").split()]
        if len(values) == n * (n + 1) // 2 and all(map(math.isfinite, values)):
            result[name] = values
    return result


def matrix_value(name, values, n):
    if (
        not isinstance(values, list)
        or len(values) != n * (n + 1) // 2
        or any(type(v) not in (float, int) or not -1e6 <= v <= 1e6 for v in values)
    ):
        raise ValueError("矩阵需要按导体序给出完整、有限的下三角数值")
    matrix = np.zeros((n, n))
    matrix[np.tril_indices(n)] = values
    matrix = matrix + matrix.T - np.diag(np.diag(matrix))
    if name in ("Rmatrix", "Cmatrix") and np.linalg.eigvalsh(matrix)[0] < -1e-12:
        raise ValueError("电阻和电容矩阵须半正定")
    rows = (
        " ".join(format(float(v), ".15g") for v in matrix[i, : i + 1]) for i in range(n)
    )
    return "[" + " | ".join(rows) + "]"
