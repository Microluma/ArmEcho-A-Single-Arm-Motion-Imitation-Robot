"""Draw a deterministic Sobol prefix inside the audited MoveIt bounds."""

from pathlib import Path
import json

import numpy as np
from scipy.stats import qmc
import yaml

PHASE = Path(__file__).resolve().parents[1]


def main():
    config = yaml.safe_load((PHASE / "config/analysis_config.yaml").read_text())
    model_audit = json.loads((PHASE / "data/model_verification.json").read_text())
    if model_audit["status"] != "passed":
        raise RuntimeError("Phase 8.1 must pass before sampling")
    n = config["samples"]
    if not isinstance(n, int) or n < 1:
        raise ValueError("samples must be a positive integer")
    limits = np.array([joint["simulation_limits_rad"] for joint in model_audit["joints"]])
    unit = qmc.Sobol(d=len(limits), scramble=True, seed=config["sobol_seed"]).random_base2((n - 1).bit_length())[:n]
    samples = qmc.scale(unit, limits[:, 0], limits[:, 1])
    destination = PHASE / "data/joint_samples/sobol.npz"
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination, sample_id=np.arange(n), q_rad=samples,
                        limits_rad=limits, joint_names=[j["joint"] for j in model_audit["joints"]])
    print(f"{n:,} Sobol samples written to {destination}")


if __name__ == "__main__":
    main()
