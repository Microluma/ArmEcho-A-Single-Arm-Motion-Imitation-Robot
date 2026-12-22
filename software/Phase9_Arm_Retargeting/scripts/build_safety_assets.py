"""Build the Phase 9 online self-collision proxy assets (RT-04).

The MoveIt audit shows every self-collision of the current model involves only
links 4/5 (wrist) against base_link: 0 collisions were found for any other
non-adjacent pair over the 100k/262k labelled samples.  This script turns the
URDF collision meshes into a small lookup asset for an online check that does
not need MoveIt:

* base_link collision mesh -> 3 mm distance grid (uint8 mm, 250 = far);
* link4/link5 collision meshes -> surface point sets in their link frames
  (5 mm voxel-decimated).

At runtime `online_safety.SafetyChecker` transforms the wrist points with the
URDF chain and looks up the base distance grid.  See
`validate_online_safety.py` for the MoveIt comparison report.

    python3 Phase9_Arm_Retargeting/scripts/build_safety_assets.py
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import struct
from xml.etree import ElementTree as ET

import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation

PROJECT = Path(__file__).resolve().parents[1]
SOFTWARE = PROJECT.parent
REPO = SOFTWARE.parent
URDF = SOFTWARE / "ros2_ws/src/arm5dof_description/urdf/arm_5dof.urdf"
MESHES = REPO / "meshes/collision"
DEFAULT_OUT = PROJECT / "data/safety/collision_proxy.npz"
MESH_FILES = {"base_link": "base_link_collision.STL",
              "link4": "link_4_collision.STL", "link5": "link_5_collision.STL"}
VOXEL_M = 0.003
PADDING_M = 0.03
FAR_MM = 250
BASE_SAMPLES = 1_000_000
WRIST_SAMPLES = 8_000
WRIST_DECIMATE_M = 0.005
SEED = 1
DEFAULT_MARGIN_MM = 4.0


def load_stl(path):
    data = Path(path).read_bytes()
    count = struct.unpack("<I", data[80:84])[0]
    dtype = np.dtype([("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attr", "<u2")])
    if 84 + 50 * count != len(data):
        raise RuntimeError(f"Expected a binary STL: {path}")
    return np.frombuffer(data[84:84 + 50 * count], dtype=dtype)["vertices"].astype(float)


def origin_matrix(element):
    origin = element.find("origin")
    matrix = np.eye(4)
    if origin is not None:
        matrix[:3, 3] = np.fromstring(origin.attrib.get("xyz", "0 0 0"), sep=" ")
        matrix[:3, :3] = Rotation.from_euler(
            "xyz", np.fromstring(origin.attrib.get("rpy", "0 0 0"), sep=" ")).as_matrix()
    return matrix


def sample_surface(triangles, count, rng):
    v0, v1, v2 = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    area = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    index = rng.choice(len(triangles), size=count, p=area / area.sum())
    r1 = np.sqrt(rng.random(count))
    r2 = rng.random(count)
    return ((1 - r1)[:, None] * v0[index] + (r1 * (1 - r2))[:, None] * v1[index]
            + (r1 * r2)[:, None] * v2[index])


def voxel_decimate(points, voxel):
    keys = np.floor(points / voxel).astype(np.int64)
    _, first = np.unique(keys, axis=0, return_index=True)
    return points[np.sort(first)]


def sha256_file(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def build(output=DEFAULT_OUT, seed=SEED):
    root = ET.parse(URDF).getroot()
    links = {link.attrib["name"]: link for link in root.findall("link")}
    rng = np.random.default_rng(seed)
    base_triangles = load_stl(MESHES / MESH_FILES["base_link"])
    points = sample_surface(base_triangles, BASE_SAMPLES, rng)
    origin = points.min(axis=0) - PADDING_M
    upper = points.max(axis=0) + PADDING_M
    shape = np.ceil((upper - origin) / VOXEL_M).astype(int) + 1
    occupied = np.zeros(shape, dtype=bool)
    ijk = np.floor((points - origin) / VOXEL_M).astype(int)
    occupied[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True
    distance_mm = ndimage.distance_transform_edt(~occupied) * VOXEL_M * 1000.
    distance_mm = np.clip(np.rint(distance_mm), 0, FAR_MM).astype(np.uint8)

    wrist = {}
    for name in ("link4", "link5"):
        triangles = load_stl(MESHES / MESH_FILES[name])
        mesh_origin = origin_matrix(links[name].find("collision"))
        cloud = sample_surface(triangles, WRIST_SAMPLES, rng)
        cloud = cloud @ mesh_origin[:3, :3].T + mesh_origin[:3, 3]
        wrist[name] = voxel_decimate(cloud, WRIST_DECIMATE_M).astype(np.float32)

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output, distance_mm=distance_mm, origin_m=origin.astype(np.float64),
        voxel_m=np.float64(VOXEL_M), far_mm=np.uint8(FAR_MM),
        link4_points_m=wrist["link4"], link5_points_m=wrist["link5"])
    summary = {
        "schema": "phase9.safety_proxy.v1",
        "urdf_sha256": sha256_file(URDF),
        "mesh_sha256": {name: sha256_file(MESHES / filename) for name, filename in MESH_FILES.items()},
        "seed": seed,
        "base_grid": {"shape": shape.tolist(), "voxel_m": VOXEL_M, "origin_m": origin.tolist(),
                      "padding_m": PADDING_M, "occupied_voxels": int(occupied.sum()),
                      "samples": BASE_SAMPLES},
        "wrist_points": {name: {"count": int(len(points)), "decimate_m": WRIST_DECIMATE_M,
                                "samples": WRIST_SAMPLES} for name, points in wrist.items()},
        "distance_mm": {"dtype": "uint8", "far_mm": FAR_MM},
        "default_clearance_margin_mm": DEFAULT_MARGIN_MM,
        "proxy_sha256": sha256_file(output),
    }
    summary_path = output.with_name("summary.json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    build(args.output, args.seed)


if __name__ == "__main__":
    main()
