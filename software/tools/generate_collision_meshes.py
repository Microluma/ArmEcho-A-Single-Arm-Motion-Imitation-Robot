#!/usr/bin/env python3
"""Derive lightweight collision STLs from the six zero-pose CAD visuals.

Requires VTK (python3-vtk9 on the development system). The output retains
metres and the shoulder frame of the CAD exports.
"""

from pathlib import Path

import vtk


STL_ROOT = Path(__file__).resolve().parents[2] / "meshes"
COLLISION_MODELS = (
    ("base_link.STL", "base_link", 4600),
    ("link_1.STL", "link_1", 3800),
    ("link_2.STL", "link_2", 4800),
    ("link_3.STL", "link_3", 3800),
    ("link_4.STL", "link_4", 4800),
    ("derived/link_5_poe_zero.STL", "link_5", 2200),
)


def main() -> None:
    output_dir = STL_ROOT / "collision"
    output_dir.mkdir(exist_ok=True)
    for visual_file, link, target_faces in COLLISION_MODELS:
        source = vtk.vtkSTLReader()
        source.SetFileName(str(STL_ROOT / visual_file))
        source.Update()
        faces = source.GetOutput().GetNumberOfPolys()
        if faces <= target_faces:
            raise ValueError(f"{visual_file}: expected more than {target_faces} triangles, got {faces}")

        simplify = vtk.vtkQuadricDecimation()
        simplify.SetInputConnection(source.GetOutputPort())
        simplify.SetTargetReduction(1 - target_faces / faces)
        simplify.VolumePreservationOn()
        simplify.Update()
        reduced_faces = simplify.GetOutput().GetNumberOfPolys()
        if not 0 < reduced_faces < faces:
            raise RuntimeError(f"{visual_file}: decimation did not produce a reduced surface")

        output = output_dir / f"{link}_collision.STL"
        writer = vtk.vtkSTLWriter()
        writer.SetInputConnection(simplify.GetOutputPort())
        writer.SetFileTypeToBinary()
        writer.SetHeader(f"{link} collision; metres; CS_SHOULDER_J1")
        writer.SetFileName(str(output))
        if not writer.Write():
            raise OSError(f"Could not write {output}")
        print(f"{output.name}: {faces:,} → {reduced_faces:,} triangles", flush=True)


if __name__ == "__main__":
    main()
