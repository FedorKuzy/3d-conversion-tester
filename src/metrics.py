from pathlib import Path
import numpy as np
import trimesh
from scipy.spatial import cKDTree

SUPPORTED_FORMATS = (".obj", ".stl", ".ply", ".off")
SCALE_TOLERANCE = 0.001
VOLUME_AREA_TOL_PCT = 0.5
HAUSDORFF_TOL_MM = 0.15


def load_mesh(path):
    file_path = Path(path)
    ext = file_path.suffix.lower()
    if ext not in SUPPORTED_FORMATS:
        allowed = ", ".join(SUPPORTED_FORMATS)
        raise ValueError(f"Формат '{ext}' не поддерживается. Доступные форматы: {allowed}.")
    if not file_path.exists():
        raise ValueError(f"Файл '{file_path}' не найден.")
    mesh = trimesh.load(str(file_path), force="mesh")
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise ValueError(f"Файл '{file_path}' не содержит 3D-геометрии.")
    return mesh


def check_scale(ref_mesh, test_mesh, tol=SCALE_TOLERANCE):
    ref_size = ref_mesh.bounding_box.extents
    test_size = test_mesh.bounding_box.extents

    ref_diag = float(np.linalg.norm(ref_size))
    test_diag = float(np.linalg.norm(test_size))
    if ref_diag < 1e-12:
        raise ValueError("Эталонная модель имеет нулевой размер.")

    diag_ratio = test_diag / ref_diag

    axis_diffs = []
    for ref_val, test_val in zip(ref_size, test_size):
        if ref_val > 1e-9:
            axis_diffs.append(abs(test_val / ref_val - 1.0))
    max_axis_dev = float(max(axis_diffs)) if axis_diffs else abs(diag_ratio - 1.0)

    ok = abs(diag_ratio - 1.0) <= tol and max_axis_dev <= tol
    return {
        "diag_ratio": diag_ratio,
        "max_axis_deviation": max_axis_dev,
        "ok": ok,
    }


def check_watertight(ref_mesh, test_mesh):
    ref_wt = bool(ref_mesh.is_watertight)
    test_wt = bool(test_mesh.is_watertight)
    ok = test_wt if ref_wt else True
    return {
        "ref_watertight": ref_wt,
        "test_watertight": test_wt,
        "ok": ok,
    }


def check_volume_and_area(ref_mesh, test_mesh, tol_pct=VOLUME_AREA_TOL_PCT):
    if ref_mesh.area <= 1e-12:
        raise ValueError("Эталонная модель имеет нулевую площадь.")

    area_diff_pct = float(abs(test_mesh.area - ref_mesh.area) / ref_mesh.area * 100.0)
    area_ok = area_diff_pct <= tol_pct

    if ref_mesh.is_watertight and test_mesh.is_watertight and abs(ref_mesh.volume) > 1e-12:
        vol_diff_pct = float(abs(test_mesh.volume - ref_mesh.volume) / abs(ref_mesh.volume) * 100.0)
        vol_ok = vol_diff_pct <= tol_pct
    elif not ref_mesh.is_watertight:
        vol_diff_pct = None
        vol_ok = True
    else:
        vol_diff_pct = None
        vol_ok = False

    return {
        "area_diff_pct": area_diff_pct,
        "volume_diff_pct": vol_diff_pct,
        "area_ok": area_ok,
        "volume_ok": vol_ok,
        "ok": area_ok and vol_ok,
    }


def point_to_mesh_distances(points, mesh, neighbors=12):
    tree = cKDTree(mesh.vertices)
    k = min(neighbors, len(mesh.vertices))
    _, vertex_indices = tree.query(points, k=k)
    if k == 1:
        vertex_indices = vertex_indices.reshape(-1, 1)

    triangles = mesh.triangles
    vertex_faces = mesh.vertex_faces
    distances = np.zeros(len(points))

    for i, point in enumerate(points):
        face_ids = np.unique(vertex_faces[vertex_indices[i]])
        face_ids = face_ids[face_ids >= 0]
        candidate_tris = triangles[face_ids]
        repeated_point = np.tile(point, (len(candidate_tris), 1))
        closest = trimesh.triangles.closest_point(candidate_tris, repeated_point)
        dist_list = np.linalg.norm(closest - point, axis=1)
        distances[i] = dist_list.min()

    return distances


def check_hausdorff(ref_mesh, test_mesh, num_samples=2000, tol_mm=HAUSDORFF_TOL_MM):
    surf_ref, _ = trimesh.sample.sample_surface(ref_mesh, num_samples, seed=42)
    surf_test, _ = trimesh.sample.sample_surface(test_mesh, num_samples, seed=42)

    pts_ref = np.vstack([ref_mesh.vertices, surf_ref])
    pts_test = np.vstack([test_mesh.vertices, surf_test])

    d_ref_to_test = point_to_mesh_distances(pts_ref, test_mesh)
    d_test_to_ref = point_to_mesh_distances(pts_test, ref_mesh)

    max_ref_to_test = float(d_ref_to_test.max())
    max_test_to_ref = float(d_test_to_ref.max())
    hausdorff_mm = max(max_ref_to_test, max_test_to_ref)
    mean_mm = float((d_ref_to_test.mean() + d_test_to_ref.mean()) / 2.0)

    return {
        "hausdorff_mm": hausdorff_mm,
        "mean_mm": mean_mm,
        "ref_to_test_max_mm": max_ref_to_test,
        "test_to_ref_max_mm": max_test_to_ref,
        "ok": hausdorff_mm <= tol_mm,
    }


def evaluate_model(
    ref_mesh,
    test_mesh,
    scale_tol=SCALE_TOLERANCE,
    vol_area_tol_pct=VOLUME_AREA_TOL_PCT,
    hausdorff_tol_mm=HAUSDORFF_TOL_MM,
):
    scale = check_scale(ref_mesh, test_mesh, tol=scale_tol)
    watertight = check_watertight(ref_mesh, test_mesh)
    vol_area = check_volume_and_area(ref_mesh, test_mesh, tol_pct=vol_area_tol_pct)
    hausdorff = check_hausdorff(ref_mesh, test_mesh, tol_mm=hausdorff_tol_mm)

    passed = scale["ok"] and watertight["ok"] and vol_area["ok"] and hausdorff["ok"]
    return {
        "passed": passed,
        "scale": scale,
        "watertight": watertight,
        "volume_area": vol_area,
        "hausdorff": hausdorff,
    }
