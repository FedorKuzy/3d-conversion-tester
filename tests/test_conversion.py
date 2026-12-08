import sys
from pathlib import Path
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.metrics import (
    load_mesh,
    check_scale,
    check_watertight,
    check_volume_and_area,
    check_hausdorff,
    SUPPORTED_FORMATS,
    SCALE_TOLERANCE,
    VOLUME_AREA_TOL_PCT,
    HAUSDORFF_TOL_MM,
)

REF_PATH = ROOT_DIR / "models" / "orig" / "flange.obj"


def discover_test_models():
    models = []
    for folder in ["valid", "defective"]:
        folder_path = ROOT_DIR / "models" / folder
        if folder_path.exists():
            for path in sorted(folder_path.iterdir()):
                if path.is_file() and path.suffix.lower() in SUPPORTED_FORMATS:
                    models.append(path)
    return models


TEST_MODELS = discover_test_models()
TEST_IDS = [p.name for p in TEST_MODELS]


@pytest.fixture(scope="module")
def ref_mesh():
    assert REF_PATH.exists(), f"Не найден эталонный файл: {REF_PATH}"
    return load_mesh(REF_PATH)


@pytest.mark.parametrize("test_path", TEST_MODELS, ids=TEST_IDS)
def test_scale_consistency(ref_mesh, test_path):
    test_mesh = load_mesh(test_path)
    info = check_scale(ref_mesh, test_mesh, tol=SCALE_TOLERANCE)
    assert info["ok"], (
        f"Сбой масштаба в {test_path.name}: "
        f"коэффициент={info['diag_ratio']:.5f}, "
        f"макс. отклонение по осям={info['max_axis_deviation']:.5f} (допуск +/-{SCALE_TOLERANCE})"
    )


@pytest.mark.parametrize("test_path", TEST_MODELS, ids=TEST_IDS)
def test_mesh_watertight(ref_mesh, test_path):
    test_mesh = load_mesh(test_path)
    wt = check_watertight(ref_mesh, test_mesh)
    assert wt["ok"], (
        f"Нарушена герметичность в {test_path.name}: "
        f"эталон={wt['ref_watertight']}, копия={wt['test_watertight']}"
    )


@pytest.mark.parametrize("test_path", TEST_MODELS, ids=TEST_IDS)
def test_volume_and_area(ref_mesh, test_path):
    test_mesh = load_mesh(test_path)
    va = check_volume_and_area(ref_mesh, test_mesh, tol_pct=VOLUME_AREA_TOL_PCT)
    assert va["area_ok"], (
        f"Отклонение площади в {test_path.name}: {va['area_diff_pct']:.2f}% > {VOLUME_AREA_TOL_PCT}%"
    )
    assert va["volume_ok"], (
        f"Ошибка объёма в {test_path.name}: "
        + (
            f"{va['volume_diff_pct']:.2f}% > {VOLUME_AREA_TOL_PCT}%"
            if va["volume_diff_pct"] is not None
            else "объём невычислим (модель негерметична)"
        )
    )


@pytest.mark.parametrize("test_path", TEST_MODELS, ids=TEST_IDS)
def test_surface_hausdorff(ref_mesh, test_path):
    test_mesh = load_mesh(test_path)
    h = check_hausdorff(ref_mesh, test_mesh, tol_mm=HAUSDORFF_TOL_MM)
    assert h["ok"], (
        f"Превышено отклонение формы в {test_path.name}: "
        f"Хаусдорф={h['hausdorff_mm']:.4f} мм > {HAUSDORFF_TOL_MM} мм"
    )
