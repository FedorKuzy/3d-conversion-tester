import sys
from pathlib import Path

from src.metrics import (
    load_mesh,
    evaluate_model,
    SUPPORTED_FORMATS,
    SCALE_TOLERANCE,
    VOLUME_AREA_TOL_PCT,
    HAUSDORFF_TOL_MM,
)

ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_REF = ROOT_DIR / "models" / "orig" / "flange.obj"


def status_label(ok):
    return "PASS" if ok else "FAIL"


def bool_ru(value):
    return "Да" if value else "Нет"


def print_report(ref_path, test_path, result):
    scale = result["scale"]
    wt = result["watertight"]
    va = result["volume_area"]
    h = result["hausdorff"]

    if va["volume_diff_pct"] is not None:
        vol_text = f"{va['volume_diff_pct']:.3f}%"
    else:
        vol_text = "невычислим (сетка негерметична)"

    line = "-" * 64
    print(line)
    print(f"Эталон:  {ref_path.name}")
    print(f"Модель:  {test_path.name}")
    print(f"Итог:    {status_label(result['passed'])}")
    print(line)
    print(
        f"1. Масштаб:       [{status_label(scale['ok'])}] "
        f"коэфф. = {scale['diag_ratio']:.5f}, "
        f"макс. откл. по осям = {scale['max_axis_deviation']:.5f} "
        f"(допуск +/-{SCALE_TOLERANCE})"
    )
    print(
        f"2. Герметичность: [{status_label(wt['ok'])}] "
        f"эталон = {bool_ru(wt['ref_watertight'])}, "
        f"копия = {bool_ru(wt['test_watertight'])}"
    )
    print(
        f"3. Площадь/объём: [{status_label(va['ok'])}] "
        f"площадь = {va['area_diff_pct']:.3f}%, "
        f"объём = {vol_text} "
        f"(допуск <= {VOLUME_AREA_TOL_PCT}%)"
    )
    print(
        f"4. Хаусдорф:      [{status_label(h['ok'])}] "
        f"макс. = {h['hausdorff_mm']:.4f} мм, "
        f"среднее = {h['mean_mm']:.4f} мм "
        f"(допуск <= {HAUSDORFF_TOL_MM} мм)"
    )
    print(line)


def check_pair(ref_path, test_path):
    if not ref_path.exists():
        print(f"Ошибка: не найден эталонный файл '{ref_path}'.")
        return False
    if not test_path.exists():
        print(f"Ошибка: не найден проверяемый файл '{test_path}'.")
        return False

    try:
        ref_mesh = load_mesh(ref_path)
        test_mesh = load_mesh(test_path)
        result = evaluate_model(ref_mesh, test_mesh)
    except ValueError as err:
        print(f"Ошибка чтения модели: {err}")
        return False

    print_report(ref_path, test_path, result)
    return result["passed"]


def check_builtin_models():
    if not DEFAULT_REF.exists():
        print(f"Ошибка: не найден эталон '{DEFAULT_REF}'. Сначала запустите generate_models.py.")
        return

    test_files = []
    for folder in ["valid", "defective"]:
        folder_path = ROOT_DIR / "models" / folder
        if folder_path.exists():
            for path in sorted(folder_path.iterdir()):
                if path.is_file() and path.suffix.lower() in SUPPORTED_FORMATS:
                    test_files.append(path)

    if not test_files:
        print("Не найдены тестовые 3D-файлы в папке models/. Сначала запустите generate_models.py.")
        return

    ref_mesh = load_mesh(DEFAULT_REF)
    passed_count = 0

    for test_path in test_files:
        test_mesh = load_mesh(test_path)
        result = evaluate_model(ref_mesh, test_mesh)
        print_report(DEFAULT_REF, test_path, result)
        if result["passed"]:
            passed_count += 1

    failed_count = len(test_files) - passed_count
    print(f"Всего проверено моделей: {len(test_files)} | PASS: {passed_count} | FAIL: {failed_count}")


def interactive_menu():
    formats_list = " / ".join(SUPPORTED_FORMATS)
    print("================================================================")
    print("Проверка корректности конвертации 3D-моделей (OBJ, STL, PLY, OFF)")
    print("================================================================")

    while True:
        print()
        print("1 - Проверить встроенные тестовые модели")
        print(f"2 - Проверить два своих файла ({formats_list})")
        print("0 - Выход")

        try:
            choice = input("Выберите действие: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if choice == "1":
            check_builtin_models()
        elif choice == "2":
            try:
                ref_input = input(f"Путь к эталонной модели ({formats_list}): ").strip().strip('"')
                test_input = input(f"Путь к проверяемой модели ({formats_list}): ").strip().strip('"')
            except (EOFError, KeyboardInterrupt):
                print()
                break
            check_pair(Path(ref_input), Path(test_input))
        elif choice == "0":
            break
        else:
            print("Неизвестная команда. Введите 1, 2 или 0.")


def main():
    if len(sys.argv) == 2 and sys.argv[1] == "--all":
        check_builtin_models()
    elif len(sys.argv) == 3:
        check_pair(Path(sys.argv[1]), Path(sys.argv[2]))
    else:
        interactive_menu()


if __name__ == "__main__":
    main()
