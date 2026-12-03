import pytest

from src.validate_labels import check_label_file, check_line


def test_valid_line():
    assert check_line("1 0.5 0.5 0.2 0.2", 11) == []


@pytest.mark.parametrize("line", [
    "1 0.5 0.5 0.2",
    "11 0.5 0.5 0.2 0.2",
    "1 1.5 0.5 0.2 0.2",
    "1 0.5 0.5 0 0.2",
    "1 0.95 0.5 0.2 0.2",
    "1 nan 0.5 0.2 0.2",
    "car 0.5 0.5 0.2 0.2",
])
def test_invalid_line(line):
    assert check_line(line, 11)


def test_duplicate_box(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("1 0.5 0.5 0.2 0.2\n" * 2, encoding="utf-8")
    assert any("дубликат" in e for e in check_label_file(path, 11))