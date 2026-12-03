from src.prepare_dataset import group_key, split_names

NAMES = [f"{i:012d}.jpg" for i in range(30)] + [f"{i}_170709082023.png" for i in range(1, 11)]


def test_same_seed_same_split():
    assert split_names(NAMES, 42) == split_names(list(reversed(NAMES)), 42)


def test_every_file_used_once():
    files = [n for part in split_names(NAMES, 42).values() for n in part]
    assert sorted(files) == sorted(NAMES)


def test_all_splits_not_empty():
    assert all(split_names(NAMES, 42).values())


def test_series_stays_together():
    parts = split_names(NAMES, 42).values()
    assert sum(any("170709082023" in n for n in part) for part in parts) == 1


def test_video_frames_share_group():
    assert group_key("0 - 2025-04-16 16-59-56-449_00009570") == group_key(
        "0 - 2025-04-16 16-59-56-449_00026790")

    
def test_multilingual_screenshots_share_group():
    assert group_key("Screenshot from 2023-06-05 14-31-50") == group_key(
        "Снимок экрана от 2023-06-05 14-24-28")