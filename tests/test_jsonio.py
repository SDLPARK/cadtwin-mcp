import os
import threading
import time

import pytest

from cadtwin.jsonio import canonical, read_json, sha256_file, write_json


def test_roundtrip_and_no_temporary_left(tmp_path):
    path = write_json(tmp_path / "a" / "b.json", {"x": [1, 2.5], "name": "Größe ±1 µm"})
    assert read_json(path) == {"x": [1, 2.5], "name": "Größe ±1 µm"}
    assert [p.name for p in path.parent.iterdir()] == ["b.json"]
    assert len(sha256_file(path)) == 64


def test_nan_is_refused(tmp_path):
    with pytest.raises(ValueError):
        write_json(tmp_path / "bad.json", {"x": float("nan")})
    assert not any(tmp_path.iterdir())


@pytest.mark.skipif(os.name != "nt", reason="Windows sharing violation only")
def test_replace_waits_for_a_briefly_open_reader(tmp_path):
    path = write_json(tmp_path / "s.json", {"v": 1})
    stream = path.open("rb")
    threading.Thread(target=lambda: (time.sleep(0.3), stream.close())).start()
    write_json(path, {"v": 2})
    assert read_json(path) == {"v": 2}


def test_canonical_ignores_key_order():
    assert canonical({"b": 1, "a": [1, {"d": 2, "c": 3}]}) == canonical({"a": [1, {"c": 3, "d": 2}], "b": 1})
