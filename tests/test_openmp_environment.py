import os

from aqdatafusion.utils.openmp import configure_openmp_environment


def test_openmp_defaults_do_not_override_user_settings(monkeypatch) -> None:
    monkeypatch.delenv("KMP_DUPLICATE_LIB_OK", raising=False)
    monkeypatch.setenv("OMP_NUM_THREADS", "4")

    configure_openmp_environment()

    assert os.environ["KMP_DUPLICATE_LIB_OK"] == "TRUE"
    assert os.environ["OMP_NUM_THREADS"] == "4"
