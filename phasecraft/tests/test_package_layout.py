"""Regression tests for paths that must work in source and installed layouts."""

from phasecraft.lib.paths import patched_gbs_path


def test_patched_equation_module_is_packaged() -> None:
    path = patched_gbs_path()
    assert path.is_file()
    assert path.name == "generalized_binomial_sum.PATCHED.py"


def test_z_saddle_audit_uses_canonical_package_path() -> None:
    from phasecraft.bm24_saddle_audit_p1 import audit

    assert audit._PATCHED_PATH == patched_gbs_path()
