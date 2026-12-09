from vncult.envcheck import arch_support


def test_exact_cubin_is_native():
    assert arch_support(12, 1, ["sm_80", "sm_121"]) == "native"


def test_lower_minor_same_major_is_native():
    assert arch_support(12, 1, ["sm_90", "sm_120"]) == "native"


def test_higher_minor_is_not_compatible():
    assert arch_support(8, 6, ["sm_89"]) is None


def test_arch_specific_cubin_needs_exact_match():
    assert arch_support(12, 1, ["sm_120a"]) is None
    assert arch_support(9, 0, ["sm_90a"]) == "native"


def test_family_cubin_covers_same_major():
    assert arch_support(12, 1, ["sm_120f"]) == "native"


def test_ptx_only():
    assert arch_support(12, 1, ["sm_90", "compute_90"]) == "ptx"


def test_unsupported():
    assert arch_support(12, 1, ["sm_80", "sm_90"]) is None
