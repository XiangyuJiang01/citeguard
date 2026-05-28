from citeguard.conformal import conformal_p_value
from citeguard.fdr import fdr_select


def test_conformal_upper_tail_p_value():
    p = conformal_p_value(0.9, [0.1, 0.2, 0.3, 0.4])
    assert p == 1 / 5


def test_bh_selects_small_p_values():
    result = fdr_select([0.001, 0.02, 0.20, 0.90], alpha=0.10, method="bh")
    assert result.accepted == [True, True, False, False]
    assert result.num_accepted == 2


def test_by_is_no_less_conservative_than_bh():
    p_values = [0.01, 0.04, 0.06, 0.20]
    bh = fdr_select(p_values, alpha=0.10, method="bh")
    by = fdr_select(p_values, alpha=0.10, method="by")
    assert by.num_accepted <= bh.num_accepted
