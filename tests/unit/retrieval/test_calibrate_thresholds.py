import numpy as np

from scripts.calibrate_thresholds import matching_threshold, pass_rate


def test_matching_threshold_keeps_the_pass_rate():
    old = np.linspace(0.0, 1.0, 101)  # 지금 모델: 0.35 이상이 65%
    rate = pass_rate(old, 0.35)
    new = old * 2 + 1  # 점수 척도가 다른 새 모델
    t = matching_threshold(new, rate)
    assert abs(t - 1.7) < 0.01 and abs(pass_rate(new, t) - rate) < 0.02
