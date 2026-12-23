"""Pure logic: turning window probabilities into alarm segments (no model, no video)."""
import numpy as np

import inference as inf


def probs(p):
    p = np.asarray(p, float)
    one = np.stack([1 - p, np.zeros_like(p), p], axis=1)
    return {'fusion': one, 'video': one, 'audio': one}


def test_levels():
    assert inf.level_of(0.9) == 'RẤT CAO'
    assert inf.level_of(0.85) == 'RẤT CAO'
    assert inf.level_of(0.7) == 'CAO'
    assert inf.level_of(0.5) == 'TRUNG BÌNH'
    assert inf.level_of(0.49) == 'THẤP'
    assert inf.level_of(0.2) == 'THẤP'
    assert inf.level_of(0.19) is None


def test_nothing_suspicious():
    r = inf.summarize([0, 5, 10], 15, probs([0.01, 0.1, 0.19]), True)
    assert r['segments'] == [] and r['violence'] is False and r['level'] is None


def test_low_probability_is_a_watch_segment_not_an_alarm():
    # có màu nhưng chưa tới ngưỡng báo động: vẫn thành đoạn để nhân viên xem và xác minh
    r = inf.summarize([0, 5, 10], 15, probs([0.01, 0.25, 0.1]), True)
    assert [(s['start'], s['end'], s['level']) for s in r['segments']] == [(5, 10, 'THẤP')]
    assert r['violence'] is False and r['level'] == 'THẤP'


def test_adjacent_windows_merge_into_one_segment():
    r = inf.summarize([0, 5, 10, 15], 20, probs([0.2, 0.7, 0.9, 0.1]), True)
    assert len(r['segments']) == 1
    s = r['segments'][0]
    assert (s['start'], s['end'], s['peak'], s['level']) == (0, 15, 0.9, 'RẤT CAO')
    assert r['violence'] is True


def test_separate_alarms_stay_separate():
    r = inf.summarize([0, 5, 10, 15, 20], 25, probs([0.9, 0.1, 0.1, 0.1, 0.6]), True)
    assert [(s['start'], s['end']) for s in r['segments']] == [(0, 5), (20, 25)]


def test_overlapping_windows_merge():
    # cửa sổ rải đều có thể chồng nhau khi video không chia hết cho 5 giây
    r = inf.summarize([0, 3.3, 6.6], 11.6, probs([0.8, 0.8, 0.1]), True)
    assert len(r['segments']) == 1 and r['segments'][0]['end'] == 8.3


def test_last_window_is_clipped_to_duration():
    r = inf.summarize([0], 3.2, probs([0.9]), True)
    assert r['windows'][0]['t1'] == 3.2


def test_no_audio_warns():
    r = inf.summarize([0], 5, probs([0.9]), False)
    assert r['warnings'] and 'âm thanh' in r['warnings'][0]


def test_result_is_json_serialisable():
    import json
    json.dumps(inf.summarize([0, 5], 10, probs([0.9, 0.1]), True))
