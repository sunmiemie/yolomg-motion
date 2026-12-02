from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from tools.compare_tracking_runs import compare_runs
from yolomg_motion.run_artifacts import write_tracking_run
from yolomg_motion.tracking import Detection, SingleTargetTracker


def test_comparison_aligns_by_frame_not_position(tmp_path):
    left, right = tmp_path / 'left', tmp_path / 'right'
    source = str(tmp_path / 'source.mp4')
    write_tracking_run(left, [dict(frame_index=2, state='LOST'), dict(frame_index=3, state='LOCKED')],
                       dict(input=source, detect_every=3))
    write_tracking_run(right, [dict(frame_index=3, state='LOST'), dict(frame_index=4, state='LOCKED')],
                       dict(input=source, detect_every=1))
    report = compare_runs(left, right)
    assert report['shared_frames'] == 1 and report['changed_frames'] == 1
    assert report['left_only_frames'] == [2] and report['right_only_frames'] == [4]
    assert report['changes'] == [dict(frame_index=3, fields=['state'])]
    assert report['settings_differences']['detect_every'] == dict(left=3, right=1)
    assert {p.name for p in left.iterdir()} == {'tracks.json'}


def test_comparison_refuses_different_sources_and_duplicate_indices(tmp_path):
    left, right = tmp_path / 'left', tmp_path / 'right'
    write_tracking_run(left, [], dict(input='one.mp4'))
    write_tracking_run(right, [], dict(input='two.mp4'))
    with pytest.raises(ValueError, match='different source'):
        compare_runs(left, right)
    write_tracking_run(right, [dict(frame_index=2)] * 2, dict(input='one.mp4'))
    with pytest.raises(ValueError, match='unique'):
        compare_runs(left, right)


def test_comparison_reports_real_template_score_change_without_box_change(tmp_path):
    rng = np.random.default_rng(7)
    reference = rng.integers(0, 256, (72, 96, 3), dtype=np.uint8)
    following = reference.copy()
    following[24:36, 32:44] = 255 - following[24:36, 32:44]
    original = [frame.copy() for frame in (reference, following)]
    rows = []
    for name, patch_width in (('left', 24), ('right', 32)):
        tracker = SingleTargetTracker(confirmations=1, min_template_width=patch_width,
                                      appearance_threshold=.3)
        tracker.update(reference, [Detection((32, 24, 44, 36), .9)], 0)
        row = asdict(tracker.update(following, None, 1))
        row.update(frame_index=1, timestamp_seconds=1 / 30, detector_ran=False,
                   motion_valid=True, detections=None)
        rows.append(row)
        write_tracking_run(tmp_path / name, [row], dict(input='synthetic.mp4', input_fps=30))
    assert rows[0]['state'] == rows[1]['state'] == 'LOCKED'
    assert rows[0]['bbox'] == rows[1]['bbox']
    assert rows[0]['appearance_score'] != rows[1]['appearance_score']
    report = compare_runs(tmp_path / 'left', tmp_path / 'right')
    assert report['changed_frames'] == 1
    assert report['changes'] == [dict(frame_index=1, fields=['appearance_score'])]
    assert report['changed_field_counts']['appearance_score'] == 1
    for frame, before in zip((reference, following), original):
        np.testing.assert_array_equal(frame, before)


@pytest.mark.parametrize('left_layout,right_layout', [
    ('v2', 'v2'), ('legacy', 'legacy'), ('v2', 'legacy'), ('legacy', 'v2'),
])
def test_cli_compares_scores_in_both_formats_without_changing_artifacts(tmp_path, left_layout, right_layout):
    # 包含零分与缺失评分，不能用真假值或舍入把它们混为一谈。
    cases = [('appearance_score', .7, .9), ('detector_confidence', .8, .9),
             ('appearance_score', None, 0), ('detector_confidence', None, 0),
             ('appearance_score', 0, None), ('detector_confidence', 0, None),
             ('appearance_score', .8, .8), ('detector_confidence', 0, 0),
             ('appearance_score', None, None)]
    all_rows = []
    for side in (1, 2):
        rows = []
        for index, case in enumerate(cases, 2):
            row = dict(frame_index=index, timestamp_seconds=index / 30, state='LOCKED',
                       bbox=[10, 12, 20, 22], track_id=1, source='template',
                       detector_confidence=None, appearance_score=.8, detector_ran=False,
                       motion_valid=True, detections=None)
            if case[0] == 'detector_confidence':
                row.update(source='detector', appearance_score=None, detector_ran=True,
                           detections=[dict(bbox=[10, 12, 20, 22], confidence=.8),
                                       dict(bbox=[10, 12, 20, 22], confidence=.9)])
            row[case[0]] = case[side]
            rows.append(row)
        all_rows.append(rows)
    for name, layout, rows in zip(('left', 'right'), (left_layout, right_layout), all_rows):
        directory = tmp_path / name
        metadata = dict(input=str(tmp_path / 'synthetic.mp4'), input_fps=30, output_frames=len(rows))
        if layout == 'v2':
            write_tracking_run(directory, rows, metadata)
        else:
            directory.mkdir()
            (directory / 'tracks.json').write_text(json.dumps(rows), encoding='utf-8')
            (directory / 'summary.json').write_text(json.dumps(metadata), encoding='utf-8')
    before = {path: path.read_bytes() for path in tmp_path.rglob('*') if path.is_file()}
    script = Path(__file__).resolve().parents[1] / 'tools' / 'compare_tracking_runs.py'
    result = subprocess.run([sys.executable, '-B', str(script), '--left', str(tmp_path / 'left'),
                             '--right', str(tmp_path / 'right')], cwd=tmp_path, text=True,
                            capture_output=True, timeout=30)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report['shared_frames'] == len(cases)
    assert report['changed_frames'] == 6
    assert report['changes'] == [dict(frame_index=index, fields=[case[0]])
                                 for index, case in enumerate(cases[:6], 2)]
    assert report['changed_field_counts']['appearance_score'] == 3
    assert report['changed_field_counts']['detector_confidence'] == 3
    assert sum(report['changed_field_counts'].values()) == 6
    assert report['settings_differences'] == {}
    assert report['left_only_frames'] == report['right_only_frames'] == []
    assert {path: path.read_bytes() for path in tmp_path.rglob('*') if path.is_file()} == before
