from concurrent.futures import ThreadPoolExecutor
import json
from osp_exploration.experiment_paths import allocate_experiment_directory


def test_allocation_continues_existing_numbers_and_preserves_run_id(tmp_path):
    (tmp_path / 'ex028').mkdir()
    (tmp_path / 'rollouts').mkdir()
    (tmp_path / 'old_run').symlink_to('ex028', target_is_directory=True)
    output = allocate_experiment_directory(tmp_path, 'unique_ros_run')
    assert output.name == 'ex029_r'
    assert json.loads((output / 'experiment.json').read_text())['run_id'] == 'unique_ros_run'


def test_simultaneous_allocations_do_not_share_or_overwrite_results(tmp_path):
    with ThreadPoolExecutor(max_workers=4) as pool:
        outputs = list(pool.map(lambda n: allocate_experiment_directory(tmp_path, str(n)), range(8)))
    assert len(set(outputs)) == 8
    assert sorted(p.name for p in outputs) == [f'ex{n:03d}_r' for n in range(1, 9)]
    assert {json.loads((p / 'experiment.json').read_text())['run_id'] for p in outputs} == set(map(str, range(8)))


def test_random_series_continues_numeric_order(tmp_path):
    (tmp_path/'ex028').mkdir();(tmp_path/'ex029_r').mkdir()
    assert allocate_experiment_directory(tmp_path,'next_random_run').name=='ex030_r'
