from src.benchmark import parse_training_minutes, training_energy_kwh


def test_parse_training_minutes_takes_last_done_line(tmp_path):
    log = tmp_path / 'train_log.txt'
    log.write_text('Feature extraction: 7.1 min\nDone in 7.1 min | x\nretry\nDone in 65.3 min | Best Val Acc: 99.94%\n')
    assert parse_training_minutes(log) == 65.3


def test_parse_training_minutes_without_done_line_is_none(tmp_path):
    log = tmp_path / 'train_log.txt'
    log.write_text('Epoch 1/10 | still running\n')
    assert parse_training_minutes(log) is None


def test_missing_log_is_none(tmp_path):
    assert parse_training_minutes(tmp_path / 'absent.txt') is None


def test_one_hour_at_125_watts_is_an_eighth_of_a_kilowatt_hour():
    assert training_energy_kwh(60, 125) == 0.125
