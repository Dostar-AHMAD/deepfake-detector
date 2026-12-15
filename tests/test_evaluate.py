import csv

import numpy as np

from src.evaluate import write_predictions_csv


def test_predictions_csv_has_one_row_per_image(tmp_path):
    path = tmp_path / 'predictions.csv'
    write_predictions_csv(path, ['a.jpg', 'b.jpg'], np.array([0, 1]), np.array([0.9, 0.2]))

    rows = list(csv.DictReader(path.open()))
    assert rows == [
        {'path': 'a.jpg', 'label': 'fake', 'fake_probability': '0.900000'},
        {'path': 'b.jpg', 'label': 'real', 'fake_probability': '0.200000'},
    ]
