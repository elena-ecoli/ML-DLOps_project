from io import BytesIO
from unittest.mock import Mock, patch

import pandas as pd
import pytest

from train import prepare_data, read_s3_csv


def test_read_s3_csv_without_network():
    # Mock S3: никакого обращения к облаку.
    fake_s3 = Mock()
    fake_s3.get_object.return_value = {"Body": BytesIO(b"price,beds\n120,2\n90,1\n")}
    with patch("train.boto3.client", return_value=fake_s3) as client:
        result = read_s3_csv("test-bucket", "listings.csv")
    assert client.call_args.args == ("s3",)
    fake_s3.get_object.assert_called_once_with(Bucket="test-bucket", Key="listings.csv")
    pd.testing.assert_frame_equal(
        result, pd.DataFrame({"price": [120, 90], "beds": [2, 1]})
    )


def test_prepare_features(sample_data):
    before = sample_data.copy(deep=True)
    X, y = prepare_data(sample_data)
    expected_columns = [
        "latitude", "longitude", "accommodates", "bathrooms", "bedrooms",
        "beds", "minimum_nights", "neighbourhood_cleansed", "property_type",
        "room_type",
    ]
    assert list(X.columns) == expected_columns
    assert len(X) == len(y) == len(sample_data)
    pd.testing.assert_series_equal(y, before["price"])
    pd.testing.assert_frame_equal(sample_data, before)


@pytest.mark.parametrize("column", ["price", "beds", "room_type"])
def test_missing_required_column(sample_data, column):
    with pytest.raises(ValueError, match=column):
        prepare_data(sample_data.drop(columns=[column]))
