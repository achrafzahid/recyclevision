import numpy as np
import pytest
from recyclevision.data.coco_masks import encode_rle, decode_mask, _compress_counts, _uncompress_counts


@pytest.mark.parametrize("shape", [(5,7), (1,1), (22,19)])
def test_coco_compressed_and_uncompressed_roundtrip(shape):
    rng = np.random.default_rng(25)
    m = (rng.random(shape) > .6)
    for compressed in (True, False):
        rle = encode_rle(m, compressed=compressed)
        assert np.array_equal(decode_mask(rle, *shape), m)


def test_rle_integer_delta_encoding_and_zero_runs():
    counts = [0, 45, 0, 70, 15, 0, 70, 160, 0, 23]
    assert _uncompress_counts(_compress_counts(counts)) == counts


def test_polygon_mask_has_correct_shape():
    mask = decode_mask([[2,2,7,2,7,7,2,7]], 10, 10)
    assert mask.shape == (10,10) and mask[4,4] and not mask[0,0]
