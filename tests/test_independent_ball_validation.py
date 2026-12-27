"""Independent label validation must fail before detector inference on invalid data."""

from copy import deepcopy

import pytest

from experiments.evaluate_independent_ball import validate


def sample():
    item={"video":"fixture.mp4","video_sha256":"fixture","frame":3,"width":100,"height":100,
          "image":"images/fixture.jpg","reviewed":True,"visibility":"visible","center_pixels":[10,20]}
    return item,{"items":[deepcopy(item)]}


def test_valid_exact_manifest_and_native_coordinates():
    item,manifest=sample()
    validate([item],manifest)


@pytest.mark.parametrize("change",["foreign","duplicate","outside","unreviewed"])
def test_invalid_annotations_are_rejected(change):
    item,manifest=sample()
    items=[item]
    if change=="foreign":
        item['video_sha256']='other'
    elif change=="duplicate":
        items.append(deepcopy(item))
    elif change=="outside":
        item['center_pixels']=[120,20]
    else:
        item['reviewed']=False
    with pytest.raises(ValueError):
        validate(items,manifest)
