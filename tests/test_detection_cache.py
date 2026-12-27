"""Raw cache must record actual scores and refuse overwrites."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from src.tracking.detection_cache import DetectionRecorder


class Array:
    def __init__(self, values):
        self.values=values

    def cpu(self):
        return self

    def tolist(self):
        return self.values


def test_raw_scores_classes_and_native_frame_are_preserved(tmp_path):
    weights=tmp_path/'fixture.pt'
    weights.write_bytes(b'fixture')
    record=DetectionRecorder(weights,tmp_path/'cache')
    record.frame_index=78
    boxes=SimpleNamespace(xyxy=Array([[1,2,4,8]]),conf=Array([.23]),cls=Array([0]))
    prediction=SimpleNamespace(results=[SimpleNamespace(boxes=boxes,orig_img=np.zeros((10,20,3),np.uint8),names={0:'person'})])
    record(prediction)
    data=json.loads((tmp_path/'cache'/'000078.json').read_text())
    assert data['predictions'][0]['confidence']==.23 and data['native_shape']==[10,20,3]
    with pytest.raises(FileExistsError):
        record(prediction)
