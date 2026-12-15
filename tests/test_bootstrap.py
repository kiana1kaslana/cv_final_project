import numpy as np
import pytest
from bootstrap_comparison import paired_intervals


def test_identical_predictions_have_zero_paired_difference():
    matrix=np.zeros((2,4,4),dtype=np.int64)
    matrix[0,:2,:2]=[[8,2],[1,9]]
    matrix[1,:2,:2]=[[2,3],[4,1]]
    result=paired_intervals({'baseline':matrix,'context':matrix.copy()},draws=100)
    assert result['comparisons']['context']=={
        'difference_from_baseline_pp':0.0,'percentile_95_interval_pp':[0.0,0.0]}


def test_known_dice_gain_excludes_absent_classes():
    base=np.zeros((3,4,4),dtype=np.int64);base[:,:2,:2]=[[3,1],[1,3]]
    perfect=np.zeros_like(base);perfect[:,0,0]=perfect[:,1,1]=4
    result=paired_intervals({'baseline':base,'context':perfect},draws=100)
    assert result['observed_scores']['baseline']==.75
    assert result['comparisons']['context']=={
        'difference_from_baseline_pp':25.0,'percentile_95_interval_pp':[25.0,25.0]}


def test_unaligned_sample_counts_are_rejected():
    with pytest.raises(ValueError,match='aligned'):
        paired_intervals({'baseline':np.ones((2,4,4),dtype=np.int64),
                          'context':np.ones((3,4,4),dtype=np.int64)},draws=100)
