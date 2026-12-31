import pytest

from app.pipeline.retrieval.rrf import reciprocal_rank_fusion


def test_rrf_scores_and_order():
    fused = reciprocal_rank_fusion({"dense": ["a", "b", "c"], "sparse": ["c", "a", "d"]}, k=60)
    scores = {f.key: f.score for f in fused}
    assert scores["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert scores["c"] == pytest.approx(1 / 63 + 1 / 61)
    assert scores["d"] == pytest.approx(1 / 63)
    assert [f.key for f in fused] == ["a", "c", "b", "d"]
    assert fused[0].ranks == {"dense": 1, "sparse": 2}


def test_rrf_ignores_duplicates_within_a_list_and_handles_empty():
    fused = reciprocal_rank_fusion({"dense": ["a", "a", "b"], "sparse": []}, k=60)
    assert [f.key for f in fused] == ["a", "b"]
    assert fused[1].ranks == {"dense": 3}
    assert reciprocal_rank_fusion({"dense": [], "sparse": []}) == []


def test_rrf_rejects_bad_k():
    with pytest.raises(ValueError):
        reciprocal_rank_fusion({"x": ["a"]}, k=0)


def test_rrf_weights_down_weight_a_list():
    fused = reciprocal_rank_fusion({"dense": ["a", "b"], "sparse": ["b", "a"]}, k=60, weights={"sparse": 0.5})
    assert [f.key for f in fused] == ["a", "b"]
    assert fused[0].score == pytest.approx(1 / 61 + 0.5 / 62)
