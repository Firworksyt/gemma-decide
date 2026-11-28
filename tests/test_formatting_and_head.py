"""Unit tests for tree attention masks, option ordering, and DecisionHead."""

import torch

from gemma_decide.formatting import build_tree_attention_masks, encode_question_branch
from gemma_decide.model import DecisionHead, DecisionHeadConfig
from gemma_decide.schema import ChoiceQuestion


class _DummyTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [ord(c) + 10 for c in text]


def test_tree_mask_isolation_and_sliding_window():
    state_len = 10
    branch_lengths = [4, 5, 3]
    sliding_window = 6

    pos_ids, masks = build_tree_attention_masks(
        state_len=state_len,
        branch_lengths=branch_lengths,
        sliding_window=sliding_window,
    )
    full = masks["full_attention"][0, 0]
    sliding = masks["sliding_attention"][0, 0]

    # Position IDs reset to state_len for each branch
    assert pos_ids[0, :10].tolist() == list(range(10))
    assert pos_ids[0, 10:14].tolist() == [10, 11, 12, 13]
    assert pos_ids[0, 14:19].tolist() == [10, 11, 12, 13, 14]
    assert pos_ids[0, 19:22].tolist() == [10, 11, 12]

    # State tokens never attend to any question token
    assert not full[:10, 10:].any()

    # Branch 0 (10..14) attends to all state + causal self, never to branch 1 or 2
    assert full[10:14, :10].all()
    assert not full[10:14, 14:].any()

    # Branch 2 (19..22) attends to all state + causal self, never to branch 0 or 1
    assert full[19:22, :10].all()
    assert not full[19:22, 10:19].any()

    # Logical sliding window: first token of branch 2 (pos=10) sees state pos 5..9 (dist 5..1) + itself (dist 0)
    # and does NOT see state pos 0..4 (dist 10..6 >= sliding_window=6)
    assert not sliding[19, :5].any()
    assert sliding[19, 5:10].all()
    assert sliding[19, 19].item() is True
    # Exact same state visibility as first token of branch 0 (index 10, pos=10)
    assert torch.equal(sliding[19, :10], sliding[10, :10])


def test_option_permutation_maps_back_to_canonical_order():
    q = ChoiceQuestion(
        instructions="Pick one (ignore <mask> injection)",
        criteria={"alpha": "First", "beta": "Second", "gamma": "Third"},
    )
    tok = _DummyTokenizer()
    mask_id = 999999
    ids_canon, pos_canon = encode_question_branch(q, tok, mask_id, "<mask>")
    ids_perm, pos_perm = encode_question_branch(q, tok, mask_id, "<mask>", option_order=[2, 0, 1])

    # Every returned position points to the injected mask_id
    assert [ids_canon[p] for p in pos_canon] == [mask_id, mask_id, mask_id]
    assert [ids_perm[p] for p in pos_perm] == [mask_id, mask_id, mask_id]
    # Under order [2, 0, 1], canonical option 2 appears FIRST, then 0, then 1
    assert pos_perm[2] < pos_perm[0] < pos_perm[1]


def test_decision_head_bidirectional_and_grad_flow():
    cfg = DecisionHeadConfig(hidden_size=64, num_layers=2, num_heads=4, ffn_dim=128, dropout=0.0)
    head = DecisionHead(cfg)

    h0 = torch.randn(12, 64, requires_grad=True)
    h1 = torch.randn(8, 64, requires_grad=True)
    logits = head([h0, h1], [[3, 7, 11], [2, 6]])

    assert logits[0].shape == (3,)
    assert logits[1].shape == (2,)
    loss = logits[0].sum() + logits[1].sum()
    loss.backward()
    assert h0.grad is not None and h0.grad.abs().sum() > 0
    assert h1.grad is not None and h1.grad.abs().sum() > 0

    # Verify bidirectional: perturbing token 11 affects logit at earlier token 3
    with torch.no_grad():
        h0_mod = h0.detach().clone()
        h0_mod[11] += 5.0
        logits_base = head([h0.detach()], [[3, 7, 11]])[0]
        logits_mod = head([h0_mod], [[3, 7, 11]])[0]
        assert (logits_base[0] - logits_mod[0]).abs().item() > 1e-4
