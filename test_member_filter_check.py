import json

import member_filter_check


def test_member_step_never_ranks_the_right_message_lower():
    with open("eval_set.json", encoding="utf-8") as f:
        rows = member_filter_check.check(json.load(f))
    for r in rows:
        assert r["rank_member_first"] <= r["rank_all_messages"], r["question"]
    assert member_filter_check.rates(rows, "rank_member_first")["top1"] > member_filter_check.rates(rows, "rank_all_messages")["top1"]
