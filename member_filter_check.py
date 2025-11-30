"""Does finding the member first matter? For each labelled question in eval_set.json, rank messages two ways with the same
MiniLM embeddings: only the named member's messages (what main.py does) and all 100 messages with no member step. Records the
rank of the expected message under each. Writes member_filter_check.csv (one row per question) and prints top-1 and top-3 rates."""
import csv
import json

import main

OUT = "member_filter_check.csv"


def rank_of(question, pool, target_idx):
    ranked = main.rank_messages(question, pool)
    order = [m["idx"] for m in ranked]
    return order.index(target_idx) + 1 if target_idx in order else None


def check(items):
    rows = []
    for item in items:
        subject = main.find_subject(item["question"])
        member_pool = [m for m in main.flat_messages if m["subject"] == subject]
        rows.append({"question": item["question"],
                     "rank_member_first": rank_of(item["question"], member_pool, item["message"]),
                     "rank_all_messages": rank_of(item["question"], main.flat_messages, item["message"]),
                     "member_messages": len(member_pool)})
    return rows


def rates(rows, key):
    n = len(rows)
    return {"top1": sum(r[key] == 1 for r in rows) / n, "top3": sum(r[key] is not None and r[key] <= 3 for r in rows) / n}


def main_():
    with open("eval_set.json", encoding="utf-8") as f:
        rows = check(json.load(f))
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for key in ("rank_member_first", "rank_all_messages"):
        print(key, rates(rows, key))
    print("questions", len(rows), "members' messages, median", sorted(r["member_messages"] for r in rows)[len(rows) // 2])


if __name__ == "__main__":
    main_()
