# Findings

Measured results from this repository. Every number below comes from a file in the repository, named under each finding.

## How often does the engine find the right member, message and answer?

**How it was tested:** `eval_qa.py` scores 26 hand-written, paraphrased questions (`eval_set.json`), each labelled with the message
that answers it and a phrase the answer must contain. Subject = spaCy NER with fuzzy first-name matching picked the right member;
retrieval = the top-ranked message (cosine similarity over `all-MiniLM-L6-v2` embeddings) is the labelled one; answer = the returned
answer contains the phrase.

| Measure | Right | Of | Share |
|---|---|---|---|
| Member (subject) | 26 | 26 | 100% |
| Message (retrieval) | 25 | 26 | 96% |
| Answer | 25 | 26 | 96% |

The one miss asks for Lorenzo's Thursday booking; the top-ranked message is his Saturday dinner at The Fat Duck.

**Decision:** CI fails if answer accuracy drops below 90%.

**Skills shown:** sentence-transformers embeddings, cosine-similarity ranking, spaCy NER, fuzzy matching, labelled evaluation set,
CI quality gate.

**Source:** `eval_results.csv`, `eval_set.json`, `eval_qa.py`; the 90% gate is `test_counts.py` (`assert scores["answer_ok"] >= 0.9`),
run in `.github/workflows/ci.yml`.

## What did fixing how counts are read change?

**How it was tested:** the same 26 questions before and after the extraction rules stopped reading dates such as "November 20" as
quantities and learned number words such as "four".

| Run | Answers right | Share |
|---|---|---|
| Before the fix | 22 of 26 | 85% |
| After the fix | 25 of 26 | 96% |

Before the fix, "How many front-row seats does Hans need?" was answered "Hans Müller has 20 item(s)", and two companion questions
about Hans were answered wrongly.

**Decision:** the quantity rules skip dates and accept number words; the evaluation stays in CI so a regression shows up.

**Skills shown:** regex extraction rules, error analysis on labelled questions.

**Source:** `README.md`, `test_counts.py` (the date and number-word cases); the earlier `eval_results.csv` in commit 79e2417 (22 of 26), the current `eval_results.csv` (25 of 26).

## Does finding the member first matter?

**Test.** `member_filter_check.py` ranks messages for each of the 26 labelled questions two ways, with the same MiniLM embeddings:
only the named member's messages (what `main.py` does, a median of 10 messages) and all 100 messages with no member step. It records
where the expected message lands under each.

| Search | Right message first | Right message in the top 3 |
|---|---|---|
| Member's messages only | 25 of 26 (96%) | 26 of 26 (100%) |
| All 100 messages | 23 of 26 (88%) | 24 of 26 (92%) |

**What it shows.** Skipping the member step costs two first-place answers and two top-3 places. The losses are the questions where
other members wrote similar messages: "What is Armand's new phone number?" drops from 1st to 5th because other members also post
numbers, and Lorenzo's restaurant request drops from 3rd to 21st. The member step never ranks the right message lower.

**Decision.** The engine keeps finding the member before it ranks. `test_member_filter_check.py` fails if the member step ever ranks
a labelled message lower than the plain search.

**Source.** `member_filter_check.csv` (rank under each search, per question), `member_filter_check.py`, `eval_set.json`.
