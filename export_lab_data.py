"""Exports the member messages and their embeddings for the portfolio Lab demo, with Python's answers to check the browser against.

Usage: python export_lab_data.py <output_dir>

The Lab runs the same all-MiniLM-L6-v2 model in the browser (Transformers.js, its 8-bit ONNX copy) to embed the visitor's
question, ranks the member's messages by cosine similarity against the embeddings written here, and reads the answer with the
same regex rules as main.py. This writes:
- messages.json: every message (member and text, in messages.json order) and the member list;
- embeddings.bin: the messages' embeddings from main.py, as little-endian float16, 384 values per message, in the same order;
- answers.json: for each question in eval_set.json, what main.py returns: the member find_subject picked (and whether spaCy's NER
  or the first-name fallback found it), the top 5 messages with their similarity, and the answer.
"""
import json
import os
import sys

import numpy as np

import main


def subject_source(question):
    """Which step of main.find_subject named the member: 'ner', 'first_name' or None."""
    for ent in main.nlp(question).ents:
        if ent.label_ == "PERSON" and main.map_person_to_username(ent.text):
            return "ner"
    return "first_name" if main.find_subject(question) else None


def main_export(out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    msgs = main.flat_messages
    emb = np.vstack([m["embedding"] for m in msgs]).astype("<f2")
    with open(os.path.join(out_dir, "embeddings.bin"), "wb") as f:
        f.write(emb.tobytes())
    with open(os.path.join(out_dir, "messages.json"), "w", encoding="utf-8") as f:
        json.dump({"note": "messages.json from github.com/Deshraj-Jogiya/NLP-based-Q-A-system; synthetic concierge requests.",
                   "model": main.EMBEDDING_MODEL, "dims": int(emb.shape[1]), "members": main.known_usernames,
                   "messages": [[m["subject"], m["message"]] for m in msgs]}, f, ensure_ascii=False)

    with open("eval_set.json", encoding="utf-8") as f:
        items = json.load(f)
    answers = []
    for item in items:
        q = item["question"]
        subject = main.find_subject(q)
        ranked = main.rank_messages(q, [m for m in msgs if m["subject"] == subject]) if subject else []
        q_emb = main.embedder.encode([q], convert_to_numpy=True)
        top = []
        for m in ranked[:5]:
            sim = float(main.cosine_similarity(q_emb, m["embedding"][None])[0][0])
            top.append([int(m["idx"]), round(sim, 6)])
        answers.append({"question": q, "labelled": item["message"], "subject": subject, "subject_source": subject_source(q),
                        "top": top, "answer": main.answer_question(q)["answer"]})
    with open(os.path.join(out_dir, "answers.json"), "w", encoding="utf-8") as f:
        json.dump({"source": "main.py answer_question on eval_set.json", "questions": answers}, f, ensure_ascii=False, indent=1)
    print(f"{len(msgs)} messages ({emb.nbytes / 1e6:.1f} MB of embeddings) and {len(answers)} answered questions written to {out_dir}")
    print("subject found by:", {s: sum(a["subject_source"] == s for a in answers) for s in ("ner", "first_name", None)})


if __name__ == "__main__":
    main_export(sys.argv[1])
