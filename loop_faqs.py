import warnings
warnings.filterwarnings("ignore", message=".*type is unknown and inference may fail.*", category=UserWarning)

import argparse
import os
import re
import time

from core.rag_engine import query_hybrid_graphrag


def load_questions(path: str) -> list[str]:
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip() and not line.startswith("#")]


def count_completed(out_path: str) -> int:
    if not os.path.isfile(out_path):
        return 0
    with open(out_path, "r", encoding="utf-8") as f:
        return sum(1 for line in f if re.match(r"^Q\d+\.", line))


def to_one_liner(raw_text: str) -> str:
    line = " ".join(str(raw_text).strip().splitlines())
    line = re.sub(r"^[-*•\d.)\s]+", "", line).strip()
    # Keep only the first sentence if the model returns more than one
    first_sentence = re.split(r"(?<=[.!?])\s+", line, maxsplit=1)[0]
    return first_sentence.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Loop DPDP questions from a .txt file through Hybrid GraphRAG")
    parser.add_argument("--questions", type=str, default="dpdp_questions.txt", help="Input .txt file with one question per line")
    parser.add_argument("--out", type=str, default="dpdp_100_faqs.txt", help="Output .txt file for Q&A pairs")
    parser.add_argument("--k", type=int, default=3, help="Top-k chunks to retrieve per question (default: 3)")
    parser.add_argument("--delay", type=float, default=1.5, help="Pause in seconds between API calls (default: 1.5)")
    args = parser.parse_args()

    questions = load_questions(args.questions)
    already_done = count_completed(args.out)

    if already_done >= len(questions):
        print(f"\n[+] All {len(questions)} FAQs are already saved in {args.out}\n")
        return

    print(f"\n[*] Running {len(questions)} questions from {args.questions} (starting at Q{already_done + 1})...\n")

    with open(args.out, "a", encoding="utf-8") as out_f:
        for idx, question in enumerate(questions, start=1):
            if idx <= already_done:
                continue

            prompt_q = (
                f"{question} "
                "(Answer in ONE simple, plain-English sentence under 25 words so anyone can understand the DPDP law, with no jargon or bullet points.)"
            )
            res = query_hybrid_graphrag(prompt_q, k=args.k)
            answer = to_one_liner(res["answer"])

            out_f.write(f"Q{idx}. {question}\n")
            out_f.write(f"A{idx}. {answer}\n\n")
            out_f.flush()

            print(f"[Q{idx}/{len(questions)}] {question}")
            print(f"   -> {answer}\n")

            if idx < len(questions) and args.delay > 0:
                time.sleep(args.delay)

    print(f"[+] Completed! All {len(questions)} one-liner FAQs saved to {args.out}\n")


if __name__ == "__main__":
    main()
