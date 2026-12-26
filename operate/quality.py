"""Ask a server 20 questions with known answers. Quick to run, and only a rough guide.

    uv run -m operate.quality
    uv run -m operate.quality --url http://127.0.0.1:11434 --model gpt-oss:20b
"""

import argparse
import re

from common import save
from operate.load import ask

NOTE = ("Hi all. The Lisbon trip moves from 4 May to 11 May because Priya is at a wedding. The hotel is now "
        "Casa Verde, not the Alma. Tom will book trains. Budget stays at 2,400 euros. Send receipts to Mei.")
READ = f"Read this message.\n\n{NOTE}\n\n"

# (kind, question, pattern the answer must match)
QUESTIONS = [
    ("facts", "What is the chemical symbol for gold? Reply with only the symbol.", r"\bAu\b"),
    ("facts", "Which planet is closest to the Sun? Reply with one word.", r"\bMercury\b"),
    ("facts", "Who wrote Pride and Prejudice? Reply with only the name.", r"\bAusten\b"),
    ("facts", "What is the capital of Australia? Reply with one word.", r"\bCanberra\b"),
    ("facts", "In which year did the Berlin Wall fall? Reply with only the year.", r"\b1989\b"),
    ("reasoning", "What is 17 times 24? Reply with only the number.", r"\b408\b"),
    ("reasoning", "A shirt costs $40 after a 20% discount. What was the original price in dollars? Reply with only the number.", r"\b50\b"),
    ("reasoning", "Ana is taller than Ben. Ben is taller than Cy. Who is shortest? Reply with one word.", r"\bCy\b"),
    ("reasoning", "A train leaves at 14:50 and arrives at 17:15. How many minutes is the trip? Reply with only the number.", r"\b145\b"),
    ("reasoning", "I have 3 boxes with 4 bags each, and 5 coins in each bag. I lose 7 coins. How many are left? Reply with only the number.", r"\b53\b"),
    ("reading", READ + "What is the new date of the trip? Reply with only the date.", r"\b11(th)?( of)? May\b|\bMay 11(th)?\b"),
    ("reading", READ + "Which hotel are they staying at? Reply with only the name.", r"^\W*(the )?Casa Verde\W*$"),
    ("reading", READ + "Who gets the receipts? Reply with only the name.", r"^\W*Mei\W*$"),
    ("reading", READ + "Why did the date change? Reply in one short sentence.", r"\bwedding\b"),
    ("reading", READ + "Who is booking flights? If the message doesn't say, reply with only the word UNKNOWN.", r"^\W*UNKNOWN\W*$"),
    ("instructions", "Reply with only the word banana, in capital letters.", r"^\W*BANANA\W*$"),
    ("instructions", "List three colors, separated by commas, on one line, with nothing else.", r"^\s*\w+, ?\w+, ?\w+\.?\s*$"),
    ("instructions", 'Reply with only this JSON, with the right number filled in: {"legs_on_a_spider": ?}', r'^\s*(```(json)?\s*)?\{\s*"legs_on_a_spider"\s*:\s*8\s*\}\s*(```)?\s*$'),
    ("instructions", "Write the word 'stop' backwards. Reply with only the result.", r"^\W*pots\W*$"),
    ("instructions", "Translate 'good morning' into Spanish. Reply with only the translation.", r"^\W*buenos d[ií]as\W*$"),
]


def right(answer, pattern):
    return re.search(pattern, answer.strip(), 0 if pattern.isupper() or "BANANA" in pattern else re.I) is not None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--model")
    parser.add_argument("--note", default="")
    args = parser.parse_args()
    score, wrong = {}, []
    for kind, question, pattern in QUESTIONS:
        result = ask(args.url, args.model, [{"role": "user", "content": question}], 2000)
        if "error" in result:
            raise SystemExit(f"No answer from {args.url}: {result['error']}")
        ok = right(result["text"], pattern)
        score.setdefault(kind, []).append(ok)
        if not ok:
            wrong.append((question.replace(READ, "[message] "), " ".join(result["text"].split())[:80] or "(nothing)"))
    lines = [f"{kind:<14}{sum(v)}/{len(v)}" for kind, v in score.items()]
    lines.append(f"{'Total':<14}{sum(map(sum, score.values()))}/{len(QUESTIONS)}")
    print("\n".join(lines))
    for question, answer in wrong:
        print(f"\n  Asked:  {question}\n  Got:    {answer}")
    save("quality", args, "\n".join(lines))


if __name__ == "__main__":
    main()
