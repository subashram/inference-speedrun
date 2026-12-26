"""Feel a speed before you choose it as a target. No model involved.

    uv run -m operate.feel --first 2 --speed 15
"""

import argparse
import time

TEXT = (
    "Bread rises because yeast eats the sugar in the dough and gives off gas. The gas is "
    "trapped by gluten, a stretchy net that forms when you knead flour and water together. "
    "In the oven the bubbles swell, the net sets firm, and you are left with a light loaf."
)
TOKENS = 59  # what Qwen3 counts in those 50 words

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--first", type=float, default=2, help="seconds before the first word")
    parser.add_argument("--speed", type=float, default=15, help="tokens per second after that")
    args = parser.parse_args()
    if args.first < 0 or args.speed <= 0:
        parser.error("--first can't be negative, and --speed must be above 0")
    print("> Why does bread rise?\n", flush=True)
    time.sleep(args.first)
    words = TEXT.split()
    for word in words:
        print(word, end=" ", flush=True)
        time.sleep(TOKENS / len(words) / args.speed)
    print()
