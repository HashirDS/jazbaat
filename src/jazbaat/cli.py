"""Command line: ``jazbaat "text"``, ``jazbaat train``, ``jazbaat eval``."""

from __future__ import annotations

import argparse
import json
import sys

from . import __version__, analyze


def _print_result(text: str, result, as_json: bool) -> None:
    if as_json:
        print(json.dumps({"text": text, **result.to_dict()}, ensure_ascii=False))
    else:
        print(f"{result.label:<9} {result.score:+.3f}  [{result.script}]  {text}")


def _cmd_analyze(args) -> int:
    texts = args.text or [line.rstrip("\n") for line in sys.stdin if line.strip()]
    if args.model:
        from .model import SentimentModel

        results = SentimentModel.load(args.model).predict(texts)
    else:
        results = [analyze(t) for t in texts]
    for text, result in zip(texts, results):
        _print_result(text, result, args.json)
    return 0


def _cmd_train(args) -> int:
    from .model import SentimentModel, load_csv

    texts, labels = load_csv(args.csv, args.text_col, args.label_col)
    if args.test_size > 0:
        from sklearn.model_selection import train_test_split

        x_tr, x_te, y_tr, y_te = train_test_split(
            texts, labels, test_size=args.test_size, random_state=42, stratify=labels
        )
    else:
        x_tr, y_tr, x_te, y_te = texts, labels, [], []

    model = SentimentModel().fit(x_tr, y_tr)
    model.save(args.output)
    print(f"Trained on {len(x_tr)} rows -> {args.output}")
    if x_te:
        print(f"Held-out ({len(x_te)} rows):")
        print(model.evaluate(x_te, y_te))
    return 0


def _cmd_eval(args) -> int:
    from .model import SentimentModel, canonical_label, load_csv

    texts, labels = load_csv(args.csv, args.text_col, args.label_col)
    if args.model:
        print(SentimentModel.load(args.model).evaluate(texts, labels))
        return 0

    # Lexicon baseline: no sklearn needed for the numbers themselves.
    gold = [canonical_label(l) for l in labels]
    pred = [analyze(t).label for t in texts]
    acc = sum(g == p for g, p in zip(gold, pred)) / max(len(gold), 1)
    print(f"lexicon baseline on {len(gold)} rows: accuracy={acc:.3f}")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    # Let "jazbaat some text" work without typing the subcommand.
    if argv and argv[0] not in {"analyze", "train", "eval", "-h", "--help", "--version"}:
        argv.insert(0, "analyze")

    parser = argparse.ArgumentParser(prog="jazbaat", description=__doc__)
    parser.add_argument("--version", action="version", version=f"jazbaat {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("analyze", help="score text (args, or one per line on stdin)")
    p.add_argument("text", nargs="*")
    p.add_argument("--model", help="trained .joblib model; default is the lexicon")
    p.add_argument("--json", action="store_true", help="one JSON object per line")
    p.set_defaults(func=_cmd_analyze)

    for name, func, helptext in (
        ("train", _cmd_train, "train a model from a CSV"),
        ("eval", _cmd_eval, "evaluate the lexicon or a model on a CSV"),
    ):
        p = sub.add_parser(name, help=helptext)
        p.add_argument("csv")
        p.add_argument("--text-col", default="text")
        p.add_argument("--label-col", default="label")
        if name == "train":
            p.add_argument("-o", "--output", default="jazbaat-model.joblib")
            p.add_argument("--test-size", type=float, default=0.2)
        else:
            p.add_argument("--model")
        p.set_defaults(func=func)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
