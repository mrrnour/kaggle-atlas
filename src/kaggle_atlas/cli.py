"""The public command line (ticket 138): the commands the public copy of the atlas needs, to
build the database and the public page. The local copy adds the rest (``cli_local``, when
present: ``python -m kaggle_atlas`` runs it)."""

from __future__ import annotations

import argparse
import csv
import sqlite3
import tempfile
from pathlib import Path

from kaggle_atlas.build import build_db
from kaggle_atlas.gold import GOLD_REF, export_gold
from kaggle_atlas.texts import DEFAULT_MANIFEST, build_texts, check_texts

DEFAULT_DB = Path("build/recommender.db")
TEXTS_HELP = "the folder of private.db, which holds the saved texts (default data/)"


def run_build_db(out: Path, ref: str, meta_kaggle: Path | None, reports: Path,
                 texts: Path | None = None, reviews: Path | None = None,
                 data_files: Path | None = None, secondary: Path | None = None,
                 embeddings: Path | None = None, code: Path | None = None,
                 state_dir: Path | None = None,
                 rules_dir: Path | None = None, gold_layer: Path | None = None,
                 gold: bool = True, taeyang4: Path | None = None,
                 manifest: Path = DEFAULT_MANIFEST) -> None:  # fmt: skip
    """Build the database at ``out`` from the gold layer on ``ref`` and Meta Kaggle. ADR 0023:
    from the gold layer's file instead when ``gold_layer`` is given, with no gold layer when
    ``gold`` is off, and TaeyanG4 from its layer's file (``taeyang4``) when given."""
    from kaggle_atlas.gold import layer_version

    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        if not gold:
            commit, export = "no gold layer", None
        elif gold_layer is not None:
            commit, export = layer_version(gold_layer) or "?", None
        else:
            commit, export = export_gold(Path.cwd(), Path(tmp), ref), Path(tmp)
        result = build_db(export, out, version=commit, meta_kaggle=meta_kaggle, texts=texts,
                          manifest=manifest if texts else None, reviews=reviews,
                          data_files=data_files,
                          cache=out.parent / "measure_cache.json", secondary=secondary,
                          embeddings=embeddings, code=code,
                          state_dir=state_dir, rules_dir=rules_dir, gold_layer=gold_layer,
                          gold=gold, taeyang4=taeyang4)  # fmt: skip
    print(f"built {out} from {gold_layer or ref} ({commit[:7]})")
    if result.code:
        print(result.code.summary())
    if result.text:
        print(
            f"text: {result.text.chunks:,} chunks from {result.text.texts:,} saved texts, "
            f"{result.text.tags} tag documents; vectors: {result.text.embedded}"
        )
    for name, count in result.counts.items():
        print(f"{name:20} {count:>9,}")
    if result.meta_kaggle:
        reports.mkdir(parents=True, exist_ok=True)
        target = reports / "meta_kaggle.md"
        target.write_text(result.meta_kaggle.markdown())
        print(f"Meta Kaggle report: {target}")
    if result.fills:
        reports.mkdir(parents=True, exist_ok=True)
        (reports / "tag_fills.md").write_text(result.fills.markdown())
        export_gaps(out, reports / "tag_gaps.csv")
        print(f"tag fills and gaps: {reports / 'tag_fills.md'}, {reports / 'tag_gaps.csv'}")
    if result.secondary:
        reports.mkdir(parents=True, exist_ok=True)
        (reports / "secondary.md").write_text(result.secondary.markdown())
        print(
            f"secondary steps: {result.secondary.verified:,} verified of "
            f"{result.secondary.rows:,}; report: {reports / 'secondary.md'}"
        )
    if result.shapes:
        target = reports / "shape_rules.md"
        target.write_text(result.shapes.markdown())
        print(f"verified shape tags: {result.shapes.competitions_tagged:,} competitions; "
              f"report: {target}")  # fmt: skip


def export_gaps(db: Path, target: Path) -> None:
    """Write the tag gap list to a CSV report."""
    con = sqlite3.connect(db)
    with target.open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["entity_kind", "entity_id", "tag_group", "evidence", "proposed_source"])
        writer.writerows(con.execute(
            "SELECT entity_kind, entity_id, tag_group, evidence, proposed_source FROM tag_gap "
            "ORDER BY entity_kind, entity_id, tag_group"))  # fmt: skip
    con.close()


def run_insights(args: argparse.Namespace) -> None:
    """Write the HTML insights report (ticket 41)."""
    from kaggle_atlas.insights import write_report

    # ticket 131: --public writes the page to share (no study, none of your state) beside it
    out = args.out or Path("build/insights.public.html" if args.public else "build/insights.html")
    found = write_report(args.db, out, public=args.public)
    print(f"wrote {out}: {found['solutions']} solutions from {found['studied']} "
          "competitions")  # fmt: skip


def run_texts(args: argparse.Namespace) -> int:
    """Rebuild the saved texts and the manifest, or check the texts against it."""
    if args.check:
        ok, missing, changed = check_texts(args.manifest, args.state_dir)
        print(f"{ok:,} saved texts match the manifest, {len(missing):,} missing, "
              f"{len(changed):,} changed")  # fmt: skip
        for path in changed[:20]:
            print(f"changed: {path}")
        return 1 if changed else 0
    report = build_texts(args.db, args.meta_kaggle, args.state_dir, args.manifest)
    args.reports.mkdir(parents=True, exist_ok=True)
    (args.reports / "texts.md").write_text(report.markdown())
    print(report.markdown(), end="")
    return 0


def add_public(commands: argparse._SubParsersAction,  # type: ignore[type-arg]
               local: bool = False) -> None:  # fmt: skip
    """download, build-db, texts, rules-read and insights, on the command line's subcommands;
    ``local``: with the options that read the secondary sources (the local copy's, ticket 135)."""
    down = commands.add_parser("download", help="fetch the Meta Kaggle files that are missing, "
                               "by Kaggle's API (needs a Kaggle API token)")
    down.add_argument("--meta-kaggle", type=Path, default=Path("data/meta-kaggle"))
    build = commands.add_parser("build-db", help="build the database from the gold layer")
    build.add_argument("--out", type=Path, default=DEFAULT_DB)
    build.add_argument("--ref", default=GOLD_REF, help="git ref holding the gold layer")
    build.add_argument("--meta-kaggle", type=Path, help="folder of Meta Kaggle CSV files")
    build.add_argument("--reports", type=Path, default=Path("build/reports"))
    build.add_argument("--texts", type=Path,
                       help="the folder of private.db, whose saved texts (make texts) give the "
                            "shape quotes")
    build.add_argument("--reviews", type=Path, default=Path("catalog/tags.yml"))
    build.add_argument("--data-files", type=Path, default=Path("catalog/data_files.yml"))
    build.add_argument("--embeddings", type=Path, default=Path("build/embedding_cache.sqlite"),
                       help="vector cache (bge-small, by text sha256)")  # fmt: skip
    build.add_argument("--no-embeddings", action="store_true", help="BM25 only, no vectors")
    build.add_argument("--code", type=Path, default=Path("data/code"),
                       help="code fetched from write-up links (make-db --step code)")
    build.add_argument("--state-dir", type=Path, default=Path("data"),
                       help="the folder of public.db and private.db: the rules reading, code "
                            "checks, mentions and write-up files the build adds (ticket 128)")
    build.add_argument("--rules-dir", type=Path, default=None,
                       help="read the rules reading's steps from here instead of --state-dir "
                            "(make db-no-taeyang4: a reading of every write-up)")  # fmt: skip
    build.add_argument("--gold-layer", type=Path, default=None,
                       help="ADR 0023: start from the gold layer's file (build/layers/gold.db) "
                            "instead of exporting --ref")  # fmt: skip
    build.add_argument("--no-gold", action="store_true",
                       help="ADR 0023: build without the gold layer (its switch, off)")
    if local:
        build.add_argument(
            "--secondary", type=Path, help="folder of secondary sources (make secondary)"
        )
        build.add_argument("--taeyang4", type=Path, default=None,
                           help="ADR 0023: TaeyanG4 from its layer's file "
                                "(build/layers/taeyang4.db) instead of --secondary's CSV "
                                "files")  # fmt: skip
    build.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST,
                       help="the saved texts' manifest (with --texts)")

    texts = commands.add_parser("texts", help="save competition and write-up texts")
    texts.add_argument("--db", type=Path, default=DEFAULT_DB)
    texts.add_argument("--meta-kaggle", type=Path, default=Path("data/meta-kaggle"))
    texts.add_argument("--state-dir", type=Path, default=None, help=TEXTS_HELP)
    texts.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    texts.add_argument("--reports", type=Path, default=Path("build/reports"))
    texts.add_argument("--check", action="store_true", help="only check texts against hashes")

    rr = commands.add_parser("rules-read", help="read by rules the write-ups no verified "
                             "TaeyanG4 claim covers: new, changed and those older rules read "
                             "(tickets 99, 100, 108); --every for all of them")
    rr.add_argument("--texts", type=Path, default=None, help=TEXTS_HELP)
    rr.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    if local:
        rr.add_argument("--strategies", type=Path,
                        default=Path("data/secondary/taeyang4/strategies.csv"))
    rr.add_argument("--state-dir", type=Path, default=None,
                    help="the folder of public.db and private.db (default data/)")
    rr.add_argument("--rebuild-all", action="store_true", help="read every write-up again")
    rr.add_argument("--every", action="store_true",
                    help="read every saved write-up, claimed or not: the rules-only build "
                         "(make db-no-taeyang4) or a build merged with TaeyanG4; give it a "
                         "--state-dir of its own")  # fmt: skip
    rr.add_argument("--db", type=Path, default=None,
                    help="the import step's database (make db: build/stage.db): a write-up whose "
                    "claims none is verified is read too (ticket 108); without it, only "
                    "write-ups with no claim")  # fmt: skip

    ins = commands.add_parser("insights", help="write the HTML insights report (ticket 41)")
    ins.add_argument("--db", type=Path, default=DEFAULT_DB)
    ins.add_argument("--out", type=Path, default=None,
                     help="default build/insights.html; with --public build/insights.public.html")
    ins.add_argument("--public", action="store_true", help="ticket 131: the page to share: no "
                     "study, none of your state, the atlas's own layers only")
    page = commands.add_parser("page", help="the published page on this computer, in seconds: "
                               "copied from the repo's gh-pages and served on 127.0.0.1, where the "
                               "LLM options (Claude with your key, Ollama) work with no setup")  # fmt: skip
    page.add_argument("--out", type=Path, default=Path("build/page"))
    page.add_argument("--port", type=int, default=8765)
    page.add_argument("--no-open", action="store_true", help="do not open the browser")


def run_public(args: argparse.Namespace) -> bool:
    """Run ``args``' command when it is one of these; False when it is not."""
    if args.command == "download":
        from kaggle_atlas import meta_kaggle_download

        fetched = meta_kaggle_download.download(args.meta_kaggle)
        print(f"{len(fetched)} files downloaded into {args.meta_kaggle}")
    elif args.command == "build-db":
        run_build_db(
            args.out,
            args.ref,
            args.meta_kaggle,
            args.reports,
            args.texts,
            args.reviews,
            args.data_files,
            getattr(args, "secondary", None),
            None if args.no_embeddings else args.embeddings,
            args.code,
            args.state_dir,
            args.rules_dir,
            args.gold_layer,
            not args.no_gold,
            getattr(args, "taeyang4", None),
            args.manifest,
        )
    elif args.command == "texts":
        code = run_texts(args)
        if code:
            raise SystemExit(code)
    elif args.command == "rules-read":
        from kaggle_atlas import rules_reading

        strategies = getattr(args, "strategies", None) or Path("strategies.csv")  # unread: --every
        print(rules_reading.read(args.texts, args.manifest, strategies, args.state_dir,
                                 rebuild_all=args.rebuild_all, db=args.db,
                                 every=args.every).summary())
    elif args.command == "insights":
        run_insights(args)
    elif args.command == "page":
        from kaggle_atlas import local_page

        local_page.run(Path.cwd(), args.out, args.port, not args.no_open)
    else:
        return False
    return True


def main(argv: list[str] | None = None) -> None:
    """The public copy's command line."""
    parser = argparse.ArgumentParser(prog="kaggle_atlas", description=__doc__)
    add_public(parser.add_subparsers(dest="command", required=True))
    run_public(parser.parse_args(argv))
