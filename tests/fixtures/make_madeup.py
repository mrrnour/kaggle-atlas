"""Write tests/fixtures/madeup/: a made-up Meta Kaggle in the real files' shape (ticket 142).

    python tests/fixtures/make_madeup.py

Three made-up competitions, their teams, scores, tags and write-ups; no Kaggle text. The public
repo's tests build the database and the public page from it (the real sample,
tests/fixtures/meta_kaggle_sample/, holds Kaggle text and stays private). The output is committed;
run this again only to change it.
"""

from __future__ import annotations

import csv
import hashlib
import shutil
from pathlib import Path

OUT = Path(__file__).with_name("madeup")

COMPETITION_COLUMNS = (
    "Id", "Slug", "Title", "Subtitle", "HostSegmentTitle", "ForumId", "OrganizationId",
    "EnabledDate", "DeadlineDate", "ProhibitNewEntrantsDeadlineDate", "TeamMergerDeadlineDate",
    "TeamModelDeadlineDate", "ModelSubmissionDeadlineDate", "FinalLeaderboardHasBeenVerified",
    "HasKernels", "OnlyAllowKernelSubmissions", "HasLeaderboard", "LeaderboardPercentage",
    "ScoreTruncationNumDecimals", "EvaluationAlgorithmAbbreviation", "EvaluationAlgorithmName",
    "EvaluationAlgorithmDescription", "EvaluationAlgorithmIsMax", "MaxDailySubmissions",
    "NumScoredSubmissions", "MaxTeamSize", "BanTeamMergers", "EnableTeamModels", "RewardType",
    "RewardQuantity", "NumPrizes", "UserRankMultiplier", "CanQualifyTiers", "TotalTeams",
    "TotalCompetitors", "TotalSubmissions", "LicenseName", "Overview", "Rules",
    "DatasetDescription", "TotalCompressedBytes", "TotalUncompressedBytes", "ValidationSetName",
    "ValidationSetValue", "EnableSubmissionModelHashes", "EnableSubmissionModelAttachments",
    "HostName", "CompetitionTypeId")  # fmt: skip
TEAM_COLUMNS = (
    "Id", "CompetitionId", "TeamLeaderId", "TeamName", "ScoreFirstSubmittedDate",
    "LastSubmissionDate", "PublicLeaderboardSubmissionId", "PrivateLeaderboardSubmissionId",
    "IsBenchmark", "Medal", "MedalAwardDate", "PublicLeaderboardRank", "PrivateLeaderboardRank",
    "WriteUpForumTopicId")  # fmt: skip
SUBMISSION_COLUMNS = (
    "Id", "SubmittedUserId", "TeamId", "SourceKernelVersionId", "SubmissionDate", "ScoreDate",
    "IsAfterDeadline", "IsSelected", "PublicScoreLeaderboardDisplay", "PublicScoreFullPrecision",
    "PrivateScoreLeaderboardDisplay", "PrivateScoreFullPrecision")  # fmt: skip
TAG_COLUMNS = ("Id", "ParentTagId", "Name", "Slug", "FullPath", "Description", "DatasetCount",
               "CompetitionCount", "KernelCount")  # fmt: skip
TOPIC_COLUMNS = ("Id", "ForumId", "KernelId", "LastForumMessageId", "FirstForumMessageId",
                 "CreationDate", "LastCommentDate", "Title", "IsSticky", "TotalViews", "Score",
                 "TotalMessages", "TotalReplies")  # fmt: skip
MESSAGE_COLUMNS = ("Id", "ForumTopicId", "PostUserId", "PostDate", "ReplyToForumMessageId",
                   "Message", "RawMarkdown", "Medal", "MedalAwardDate")  # fmt: skip

TAGS = [  # (id, parent, name, slug, full path)
    (90100, "", "data type", "data-type", "data type"),
    (90101, 90100, "tabular", "tabular-data", "data type > tabular"),
    (90102, 90100, "image", "image-data", "data type > image"),
    (90200, "", "task", "task", "task"),
    (90201, 90200, "binary classification", "binary-classification",
     "task > binary-classification"),
    (90202, 90200, "regression", "regression", "task > regression"),
    (90203, 90200, "multiclass classification", "multiclass-classification",
     "task > multiclass-classification"),
]

# (id, slug, title, metric abbreviation, metric name, higher is better, tags, year, bytes)
COMPETITIONS = [
    (80001, "made-up-churn", "Made-up Churn: will a subscriber leave?", "AUC",
     "Area Under Receiver Operating Characteristic Curve", True, (90101, 90201), 2021,
     (12_000_000, 40_000_000)),
    (80002, "made-up-prices", "Made-up Prices: the price of a used bike", "RMSE",
     "Root Mean Squared Error", False, (90101, 90202), 2022, (3_000_000, 9_000_000)),
    (80003, "made-up-leaves", "Made-up Leaves: which tree is this leaf from?",
     "CategorizationAccuracy", "Categorization Accuracy", True, (90102, 90203), 2023,
     (900_000_000, 950_000_000)),
]

# made-up write-ups, per competition by rank: the words the fixed rules read
WRITEUPS = {
    "made-up-churn": [
        "Thanks to the hosts. Our final model is a LightGBM trained on 5-fold stratified "
        "cross-validation. Feature engineering mattered most: target encoding of the plan id, "
        "counts per user and the days since the last login. We averaged it with an XGBoost "
        "model; the blend gained 0.002 AUC over the single model.",
        "We used CatBoost with its own handling of categorical columns and group k-fold by "
        "user. Lag features of the monthly usage helped. The final submission is a weighted "
        "average of three CatBoost seeds.",
        "A logistic regression on one-hot encoded columns, then a LightGBM on the same "
        "features with stratified 5-fold. Simple, and the gap to first place was small.",
    ],
    "made-up-prices": [
        "We predicted the log of the price with LightGBM and 10-fold cross-validation. Key "
        "features: the age of the bike, the brand's mean price (target encoding inside each "
        "fold) and the text length of the listing. Stacking with a ridge regression on top of "
        "LightGBM and XGBoost gave the final score.",
        "A random forest and a gradient boosting model, averaged. We filled missing values with "
        "the median and used k-fold cross-validation.",
        "XGBoost on the raw columns plus ratio features, tuned with Optuna, 5-fold.",
    ],
    "made-up-leaves": [
        "An ensemble of EfficientNet and ResNet models fine-tuned on the leaf photos, with "
        "heavy augmentation (flips, crops, colour jitter) and test-time augmentation. We used "
        "5-fold stratified cross-validation and averaged the folds' predictions.",
        "A single ConvNeXt trained with mixup and label smoothing; pseudo-labelling of the "
        "test set gave the last step up.",
        "Transfer learning from an ImageNet ResNet50, then a k-nearest neighbours vote on its "
        "embeddings.",
    ],
}
TEAMS = ["Alpha Team", "Beta Squad", "Gamma Ray"]


def _write(name: str, columns: tuple[str, ...], rows: list[dict[str, object]]) -> None:
    target = OUT / "meta_kaggle" / name
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="", encoding="utf-8") as handle:
        out = csv.DictWriter(handle, columns, quoting=csv.QUOTE_ALL)
        out.writeheader()
        for row in rows:
            out.writerow({c: row.get(c, "") for c in columns})


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    comps, teams, subs, comp_tags, topics, messages, manifest = [], [], [], [], [], [], []
    texts = OUT / "texts"
    for cid, slug, title, abbr, metric, is_max, tags, year, (packed, whole) in COMPETITIONS:
        comps.append({
            "Id": cid, "Slug": slug, "Title": title, "Subtitle": "A made-up competition",
            "HostSegmentTitle": "Featured", "ForumId": cid + 1_000_000,
            "EnabledDate": f"01/10/{year} 00:00:00", "DeadlineDate": f"04/10/{year} 23:59:00",
            "FinalLeaderboardHasBeenVerified": "True", "HasKernels": "True",
            "OnlyAllowKernelSubmissions": "False", "HasLeaderboard": "True",
            "LeaderboardPercentage": "30", "ScoreTruncationNumDecimals": "5",
            "EvaluationAlgorithmAbbreviation": abbr, "EvaluationAlgorithmName": metric,
            "EvaluationAlgorithmIsMax": str(is_max), "MaxDailySubmissions": "5",
            "NumScoredSubmissions": "2", "MaxTeamSize": "5", "RewardType": "USD",
            "RewardQuantity": "10000.0000", "NumPrizes": "3", "TotalTeams": "3",
            "TotalCompetitors": "7", "TotalSubmissions": "60",
            "Overview": f"# Description\n\nA made-up competition: {title}",
            "TotalCompressedBytes": packed, "TotalUncompressedBytes": whole,
            "CompetitionTypeId": "1"})  # fmt: skip
        for i, tag in enumerate(tags):
            comp_tags.append({"Id": cid * 10 + i, "CompetitionId": cid, "TagId": tag})
        for rank, (team, words) in enumerate(zip(TEAMS, WRITEUPS[slug], strict=True), 1):
            tid, sid, topic = cid * 100 + rank, cid * 1000 + rank, cid * 10 + rank
            score = (0.90 - rank / 100) if is_max else (0.20 + rank / 100)
            teams.append({
                "Id": tid, "CompetitionId": cid, "TeamLeaderId": tid + 5, "TeamName": team,
                "LastSubmissionDate": f"04/10/{year}", "PublicLeaderboardSubmissionId": sid,
                "PrivateLeaderboardSubmissionId": sid, "IsBenchmark": "False",
                "Medal": str(rank), "PublicLeaderboardRank": rank,
                "PrivateLeaderboardRank": rank, "WriteUpForumTopicId": topic})  # fmt: skip
            subs.append({
                "Id": sid, "SubmittedUserId": tid + 5, "TeamId": tid,
                "SubmissionDate": f"04/10/{year}", "ScoreDate": f"04/10/{year}",
                "IsAfterDeadline": "False", "IsSelected": "True",
                "PublicScoreLeaderboardDisplay": f"{score:.5f}",
                "PublicScoreFullPrecision": f"{score}",
                "PrivateScoreLeaderboardDisplay": f"{score:.5f}",
                "PrivateScoreFullPrecision": f"{score}"})  # fmt: skip
            topics.append({"Id": topic, "ForumId": cid + 1_000_000, "FirstForumMessageId": topic,
                           "LastForumMessageId": topic, "CreationDate": f"04/12/{year} 10:00:00",
                           "Title": f"{rank} place solution", "IsSticky": "False",
                           "TotalMessages": "1", "TotalReplies": "0"})  # fmt: skip
            messages.append({"Id": topic, "ForumTopicId": topic, "PostUserId": tid + 5,
                             "PostDate": f"04/12/{year} 10:00:00", "Message": words,
                             "RawMarkdown": words})  # fmt: skip
            path = f"writeup/{slug}/{topic}.md"
            body = words + "\n"
            (texts / path).parent.mkdir(parents=True, exist_ok=True)
            (texts / path).write_text(body, encoding="utf-8")
            manifest.append({
                "path": path, "kind": "writeup", "competition": slug, "rank": rank,
                "team_id": tid, "topic_id": topic,
                "url": f"https://www.kaggle.com/competitions/{slug}/discussion/{topic}",
                "source": "meta-kaggle:ForumMessages",
                "sha256": hashlib.sha256(body.encode()).hexdigest(),
                "bytes": len(body.encode())})  # fmt: skip
    _write("Competitions.csv", COMPETITION_COLUMNS, comps)
    _write("Teams.csv", TEAM_COLUMNS, teams)
    _write("Submissions.csv", SUBMISSION_COLUMNS, subs)
    _write("CompetitionTags.csv", ("Id", "CompetitionId", "TagId"), comp_tags)
    _write("Tags.csv", TAG_COLUMNS, [dict(zip(TAG_COLUMNS[:5], t, strict=True)) for t in TAGS])
    _write("ForumTopics.csv", TOPIC_COLUMNS, topics)
    _write("Forums.csv", ("Id", "ParentForumId", "Title"),
           [{"Id": c[0] + 1_000_000, "Title": c[2]} for c in COMPETITIONS])
    _write("ForumMessages.csv", MESSAGE_COLUMNS, messages)
    columns = ("path", "kind", "competition", "rank", "team_id", "topic_id", "url", "source",
               "sha256", "bytes")  # fmt: skip
    with (OUT / "texts_manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        out = csv.DictWriter(handle, columns)
        out.writeheader()
        out.writerows(manifest)
    print(f"wrote {OUT}: {len(comps)} competitions, {len(teams)} teams, {len(manifest)} write-ups")


if __name__ == "__main__":
    main()
