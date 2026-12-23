"""Read a solution's steps from its code by fixed rules (ticket 51); no LLM.

The code is what ``kaggle_atlas.code_fetch`` fetched on demand into
``data/code/<owner>__<repo>/`` (``read_solution_code``, one solution at a time): Python
files and notebooks are read with ``ast`` (a notebook's code cells joined), R files line by line
with regular expressions. Each rule names a technique in the write-up steps' vocabulary
(TaeyanG4's ids, ``catalog/tags.yml``) and keeps its evidence: the file, the lines and a short
quote of them, and the detail the code states (group-by keys and functions, window sizes, lags,
new column names, model parameters, number of folds).

A step is ``final_used`` when its file leads to the submission: the files that write a
submission, the local modules they import, and, transitively, the files that write a file a
used file reads (pipelines often hand features and predictions over through files on disk).
Otherwise it is ``mentioned``. A repository with no file that writes a submission is read as
a whole: every step is ``mentioned``.

``import_code_steps`` (the build) stores every team's code links with what
``kaggle_atlas.code_scan`` found (``solution_code_link``), and for the repositories fetched on
demand the evidence (``code_step``) and one write-up step per team and technique
(``extracted_by = kaggle_atlas.code_steps``, confidence ``inferred``); a technique the team's
write-up already names is not added again.
"""

from __future__ import annotations

import ast
import json
import re
import sqlite3
import warnings
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from kaggle_atlas.code_fetch import (
    Link,
    fetch_gist,
    fetch_github,
    linked_code,
    read_manifest,
    write_manifest,
)
from kaggle_atlas.code_scan import checks, scan_key
from kaggle_atlas.records import has_table, load_rules

EXTRACTED_BY = "kaggle_atlas.code_steps"
SOURCE = "linked-code"
LICENCE = "per-repository"
FIDELITY = "read from code by rules"
QUOTE = 300
MAX_FILES = 400  # files read per repository
MAX_DETAIL = 12  # items listed per detail

STAGES = {
    "load": "preprocessing",
    "features": "feature-engineering",
    "validate": "validation",
    "models": "modeling",
    "ensemble": "ensemble",
}


@dataclass(frozen=True)
class Found:
    """One place in a file where a rule fired."""

    path: str
    line: int
    end: int
    module: str
    technique: str
    detail: tuple[str, ...]  # e.g. ("keys: var15", "functions: mean, std")
    quote: str


@dataclass
class Repo:
    """What the rules read from one repository."""

    found: list[Found] = field(default_factory=list)
    used_files: set[str] = field(default_factory=set)
    entries: set[str] = field(default_factory=set)  # files that write a submission
    files: int = 0


# --- Python call rules -------------------------------------------------------------------------

CALLS: dict[str, tuple[str, str]] = {}  # call name -> (module, technique)


def _add(module: str, technique: str, names: str) -> None:
    for name in names.split():
        CALLS[name] = (module, technique)


_add("load", "new:table-join", "merge join")
_add("load", "new:table-concat", "concat")
_add(
    "load",
    "missing-value-imputation",
    "fillna SimpleImputer KNNImputer IterativeImputer interpolate",
)
_add("load", "new:deduplication", "drop_duplicates")
_add("load", "new:date-parsing", "to_datetime")
_add("features", "one-hot-encoding", "get_dummies OneHotEncoder")
_add("features", "label-encoding", "LabelEncoder OrdinalEncoder factorize")
_add("features", "target-encoding", "TargetEncoder")
_add("features", "pca", "PCA IncrementalPCA KernelPCA")
_add("features", "truncated-svd", "TruncatedSVD")
_add("features", "tf-idf", "TfidfVectorizer TfidfTransformer")
_add("features", "n-grams", "CountVectorizer HashingVectorizer")
_add("features", "clustering-features", "KMeans MiniBatchKMeans DBSCAN GaussianMixture")
_add("features", "new:tsne-features", "TSNE")
_add("features", "new:matrix-factorization", "NMF FastICA LatentDirichletAllocation")
_add("features", "new:random-projection", "GaussianRandomProjection SparseRandomProjection")
_add("features", "word2vec", "Word2Vec FastText Doc2Vec")
_add("features", "standardization", "StandardScaler")
_add("features", "normalization", "MinMaxScaler RobustScaler MaxAbsScaler Normalizer normalize")
_add("features", "new:quantile-transform", "QuantileTransformer PowerTransformer")
_add("features", "new:binning", "qcut cut KBinsDiscretizer digitize")
_add(
    "features",
    "feature-selection",
    "VarianceThreshold SelectKBest SelectPercentile "
    "SelectFromModel RFE RFECV BorutaPy mutual_info_classif mutual_info_regression",
)
_add("features", "rolling-window-features", "rolling expanding")
_add("features", "new:ewm-features", "ewm")
_add("features", "lag-features", "shift")
_add("features", "new:pct-change-features", "pct_change")
_add("validate", "k-fold-cross-validation", "KFold RepeatedKFold")
_add("validate", "stratified-k-fold", "StratifiedKFold RepeatedStratifiedKFold")
_add("validate", "group-k-fold", "GroupKFold GroupShuffleSplit")
_add("validate", "stratified-group-k-fold", "StratifiedGroupKFold")
_add("validate", "time-series-split", "TimeSeriesSplit")
_add("validate", "new:multilabel-stratified-k-fold", "MultilabelStratifiedKFold")
_add("validate", "new:holdout-validation", "train_test_split")
_add("models", "lightgbm", "LGBMClassifier LGBMRegressor LGBMRanker")
_add("models", "xgboost", "XGBClassifier XGBRegressor XGBRanker")
_add("models", "catboost", "CatBoostClassifier CatBoostRegressor CatBoostRanker CatBoost")
_add("models", "random-forest", "RandomForestClassifier RandomForestRegressor")
_add("models", "extra-trees", "ExtraTreesClassifier ExtraTreesRegressor")
_add(
    "models",
    "gradient-boosted-decision-trees",
    "GradientBoostingClassifier "
    "GradientBoostingRegressor HistGradientBoostingClassifier HistGradientBoostingRegressor",
)
_add("models", "new:adaboost", "AdaBoostClassifier AdaBoostRegressor")
_add("models", "logistic-regression", "LogisticRegression SGDClassifier")
_add("models", "ridge-regression", "Ridge RidgeClassifier RidgeCV")
_add("models", "linear-regression", "LinearRegression Lasso LassoCV ElasticNet ElasticNetCV")
_add("models", "svm", "SVC SVR LinearSVC LinearSVR NuSVC")
_add("models", "k-nearest-neighbors", "KNeighborsClassifier KNeighborsRegressor")
_add("models", "naive-bayes", "GaussianNB MultinomialNB BernoulliNB")
_add("models", "neural-network", "MLPClassifier MLPRegressor Sequential")
_add("models", "new:regularized-greedy-forest", "RGFClassifier RGFRegressor")
_add("models", "new:factorization-machine", "FFM FMClassifier")
_add("ensemble", "stacking", "StackingClassifier StackingRegressor")
_add("ensemble", "rank-averaging", "rankdata")

LIBRARY_TRAIN = {
    ("lgb", "train"): "lightgbm",
    ("lightgbm", "train"): "lightgbm",
    ("xgb", "train"): "xgboost",
    ("xgboost", "train"): "xgboost",
    ("lgb", "cv"): "lightgbm",
    ("xgb", "cv"): "xgboost",
}
AGG = {
    "agg",
    "aggregate",
    "transform",
    "mean",
    "sum",
    "std",
    "var",
    "min",
    "max",
    "median",
    "count",
    "nunique",
    "size",
    "first",
    "last",
    "skew",
    "quantile",
    "cumsum",
    "cumcount",
    "rank",
    "apply",
}
TARGETS = re.compile(r"^(target|label|labels|y|is_\w+|TARGET|Target|Label|outcome|response)$")
PARAMS = {
    "learning_rate",
    "eta",
    "num_leaves",
    "max_depth",
    "n_estimators",
    "num_boost_round",
    "nrounds",
    "num_round",
    "subsample",
    "colsample_bytree",
    "min_child_weight",
    "min_child_samples",
    "reg_alpha",
    "reg_lambda",
    "lambda_l1",
    "lambda_l2",
    "objective",
    "eval_metric",
    "metric",
    "iterations",
    "depth",
    "l2_leaf_reg",
    "C",
    "alpha",
    "n_neighbors",
    "hidden_layer_sizes",
    "epochs",
    "batch_size",
    "max_features",
    "min_samples_leaf",
    "boosting_type",
    "loss_function",
    "early_stopping_rounds",
    "feature_fraction",
    "bagging_fraction",
    "max_bin",
    "kernel",
    "penalty",
}
SPLITS = ("n_splits", "n_folds", "k", "nfold", "n_repeats", "test_size")
WINDOW = ("window", "span", "alpha", "halflife", "com", "min_periods", "periods")
UNARY = {
    "log": "new:log-transform",
    "log1p": "new:log-transform",
    "log2": "new:log-transform",
    "log10": "new:log-transform",
    "sqrt": "new:log-transform",
    "rank": "new:rank-transform",
    "clip": "new:clipping",
    "round": "new:rounding",
    "abs": "new:absolute-value",
}
BINOPS = {
    ast.Div: "new:ratio-features",
    ast.Sub: "new:difference-features",
    ast.Mult: "new:product-features",
    ast.Add: "new:sum-features",
}
ROW_STATS = {"sum", "mean", "std", "max", "min", "median", "var", "count", "nunique", "skew"}


def _dotted(node: ast.AST) -> list[str]:
    """``np.random.seed`` -> ['np', 'random', 'seed']; calls and subscripts are walked through."""
    parts: list[str] = []
    while True:
        if isinstance(node, ast.Attribute):
            parts.append(node.attr)
            node = node.value
        elif isinstance(node, ast.Call):
            node = node.func
        elif isinstance(node, ast.Subscript):
            node = node.value
        elif isinstance(node, ast.Name):
            parts.append(node.id)
            break
        else:
            break
    return parts[::-1]


def _literal(node: ast.AST | None) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, (str, int, float, bool)):
        return str(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        inner = _literal(node.operand)
        return f"-{inner}" if inner is not None else None
    return None


def _strings(node: ast.AST | None) -> list[str]:
    """The string literals of a node: a constant, a list or tuple of them."""
    if node is None:
        return []
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value]
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return [s for e in node.elts for s in _strings(e)]
    return []


def _column(node: ast.AST) -> str | None:
    """The column a subscript names (``df['a']`` -> 'a')."""
    if isinstance(node, ast.Subscript):
        names = _strings(node.slice)
        return names[0] if len(names) == 1 else None
    return None


TABLE = re.compile(r"df|data|train|test|^x|feat|full|all|^tr|^te|tmp|sub|frame|table|^d$", re.I)
NOT_TABLE = re.compile(
    r"loss|log|metric|result|config|cfg|param|arg|stat|info|hist|meter|"
    r"state|score|kwarg|option|setting|summary|record|output|ckpt|batch",
    re.I,
)


def _table_like(name: str) -> bool:
    """Whether a variable's name says it holds a table (``df``, ``train``, ``X_feats``), not a
    dict of settings or logs: only a table's new keys are new columns."""
    return bool(TABLE.search(name)) and not NOT_TABLE.search(name)


def _quote(lines: list[str], start: int, end: int) -> str:
    text = " ".join(line.strip() for line in lines[start - 1 : min(end, start + 5)])
    text = re.sub(r"\s+", " ", text)
    return text[:QUOTE] + ("…" if len(text) > QUOTE else "")


def _keywords(call: ast.Call, names: Iterable[str]) -> list[str]:
    wanted = set(names)
    return [
        f"{k.arg}={_literal(k.value)}"
        for k in call.keywords
        if k.arg in wanted and _literal(k.value) is not None
    ]


def _dict_params(node: ast.Dict) -> list[str]:
    out = []
    for key, value in zip(node.keys, node.values, strict=False):
        name = _literal(key) if key is not None else None
        if name in PARAMS and _literal(value) is not None:
            out.append(f"{name}={_literal(value)}")
    return out


class _Reader(ast.NodeVisitor):
    def __init__(self, path: str, lines: list[str]) -> None:
        self.path, self.lines = path, lines
        self.found: list[Found] = []
        self.dicts: dict[str, list[str]] = {}  # name -> model parameters of a dict literal
        self.new_columns: list[tuple[int, str]] = []
        self.column: str | None = None  # the column the statement being read assigns

    def add(self, node: ast.AST, module: str, technique: str, *detail: str) -> None:
        start = getattr(node, "lineno", 1)
        end = getattr(node, "end_lineno", start) or start
        if (
            module == "features"
            and self.column
            and not any(d.startswith("new columns: ") for d in detail)
        ):
            detail = (f"new columns: {self.column}", *detail)
        self.found.append(
            Found(
                self.path,
                start,
                end,
                module,
                technique,
                tuple(d for d in detail if d),
                _quote(self.lines, start, end),
            )
        )

    def visit_Assign(self, node: ast.Assign) -> None:
        if isinstance(node.value, ast.Dict):
            params = _dict_params(node.value)
            for target in node.targets:
                if isinstance(target, ast.Name) and params:
                    self.dicts[target.id] = params
        for target in node.targets:
            column = _column(target)
            owner = _dotted(target)[:1]
            if (
                column is not None
                and _literal(node.value) is None
                and not (owner and owner[0] in self.dicts)
                and bool(owner)
                and _table_like(owner[0])
            ):
                self.new_columns.append((node.lineno, column))
                self.column = column
                before = len(self.found)
                self._column_value(node, column, node.value)
                if len(self.found) > before:  # named by its expression: not read again
                    self.column = None
                    return
        self.generic_visit(node)
        self.column = None

    def _column_value(self, node: ast.AST, column: str, value: ast.AST) -> None:
        """The kind of a new column from its expression: a ratio, a difference, a transform."""
        if isinstance(value, ast.BinOp) and type(value.op) in BINOPS:
            sides = [_column(value.left), _column(value.right)]
            if all(sides):
                self.add(
                    node,
                    "features",
                    BINOPS[type(value.op)],
                    f"new columns: {column} = {sides[0]} {_OP[type(value.op)]} {sides[1]}",
                )
                return
        for inner in ast.walk(value):
            if isinstance(inner, ast.Call):
                name = _dotted(inner.func)
                last = name[-1] if name else ""
                if last in UNARY and (len(name) > 1 or last in ("log", "sqrt")):
                    self.add(node, "features", UNARY[last], f"new columns: {column}")
                    return
                if last in ROW_STATS and any(
                    k.arg == "axis" and _literal(k.value) == "1" for k in inner.keywords
                ):
                    self.add(
                        node,
                        "features",
                        "new:row-statistics",
                        f"new columns: {column}",
                        f"functions: {last}",
                    )
                    return

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        bases = {".".join(_dotted(b)) for b in node.bases}
        if bases & {
            "nn.Module",
            "torch.nn.Module",
            "Module",
            "pl.LightningModule",
            "LightningModule",
            "keras.Model",
            "Model",
        }:
            self.add(node, "models", "neural-network", f"class {node.name}")
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        name = _dotted(node.func)
        last = name[-1] if name else ""
        pair = tuple(name[-2:]) if len(name) >= 2 else ()
        if pair in LIBRARY_TRAIN:
            params = self._params(node)
            self.add(node, "models", LIBRARY_TRAIN[pair], f"{'.'.join(pair)}", *params)
        elif last in AGG and "groupby" in name[:-1]:
            self._groupby(node, name, last)
        elif last == "insert" and len(node.args) >= 2 and _strings(node.args[1]):
            column = _strings(node.args[1])[0]
            self.new_columns.append((node.lineno, column))
            if len(node.args) >= 3:
                self._column_value(node, column, node.args[2])
        elif last == "map" and any(
            isinstance(a, ast.Call) and _dotted(a.func)[-1:] == ["value_counts"] for a in node.args
        ):
            self.add(node, "features", "frequency-encoding", "value counts mapped to rows")
        elif last == "codes" or (
            last in ("astype",) and _strings(node.args[0] if node.args else None) == ["category"]
        ):
            self.add(node, "features", "label-encoding", "category codes")
        elif last in CALLS:
            self._call(node, name, last)
        elif last == "from_pretrained" and len(name) >= 2 and name[-2].startswith("Auto"):
            model = _strings(node.args[0] if node.args else None)
            self.add(
                node, "models", "transformer", f"{name[-2]}", f"model: {model[0]}" if model else ""
            )
        elif last == "create_model" and name[:1] == ["timm"]:
            model = _strings(node.args[0] if node.args else None)
            self.add(node, "models", "cnn", "timm", f"model: {model[0]}" if model else "")
        self.generic_visit(node)

    def _params(self, node: ast.Call) -> list[str]:
        params = _keywords(node, PARAMS)
        for arg in [*node.args, *(k.value for k in node.keywords if k.arg in ("params", None))]:
            if isinstance(arg, ast.Name) and arg.id in self.dicts:
                params += self.dicts[arg.id]
            elif isinstance(arg, ast.Dict):
                params += _dict_params(arg)
        return list(dict.fromkeys(params))

    def _groupby(self, node: ast.Call, name: list[str], last: str) -> None:
        keys: list[str] = []
        column: str | None = None
        inner: ast.AST = node.func
        while isinstance(inner, (ast.Attribute, ast.Call, ast.Subscript)):
            if isinstance(inner, ast.Subscript):
                column = column or next(iter(_strings(inner.slice)), None)
            if isinstance(inner, ast.Call) and _dotted(inner.func)[-1:] == ["groupby"]:
                keys = [s for a in inner.args for s in _strings(a)]
                keys += [s for k in inner.keywords if k.arg == "by" for s in _strings(k.value)]
                break
            inner = inner.value if isinstance(inner, (ast.Attribute, ast.Subscript)) else inner.func
        functions = [last] if last not in ("agg", "aggregate", "transform", "apply") else []
        for arg in [*node.args, *(k.value for k in node.keywords)]:
            functions += _strings(arg)
            if isinstance(arg, ast.Dict):
                functions += [s for v in arg.values for s in _strings(v)]
            if isinstance(arg, ast.Attribute):
                functions.append(arg.attr)
        for keyword in node.keywords:  # named aggregation: agg(x_mean=('x', 'mean'))
            if keyword.arg and isinstance(keyword.value, ast.Tuple):
                functions += _strings(keyword.value)[1:]
        detail = [
            f"keys: {', '.join(keys)}" if keys else "",
            f"functions: {', '.join(dict.fromkeys(functions))}" if functions else "",
            f"column: {column}" if column else "",
        ]
        if column and TARGETS.match(column) and last in ("mean", "agg", "transform", "sum"):
            self.add(node, "features", "target-encoding", *detail)
        elif set(functions) & {"count", "size"} and last in ("transform", "count", "size"):
            self.add(node, "features", "frequency-encoding", *detail)
        else:
            self.add(node, "features", "aggregation-features", *detail)

    def _call(self, node: ast.Call, name: list[str], last: str) -> None:
        module, technique = CALLS[last]
        if last in ("merge", "join") and len(name) < 2:
            return
        if last == "join" and (
            "path" in name
            or not any(k.arg in ("on", "how", "lsuffix", "rsuffix") for k in node.keywords)
        ):
            return  # os.path.join, str.join: not a table join
        if last in ("shift", "cut", "rank", "normalize", "digitize") and len(name) < 2:
            return
        if last == "concat" and name[:1] not in (["pd"], ["pandas"]):
            return
        detail: list[str] = []
        if module == "models":
            detail = [last, *self._params(node)]
        elif module == "validate":
            detail = [last, *_keywords(node, SPLITS)]
            if not detail[1:] and node.args and _literal(node.args[0]) is not None:
                detail.append(f"n_splits={_literal(node.args[0])}")
        elif technique in (
            "rolling-window-features",
            "new:ewm-features",
            "lag-features",
            "new:pct-change-features",
        ):
            if technique == "lag-features" and not node.args and not node.keywords:
                return
            sizes = [v for a in node.args[:1] if (v := _literal(a)) is not None]
            detail = [f"{last}({', '.join(sizes + _keywords(node, WINDOW))})"]
        elif last in ("merge", "join"):
            keys = [
                s for k in node.keywords if k.arg in ("on", "left_on") for s in _strings(k.value)
            ]
            detail = [f"on: {', '.join(keys)}" if keys else ""]
        elif module == "features":
            detail = [
                last,
                *_keywords(
                    node,
                    ("n_components", "n_clusters", "ngram_range", "max_features", "k", "q", "bins"),
                ),
            ]
        else:
            detail = [last]
        self.add(node, module, technique, *detail)


_OP = {ast.Div: "/", ast.Sub: "-", ast.Mult: "*", ast.Add: "+"}


def notebook_source(text: str) -> str:
    """A notebook's code cells, joined; shell and magic lines blanked, so lines still count."""
    try:
        cells = json.loads(text).get("cells", [])
    except (json.JSONDecodeError, AttributeError):
        return ""
    out = []
    for cell in cells:
        if cell.get("cell_type") != "code":
            continue
        source = cell.get("source", "")
        source = "".join(source) if isinstance(source, list) else str(source)
        out += [
            "" if line.lstrip().startswith(("%", "!")) else line for line in source.splitlines()
        ]
    return "\n".join(out)


def python_steps(source: str, path: str) -> list[Found]:
    try:
        with warnings.catch_warnings():  # old code: invalid escapes in strings
            warnings.simplefilter("ignore")
            tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError):
        return []
    lines = source.splitlines()
    reader = _Reader(path, lines)
    try:
        reader.visit(tree)
    except RecursionError:
        return reader.found
    marked = {(f.line, c) for f in reader.found for c in _columns_of(f)}
    columns = [
        c
        for line, c in reader.new_columns
        if (line, c) not in marked and not TARGETS.match(c) and c.lower() != "id"
    ]
    if columns:
        first = min(line for line, _ in reader.new_columns)
        reader.found.append(
            Found(
                path,
                first,
                first,
                "features",
                "feature-engineering",
                (f"new columns: {', '.join(dict.fromkeys(columns))}",),
                _quote(lines, first, first),
            )
        )
    return reader.found


def _columns_of(found: Found) -> list[str]:
    for detail in found.detail:
        if detail.startswith("new columns: "):
            return [detail.removeprefix("new columns: ").split(" = ")[0]]
    return []


# --- R rules -----------------------------------------------------------------------------------

R_RULES: list[tuple[str, str, str]] = [  # (pattern, module, technique)
    (r"\bxgb\.train\s*\(|\bxgboost\s*\(", "models", "xgboost"),
    (r"\blgb\.train\s*\(|\blightgbm\s*\(", "models", "lightgbm"),
    (r"\bcatboost\.train\s*\(", "models", "catboost"),
    (r"\brandomForest\s*\(|\branger\s*\(", "models", "random-forest"),
    (r"\bextraTrees\s*\(", "models", "extra-trees"),
    (r"\bgbm\s*\(|\bh2o\.gbm\s*\(", "models", "gradient-boosted-decision-trees"),
    (r"\b(cv\.)?glmnet\s*\(", "models", "linear-regression"),
    (r"\bglm\s*\(.*binomial", "models", "logistic-regression"),
    (r"\b(svm|ksvm)\s*\(", "models", "svm"),
    (r"\b(h2o\.deeplearning|keras_model_sequential|nnet)\s*\(", "models", "neural-network"),
    (r"\bknn\s*\(", "models", "k-nearest-neighbors"),
    (r"\bcreateFolds\s*\(|\bnfold\s*=", "validate", "k-fold-cross-validation"),
    (r"\bprcomp\s*\(|\bprincomp\s*\(", "features", "pca"),
    (r"\bkmeans\s*\(", "features", "clustering-features"),
    (r"\bRtsne\s*\(", "features", "new:tsne-features"),
    (r"\bmerge\s*\(", "load", "new:table-join"),
    (
        r"\bdummyVars\s*\(|\bmodel\.matrix\s*\(|\bsparse\.model\.matrix\s*\(",
        "features",
        "one-hot-encoding",
    ),
    (r"\b(log|log1p)\s*\(\s*\w+\$", "features", "new:log-transform"),
    (r"\bshift\s*\(", "features", "lag-features"),
    (r"\bfrollmean\s*\(|\brollapply\s*\(", "features", "rolling-window-features"),
    (r":=\s*\.N\b.*\bby\s*=", "features", "frequency-encoding"),
    (
        r":=\s*(mean|sum|max|min|sd|median|uniqueN)\s*\(.*\bby\s*=",
        "features",
        "aggregation-features",
    ),
    (r"\browSums\s*\(|\browMeans\s*\(|\bapply\s*\(.*,\s*1\s*,", "features", "new:row-statistics"),
    (r"\bis\.na\s*\(.*\)\s*\]\s*<-", "load", "missing-value-imputation"),
]
R_PARAMS = re.compile(
    r"\b(eta|max_depth|max\.depth|subsample|colsample_bytree|min_child_weight|"
    r"nrounds|num_leaves|learning_rate|ntree|mtry|alpha|lambda|nfold|k)\s*=\s*"
    r"([\w.\"'-]+)"
)


def r_steps(source: str, path: str) -> list[Found]:
    found = []
    lines = source.splitlines()
    for number, line in enumerate(lines, 1):
        code = line.split("#", 1)[0]
        for pattern, module, technique in R_RULES:
            if re.search(pattern, code):
                detail = [f"{k}={v.strip(chr(34) + chr(39))}" for k, v in R_PARAMS.findall(code)]
                found.append(
                    Found(
                        path,
                        number,
                        number,
                        module,
                        technique,
                        tuple(detail),
                        _quote(lines, number, number),
                    )
                )
    return found


# --- which files lead to the submission --------------------------------------------------------

FILE_NAME = re.compile(
    r"""["']([^"'\n]*?([\w.-]+\.(?:csv|csv\.gz|pkl|pickle|npy|npz|h5|hdf5|
                       feather|parquet|rds|RData|txt|json|joblib|bin|gz|zip)))["']""",
    re.X,
)
WRITES = re.compile(
    r"to_csv|to_pickle|to_parquet|to_feather|to_hdf|np\.save|savez|savetxt|"
    r"pickle\.dump|joblib\.dump|dump\(|write\.csv|write\.table|fwrite|saveRDS|save\(|"
    r"write_csv|\.save_model|open\([^)]*['\"]w"
)
SUBMISSION = re.compile(r"sub(mission|mit)?[\w.-]*\.(csv|csv\.gz|gz|zip)|submission", re.I)
IMPORT = re.compile(r"^\s*(?:from\s+([\w.]+)\s+import|import\s+([\w.]+))", re.M)
SUBMISSION_VARIABLE = re.compile(
    r"\b(sub|subm|submission|sample_submission|sample_sub)\b\s*\.\s*to_csv"
)
TEST_PREDICTIONS = re.compile(r"test[_-]?pred|pred\w*[_-]test|final", re.I)
R_SOURCE = re.compile(r"\bsource\s*\(\s*[\"']([^\"']+)[\"']")


def io_of(source: str) -> tuple[set[str], set[str], set[str], int]:
    """(file names read, file names written, local modules imported, what it writes: 2 a
    submission, 1 test-set predictions, 0 neither). Commented-out lines are skipped."""
    reads, writes = set(), set()
    level = 0
    for line in source.splitlines():
        if line.lstrip().startswith("#"):
            continue
        names = {m[1].lower() for m in FILE_NAME.findall(line)}
        if WRITES.search(line):
            writes |= names
            if SUBMISSION.search(line) or SUBMISSION_VARIABLE.search(line):
                level = 2
            elif TEST_PREDICTIONS.search(line):
                level = max(level, 1)
        else:
            reads |= names
    imports = {(a or b).split(".")[-1].lower() for a, b in IMPORT.findall(source)}
    imports |= {Path(p).stem.lower() for p in R_SOURCE.findall(source)}
    return reads, writes, imports, level


def used_files(sources: dict[str, str]) -> tuple[set[str], set[str]]:
    """(the files that lead to a submission, the files that write one). Without a file that
    writes a submission, the files that write test-set predictions stand in for it; a file
    that imports one of them runs it, so is one too."""
    io = {path: io_of(text) for path, text in sources.items()}
    stems = defaultdict(set)
    for path in sources:
        stems[Path(path).stem.lower()].add(path)
    best = max((level for *_, level in io.values()), default=0)
    entries = {p for p, (*_, level) in io.items() if best and level == best}
    entry_stems = {Path(p).stem.lower() for p in entries}
    entries |= {p for p, (_, _, imports, _) in io.items() if imports & entry_stems}
    used, todo = set(entries), list(entries)
    while todo:
        path = todo.pop()
        reads, _, imports, _ = io[path]
        for other, (_, writes, _, _) in io.items():
            if other not in used and (
                writes & reads or other in {p for s in imports for p in stems.get(s, ())}
            ):
                used.add(other)
                todo.append(other)
    return used, entries


ENSEMBLE: list[tuple[str, str, str]] = [  # (pattern, technique, detail)
    (r"\brank(data)?\s*\(|\.rank\s*\(", "rank-averaging", "ranks of the models' predictions"),
    (
        r"\boptim\s*\(|\bminimize\s*\(|\bfmin\w*\s*\(",
        "weighted-averaging",
        "weights fitted by an optimiser",
    ),
    (
        r"\b0?\.\d+\s*\*\s*[\w\[\]'\".]+[^\n]*\+\s*0?\.\d+\s*\*",
        "weighted-averaging",
        "fixed weights",
    ),
    (
        r"(np\.mean\s*\(|\.mean\s*\(\s*axis\s*=\s*[01]|\browMeans\s*\().*(pred|oof|sub|prob)"
        r"|(pred|oof|sub|prob)\w*\s*(=|<-).*(np\.mean\s*\(|\browMeans\s*\()",
        "prediction-averaging",
        "mean of the models' predictions",
    ),
]
BLEND_NAME = re.compile(r"blend|stack|ensemble|combine|final|level2|meta", re.I)


def blend_steps(sources: dict[str, str], found: list[Found], entries: set[str]) -> list[Found]:
    """Ensemble steps of the files that combine the models' outputs: a file that writes a
    submission and reads two or more files other files write, or whose name says it blends."""
    io = {path: io_of(text) for path, text in sources.items()}
    written = {path: w for path, (_, w, _, _) in io.items()}
    out = []
    for path, text in sources.items():
        reads = io[path][0]
        outputs = {n for other, w in written.items() if other != path for n in w & reads}
        if not ((path in entries and len(outputs) >= 2) or BLEND_NAME.search(Path(path).stem)):
            continue
        lines = text.splitlines()
        seen = set()
        for number, line in enumerate(lines, 1):
            code = line.split("#", 1)[0]
            for pattern, technique, detail in ENSEMBLE:
                if technique not in seen and re.search(pattern, code):
                    seen.add(technique)
                    out.append(
                        Found(
                            path,
                            number,
                            number,
                            "ensemble",
                            technique,
                            (detail,),
                            _quote(lines, number, number),
                        )
                    )
        models = [f for f in found if f.path == path and f.module == "models"]
        if models and len(outputs) >= 2:
            first = models[0]
            out.append(
                Found(
                    path,
                    first.line,
                    first.end,
                    "ensemble",
                    "stacking",
                    (f"a {first.technique} model on {len(outputs)} models' outputs",),
                    first.quote,
                )
            )
    return out


# a step drawn under another stage than its module's: the submission file is the Output
STEP_STAGE = {"new:submission-file": "inference"}


def output_steps(sources: dict[str, str], entries: set[str]) -> list[Found]:
    """The output step: each line of a file that writes the submission, with the file it writes."""
    found = []
    for path in sorted(entries):
        for number, line in enumerate(sources.get(path, "").splitlines(), 1):
            if line.lstrip().startswith("#") or not WRITES.search(line):
                continue
            if not (SUBMISSION.search(line) or SUBMISSION_VARIABLE.search(line)):
                continue
            names = [m[1] for m in FILE_NAME.findall(line)]
            detail = (f"file: {names[0]}",) if names else ()
            found.append(
                Found(
                    path,
                    number,
                    number,
                    "ensemble",
                    "new:submission-file",
                    detail,
                    line.strip()[:QUOTE],
                )
            )
    return found


def read_repo(folder: Path) -> Repo:
    """Every rule's findings in a fetched repository, and which files lead to the submission."""
    repo = Repo()
    sources: dict[str, str] = {}
    for path in sorted(folder.rglob("*"))[: MAX_FILES * 3]:
        suffix = path.suffix.lower()
        if not path.is_file() or suffix not in (".py", ".ipynb", ".r", ".rmd"):
            continue
        if len(sources) >= MAX_FILES:
            break
        rel = path.relative_to(folder).as_posix()
        text = path.read_text(encoding="utf-8", errors="replace")
        sources[rel] = notebook_source(text) if suffix == ".ipynb" else text
    repo.files = len(sources)
    for rel, text in sources.items():
        if rel.lower().endswith((".r", ".rmd")):
            repo.found += r_steps(text, rel)
        else:
            repo.found += python_steps(text, rel)
    repo.used_files, repo.entries = used_files(sources)
    repo.found += blend_steps(sources, repo.found, repo.entries)
    repo.found += output_steps(sources, repo.entries)
    return repo


# --- the database ------------------------------------------------------------------------------


def _merge(details: Iterable[tuple[str, ...]]) -> str:
    """The details of a technique's findings, one line per kind, values each once."""
    kinds: dict[str, list[str]] = {}
    bare: list[str] = []
    for detail in details:
        for item in detail:
            if ": " in item:
                kind, value = item.split(": ", 1)
                kinds.setdefault(kind, []).extend(v.strip() for v in value.split(", "))
            else:
                bare.append(item)
    parts = []
    if bare:
        values = list(dict.fromkeys(bare))
        parts.append(", ".join(values[:MAX_DETAIL]) + (" …" if len(values) > MAX_DETAIL else ""))
    for kind, values in kinds.items():
        values = list(dict.fromkeys(v for v in values if v))
        parts.append(
            f"{kind}: {', '.join(values[:MAX_DETAIL])}"
            + (f" (+{len(values) - MAX_DETAIL} more)" if len(values) > MAX_DETAIL else "")
        )
    return "; ".join(parts)


LINK_FIELDS = (
    "kaggle_team_id",
    "solution_id",
    "kind",
    "repo",
    "url",
    "subdir",
    "status",
    "has_solution_code",
    "py",
    "ipynb",
    "r",
    "has_readme",
    "size_kb",
    "commit_id",
    "last_push",
    "checked_at",
    "reason",
    "fetched",
    "steps",
    "used",
    "extracted_by",
    "found_on",
)


def _schema(con: sqlite3.Connection) -> None:
    con.execute(
        "CREATE TABLE IF NOT EXISTS code_step (id INTEGER PRIMARY KEY, "
        "kaggle_team_id INTEGER NOT NULL REFERENCES kaggle_team (id), repo TEXT NOT NULL, "
        "url TEXT NOT NULL, path TEXT NOT NULL, line_start INTEGER NOT NULL, "
        "line_end INTEGER NOT NULL, module TEXT NOT NULL, technique_name TEXT NOT NULL, "
        "detail TEXT NOT NULL, quote TEXT NOT NULL, used INTEGER NOT NULL CHECK (used IN (0, 1)), "
        "extracted_by TEXT NOT NULL)"
    )
    # one row per team and linked repository, gist or notebook: what the scan found (status,
    # file counts, whether it holds solution code) and, once fetched on demand, the steps read
    con.execute(
        "CREATE TABLE IF NOT EXISTS solution_code_link (kaggle_team_id INTEGER NOT NULL "
        "REFERENCES kaggle_team (id), solution_id TEXT NOT NULL, kind TEXT NOT NULL, "
        "repo TEXT NOT NULL, url TEXT NOT NULL, subdir TEXT NOT NULL, status TEXT NOT NULL, "
        "has_solution_code INTEGER CHECK (has_solution_code IN (0, 1)), py INTEGER, "
        "ipynb INTEGER, r INTEGER, has_readme INTEGER, size_kb INTEGER, commit_id TEXT, "
        "last_push TEXT, checked_at TEXT, reason TEXT, fetched INTEGER NOT NULL, "
        "steps INTEGER NOT NULL, used INTEGER NOT NULL, extracted_by TEXT NOT NULL, "
        "found_on TEXT NOT NULL DEFAULT 'write-up', PRIMARY KEY (kaggle_team_id, repo))"
    )
    # user 2026-12-17: where the link was found, the write-up's text or its page (code_fetch)
    if "found_on" not in {r[1] for r in con.execute("PRAGMA table_info(solution_code_link)")}:
        con.execute("ALTER TABLE solution_code_link ADD COLUMN found_on TEXT NOT NULL "
                    "DEFAULT 'write-up'")  # fmt: skip
    con.execute(
        "INSERT OR IGNORE INTO licence (id, name, url, notes) VALUES (?, "
        "'per repository (code_repo in data/public.db)', NULL, 'facts and short quotes only; the "
        "code stays in the git-ignored data/code/')",
        (LICENCE,),
    )
    con.execute(
        "INSERT OR IGNORE INTO source (id, name, kind, version, url, licence_id, official) "
        "VALUES (?, 'Code that write-ups link to (GitHub repositories, gists)', 'code', "
        "'code_repo in data/public.db', NULL, ?, 0)",
        (SOURCE, LICENCE),
    )


@dataclass
class CodeReport:
    links: int = 0  # team links to code
    valid: int = 0  # links the scan found
    with_code: int = 0  # valid links that hold solution code
    fetched: int = 0  # repositories fetched on demand
    teams: int = 0  # teams that got at least one code step
    steps: int = 0
    used: int = 0

    def summary(self) -> str:
        return (
            f"code: {self.links:,} links to code, {self.valid:,} valid, {self.with_code:,} "
            f"with solution code; {self.fetched:,} fetched on demand: {self.steps:,} steps "
            f"for {self.teams:,} teams ({self.used:,} lead to the submission)"
        )


def _int(value: str | None) -> int | None:
    return int(value) if value not in (None, "") and str(value).isdigit() else None


def _team_steps(
    con: sqlite3.Connection,
    team: int,
    links: list[Link],
    code: Path,
    fetched: dict[str, dict[str, str]],
    scanned: dict[str, dict[str, str]],
    report: CodeReport,
    cache: dict[str, Repo],
) -> None:
    """Read and store one team's code steps and its link rows; the team's earlier code rows
    are replaced."""
    con.execute("DELETE FROM code_step WHERE kaggle_team_id = ?", (team,))
    con.execute("DELETE FROM solution_code_link WHERE kaggle_team_id = ?", (team,))
    con.execute(
        "DELETE FROM writeup_step WHERE kaggle_team_id = ? AND extracted_by = ?",
        (team, EXTRACTED_BY),
    )
    prose = {
        name
        for (name,) in con.execute(
            "SELECT technique_name FROM writeup_step WHERE kaggle_team_id = ? AND verified = 1 "
            "AND usage_status = 'final_used'",
            (team,),
        )
    }
    position = con.execute(
        "SELECT coalesce(max(position), 0) FROM writeup_step WHERE kaggle_team_id = ?", (team,)
    ).fetchone()[0]
    tied = load_rules()
    technique_ids = dict(con.execute("SELECT name, id FROM technique"))
    found: dict[str, list[tuple[Link, str, Found, bool]]] = defaultdict(list)
    for link in links:
        row = fetched.get(link.repo, {})
        scan = scanned.get(scan_key(link.kind, link.repo), {})
        folder = code / link.folder
        sub = link.subdir if link.subdir and (folder / link.subdir).is_dir() else ""
        count = used_count = 0
        here = row.get("status") == "ok" and folder.exists()
        if here:
            key = f"{link.repo}/{sub}"
            if key not in cache:  # the folder the link points into, else the repository
                cache[key] = read_repo(folder / sub if sub else folder)
            repo = cache[key]
            commit = row.get("commit") or "HEAD"
            base = (
                f"https://github.com/{link.repo}/blob/{commit}" + (f"/{sub}" if sub else "")
                if link.kind == "github"
                else link.url
            )
            evidence = []
            for item in repo.found:
                used = item.path in repo.used_files
                url = f"{base}/{item.path}#L{item.line}" if link.kind == "github" else base
                found[item.technique].append((link, url, item, used))
                evidence.append(
                    (
                        team,
                        link.repo,
                        url,
                        item.path,
                        item.line,
                        item.end,
                        item.module,
                        item.technique,
                        _merge([item.detail]),
                        item.quote,
                        int(used),
                        EXTRACTED_BY,
                    )
                )
                count, used_count = count + 1, used_count + used
            con.executemany(
                "INSERT INTO code_step (kaggle_team_id, repo, url, path, line_start, line_end, "
                "module, technique_name, detail, quote, used, extracted_by) VALUES "
                "(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                evidence,
            )
        status = scan.get("status") or (
            "not checked (Kaggle notebook)" if link.kind == "kernel" else "not checked"
        )
        has = scan.get("has_solution_code")
        con.execute(
            f"INSERT OR REPLACE INTO solution_code_link ({', '.join(LINK_FIELDS)}) VALUES "
            f"({', '.join('?' * len(LINK_FIELDS))})",
            (
                team,
                f"meta-kaggle-team-{team}",
                link.kind,
                link.repo,
                link.url,
                link.subdir,
                status,
                int(has) if has in ("0", "1") else None,
                _int(scan.get("py")),
                _int(scan.get("ipynb")),
                _int(scan.get("r")),
                _int(scan.get("has_readme")),
                _int(scan.get("size_kb")),
                scan.get("commit") or row.get("commit") or None,
                scan.get("last_push") or None,
                scan.get("checked_at") or None,
                scan.get("reason") or None,
                int(here),
                count,
                used_count,
                EXTRACTED_BY,
                link.found,
            ),
        )
        report.valid += status == "ok"
        report.with_code += status == "ok" and has == "1"
    steps, added = [], 0
    for technique, items in found.items():
        if technique in prose:
            continue
        traced = [i for i in items if i[3]]
        link, url, item, _ = (traced or items)[0]
        rule = tied.get(technique)
        files = len({(i[0].repo, i[2].path) for i in (traced or items)})
        detail = _merge(i[2].detail for i in (traced or items))
        reason = f"{FIDELITY}: {files} file{'s' * (files != 1)} of {link.repo}" + (
            f"; {detail}" if detail else ""
        )
        position += 1
        steps.append(
            (
                team,
                f"code:{link.repo}:{item.path}:{item.line}",
                position,
                STEP_STAGE.get(technique, STAGES[item.module]),
                item.module,
                technique,
                technique_ids.get(rule.technique) if rule else None,
                "final_used" if traced else "mentioned",
                item.quote,
                f"read from code: {item.module}/{technique}",
                url,
                None,
                1,
                0,
                reason,
                SOURCE,
                "inferred",
                EXTRACTED_BY,
            )
        )
        added += 1
        report.used += bool(traced)
    con.executemany(
        "INSERT INTO writeup_step (kaggle_team_id, strategy_id, position, stage, module, "
        "technique_name, technique_id, usage_status, quote, rule, matched_source, "
        "matched_sha256, verified, rankable, reason, source_id, confidence, extracted_by) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        steps,
    )
    report.steps += added
    report.teams += added > 0


def _team_links(con: sqlite3.Connection, texts: Path, manifest: Path) -> dict[int, list[Link]]:
    teams = {row[0] for row in con.execute("SELECT id FROM kaggle_team")}
    by_team: dict[int, list[Link]] = defaultdict(list)
    for link in linked_code(texts, manifest):
        if link.team_id in teams:
            by_team[link.team_id].append(link)
    return by_team


def import_code_steps(
    con: sqlite3.Connection, texts: Path, manifest: Path, code: Path, where: Path | None = None
) -> CodeReport:
    """The build's step: every team's code links with what the scan found
    (``code_repo``, ``kaggle_notebook``), and the steps of the repositories fetched on demand
    (``code_repo``'s fetch columns; ticket 128)."""
    report = CodeReport()
    _schema(con)
    if not has_table(con, "writeup_step"):
        return report
    fetched = read_manifest(where)
    scanned = checks(where)
    cache: dict[str, Repo] = {}  # repository/folder -> what the rules read
    for team, links in sorted(_team_links(con, texts, manifest).items()):
        report.links += len(links)
        _team_steps(con, team, links, code, fetched, scanned, report, cache)
    report.fetched = sum(r.get("status") == "ok" for r in fetched.values())
    return report


def resolve(
    con: sqlite3.Connection, target: str, texts: Path, manifest: Path
) -> tuple[int, list[Link]]:
    """The team and its code links a target names: a solution id, a team id, or the URL of a
    repository a write-up links to (its first team)."""
    by_team = _team_links(con, texts, manifest)
    number = target.removeprefix("meta-kaggle-team-")
    if number.isdigit():
        team = int(number)
        if team not in by_team:
            raise ValueError(f"team {team}'s write-up links to no code")
        return team, by_team[team]
    match = re.search(r"github\.com/([\w.-]+/[\w.-]+)", target)
    repo = (match[1] if match else target).removesuffix(".git").lower()
    for team, links in sorted(by_team.items()):
        if any(link.repo.lower() == repo for link in links):
            return team, links
    raise ValueError(f"no write-up links to {target!r}")


def read_solution_code(
    db: Path, target: str, code: Path, texts: Path, manifest: Path, refresh: bool = False
) -> CodeReport:
    """On demand: fetch the code one solution's write-up links to (GitHub tarball or gist, the
    same caps), read its steps by rules and store them in ``db`` for that team. The fetched
    code stays in ``code`` (git-ignored), so the next build reads it again."""
    con = sqlite3.connect(db)
    con.execute("PRAGMA foreign_keys = ON")
    try:
        _schema(con)
        team, links = resolve(con, target, texts, manifest)
        fetched = read_manifest()
        for link in links:
            if link.kind == "kernel" or (
                not refresh and fetched.get(link.repo, {}).get("status") == "ok"
            ):
                continue
            result = (
                fetch_github(link.repo, code / link.folder)
                if link.kind == "github"
                else fetch_gist(link.repo.removeprefix("gist/"), code / link.folder)
            )
            fetched[link.repo] = {
                "repo": link.repo,
                "url": link.url,
                **result,
                "fetched_at": datetime.now(UTC).isoformat(timespec="seconds"),
            }
            write_manifest(fetched)
        report = CodeReport(links=len(links))
        _team_steps(con, team, links, code, fetched, checks(), report, {})
        report.fetched = sum(fetched.get(link.repo, {}).get("status") == "ok" for link in links)
        con.commit()
        return report
    finally:
        con.close()
