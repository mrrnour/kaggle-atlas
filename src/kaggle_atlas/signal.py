"""Signal data as one class (ticket 65, user 2026-12-08): a value sampled over time (sound,
EEG, motion sensors, seismic, gravitational waves, power lines). "Audio" and "Signal" were two
kinds of data; audio is a kind of signal, so the page shows one class, Signal, with a sub-kind
per competition. Signal is well defined and is turned into another form before modelling, and
that choice is the main design decision of these competitions, so each solution records the
forms its steps turn the signal into: a spectrogram or other image, extracted features (a
table), or the raw waveform or sequence. Rule-based extraction, over the words the build already
has.

Ticket 66 (user 2026-12-09: "signal is not input data"): Signal is a layer beside Kinds of data,
not one of them. Kinds of data says what the files are; Signal says what the values measure. So a
signal competition's kind of data is its file kind again: Audio (sound files), Tabular (samples as
CSV or parquet rows) or Arrays and binary files (npy, hdf5, mat; the old "Binary files" kind,
renamed), and it keeps its signal sub-kind and its solutions' forms beside it."""

from __future__ import annotations

import re
from typing import Any

Json = dict[str, Any]
SIGNAL_KINDS = ("Signal", "Audio")  # the kinds of data that are signals
SIGNAL = "Signal"
AUDIO, TABULAR = "Audio", "Tabular"
ARRAYS = "Arrays and binary files"  # was "Binary files" (user 2026-12-09)
RENAMED = {"Binary files": ARRAYS, "Binary-file": ARRAYS}
# array files named on a signal competition's data page: its kind of data is Arrays
ARRAY_FILES = r"\.(?:npy|npz|hdf5|h5|mat)\b|\bhdf5\b|\bnumpy arrays?\b"
# Reviewed by hand where the data page names only the label CSV (2026-12-09): the file kind of
# the samples themselves, with the reason. Not read from the pages; a file list would replace it.
REVIEWED_FILES: dict[str, tuple[str, str]] = {
    "g2net-gravitational-wave-detection": (ARRAYS, "one .npy array of three detectors per sample"),
    "g2net-detecting-continuous-gravitational-waves": (ARRAYS, "one .hdf5 file per sample"),
    "seti-breakthrough-listen": (ARRAYS, "one .npy cadence array per sample"),
    "hms-harmful-brain-activity-classification": (TABULAR, "EEG and spectrograms as parquet"),
}  # fmt: skip

# a signal competition's sub-kind: the first whose words its title and pages name
SUB_KINDS = (
    ("audio", r"\baudio\b|\bspeech\b|\bsounds?\b|soundscape|birdsong|bird ?calls?|\bbirds?\b|"
              r"\.(?:wav|mp3|ogg|flac)\b|recordings? of"),
    ("motion sensors", r"accelerometer|\bimu\b|gyroscope|\bwrist\b|wearable|sensor data"),
    ("physiological (EEG, ECG)", r"\beeg\b|\becg\b|\bekg\b|\bemg\b|\bbrain\b|\bbci\b|"
                                 r"electroenceph|heart ?beat"),
    ("seismic", r"seismic|earthquake|volcan|waveform inversion"),
    ("physics and radio", r"gravitational|\bseti\b|radio telescope|\bradio\b|cadence"),
    ("electrical", r"power ?lines?|\bvoltage\b|partial discharge|\bgrid\b"),
)  # fmt: skip
# the forms a solution's steps turn the signal into
FORMS = (
    ("spectrogram or image", r"spectrogram|\bmel\b|log-?mel|\bstft\b|\bcqt\b|scalogram|wavelet|"
                             r"\b2d\b|\bimages?\b|efficientnet|resnet|convnext|nfnet|\bvit\b|"
                             r"regnet|densenet|\bseresnext"),
    ("raw waveform or sequence", r"\b1d\b|conv1d|1d-?cnn|wavenet|raw (?:wave|signal|audio|data)|"
                                 r"\blstm\b|\bgru\b|\brnn\b|recurrent|wav2vec|hubert|squeezeformer"),
    ("extracted features (table)", r"\bfft\b|rolling|statistic|tsfresh|band ?power|\bmfccs?\b|"
                                   r"lightgbm|xgboost|catboost|gradient boost|aggregat"),
)  # fmt: skip


def is_signal(comp: Json) -> bool:
    kinds = [k.strip() for k in (comp.get("data_types") or "").split(";")]
    return any(k in SIGNAL_KINDS for k in kinds)


def sub_kind(comp: Json, pages: str = "") -> str:
    """The sub-kind of a signal competition; "other signal" when no rule names one."""
    kinds = [k.strip() for k in (comp.get("data_types") or "").split(";")]
    if "Audio" in kinds:
        return "audio"
    title = f"{comp.get('title', '')} {comp.get('slug', '').replace('-', ' ')}".lower()
    for text in (title, pages.lower()):  # the title first: "EEG" in it beats "sensors" on a page
        for name, pattern in SUB_KINDS[1:]:  # audio is decided by its kind
            if re.search(pattern, text):
                return name
    return "other signal"


def forms(solution: Json) -> list[str]:
    """The forms the solution's steps turn the signal into, in FORMS order."""
    text = " ".join(f"{s.get('name', '')} {s.get('technique', '')} {s.get('how', '')}"
                    for s in solution.get("steps", [])).lower()  # fmt: skip
    return [name for name, pattern in FORMS if re.search(pattern, text)]


def file_kind(slug: str, kind: str, data_page: str = "") -> tuple[str, str]:
    """A signal competition's kind of data (what its files are), and why: Audio for an audio
    sub-kind, else a reviewed decision, else Arrays when its data page names array files, else
    Tabular (its samples come as CSV or parquet rows)."""
    if kind == "audio":
        return AUDIO, "its signal is audio"
    if slug in REVIEWED_FILES:
        found, reason = REVIEWED_FILES[slug]
        return found, f"reviewed: {reason}"
    if re.search(ARRAY_FILES, data_page, re.IGNORECASE):
        return ARRAYS, "its data page names array files"
    return TABULAR, "its data page names only tables (CSV, parquet)"


def apply(competitions: dict[str, Json], pages: dict[str, str],
          data_pages: dict[str, str] | None = None) -> int:
    """Set each signal competition's sub-kind and its kind of data (file_kind, in place of
    Signal or Audio), each of its solutions' forms, and rename Binary files for every
    competition. ``pages``: a competition's title-free page words (overview and data);
    ``data_pages``: its data page alone. Returns how many competitions are signal."""
    n = 0
    for slug, comp in competitions.items():
        signal_comp, kind = is_signal(comp), ""
        if signal_comp:
            n += 1
            comp["signal_kind"] = sub_kind(comp, pages.get(slug, ""))
            kind, why = file_kind(slug, comp["signal_kind"], (data_pages or {}).get(slug, ""))
            comp["signal_file_kind_from"] = why
            for sol in comp.get("solutions", []):
                sol["signal_forms"] = forms(sol)
        for field in ("data_types", "input_type"):
            kinds = [k.strip() for k in (comp.get(field) or "").split(";") if k.strip()]
            kinds = [kind if signal_comp and k in SIGNAL_KINDS else RENAMED.get(k, k)
                     for k in kinds]
            if comp.get(field) is not None:
                comp[field] = "; ".join(dict.fromkeys(kinds))
    return n
