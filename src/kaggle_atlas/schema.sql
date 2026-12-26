-- The unified recommender database. SQLite is the source of truth (ADR-0009).
--
-- Every fact row carries its provenance:
--   source_id    the source it came from (table `source`)
--   confidence   gold (made by hand in this repo), imported (taken from an outside source)
--                or inferred (derived by a rule or model, with its evidence span)
--   extracted_by the program or person that wrote the row
-- Columns named `evidence` keep the old study's free-text "source" notes (which write-up,
-- data page or rule a value came from); they are not foreign keys.

PRAGMA foreign_keys = ON;

CREATE TABLE licence (
  id    TEXT PRIMARY KEY,
  name  TEXT NOT NULL,
  url   TEXT,
  notes TEXT
);

CREATE TABLE source (
  id         TEXT PRIMARY KEY,
  name       TEXT NOT NULL,
  kind       TEXT NOT NULL,            -- gold, meta-kaggle, hf-dataset, saved-text, ...
  version    TEXT NOT NULL,            -- date or commit
  url        TEXT,
  licence_id TEXT NOT NULL REFERENCES licence (id),
  sha256     TEXT,                     -- of the file read, when the source is a file
  official   INTEGER NOT NULL DEFAULT 0 CHECK (official IN (0, 1))  -- rows verified by source
);

CREATE TABLE competition (
  slug                 TEXT PRIMARY KEY,
  title                TEXT,
  year                 TEXT,
  domain               TEXT,
  task                 TEXT,
  problem_type         TEXT,
  input_type           TEXT,
  data_types           TEXT,
  metric               TEXT,
  higher_is_better     TEXT,
  public_share_percent TEXT,
  teams                INTEGER,
  source_id            TEXT NOT NULL REFERENCES source (id),
  confidence           TEXT NOT NULL CHECK (confidence IN ('gold', 'imported', 'inferred')),
  extracted_by         TEXT NOT NULL
);

CREATE TABLE dataset_profile (
  id               INTEGER PRIMARY KEY,
  competition_slug TEXT NOT NULL REFERENCES competition (slug),
  field            TEXT NOT NULL,
  value            TEXT,
  evidence         TEXT,
  source_id        TEXT NOT NULL REFERENCES source (id),
  confidence       TEXT NOT NULL CHECK (confidence IN ('gold', 'imported', 'inferred')),
  extracted_by     TEXT NOT NULL
);

-- Controlled vocabulary. Phase 2 fills groups, synonyms and parents from the taxonomy.
CREATE TABLE tag (
  id           INTEGER PRIMARY KEY,
  name         TEXT NOT NULL,
  tag_group    TEXT NOT NULL,
  parent_id    INTEGER REFERENCES tag (id),
  synonyms     TEXT NOT NULL DEFAULT '[]',  -- JSON array
  source_id    TEXT NOT NULL REFERENCES source (id),
  confidence   TEXT NOT NULL CHECK (confidence IN ('gold', 'imported', 'inferred')),
  extracted_by TEXT NOT NULL,
  UNIQUE (name, tag_group)
);

-- The gold study's own tags, put aside (ADR-0014): read only to check what the rules extract
CREATE TABLE gold_tag (
  id           INTEGER PRIMARY KEY,
  subject      TEXT NOT NULL,      -- a competition slug or a gold solution id
  subject_kind TEXT NOT NULL CHECK (subject_kind IN ('competition', 'solution')),
  tag_group    TEXT NOT NULL,
  name         TEXT NOT NULL,
  evidence     TEXT
);

CREATE TABLE competition_tag (
  id               INTEGER PRIMARY KEY,
  competition_slug TEXT NOT NULL REFERENCES competition (slug),
  tag_id           INTEGER NOT NULL REFERENCES tag (id),
  evidence         TEXT,
  rankable         INTEGER NOT NULL CHECK (rankable IN (0, 1)),  -- may influence a ranking
  source_id        TEXT NOT NULL REFERENCES source (id),
  confidence       TEXT NOT NULL CHECK (confidence IN ('gold', 'imported', 'inferred')),
  extracted_by     TEXT NOT NULL,
  matched_source   TEXT,      -- the saved text the quote was found in (ADR-0008), if any
  matched_sha256   TEXT       -- and its hash, as the manifest records it
);

CREATE TABLE solution (
  id               TEXT PRIMARY KEY,   -- the old report's solution id
  competition_slug TEXT NOT NULL REFERENCES competition (slug),
  rank             TEXT,
  team             TEXT,
  fidelity         TEXT CHECK (fidelity IN ('ported', 'reconstructed', 'partial', 'write-up')),
  modality         TEXT,
  metric           TEXT,
  validation       TEXT,
  imbalance        TEXT,
  ensemble         TEXT,
  reported_score   TEXT,
  sources          TEXT,
  assumptions      TEXT,
  licence          TEXT,               -- licence of the solution's own code, as stated
  problem          TEXT,
  inputs           TEXT,
  outputs          TEXT,
  loss             TEXT,
  post_processing  TEXT,
  transductive_or_leak TEXT,
  production_notes TEXT,
  keywords         TEXT,
  reviewed_entry   TEXT,               -- its line in reviewed.txt; NULL when not reviewed
  source_id        TEXT NOT NULL REFERENCES source (id),
  confidence       TEXT NOT NULL CHECK (confidence IN ('gold', 'imported', 'inferred')),
  extracted_by     TEXT NOT NULL
);

CREATE TABLE technique (
  id           INTEGER PRIMARY KEY,
  name         TEXT NOT NULL UNIQUE,
  source_id    TEXT NOT NULL REFERENCES source (id),
  confidence   TEXT NOT NULL CHECK (confidence IN ('gold', 'imported', 'inferred')),
  extracted_by TEXT NOT NULL
);

CREATE TABLE pipeline_step (
  id           INTEGER PRIMARY KEY,
  solution_id  TEXT NOT NULL REFERENCES solution (id),
  position     INTEGER NOT NULL,       -- order within the solution
  stage        TEXT NOT NULL CHECK (stage IN ('ETL', 'Feature engineering', 'ML model',
                                              'Performance metric', 'Output')),
  name         TEXT,
  how          TEXT,
  why          TEXT,
  quote        TEXT,                   -- the authors' words a stated step rests on
  technique_id INTEGER REFERENCES technique (id),
  learning     TEXT,
  origin       TEXT,                   -- stated / made up by Claude
  keywords     TEXT,
  certain      INTEGER,
  source_id    TEXT NOT NULL REFERENCES source (id),
  confidence   TEXT NOT NULL CHECK (confidence IN ('gold', 'imported', 'inferred')),
  extracted_by TEXT NOT NULL,
  UNIQUE (solution_id, position)
);

CREATE TABLE solution_tag (
  id           INTEGER PRIMARY KEY,
  solution_id  TEXT NOT NULL REFERENCES solution (id),
  tag_id       INTEGER NOT NULL REFERENCES tag (id),
  kind         TEXT NOT NULL CHECK (kind IN ('method', 'data')),
  source_id    TEXT NOT NULL REFERENCES source (id),
  confidence   TEXT NOT NULL CHECK (confidence IN ('gold', 'imported', 'inferred')),
  extracted_by TEXT NOT NULL
);

CREATE TABLE reference (
  id               INTEGER PRIMARY KEY,
  url              TEXT NOT NULL,
  competition_slug TEXT REFERENCES competition (slug),
  rank             TEXT,
  kind             TEXT,
  solution_id      TEXT REFERENCES solution (id),
  source_id        TEXT NOT NULL REFERENCES source (id),
  confidence       TEXT NOT NULL CHECK (confidence IN ('gold', 'imported', 'inferred')),
  extracted_by     TEXT NOT NULL
);

CREATE TABLE leaderboard_entry (
  id               INTEGER PRIMARY KEY,
  competition_slug TEXT NOT NULL REFERENCES competition (slug),
  private_rank     INTEGER,
  team             TEXT,
  private_score    REAL,
  public_score     REAL,
  public_rank      INTEGER,
  benchmark        TEXT,
  source_id        TEXT NOT NULL REFERENCES source (id),
  confidence       TEXT NOT NULL CHECK (confidence IN ('gold', 'imported', 'inferred')),
  extracted_by     TEXT NOT NULL
);

-- Published model settings of the rebuilt notebooks.
CREATE TABLE model_setting (
  id           INTEGER PRIMARY KEY,
  notebook     TEXT,
  model        TEXT,
  library      TEXT,
  parameter    TEXT,
  value        TEXT,
  evidence     TEXT,
  source_id    TEXT NOT NULL REFERENCES source (id),
  confidence   TEXT NOT NULL CHECK (confidence IN ('gold', 'imported', 'inferred')),
  extracted_by TEXT NOT NULL
);

-- Lessons drawn from write-ups, each with the quotes it rests on.
CREATE TABLE lesson (
  id               INTEGER PRIMARY KEY,
  section          TEXT,
  competition_slug TEXT NOT NULL REFERENCES competition (slug),
  topic            INTEGER,            -- Kaggle discussion topic id
  rank             TEXT,
  author           TEXT,
  lesson           TEXT NOT NULL,
  quotes           TEXT NOT NULL,      -- JSON array
  source_id        TEXT NOT NULL REFERENCES source (id),
  confidence       TEXT NOT NULL CHECK (confidence IN ('gold', 'imported', 'inferred')),
  extracted_by     TEXT NOT NULL
);

-- The study's principles for fraud and credit tabular problems (docs/study/playbook.yml),
-- for the app's Principles tab. The wording is the study's; every count is computed from
-- the stated steps: strategies and contrast are {stage: [technique names]}.
CREATE TABLE principle (
  id           INTEGER PRIMARY KEY,
  position     INTEGER NOT NULL,
  title        TEXT NOT NULL,
  advice       TEXT NOT NULL,
  strategies   TEXT NOT NULL,   -- JSON
  contrast     TEXT NOT NULL,   -- JSON
  domains      TEXT NOT NULL,   -- JSON: the competitions' domains in scope
  data_type    TEXT NOT NULL,   -- a data type the competitions in scope have
  source_id    TEXT NOT NULL REFERENCES source (id),
  confidence   TEXT NOT NULL CHECK (confidence IN ('gold', 'imported', 'inferred')),
  extracted_by TEXT NOT NULL
);

-- Training time of each rebuilt notebook (docs/study/runtime.csv), for the app's Run time
-- tab (ticket 23). hours is measured when the notebook ran, else the benchmark estimate.
CREATE TABLE notebook_runtime (
  id           INTEGER PRIMARY KEY,
  notebook     TEXT NOT NULL UNIQUE,
  competition_slug TEXT NOT NULL,
  rank         TEXT NOT NULL,
  team         TEXT NOT NULL,
  solution_id  TEXT REFERENCES solution (id),  -- null: a timed notebook not in the gold layer
  libraries    TEXT,
  train_rows   INTEGER,
  columns      INTEGER,
  hours        REAL,
  basis        TEXT,      -- measured, benchmark estimate or none
  band         TEXT,      -- the old report's time band
  outcome      TEXT,      -- ok, or why it was skipped
  source_id    TEXT NOT NULL REFERENCES source (id),
  confidence   TEXT NOT NULL CHECK (confidence IN ('gold', 'imported', 'inferred')),
  extracted_by TEXT NOT NULL
);

-- How far a rebuilt notebook was checked against its original.
CREATE TABLE crosscheck (
  id           INTEGER PRIMARY KEY,
  notebook     TEXT NOT NULL UNIQUE,
  solution_id  TEXT NOT NULL REFERENCES solution (id),
  submission   TEXT,
  end_to_end   TEXT,
  in_principle TEXT,
  kaggle_score TEXT,
  source_id    TEXT NOT NULL REFERENCES source (id),
  confidence   TEXT NOT NULL CHECK (confidence IN ('gold', 'imported', 'inferred')),
  extracted_by TEXT NOT NULL
);

CREATE TABLE crosscheck_component (
  id            INTEGER PRIMARY KEY,
  crosscheck_id INTEGER NOT NULL REFERENCES crosscheck (id),
  position      INTEGER NOT NULL,
  component     TEXT NOT NULL,
  grade         TEXT,
  note          TEXT,
  source_id     TEXT NOT NULL REFERENCES source (id),
  confidence    TEXT NOT NULL CHECK (confidence IN ('gold', 'imported', 'inferred')),
  extracted_by  TEXT NOT NULL,
  UNIQUE (crosscheck_id, position)
);

-- Pieces of saved texts, for BM25 and the vector index (filled in later phases).
CREATE TABLE saved_text_chunk (
  id           INTEGER PRIMARY KEY,
  solution_id  TEXT REFERENCES solution (id),
  kaggle_team_id INTEGER REFERENCES kaggle_team (id),  -- a write-up's team (ticket 16)
  competition_slug TEXT,                 -- the competition the text belongs to
  kind         TEXT NOT NULL DEFAULT 'writeup',  -- writeup, overview, data or metric
  text_sha256  TEXT NOT NULL,          -- the saved text it was cut from
  position     INTEGER NOT NULL,
  text         TEXT NOT NULL,
  source_id    TEXT NOT NULL REFERENCES source (id),
  confidence   TEXT NOT NULL CHECK (confidence IN ('gold', 'imported', 'inferred')),
  extracted_by TEXT NOT NULL
);
-- The same text can be saved for two owners (one write-up shared by two teams); NULL team
-- ids are folded so competition pages are unique too.
CREATE UNIQUE INDEX saved_text_chunk_owner ON saved_text_chunk
  (text_sha256, position, competition_slug, kind, coalesce(kaggle_team_id, -1));

-- Imported layer: Meta Kaggle (ADR-0011), official metadata, verified by source.
CREATE TABLE kaggle_competition (
  id                         INTEGER PRIMARY KEY,   -- Meta Kaggle Competitions.Id
  slug                       TEXT NOT NULL UNIQUE,
  title                      TEXT,
  subtitle                   TEXT,
  host_segment               TEXT,
  enabled_date               TEXT,
  deadline_date              TEXT,
  metric                     TEXT,                  -- EvaluationAlgorithmName
  metric_abbreviation        TEXT,
  higher_is_better           TEXT,
  leaderboard_percentage     TEXT,
  total_teams                INTEGER,
  total_competitors          INTEGER,
  total_submissions          INTEGER,
  licence_name               TEXT,
  forum_id                   INTEGER,
  final_leaderboard_verified TEXT,
  reward_type                TEXT,                  -- RewardType: USD, EUR, Kudos, Swag, ...
  reward_quantity            REAL,                  -- RewardQuantity: the prize, in reward_type
  -- TotalCompressedBytes / TotalUncompressedBytes as the file states them; for some
  -- competitions the two are swapped, so the larger is the data on disk, the smaller the download
  total_compressed_bytes     INTEGER,
  total_uncompressed_bytes   INTEGER,
  source_id                  TEXT NOT NULL REFERENCES source (id),
  confidence                 TEXT NOT NULL CHECK (confidence IN ('gold', 'imported', 'inferred')),
  extracted_by               TEXT NOT NULL
);

-- Domain of a Meta Kaggle competition the gold study did not cover (ticket 50, domains.py):
-- from its Kaggle subject tag or a title rule of catalog/domains.yml; gold domains stay in
-- competition.domain.
CREATE TABLE competition_domain (
  slug     TEXT PRIMARY KEY REFERENCES kaggle_competition (slug),
  domain   TEXT NOT NULL,
  source   TEXT NOT NULL CHECK (source IN ('Kaggle tag', 'title rule')),
  evidence TEXT NOT NULL   -- the tag path, or the title word that matched
);

-- Teams ranked in the top of their leaderboard or with a write-up (see meta_kaggle.MAX_RANK).
CREATE TABLE kaggle_team (
  id               INTEGER PRIMARY KEY,             -- Meta Kaggle Teams.Id
  competition_id   INTEGER NOT NULL REFERENCES kaggle_competition (id),
  name             TEXT,
  private_rank     INTEGER,
  public_rank      INTEGER,
  medal            TEXT,
  is_benchmark     TEXT,
  writeup_topic_id INTEGER,                         -- Teams.WriteUpForumTopicId
  first_submission_date TEXT,
  last_submission_date  TEXT,
  private_submission_id INTEGER,                    -- the submission its private rank is for
  public_submission_id  INTEGER,
  private_score    REAL,                            -- from Submissions.csv
  public_score     REAL,
  source_id        TEXT NOT NULL REFERENCES source (id),
  confidence       TEXT NOT NULL CHECK (confidence IN ('gold', 'imported', 'inferred')),
  extracted_by     TEXT NOT NULL
);
CREATE INDEX kaggle_team_by_rank ON kaggle_team (competition_id, private_rank);

-- Who was on each kept team: Meta Kaggle's TeamMemberships, named from Users (ticket 144)
CREATE TABLE kaggle_team_member (
  team_id          INTEGER NOT NULL REFERENCES kaggle_team (id),
  user_name        TEXT NOT NULL,                   -- Users.UserName
  display_name     TEXT,                            -- Users.DisplayName
  source_id        TEXT NOT NULL REFERENCES source (id),
  confidence       TEXT NOT NULL CHECK (confidence IN ('gold', 'imported', 'inferred')),
  extracted_by     TEXT NOT NULL,
  PRIMARY KEY (team_id, user_name)
);

-- Entity resolution: a solution of ours and the official team it is.
CREATE TABLE solution_team (
  solution_id    TEXT NOT NULL REFERENCES solution (id),
  kaggle_team_id INTEGER NOT NULL REFERENCES kaggle_team (id),
  match          TEXT NOT NULL CHECK (match IN ('rank and name', 'rank only')),
  source_id      TEXT NOT NULL REFERENCES source (id),
  confidence     TEXT NOT NULL CHECK (confidence IN ('gold', 'imported', 'inferred')),
  extracted_by   TEXT NOT NULL,
  PRIMARY KEY (solution_id, kaggle_team_id)
);

-- Where an outside source disagrees with a row we keep; the row itself is not changed.
CREATE TABLE resolution_conflict (
  id          INTEGER PRIMARY KEY,
  entity_kind TEXT NOT NULL,
  entity_id   TEXT NOT NULL,
  field       TEXT NOT NULL,
  ours        TEXT,
  theirs      TEXT,
  source_id   TEXT NOT NULL REFERENCES source (id)
);

-- Ticket 12: tags of Meta Kaggle teams found in their saved write-ups (inferred, with the
-- quoted span), the tag gap list per entity, and tag coverage before and after the fills.
CREATE TABLE writeup_tag (
  id             INTEGER PRIMARY KEY,
  kaggle_team_id INTEGER NOT NULL REFERENCES kaggle_team (id),
  tag_id         INTEGER NOT NULL REFERENCES tag (id),
  evidence       TEXT NOT NULL,      -- the quoted span and the rule
  rankable       INTEGER NOT NULL CHECK (rankable IN (0, 1)),
  source_id      TEXT NOT NULL REFERENCES source (id),
  confidence     TEXT NOT NULL CHECK (confidence IN ('gold', 'imported', 'inferred')),
  extracted_by   TEXT NOT NULL,
  matched_source TEXT,
  matched_sha256 TEXT
);

CREATE TABLE tag_gap (
  id              INTEGER PRIMARY KEY,
  entity_kind     TEXT NOT NULL CHECK (entity_kind IN ('competition', 'solution', 'team')),
  entity_id       TEXT NOT NULL,
  tag_group       TEXT NOT NULL,
  evidence        TEXT NOT NULL,     -- what was searched and not found
  proposed_source TEXT NOT NULL
);

CREATE TABLE tag_coverage (
  tag_group  TEXT PRIMARY KEY,
  level      TEXT NOT NULL,          -- competition or solution
  population INTEGER NOT NULL,       -- entities the group is counted over
  before     INTEGER NOT NULL,       -- entities with a tag before the ticket-12 fills
  after      INTEGER NOT NULL        -- and after them
);

-- Ticket 09: technique steps of Meta Kaggle teams from a secondary source (TaeyanG4). A step
-- is verified (and rankable) only with an official team, a confirmed rank, a rule tying its
-- technique to ours and a verbatim quote in the team's saved write-up. usage_status keeps
-- negative evidence (tested_rejected, failed): such a step is a fact, not a pipeline step.
CREATE TABLE writeup_step (
  id             INTEGER PRIMARY KEY,
  kaggle_team_id INTEGER NOT NULL REFERENCES kaggle_team (id),
  strategy_id    TEXT NOT NULL,      -- the source's row id
  position       INTEGER NOT NULL,   -- order of the row in the source, per team
  stage          TEXT NOT NULL,      -- the source's pipeline stage
  module         TEXT NOT NULL,      -- load, features, validate, models or ensemble
  technique_name TEXT NOT NULL,      -- the source's technique id
  technique_id   INTEGER REFERENCES technique (id),  -- ours, when a rule ties them
  usage_status   TEXT NOT NULL,      -- final_used, tested_rejected, failed, mentioned, unknown
  quote          TEXT,               -- the write-up sentence, word for word
  rule           TEXT,
  matched_source TEXT,
  matched_sha256 TEXT,
  verified       INTEGER NOT NULL CHECK (verified IN (0, 1)),
  rankable       INTEGER NOT NULL CHECK (rankable IN (0, 1)),
  reason         TEXT NOT NULL,      -- why it is (not) verified
  source_id      TEXT NOT NULL REFERENCES source (id),
  confidence     TEXT NOT NULL CHECK (confidence IN ('gold', 'imported', 'inferred')),
  extracted_by   TEXT NOT NULL
);

-- Ticket 16: BM25 (FTS5) over the chunks and the intake tags' text, and bge-small vectors
-- for both. Vectors are float32, L2-normalised, computed once (cached by text sha256).
CREATE VIRTUAL TABLE chunk_fts USING fts5 (
  text, content = 'saved_text_chunk', content_rowid = 'id', tokenize = 'porter unicode61'
);
CREATE TABLE tag_document (
  tag_id       INTEGER PRIMARY KEY REFERENCES tag (id),
  text         TEXT NOT NULL,          -- group, name and description
  aliases      TEXT NOT NULL,          -- JSON array of phrases that name the tag
  source_id    TEXT NOT NULL REFERENCES source (id),
  confidence   TEXT NOT NULL CHECK (confidence IN ('gold', 'imported', 'inferred')),
  extracted_by TEXT NOT NULL
);
CREATE VIRTUAL TABLE tag_fts USING fts5 (
  text, content = 'tag_document', content_rowid = 'tag_id', tokenize = 'porter unicode61'
);
-- A derived cache, not a fact: each vector is recomputed from its owner row's text, so the
-- owner (saved_text_chunk or tag_document) carries the provenance.
CREATE TABLE embedding (
  owner     TEXT NOT NULL CHECK (owner IN ('chunk', 'tag')),
  owner_id  INTEGER NOT NULL,
  model     TEXT NOT NULL,
  revision  TEXT NOT NULL,
  dims      INTEGER NOT NULL,
  vector    BLOB NOT NULL,
  PRIMARY KEY (owner, owner_id)
);

-- Ticket 29: feature families (how a feature is made or chosen) and input categories (what
-- kind of data a competition gives). Families come from catalog/feature_families.yml and are
-- inferred: study only, never rankable. Input categories are the gold study's
-- docs/study/input_categories.csv.
CREATE TABLE feature_family (
  name         TEXT PRIMARY KEY,
  description  TEXT NOT NULL,
  position     INTEGER NOT NULL          -- display order
);

CREATE TABLE technique_family (
  technique_name TEXT PRIMARY KEY,       -- a gold technique or a write-up feature label
  family         TEXT NOT NULL REFERENCES feature_family (name),
  placed_by      TEXT NOT NULL,          -- listed, rule: <pattern>, or no rule
  source_id      TEXT NOT NULL REFERENCES source (id),
  confidence     TEXT NOT NULL CHECK (confidence IN ('gold', 'imported', 'inferred')),
  extracted_by   TEXT NOT NULL
);

CREATE TABLE competition_input (
  id               INTEGER PRIMARY KEY,
  competition_slug TEXT NOT NULL,
  category         TEXT NOT NULL,        -- one of the input categories (GLOSSARY)
  evidence         TEXT NOT NULL,        -- the column or file names it rests on
  found_in         TEXT NOT NULL,        -- data description or a write-up file
  source_id        TEXT NOT NULL REFERENCES source (id),
  confidence       TEXT NOT NULL CHECK (confidence IN ('gold', 'imported', 'inferred')),
  extracted_by     TEXT NOT NULL,
  UNIQUE (competition_slug, category)
);

-- Ticket 30: what each gold feature step uses (kind 'input': one of its competition's input
-- categories) and, for feature selection, how it selects (kind 'selection'). Rules on the
-- step's own words; inferred, study only.
CREATE TABLE feature_step_tag (
  id           INTEGER PRIMARY KEY,
  step_id      INTEGER NOT NULL REFERENCES pipeline_step (id),
  kind         TEXT NOT NULL CHECK (kind IN ('input', 'selection')),
  value        TEXT NOT NULL,
  evidence     TEXT NOT NULL,          -- the words of the step it rests on
  source_id    TEXT NOT NULL REFERENCES source (id),
  confidence   TEXT NOT NULL CHECK (confidence IN ('gold', 'imported', 'inferred')),
  extracted_by TEXT NOT NULL,
  UNIQUE (step_id, kind, value)
);

-- Ticket 33: how each solution combines its models. One row per stacking or averaging step
-- of a gold solution, and per verified ensemble label of a write-up team; read by rules from
-- catalog/ensembles.yml, so inferred. A proposal counts only rankable rows.
CREATE TABLE ensemble_part (
  id               INTEGER PRIMARY KEY,
  solution_id      TEXT NOT NULL,          -- a gold solution id or meta-kaggle-team-<id>
  competition_slug TEXT NOT NULL,
  source           TEXT NOT NULL CHECK (source IN ('gold', 'writeup')),
  position         INTEGER NOT NULL,       -- the step's position in its solution
  kind             TEXT NOT NULL,          -- stacking, weighted average, ... (ensembles.yml)
  meta_learner     TEXT NOT NULL,          -- stacking: the second-level models, comma-joined
  members          TEXT NOT NULL,          -- the models combined, comma-joined
  members_from     TEXT NOT NULL,          -- step, solution models or team models
  evidence         TEXT NOT NULL,          -- the words the kind rests on
  rankable         INTEGER NOT NULL CHECK (rankable IN (0, 1)),
  rank             INTEGER,                -- the solution's private leaderboard place
  source_id        TEXT NOT NULL REFERENCES source (id),
  confidence       TEXT NOT NULL CHECK (confidence IN ('gold', 'imported', 'inferred')),
  extracted_by     TEXT NOT NULL
);

-- How clearly each solution states its feature engineering (user 2026-12-07), read by rules
-- (kaggle_atlas.feature_clarity), so inferred and never rankable: the score does not read it.
-- One row per gold solution and per write-up team with a verified, used step.
CREATE TABLE feature_clarity (
  solution_id      TEXT PRIMARY KEY,       -- a gold solution id or meta-kaggle-team-<id>
  competition_slug TEXT NOT NULL,
  source           TEXT NOT NULL CHECK (source IN ('gold', 'writeup')),
  class            TEXT NOT NULL CHECK (class IN
                     ('specific', 'generic only', 'augmentation only', 'not stated')),
  feature_steps    TEXT NOT NULL,          -- the used feature techniques it rests on, comma-joined
  augmented        INTEGER NOT NULL CHECK (augmented IN (0, 1)),
  main_kind        TEXT NOT NULL,          -- its main kind of data (ADR 0021): augmentation counts only for images and video, text, signals
  text_sha256      TEXT,                   -- a vague write-up: the saved text read for sentences
  text_source_id   TEXT REFERENCES source (id),  -- and its source (none: nothing was read)
  rankable         INTEGER NOT NULL DEFAULT 0 CHECK (rankable = 0),
  source_id        TEXT NOT NULL REFERENCES source (id),
  confidence       TEXT NOT NULL CHECK (confidence IN ('gold', 'imported', 'inferred')),
  extracted_by     TEXT NOT NULL
);

-- What a vague write-up (generic only, not stated) says about its features: at most three of
-- its sentences, verbatim, with the words that made each about features and the saved text
-- they come from (catalog/lessons.yml features). Read, not checked: never pipeline steps.
CREATE TABLE feature_sentence (
  id           INTEGER PRIMARY KEY,
  solution_id  TEXT NOT NULL REFERENCES feature_clarity (solution_id),
  position     INTEGER NOT NULL,         -- its order among the solution's sentences
  sentence     TEXT NOT NULL,
  cue          TEXT NOT NULL,            -- the feature words matched
  text_sha256  TEXT NOT NULL,            -- of the saved write-up
  source_id    TEXT NOT NULL REFERENCES source (id),
  confidence   TEXT NOT NULL CHECK (confidence IN ('gold', 'imported', 'inferred')),
  extracted_by TEXT NOT NULL,
  UNIQUE (solution_id, position)
);
