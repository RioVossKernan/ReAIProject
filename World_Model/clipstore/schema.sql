-- Clip store schema. {schema} is replaced with a validated schema name.
-- Every statement is idempotent, so `init-db` can be re-run safely.
-- Videos and per-frame data live in S3; these tables index them.
-- A schema other than public must already exist (Database.init_schema creates it).

do $$ begin
  create type {schema}.clip_source as enum (
    'sampled_state_rollout',  -- record_state_clips.py: uniformly sampled start state
    'policy_rollout',         -- real Crafter frames played by a policy
    'world_model_dream',      -- dream_clips.py: imagined from a real start, real actions
    'world_model_probe'       -- dream_clips.py: imagined with one action held
  );
exception when duplicate_object then null; end $$;

-- One recording run (one output folder).
create table if not exists {schema}.clip_batches (
  batch_id               uuid primary key,
  recorder               text not null,
  args                   jsonb not null default '{}',
  seed                   bigint,
  policy                 text,
  world_model_checkpoint text,
  git_commit             text,
  git_dirty              boolean,
  host                   text,
  slurm_job_id           text,
  action_names           text[] not null,
  n_clips                integer not null default 0,
  status                 text not null default 'ingesting'
                         check (status in ('ingesting', 'complete')),
  recorded_at            timestamptz,
  created_at             timestamptz not null default now()
);

-- One clip. Public, VLM-safe metadata; the keys point into the S3 bucket.
create table if not exists {schema}.clips (
  clip_id          uuid primary key,          -- also the S3 file name
  batch_id         uuid not null references {schema}.clip_batches on delete cascade,
  local_name       text not null,             -- path in the output folder, e.g. clips/<id>
  source           {schema}.clip_source not null,
  video_key        text not null unique,      -- clips/v1/<source>/<batch>/<clip>.mp4
  sidecar_key      text not null unique,      -- clips/v1/<source>/<batch>/<clip>.json
  ground_truth_key text unique,               -- ground-truth/v1/<batch>/<clip>.json (private)
  video_bytes      integer not null,
  video_sha256     text not null,
  n_frames         smallint not null,
  fps              smallint not null,
  width            smallint not null,
  height           smallint not null,
  frame_size       smallint not null,         -- game frame side in pixels, before upscaling
  actions          smallint[] not null,       -- action taken on each frame; -1 = none (death)
  held_action      smallint,                  -- probes only
  paired_clip_id   uuid references {schema}.clips on delete set null,  -- dream <-> real
  group_key        text not null,             -- the world a clip came from
  split            text not null check (split in ('train', 'val', 'test')),
  died             boolean,
  created_at       timestamptz not null default now(),
  unique (batch_id, local_name),
  check (cardinality(actions) = n_frames)
);
create index if not exists clips_split_source on {schema}.clips (split, source);
create index if not exists clips_batch on {schema}.clips (batch_id);
create index if not exists clips_group on {schema}.clips (group_key);

-- Private ground truth for sampled-state clips. Never give it to the VLM.
create table if not exists {schema}.clip_states (
  clip_id             uuid primary key references {schema}.clips on delete cascade,
  stage               text not null,
  health              smallint not null,
  food                smallint not null,
  drink               smallint not null,
  energy              smallint not null,
  daytime             text not null,
  scene               text not null,
  stations            text not null,
  creature            text not null,
  facing              text not null,
  started_asleep      boolean not null,
  crafter_seed        bigint not null,
  crafter_episode     integer not null,
  start_step          integer not null,
  achievements_start  text[] not null,
  achievements_gained text[] not null         -- unlocked during the clip
);
create index if not exists clip_states_stage_scene on {schema}.clip_states (stage, scene);

-- VLM captions (captions.py): one per clip per captioning setup, so a rerun
-- captions only the clips that have none.
create table if not exists {schema}.clip_captions (
  clip_id    uuid not null references {schema}.clips on delete cascade,
  captioner  text not null,                  -- captioning setup, captions.CAPTIONER
  notes      text not null,                  -- the VLM's notes; summaries drop hedged lines
  samples    text[],                         -- the drafts the vote merged
  settings   jsonb not null,                 -- notes-file header: model, frames, prompt flags
  source_run text,                           -- the notes file it came from
  created_at timestamptz not null default now(),
  primary key (clip_id, captioner)
);
