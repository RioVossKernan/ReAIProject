"""Select archived captions and generate independent SCALAR rulebooks."""
import argparse
from functools import lru_cache
from pathlib import Path
import random

from .artifacts import atomic, read, save
from .caption_300 import credentials

CATEGORIES = (
    "sampled_state_rollout", "policy_rollout", "world_model_dream", "world_model_probe",
)


def select(rows, quotas, seed):
    pools = {category: {} for category in CATEGORIES}
    for category, clip_id, notes in rows:
        if notes.strip():
            pools[category][str(clip_id)] = notes.strip()
    ranked = {}
    for category in CATEGORIES:
        ids = sorted(pools[category])
        random.Random(f"{seed}:{category}").shuffle(ids)
        ranked[category] = ids
    result = {}
    if not quotas:
        raise ValueError("Configure at least one condition")
    for condition, counts in quotas.items():
        if not condition or condition in (".", "..") or Path(condition).name != condition:
            raise ValueError(f"Invalid condition name {condition!r}")
        if counts.keys() - set(CATEGORIES):
            raise ValueError(f"{condition}: unknown category")
        selected = []
        for category in CATEGORIES:
            count = counts.get(category, 0)
            if type(count) is not int or count < 0:
                raise ValueError(f"{condition}/{category}: quota must be a nonnegative integer")
            ids = ranked[category]
            if count > len(ids):
                raise ValueError(f"{condition}/{category}: requested {count}, available {len(ids)}")
            selected.extend({"id": uid, "summary": pools[category][uid], "category": category}
                            for uid in ids[:count])
        if not selected:
            raise ValueError(f"{condition}: no summaries selected")
        result[condition] = selected
    return result


def prepare(config, out, env_file):
    import psycopg
    from psycopg import sql

    settings = credentials(env_file)
    schema = settings.get("CLIPSTORE_SCHEMA") or "public"
    query = sql.SQL("""
        SELECT c.source, c.clip_id, k.notes
        FROM {} c JOIN {} k USING (clip_id)
        WHERE k.captioner = %s AND c.split = %s AND c.source::text = ANY(%s)
    """).format(sql.Identifier(schema, "clips"), sql.Identifier(schema, "clip_captions"))
    selection = {key: config[key] for key in ("captioner", "split", "seed", "quotas")}
    frozen = out / "selection.json"
    if frozen.exists():
        existing = read(frozen)
        if existing["settings"] != selection:
            raise ValueError("Selection settings changed. Choose a new output directory.")
        conditions = existing["conditions"]
    else:
        with psycopg.connect(settings["DATABASE_URL"], connect_timeout=15) as db:
            db.execute("SET TRANSACTION READ ONLY")
            rows = db.execute(query, (selection["captioner"], selection["split"], list(CATEGORIES)))
            conditions = select(rows, selection["quotas"], selection["seed"])
        save(frozen, {"settings": selection, "conditions": conditions})
    for condition, summaries in conditions.items():
        save(out / condition / "summaries.json", summaries)
        print(f"{condition}: {len(summaries)} summaries")


def shared_batches(inputs, count_tokens, limit):
    """Find a common number of balanced batches that fits every condition."""
    maximum = min(map(len, inputs.values()))
    batch_count = 1
    while True:
        batches = {
            condition: [rows[i * len(rows) // batch_count:(i + 1) * len(rows) // batch_count]
                        for i in range(batch_count)]
            for condition, rows in inputs.items()
        }
        # Count every full prompt before making any generation calls.
        counts = {condition: [count_tokens(tuple(batch)) for batch in groups]
                  for condition, groups in batches.items()}
        if all(count <= limit for lengths in counts.values() for count in lengths):
            return batches, counts
        if batch_count == maximum:
            raise ValueError("No shared batch size fits the configured context and output budgets")
        batch_count = min(maximum, batch_count * 2)


def generate(config, out, client, writer):
    frozen = read(out / "selection.json")
    if frozen["settings"] != {key: config[key] for key in ("captioner", "split", "seed", "quotas")}:
        raise ValueError("Selection settings differ from the prepared inputs")
    settings = config["anthropic"]
    limit = settings["context_tokens"] - settings["max_output_tokens"] - settings["token_margin"]
    if limit < 1 or settings["max_output_tokens"] < 1 or settings["token_margin"] < 0:
        raise ValueError("Invalid context, output or safety token budget")
    schema = writer.build_schema(False)
    inputs = {name: [(row["id"], row["summary"]) for row in rows]
              for name, rows in frozen["conditions"].items()}

    def payload(rows):
        return {
            "model": settings["model"],
            "system": writer.SYSTEM_PROMPT,
            "messages": [{"role": "user", "content": writer.build_user_prompt(rows, False)}],
        }

    @lru_cache(maxsize=64)
    def count_tokens(rows):
        return client.messages.count_tokens(**payload(rows)).input_tokens

    plan_path = out / "batch_plan.json"
    depth = 0
    while True:
        batches, counts = shared_batches(inputs, count_tokens, limit)
        batch_count = len(next(iter(batches.values())))
        if depth and batch_count >= min(map(len, inputs.values())) and batch_count > 1:
            raise ValueError("Intermediate rulebooks cannot be merged within the shared context budget")
        plan = {
            "level": depth, "batches_per_condition": batch_count, "input_limit": limit,
            "unbatched_input_tokens": {
                condition: count_tokens(tuple(rows)) for condition, rows in inputs.items()
            },
            "conditions": {
                condition: [{"ids": [uid for uid, _ in batch], "input_tokens": tokens}
                            for batch, tokens in zip(groups, counts[condition], strict=True)]
                for condition, groups in batches.items()
            },
        }
        plans = read(plan_path) if plan_path.exists() else []
        if depth < len(plans):
            if plans[depth] != plan:
                raise ValueError("Saved batch plan changed. Choose a new output directory.")
        else:
            save(plan_path, [*plans, plan])
        next_inputs = {}
        for condition, groups in batches.items():
            directory = out / condition
            next_inputs[condition] = []
            for number, batch in enumerate(groups):
                tag = f"level-{depth:02d}-batch-{number:03d}"
                request = {
                    **payload(batch),
                    "max_tokens": settings["max_output_tokens"],
                    "thinking": {"type": "adaptive"},
                    "output_config": {"effort": settings["effort"]},
                }
                request_file = directory / "batches" / f"{tag}-prompt.json"
                output_file = directory / "batches" / f"{tag}-result.json"
                if request_file.exists():
                    if read(request_file) != request:
                        raise ValueError(f"{condition}/{tag} differs from its saved prompt")
                else:
                    save(request_file, request)
                if output_file.exists():
                    result = read(output_file)
                else:
                    print(f"{condition}/{tag}: generating rulebook", flush=True)
                    with client.messages.stream(**request) as stream:
                        message = stream.get_final_message()
                    if message.stop_reason != "end_turn":
                        raise ValueError(f"{condition}/{tag} stopped with {message.stop_reason}")
                    text = "".join(block.text for block in message.content if block.type == "text")
                    rules = writer.tidy(writer.extract_json(text))
                    errors = writer.schema_errors(rules, schema)
                    if errors:
                        raise ValueError(f"{condition}/{tag}: {errors[0]}")
                    result = {"rules": rules, "input_tokens": message.usage.input_tokens,
                              "output_tokens": message.usage.output_tokens,
                              "warnings": writer.check_evidence(rules, [uid for uid, _ in batch])}
                    save(output_file, result)
                markdown = writer.render_markdown(
                    result["rules"], "Crafter rulebook",
                    f"> {settings['model']}, {settings['effort']} effort. Evidence in the saved batch files.",
                )
                next_inputs[condition].append((tag, markdown))
                if batch_count == 1:
                    save(directory / "rulebook.json", {"rulebook": markdown, **result})
                    atomic(directory / "rulebook.md", lambda stream: stream.write(markdown.encode()))
        if batch_count == 1:
            return
        inputs = next_inputs
        depth += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "generate"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    args = parser.parse_args()
    config = read(args.config)
    if args.stage == "prepare":
        prepare(config, args.out, args.env_file)
    else:
        from anthropic import Anthropic
        from SCALAR_Rulebook_Generation import generate_scalar_rulebook as writer

        generate(config, args.out, Anthropic(), writer)


if __name__ == "__main__":
    main()
