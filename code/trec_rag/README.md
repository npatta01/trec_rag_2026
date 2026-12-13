# TREC RAG Helpers

Reusable Python helpers for repository notebooks and experiments.

## Where the tests run

The pipeline was built and run on Linux, and parts of it require Linux by
design. `pytest` is green on both Linux and macOS; what cannot run on macOS is
skipped rather than failed, and each skip names what is missing.
[`code/tests/platform_support.py`](../tests/platform_support.py) holds those
conditions, and every one of them is false on a Linux host, so nothing is
hidden there.

- **`REQUIRES_LINUX_PUBLICATION`.** `competition_retrieval._rename_directory_noreplace`
  needs `renameat2`, and `competition_debug_bundle` refuses a non-Linux host
  outright, both so a directory can be published without replacing anything
  already at the destination. macOS offers `renameatx_np` with `RENAME_EXCL`,
  which nothing here uses yet.
- **`REQUIRES_RERANKER_DEPENDENCIES`.** `transformers` and
  `sentence-transformers` carry
  `sys_platform == 'linux' and platform_machine == 'x86_64'` markers in
  `pyproject.toml`, so local reranking is only installable on a Linux x86_64
  host.
- **`REQUIRES_BASH_4`.** The shard wrapper scripts under `code/tools/` use
  `declare -A`, which needs bash 4. macOS ships bash 3.2, so these are the one
  group you can recover locally: install a newer bash and put it ahead of
  `/bin` on `PATH`.
- **`REQUIRES_PROCFS`.** A few tests name the file behind a descriptor by
  reading `/proc/self/fd`. The macOS equivalent is `fcntl` `F_GETPATH`.
- **`REQUIRES_FORK_START_METHOD`.** Two tests need a child to inherit state.
  macOS defaults `multiprocessing` to `spawn`, and forking a process that
  already holds threads segfaults there.

Two things are deliberately *not* on that list, because they were real bugs
rather than platform limits.

`topic_records` reaches the hashed inode through `/proc/self/fd` where it
exists and `/dev/fd` otherwise, so the same inode binding holds on both
platforms.

`cached_segmentation_result_bundle` and `competition_cache_bundle` each create
a temporary directory and then validate paths derived from it — one by
rejecting a symlinked path component, the other with `relative_to`. `tempfile`
reports a macOS temporary directory under `/var`, a symlink to `/private/var`,
so both modules failed their own validation on the spelling of a path they
created themselves. Each now resolves that root once, through a local
`_temporary_root`, and the validators are unchanged: a symlink inside the tree
is still rejected exactly as before.

## Reusable tracing modules

`trec_rag.tracing` contains the reusable trace model and Phoenix-export
boundaries:

- `trec_rag.tracing.models` defines the immutable `SpanSpec` and `TraceBundle`
  records.
- `trec_rag.tracing.openai_semantics` converts `SpanSpec` payloads into
  normalized messages, captured generic tool schemas, OpenAI request/response
  envelopes, and OpenInference LLM attributes.
- `trec_rag.tracing.phoenix_export` exports a saved `TraceBundle`; normalized
  envelopes populate generic input/output fields while complete strict JSON is
  retained under `pi.native.input_json` and `pi.native.output_json`.
  These attributes use canonical JSON encoding and preserve every parsed value,
  including exact string contents. Native JSONL remains authoritative for
  source bytes such as whitespace and object-key order.

## Retrieval nugget coverage HTML reports

Use the year-neutral report route to view, render, browse, summarize, or
inspect completed retrieval nugget coverage results. It makes zero hosted
calls and consumes only an authenticated handoff manifest plus completed
coverage bundles:

```bash
.venv/bin/python -m trec_rag.retrieval_nugget_coverage_report \
  --handoff-manifest HANDOFF_MANIFEST \
  --coverage-root COVERAGE_ROOT \
  --output REPORT_HTML \
  --topic TOPIC_ID
```

Inputs are the handoff manifest, coverage root, local `.html` output path, and
optional repeated topic selectors. Outputs are a standalone deterministic HTML
file and a JSON receipt with the selected topic count, output SHA-256, and
`hosted_calls: 0`. The loader validates authenticated handoff identities,
complete coverage bundles, checkpoint hashes, topic selectors, and the output
path before atomic publication. Subnarratives and BM25 queries are retrieval
plan context; canonical nuggets are the judgment evidence representation.
Selected passages, full-text archives, document identifiers, provider bodies,
credentials, and private work directories are not report inputs.

The HTML has overview search/filter/sort controls, topic detail navigation,
back/forward history, disclosure panels, focus restoration, and print styles.
Choose system, light, or dark theme from the page; the default follows the
system preference. Keep the canonical report and source bundles private. A
presentation copy requires a privacy review and the existing tailnet-only
portal; do not expose a new listener or public endpoint.

Validate the route with:

```bash
.venv/bin/python -m pytest \
  code/tests/test_retrieval_nugget_coverage.py \
  code/tests/test_retrieval_nugget_coverage_report.py \
  code/tests/test_retrieval_nugget_coverage_skill.py -q

.venv/bin/python -m compileall -q \
  code/trec_rag/retrieval_nugget_coverage.py \
  code/trec_rag/retrieval_nugget_coverage_report.py
```

## Temporary organizer Pi reproduction harness

`trec_rag.experiments.organizer_pi` is a temporary experimental reproduction
harness, not a main production path. Its `inputs` module prepares byte-faithful
single-topic inputs, `event_trace` owns `piika_tool_schemas()` and constructs
durable trace bundles from native organizer artifacts, and `cli` builds and
exports those bundles. A partial
fixed-run failure record retains the selected `query_id`; native failures and
validation become error-status spans. Native Pi JSONL events are authoritative;
the bundle and Phoenix view are derived records. Keep native events, normalized
output records, bundles, and receipts together so the derived trace can always
be checked against its source.

The adapter emits only captured messages and known invocation parameters. In
particular, it does not fabricate the Pi system prompt when that prompt was not
captured. Validate semantic, export, and event-normalization behavior together:

For fixed traces with captured native thinking, the trace exposes one `CHAIN`
child per native block while retaining one LLM/cost span. Child timing is a
reconstructed equal partition of the generation interval; the extracted
reasoning is omitted from the LLM presentation to avoid duplication, while the
complete native response value remains canonically encoded under
`pi.native.output_json`.

```bash
.venv/bin/python -m pytest \
  code/tests/tracing/test_openai_semantics.py \
  code/tests/tracing/test_phoenix_export.py \
  code/tests/experiments/organizer_pi/test_event_trace.py \
  code/tests/experiments/organizer_pi/test_cli.py -q
```

Choose ignored local paths first. The CLI rejects bundle and receipt paths that
Git would track:

```bash
TRACE_ROOT=outputs/organizer-pi-phoenix/rag2026-1
git check-ignore "$TRACE_ROOT/probe"
```

Build the Piika agentic bundle from its one-topic TSV, native events, and
normalized per-query run artifact:

```bash
.venv/bin/python -m trec_rag.experiments.organizer_pi.cli build \
  --baseline piika-agentic \
  --topic rag2026-1 \
  --topic-tsv "$TRACE_ROOT/inputs/rag2026-1.tsv" \
  --events "$TRACE_ROOT/piika/merged/raw-events/rag2026-1.jsonl" \
  --record "$TRACE_ROOT/piika/merged/rag2026-1.json" \
  --session rag2026-1-comparison \
  --bundle "$TRACE_ROOT/piika/rag2026-1.trace.json"
```

Build the fixed-retrieval bundle from the same topic plus the filtered 100-row
run, published document ZIP, and unmodified organizer script:

```bash
DOCUMENT_ZIP="$TRACE_ROOT/sources/trec-rag-data/trec-rag-2026/baselines/retrieval/bm25_climbmix_top1000_with_text.jsonl.zip"
ORGANIZER_SCRIPT="$TRACE_ROOT/sources/trec-rag-data/trec-rag-2026/baselines/rag/code/ragnarok_style_ag.py"
ORGANIZER_SCRIPT_SHA256="<pinned lowercase SHA-256 from source provenance>"

.venv/bin/python -m trec_rag.experiments.organizer_pi.cli build \
  --baseline ragnarok-fixed \
  --topic rag2026-1 \
  --topic-tsv "$TRACE_ROOT/inputs/rag2026-1.tsv" \
  --events "$TRACE_ROOT/fixed/raw/rag2026-1.events.jsonl" \
  --record "$TRACE_ROOT/fixed/rows/rag2026-1.json" \
  --ranked-run "$TRACE_ROOT/inputs/rag2026-1.top100.trec" \
  --documents "$DOCUMENT_ZIP" \
  --organizer-script "$ORGANIZER_SCRIPT" \
  --organizer-script-sha256 "$ORGANIZER_SCRIPT_SHA256" \
  --session rag2026-1-comparison \
  --bundle "$TRACE_ROOT/fixed/rag2026-1.trace.json"
```

The fixed builder streams the ZIP, retains only the selected 100 document IDs,
and independently applies the organizer's 1,000-word cap to each document. It
imports `SYSTEM_PROMPT` and `prompt()` from the supplied organizer script only
after it matches the separately pinned SHA-256. Completed runs require a
matching native Pi user message. An explicit failed run with a native failure
event can still produce a partial error-status bundle when failure occurred
before prompt emission; that bundle omits evidence and prompt spans that were
not actually reached.

The captured comparison used only `rag2026-1`. The reusable converter accepts
another topic ID only when all supplied single-topic artifacts agree on that
same ID; this does not broaden the original hosted experiment.

Export is a separate command and requires the optional `observability`
dependency group (`uv sync --group observability`). Put these values in the
repository's ignored `.env` or `.env.local`; never put an API key on the command
line:

```text
PHOENIX_API_KEY=<secret>
PHOENIX_COLLECTOR_ENDPOINT=https://app.phoenix.arize.com/s/<space>
PHOENIX_PROJECT_NAME=trec-rag-2026-pi-baselines
```

Then export each saved bundle:

```bash
.venv/bin/python -m trec_rag.experiments.organizer_pi.cli export \
  --bundle "$TRACE_ROOT/piika/rag2026-1.trace.json" \
  --receipt "$TRACE_ROOT/piika/phoenix-receipt.json"

.venv/bin/python -m trec_rag.experiments.organizer_pi.cli export \
  --bundle "$TRACE_ROOT/fixed/rag2026-1.trace.json" \
  --receipt "$TRACE_ROOT/fixed/phoenix-receipt.json"
```

The Phoenix project is `trec-rag-2026-pi-baselines`. Export sends the complete
narrative, prompts, search/tool inputs and outputs, selected document text,
assistant messages, and validation record to the configured hosted collector.
This full-content transmission is intentional and must use only data authorized
for that Phoenix project. The CLI scans configured credential values before
export and writes the public project name, trace ID, root span ID, and span count
to the receipt only after every span export and the provider flush succeed. A
failed export leaves the durable bundle intact and does not create a new
receipt.

## Experimental competition retrieval run

`trec_rag.competition_retrieval` is the only supported interface for the
organizer-compatible facet experiment. Run it with the strict checked-in
configuration:

```bash
PYTHONPATH=code .venv/bin/python-rocm -m trec_rag.competition_retrieval \
  configs/rag26_competition_retrieval_v2.yaml
```

The command runs all official topics by default. Repeat `--topic ID` for an
explicit set or use `--topic-subset FILE.csv`, whose required `topic_id`
column is restored to official source order. The two selector forms cannot be
combined.

The runner executes five internal stages:

1. **Planning:** DeepSeek produces a bounded structured decomposition while the
   untouched narrative remains the first retrieval lane. Saved BM25 suggestions
   are validated historical metadata, not active lanes.
2. **Shared passage retrieval:** for every focused original or subnarrative
   query, Pyserini retrieves up to 1,000 documents. Every non-empty returned
   document is chunked and scored with Mixedbread; the query retains one global
   top-100 passage list. The fixed and agentic adapters call this same search
   boundary and cache identity.
3. **Extractive evidence:** exact source spans are scored within their own
   subnarrative, deduplicated, diversity-clustered, and selected under the
   configured budget. Raw logits are ranking values, not calibrated
   probabilities or a portable cutoff.
4. **Canonicalization:** the Nuggetizer package is wrapped for at most one
   hosted call per non-empty subnarrative. All selected passages are sent once
   for that subnarrative, with `candidate_nugget_id` retained as the upstream
   document ID and join key. Package scoring runs locally, while hosted scoring
   and assignment are deliberately bypassed; exact evidence admission and
   extractive fallback remain local. Generation quality is still experimental,
   and the adapter can be replaced behind the existing canonical-backend seam.
5. **Organizer export:** validated, evidence-backed documents are deduplicated
   and ranked at a narrative-specific depth. The 1,000-document and 100-passage
   search ceilings never pad or cap the final organizer run.

The YAML has six operational blocks. `experiment.id` fixes both
`outputs/<experiment.id>/` and the run ID; `topics.path` identifies the
narrative-only source; `execution.topic_workers` controls independent local
topic processes; and `retrieval`, `passage`, and `nuggets` fix cache locations,
model/index identities, the 1,000/100 shared-search policy, evidence budget,
claim limit, and supporting-document limit. Output paths and run tags are
conventions, not configuration knobs.

Each topic worker constructs its own scorer and may place another model copy on
the auto-selected accelerator. Choose `topic_workers` from available device
memory and use `1` on a memory-constrained single GPU. The runner intentionally
does not impose a device-count ceiling because CPU and externally sharded topic
workers use the same topic-first contract.

The checked-in full-run config sets `experiment.id: facet-deepseek-b40-v3`, so
its canonical output namespace is `outputs/facet-deepseek-b40-v3/`. A completed
run publishes these four conventional organizer and generation-handoff files
beneath that directory:

- `r_output_trec_rag_2026.tsv`: the variable-depth official evidence run;
- `retrieval_with_text.jsonl.zip`: the mandatory full-text archive;
- `generation_handoff_manifest.json`: the authenticated selected-evidence input
  consumed by competition RAG generation;
- `retrieval_export_manifest.json`: the manifest-last export seal.

The same directory also contains `cache-operation-manifest.json`, which binds
the per-topic cache-operation receipts to the sealed retrieval export for
auditing and offline-replay verification.

The official run and full-text archive are deterministic projections of each
topic's validated Evidence Bundle. Candidate-pool, provenance, and resolved
configuration sidecars are not exported; their sealed stage inputs remain
available inside the private per-topic checkpoints when needed for validation.

Per-topic stages are also sealed by hashes through
`<topic-id>/canonical/complete.json`. Resume revalidates checkpoint schemas,
source bytes, configured identities, and the hash chain rather than trusting
file existence. Each topic owns one `records.sqlite3` ledger and one dispatch
receipt. Complete and bounded-incomplete topics are both resumable; each carries
an explicit stopping reason. The projection and dispatch receipt both bind the
SHA-256 of the exact YAML bytes used by that topic, so a projection-only crash
cannot be promoted after even a non-semantic config edit. Compatible sealed topics are skipped,
request/content-addressed caches retain their existing reuse rules, and the
export is regenerated and re-read in official source order. A tracked-dirty
worktree is rejected before runtime dependencies are constructed; changing
`experiment.id` starts a separate checkpoint tree.

Planning transport, parsing, schema, or semantic failure retains exactly the
untouched original-narrative retrieval lane and produces empty downstream
evidence/canonical ledgers without a hosted canonical call. Canonical transport
or admission failure uses deterministic exact extractive evidence instead of an
unsupported model claim. Hosted calls are one-shot, and cached replies are
revalidated before reuse.

Runtime inputs are only official topic IDs and untouched narratives. Topic
titles, organizer subnarratives, organizer nuggets, and qrels are excluded from
planning, retrieval, evidence, and canonicalization; they belong only in
post-seal evaluation. Outputs include source text and generated claims, so keep
`outputs/` ignored and private.

### Sharding retrieval across dstack hosts

#### Freeze once, execute assigned topics

For distributed agentic retrieval, initialize the run plan on the coordinator
before starting any worker. Initialization selects the cohort, authenticates the
config/topic-source bytes and Git revisions, and performs no provider, Pyserini,
reranker, cache, or runtime-secret calls:

```bash
.venv/bin/python -m trec_rag.competition_agentic_retrieval \
  configs/rag26_competition_agentic_retrieval_v1.yaml \
  --initialize-only
```

The resulting `outputs/<experiment-id>/work/run_plan.json` bytes are the only
cohort authority. Copy those exact bytes to each worker and assign a disjoint
subset of IDs; workers must not independently select a cohort. An assigned-only
worker seals successful topics locally, preserves failed attempts and existing
seals, and never performs run-level aggregate export:

```bash
.venv/bin/python-rocm -m trec_rag.competition_agentic_worker \
  configs/rag26_competition_agentic_retrieval_v1.yaml \
  --plan outputs/<experiment-id>/work/run_plan.json \
  --topic rag2026-0 --topic rag2026-1
```

The worker prints a machine-readable receipt containing one outcome per assigned
topic. A plan/config/source/revision mismatch or foreign/duplicate assignment
fails closed before live dependencies are constructed. Aggregate export remains
a coordinator-only action after every planned topic has a valid seal.

Do not copy live cache directories or SQLite databases between machines. Pack
each completed topic with `trec_rag.competition_cache_bundle`, publish the two
immutable bundle files, verify them after download, and merge through the bundle
API. The archive carries the authenticated topic checkpoint, content-addressed
retrieval/document/planning/canonical/similarity entries, and portable reranker
JSONL. It excludes locks, WAL files, raw provider responses, qrels, gold data,
RAG answers, and model weights. Before publishing `bundle-complete.json`, the
packer extracts the proposed archive in isolation, reconstructs its portable
score databases, and runs the topic through a fresh cache-only replay with
network and model loading disabled. The standalone verifier repeats that proof;
a structurally valid but incomplete cache shard is rejected.

#### dstack agentic worker

The supported agentic worker is
`.dstack/rag26-agentic-retrieval-worker.yaml`, launched only through
`code/tools/apply_agentic_retrieval_worker.sh`. The launcher defaults to a
credential-free preview; use `--launch` only after reviewing the offers. It
requires dstack `0.20.29`, a clean branch with canonical upstream ancestry,
and a committed source snapshot at the exact plan revision. It copies the
already-frozen plan and canonical config into private ignored transport files;
it never creates an ephemeral commit or changes the plan's Git `HEAD`.

The plan digest and topic assignment are explicit. One topic is the normal
task; a second topic is a sequential capacity-scarcity fallback. The remote
wrapper validates the run/task identities, plan membership, Git and submodule
revisions, and named secrets before constructing live dependencies. Each topic
has isolated work, output, and cache paths and runs on the single requested
GPU. The next topic starts only after the previous topic's archive and
completion marker have both uploaded, listed, downloaded, byte-compared, and
passed semantic verification.

Use a private artifact prefix and pass the exact plan bytes and digest:

```bash
PLAN=outputs/<experiment-id>/work/run_plan.json
PLAN_SHA256=<plan_sha256-from-the-plan>

bash code/tools/apply_agentic_retrieval_worker.sh \
  --preview \
  --name agentic-rag2026-canary-0 \
  --task-name canary-0 \
  --run-id <experiment-id> \
  --plan-sha256 "$PLAN_SHA256" \
  --artifact-prefix hf://buckets/<private-bucket>/trec_rag_2026/experiments/<experiment-id> \
  --plan "$PLAN" \
  --config configs/rag26_competition_agentic_retrieval_v1.yaml \
  --topic rag2026-0
```

The worker publishes submission-critical topic bundles under
`topics/<topic-id>/`, archive first and `bundle-complete.json` last. It uses
create-only Hugging Face operations (`--ignore-existing`) and writes a safe
failure receipt under the run output and private `failures/` prefix. An
optional cache shard is uploaded only after every assigned topic has completed.
No remote deletion or overwrite path exists. Keep all bundles, plans, caches,
provider material, and outputs private; import them with the agentic collector
before the coordinator performs the final cohort-complete export.

The checked-in dstack task template is
`.dstack/rag26-retrieval-cache-shard.yaml`. Always invoke it through
`code/tools/apply_retrieval_cache_shard.sh`; the template's deliberately
nonexistent repo path makes a bare `dstack apply -f` fail locally. The launcher
requires a clean source branch whose tracking commit is an ancestor, runs the
credential-free topic preflight, clones only committed bytes into a private
temporary directory, binds that clone to the exact tracking commit, and passes
only that sanitized snapshot to dstack. Ignored `.env` files, ignored local
configs, untracked assets, and tracked-but-uncommitted changes therefore cannot
enter the transport patch. No branch push is required.

The remote wrapper commits dstack's applied patch only in the disposable
checkout, verifies a clean `HEAD`, and installs the locked CUDA environment
against the image's existing Python once per machine. It accepts one or two
unique repeated `--topic` selectors. Environment setup, bucket authentication,
model prefetch, and the CUDA gate are shared; each topic receives a distinct
one-worker config, cache root, output experiment, work root, bundle directory,
and private prefix. Topic jobs run concurrently in independent subshells. A
failed topic makes the overall task nonzero but does not interrupt or roll back
a successful sibling's immutable publication. Both the local preflight and
remote job use only the project-lock-installed `hf` executable; the `uvx hf`
fallback is intentionally unsupported.

The wrapper downloads and then resolves both public snapshots offline before
retrieval:

| Snapshot | Revision | Loaded by |
| --- | --- | --- |
| `mixedbread-ai/mxbai-rerank-base-v2` | `3ea9d4dffa7d12a4f366be8e275c349de9fc9865` | passage scoring |
| `sentence-transformers/all-MiniLM-L6-v2` | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` | evidence selection |

Model weights are temporary public assets and are not uploaded in the shard.
Successful bundles go to this private Hugging Face Bucket layout, with the
archive uploaded first and `bundle-complete.json` last:

```text
hf://buckets/Npatta01/trec_mlm_2026/
  trec_rag_2026/experiments/<run-id>/<topic-id>/
    bundle.tar.zst
    bundle-complete.json
```

The wrapper refuses a non-private bucket or any non-empty selected topic prefix.
Because the `hf` CLI performs a lexical prefix lookup after stripping a trailing
slash, every gate lists the run-level parent and then validates and filters the
exact `<topic-id>/` subtree. Safe sibling topics are ignored; malformed paths,
paths outside that run parent, and non-directory lookalike roots fail closed.
The wrapper does not delete or overwrite remote files. After both uploads for
each topic it repeats that exact-subtree validation, downloads both files,
compares their bytes, and runs the bundle verifier inside that topic's subshell.
A dstack success without every selected topic's round trip is not a completed
batch.

You may run the credential-free wrapper preflight by itself before looking at
offers. `--config` accepts only a tracked, repository-relative path:

```bash
HF_CLI_MODE=direct bash code/tools/run_retrieval_cache_shard.sh \
  --preflight \
  --topic 14 \
  --topic 37 \
  --run-id nonagentic-rag25-dev-20260806 \
  --config configs/rag25_competition_retrieval_v1.yaml
```

The dstack task accepts only the named secrets `HF_TOKEN`, `INDEX_URL`,
`PYSERINI_API_TOKEN`, and `OPENROUTER_API_KEY`. Configure them in the dstack
project; never put their values in the YAML or command line. Preview each
one- or two-topic shard without submitting it and retain the complete offers
output. The launcher's `--preview` mode supplies the declining `n` itself:

```bash
bash code/tools/apply_retrieval_cache_shard.sh \
  --preview \
  --name rag25-cache-14-37 \
  -- --topic 14 --topic 37 \
  --run-id nonagentic-rag25-dev-20260806 \
  --config configs/rag25_competition_retrieval_v1.yaml
```

The task requests one on-demand `A40`, `A6000`, or `L40S` with at least 48 GB
VRAM, 32 GB RAM, and 100 GB disk. It has a `$1.00/hour` ceiling, a five-hour
running limit, a 30-minute retry only for `no-capacity`, and zero idle retention.
Previewing is read-only. After the compliant offers and expected hosted work
have been explicitly approved, replace `--preview` with `--launch`; the launcher
then supplies dstack's `-y -d` flags itself.

Download each completed private prefix to a separate local directory and verify
before touching the shared cache:

```bash
shard_root="$(pwd)/outputs/private-cache-shards/nonagentic-rag25-dev-20260806"
mkdir -p "$shard_root/14" "$shard_root/37"

.venv/bin/hf buckets sync \
  hf://buckets/Npatta01/trec-rag-2026-artifacts/trec_rag_2026/experiments/nonagentic-rag25-dev-20260806/14 \
  "$shard_root/14"
.venv/bin/hf buckets sync \
  hf://buckets/Npatta01/trec-rag-2026-artifacts/trec_rag_2026/experiments/nonagentic-rag25-dev-20260806/37 \
  "$shard_root/37"

.venv/bin/python -m trec_rag.competition_cache_bundle verify \
  "$shard_root/14"
.venv/bin/python -m trec_rag.competition_cache_bundle verify \
  "$shard_root/37"
```

Merge only verified bundles. The merge stages every source, journals intent,
installs immutable files create-only, imports portable scores transactionally,
checkpoints SQLite WAL state for immutable readers, and publishes its completion
last. Run merges while no retrieval or other score-cache writer is using the
destination. Merges targeting the same cache root are process-serialized through
the private `cache/.cache-bundle-merge.lock`. `keep-existing`
permits only validated finite reranker/similarity values for the same identity;
it records, but never averages, small cross-device numerical differences:

```bash
.venv/bin/python -m trec_rag.competition_cache_bundle merge \
  --cache-root "$(pwd)/cache" \
  --outputs-root "$(pwd)/outputs" \
  --score-conflicts keep-existing \
  "$shard_root/14" \
  "$shard_root/37"
```

An incomplete merge journal makes competition retrieval fail closed. Re-run the
same merge after fixing the reported filesystem problem; do not delete the
journal by hand.

For the local proof, copy the canonical retrieval config under ignored
`configs/local/`, assign a new experiment ID such as
`nonagentic-rag25-dev-local-replay-20260806`, and run the same two topics with
offline cache-only mode. Keep the real `INDEX_URL` because it is part of the
retrieval identity, but mask credentials so a regression cannot reach a hosted
service:

```bash
OPENROUTER_API_KEY=offline-disabled \
PYSERINI_API_TOKEN=offline-disabled \
HF_TOKEN=offline-disabled \
TREC_RAG_CACHE_ROOT="$(pwd)/cache" \
.venv/bin/python-rocm -m trec_rag.competition_retrieval \
  configs/local/nonagentic-rag25-dev-local-replay-20260806.yaml \
  --offline-cache-only \
  --topic 14 --topic 37
```

Success requires authenticated per-topic and root cache-operation receipts with
zero misses, network/provider calls, and model batches. It should be fast because
it performs validated cache reads and local projection only, but there is no
wall-time guarantee. A missing or corrupt cache entry fails before publishing a
success receipt.

Evaluate a completed local RAG 2025 retrieval replay only after that cache-only
proof succeeds. The qrels below are **projected development qrels** generated
for diagnostics; they are not exhaustive official TREC ground truth. Keep the
report in an ignored private output directory:

```bash
.venv/bin/python -m trec_rag.competition_retrieval_evaluation \
  --run outputs/nonagentic-rag25-dev-local-replay-20260806/r_output_trec_rag_2026.tsv \
  --qrels trec-rag-data/trec-rag-2026/development-data/rag25-dev-umbrela-qrels/rag25-climbmix-umbrela-codex-gpt5.5-medium-reasoning-v1.qrels \
  --topic 14 --topic 37 \
  --output outputs/private-cache-evaluation/nonagentic-rag25-dev-20260806/topics-14-37.json
```

Repeat `--topic ID` for the exact population represented by an aggregate run.
Every selected ID must belong to the pinned 22-topic qrels population; unknown
IDs are rejected before inputs are read. The evaluator fails closed on missing
or extra run topics and on malformed TREC rows, non-`Q0` rows, invalid ranks or
scores, duplicate ranks or document IDs, conflicting run tags, ranks that are
not dense from 1 in per-topic file order, and increasing per-topic scores. The
CLI accepts only the pinned RAG 2025 assessor variant
`rag25-climbmix-umbrela-codex-gpt5.5-medium-reasoning-v1`, whose required
SHA-256 is
`42bf933ae06eb22213312b22e3f2bc39f3dcc2d54e87ebcd8125e9528ddfcc37`.
It also requires that qrels file to contain exactly the 22 development topics,
use `0` in column 2, contain only integer grades from 0 through 4, and contain
no duplicate topic/document pair. A same-named or structurally plausible file
with different bytes is rejected rather than labeled as the pinned assessor.

Each input is read once into an immutable byte snapshot. Parsing, metrics, and
SHA-256 provenance all consume that same snapshot, so replacing a file during
evaluation cannot mix identities. The canonical JSON report names the pinned
assessor variant and its fixed repository-relative path independently of how
the caller spelled `--qrels`; `assessor.input_path` preserves that invocation
path. It explicitly labels the evidence as projected development qrels and
reports aggregate plus per-topic metrics.

The output must be distinct from both inputs. Direct path reuse, normalized or
symlink aliases, and hardlinks are rejected before writing. The default metric
suite pairs judged counts and rates with relevance diagnostics at cutoffs 10,
50, and 100. Repeated `--metric NAME@CUTOFF` values must be unique, use a
supported metric, and have a positive cutoff; `--relevance-threshold` must be
an integer from 1 through 4.

The CUDA dependency group pins the same `sentence-transformers`, `transformers`,
and `numpy` versions the ROCm group resolves to, so reranker cache identities
remain interchangeable. The two groups are declared conflicting, so `uv.lock`
carries separate CUDA and ROCm resolution forks. Regenerate it on a ROCm host
whenever either group changes, because `repo.radeon.com` must be reachable while
uv resolves both forks.

`code/tools/verify_torch_groups.sh` proves three things without installing
anything:

1. **`uv.lock` is current with `pyproject.toml`.** `uv lock --check` re-resolves
   and compares the result against the committed lock, failing if they differ.
   It never writes the lock and never installs, but it does re-resolve, so it
   needs package-index access.
2. **Each group selects the torch build it should.** `uv export --frozen` reads
   the committed lock alone. The `rocm` group must resolve a `repo.radeon.com`
   wheel. The `cuda` group must resolve *exactly* `torch==2.9.1` — a direct URL,
   a CPU wheel, or any other version fails — and the export must also carry the
   `nvidia-cuda-runtime`, `nvidia-cublas`, and `nvidia-cudnn` packages a
   GPU-enabled wheel depends on, which is what separates the real build from a
   CPU-only one published under the same version.
3. **That `cuda` torch comes from PyPI.** The requirements format renders every
   registry package as `name==version` with no source attached, so
   `torch==2.9.1` reads identically whether PyPI, a mirror, or a private index
   served it. To settle it, the script also exports the same group as PEP 751
   metadata (`uv export --frozen --group cuda --format pylock.toml`), which does
   record a per-package index, and requires the single `torch` entry there to be
   version `2.9.1` with index exactly `https://pypi.org/simple`. Asking uv for
   the group-scoped export is what keeps this honest — reading an unscoped
   multi-fork `uv.lock` block would leave the fork ambiguous.

Every uv call runs with `--no-cache` and a throwaway `--cache-dir` removed on
exit, so the script neither reads nor writes the shared persistent uv cache, and
it never touches a model, retrieval, or reranker cache. Every call also runs
with `--no-python-downloads`, which is what makes "installs nothing" hold on a
host that does not already have the pinned Python 3.12.13: without it, `uv lock`
would fetch and install a managed interpreter just to resolve. With it, such a
host fails loudly instead. Safe to run beside an active pipeline task. When uv
itself fails for an unrelated reason — no network, a rejected credential, an
unknown flag — the script reports uv's own message instead of blaming the
dependency group, and it withholds the "regenerate the lock" hint, which is
printed only when the lock is actually diagnosed as stale.

```bash
./code/tools/verify_torch_groups.sh
OK   uv.lock is current with pyproject.toml
OK   rocm: torch @ https://repo.radeon.com/rocm/.../torch-2.9.1+rocm7.2.1...whl
OK   cuda: torch==2.9.1 from https://pypi.org/simple
```

`code/tests/test_verify_torch_groups.py` and
`code/tests/test_env_setup_contract.py` cover this bootstrap path hermetically:
the first runs the script against a stub `uv` on `PATH`, the second executes the
setup script's prefetch block against a stubbed `huggingface_hub` and drives the
production loaders with stub loaders. Neither reaches the network, resolves
dependencies, or downloads a model.

```bash
.venv/bin/python -m pytest \
  code/tests/test_verify_torch_groups.py \
  code/tests/test_env_setup_contract.py -q
```

These tests do write files — a throwaway SQLite score-cache database and a stub
uv cache directory — but only under pytest's per-test `tmp_path`. Nothing is
written to the shared persistent caches under `cache/` (`cache/reranker/`,
`cache/retrieval/`, `cache/documents/`), to the Hugging Face model cache, or to
the shared uv cache, so the suite is safe to run beside a live pipeline task.

**Model quality is not validated.** The two-topic pilot verifies mechanics,
provenance, fallback, and byte-stable resume behavior, but it does not establish
that generated decompositions improve retrieval or that canonical claims are
entailed. Promotion requires a frozen, held-out topic evaluation measuring
retrieval coverage, evidence quality, claim grounding, redundancy, and failure
rate.

## Agentic competition retrieval operations

Fixed and agentic retrieval are separate, strict workflows that share only the
sealed generation-handoff contract:

- `configs/rag26_competition_retrieval_v2.yaml` runs with
  `trec_rag.competition_retrieval` and keeps the fixed facet pipeline's existing
  checkpoint behavior.
- `configs/rag26_competition_agentic_retrieval_v1.yaml` runs with
  `trec_rag.competition_agentic_retrieval` and uses an authenticated run plan
  plus create-only per-topic seals.

The runners reject the other mode's config before cache or output mutation.
Both checked-in files are canonical full-run configs and select all 119 test
narratives when no `--topic` arguments are supplied. Do not edit either one for
a smoke run. Instead, make an ignored local copy, change only
`experiment.id` to a fresh smoke identity, and leave all retrieval, model,
cache, chunking, and budget identities unchanged:

```bash
mkdir -p configs/local
cp configs/rag26_competition_agentic_retrieval_v1.yaml \
  configs/local/rag26-agentic-two-topic-smoke.yaml
```

For example, set the copy's `experiment.id` to
`agentic-deepseek-two-topic-smoke-20260805`. Once create starts, do not edit
that file: resume authenticates its exact bytes. Bound a one- or two-topic
smoke with repeated selectors:

```bash
.venv/bin/python-rocm -m trec_rag.competition_agentic_retrieval \
  configs/local/rag26-agentic-two-topic-smoke.yaml \
  --topic rag2026-0 --topic rag2026-1
```

Before any live create or resume, verify the tracked worktree is clean,
submodules match the superproject, the local model revision is available to
ROCm, and the ignored `.env`/`.env.local` supplies `INDEX_URL`,
`PYSERINI_API_TOKEN`, and `OPENROUTER_API_KEY` without printing their values.
Confirm the exact selected topic count, the fresh or existing
`outputs/<experiment.id>/` namespace as appropriate, expected cache hits and
misses, and expected hosted calls. The CLI performs its own config, topic,
revision, submodule, secret-name, and namespace preflight before constructing
runtime dependencies or making hosted calls. A full live run still requires
explicit authorization.

Create is the default lifecycle mode; there is no `--create` flag. It refuses
an existing output namespace. When a full-cohort run is separately authorized,
the checked-in agentic config form is:

```bash
.venv/bin/python-rocm -m trec_rag.competition_agentic_retrieval \
  configs/rag26_competition_agentic_retrieval_v1.yaml
```

Create writes `work/run_plan.json` before topic work. Its config bytes, run ID,
source revisions, and ordered topic cohort are immutable. Initial repeated
`--topic` arguments define a subset cohort; omitting them selects the config's
complete 119-topic cohort.

If create exits with unresolved topics, keep the same config file, run ID, and
output directory. Resume-all runs every outstanding topic and skips valid
sealed successes:

```bash
.venv/bin/python-rocm -m trec_rag.competition_agentic_retrieval \
  CONFIG --resume
```

Targeted resume narrows that invocation to named outstanding topics:

```bash
.venv/bin/python-rocm -m trec_rag.competition_agentic_retrieval \
  CONFIG --resume --topic rag2026-19
```

Resume selectors never change final membership: the original run plan remains
the publication cohort. A targeted topic restarts logically from its official
narrative in a new attempt; it does not continue model state or mutate an
earlier attempt. A zero-grounded topic likewise fails once, preserves private
diagnostics, and waits for an explicit operator `--resume`. It is never
automatically retried and raw original-query passages are never substituted as
generation evidence.

Logical restart does not discard shared cache reuse. An exact retrieval request
with the same endpoint, index/corpus identity, query text, and requested depth
hits the authenticated retrieval cache. An exact reranker pair with the same
query text, passage text, model/revision, runtime/scoring, and chunker identity
hits the score cache; authenticated document bodies and the pinned local model
are also shared. A new adaptive query or query/passage pair is a normal cache
miss. Coordinator and researcher OpenRouter responses are not cached, so a
restarted topic makes fresh hosted model calls and may choose different
adaptive queries.

There is no agentic overwrite mode. Config-byte, run-ID, topic-source, code, or
submodule drift requires a fresh `experiment.id` and output namespace. Sealed
topics are immutable, and conflicting existing bytes fail closed.

Root publication happens only when every topic in the original run plan has a
valid success seal. Until then the command exits nonzero, reports unresolved
IDs and a copy-paste resume command, and leaves the root export absent. A
complete agentic output root publishes exactly these standard artifacts, with
the outer receipt last:

- `r_output_trec_rag_2026.tsv`
- `retrieval_with_text.jsonl.zip`
- `generation_handoff_manifest.json`
- `retrieval_export_manifest.json`

For a concrete 20-topic repair, first make an ignored local config copy whose
only edit is
`experiment.id: agentic-deepseek-twenty-topic-repair-20260805`, then freeze its
bytes. This create command records `rag2026-0` through `rag2026-19` as the
immutable cohort:

```bash
.venv/bin/python-rocm -m trec_rag.competition_agentic_retrieval \
  configs/local/rag26-agentic-twenty-topic-repair.yaml \
  --topic rag2026-0 --topic rag2026-1 --topic rag2026-2 \
  --topic rag2026-3 --topic rag2026-4 --topic rag2026-5 \
  --topic rag2026-6 --topic rag2026-7 --topic rag2026-8 \
  --topic rag2026-9 --topic rag2026-10 --topic rag2026-11 \
  --topic rag2026-12 --topic rag2026-13 --topic rag2026-14 \
  --topic rag2026-15 --topic rag2026-16 --topic rag2026-17 \
  --topic rag2026-18 --topic rag2026-19
```

If the first 19 topics seal and `rag2026-19` fails, repair only that twentieth
topic in the same namespace:

```bash
.venv/bin/python-rocm -m trec_rag.competition_agentic_retrieval \
  configs/local/rag26-agentic-twenty-topic-repair.yaml \
  --resume --topic rag2026-19
```

The 19 seals are authenticated and skipped. When `rag2026-19` seals, the same
invocation aggregates the original run-plan cohort and publishes all four root
artifacts for all 20 topics under
`outputs/agentic-deepseek-twenty-topic-repair-20260805/`.

RAG consumption is unchanged. Point an ignored copy of a competition RAG
config at this run's `generation_handoff_manifest.json`, give the RAG run its
own experiment/output identity and matching topic IDs, then use the existing
runner:

```bash
.venv/bin/python -m trec_rag.competition_rag \
  --config configs/local/<matching-agentic-rag-config>.yaml
```

The RAG runner does not branch on retrieval mode; it validates and consumes the
same typed handoff produced by fixed retrieval. Do not start hosted RAG
generation as part of a retrieval smoke unless it is separately authorized.

## Cache-first variable-depth retrieval baselines

This path creates three organizer-facing retrieval runs from the authenticated
`facet-deepseek-b40-v3` union without rerunning retrieval. It scores only one
deterministic candidate core per topic. For every source lane `u`, let `A_u(d)`
be the existing aggregate score, `m_u` its median, and `MAD_u` the median
absolute deviation. A document is admitted by that lane when:

```text
MAD_u > 0:  A_u(d) >= m_u + 2.5 * 1.4826 * MAD_u
MAD_u = 0:  A_u(d) >  m_u

C_t = union of the original-narrative admissions and every facet:text admission
k_t = |C_t|
```

If the union is empty, exactly the strongest original-narrative document is
used. Each authenticated `facet:<subnarrative>:text` lane is one pooled
subnarrative source; the planned BM25 query strings are not treated as separate
result pools because the source artifact has no separate result lane for them.
The same variable `k_t` and document set are used in all three submissions:

```text
authenticated source lanes
          |
          v
robust threshold each lane ----> union C_t (shared cutoff)
                                      |
                  score C_t x {narrative + subnarratives} once
                                      |
              +-----------------------+-----------------------+
              |                       |                       |
              v                       v                       v
       narrative order       narrative+facet order      evidence breadth
       P(narrative)           .5 P(narrative) +          distinct supported
                              .5 [.7 best facet +         subnarratives, then
                                  .3 second facet]        strong passage count
```

Passage breadth uses every candidate passage, suppresses overlapping passages
within each document/subnarrative, retains at most three, robust-thresholds raw
passage scores per subnarrative, and then orders by distinct supported
subnarratives, strong-passage count, and the combo score. Percentiles only
normalize ordering; they do not determine eligibility.

Build the sealed 119-topic input from the latest local artifact and shared
cache. The destination must be absent or empty. Generated inputs, archives,
receipts, model scores, and runs are private and must remain untracked:

```bash
BASELINE_SOURCE=outputs/facet-deepseek-b40-v3
BASELINE_PRIVATE=outputs/retrieval-baseline-candidate-core-v1
BASELINE_INPUT="$BASELINE_PRIVATE/input"
BASELINE_ARCHIVE="$BASELINE_PRIVATE/input.tar.gz"
mkdir -p "$BASELINE_PRIVATE"

mapfile -t BASELINE_TOPICS < <(
  .venv/bin/python - "$BASELINE_SOURCE/retrieval_export_manifest.json" <<'PY'
import json, sys
value = json.load(open(sys.argv[1], encoding="utf-8"))
for topic_id in value["selected_topic_ids"]:
    print(topic_id)
PY
)
BASELINE_TOPIC_ARGS=()
for topic_id in "${BASELINE_TOPICS[@]}"; do
  BASELINE_TOPIC_ARGS+=(--topic "$topic_id")
done

PYTHONPATH=code .venv/bin/python \
  -m trec_rag.retrieval_baseline_input_bundle build \
  --source-dir "$BASELINE_SOURCE" \
  --document-store cache/documents/v1 \
  --score-cache cache/reranker \
  --output-dir "$BASELINE_INPUT" \
  --require-official-topic-set \
  "${BASELINE_TOPIC_ARGS[@]}"

PYTHONPATH=code .venv/bin/python \
  -m trec_rag.retrieval_baseline_input_bundle create-archive \
  --input-dir "$BASELINE_INPUT" --output "$BASELINE_ARCHIVE"
sha256sum "$BASELINE_INPUT/input-manifest.json" "$BASELINE_ARCHIVE"
```

Upload only to a new prefix inside a confirmed-private Hugging Face Bucket.
The worker also verifies bucket privacy, exact one-file input, and an empty
output prefix before loading the model:

```bash
BASELINE_INPUT_PREFIX=hf://buckets/<owner>/<confirmed-private-bucket>/artifacts/retrieval-baseline-candidate-core-v1
BASELINE_OUTPUT_PREFIX=hf://buckets/<owner>/<confirmed-private-bucket>/experiments/retrieval-baseline-candidate-core-v1
.venv/bin/hf buckets info hf://buckets/<owner>/<confirmed-private-bucket> --format json
.venv/bin/hf buckets cp "$BASELINE_ARCHIVE" "$BASELINE_INPUT_PREFIX/input.tar.gz"
```

The preserved candidate-core input and privacy-scanned, checksumed score
publication are available in the canonical project artifact bucket at
`hf://buckets/Npatta01/trec-rag-2026-artifacts/trec_rag_2026/artifacts/retrieval-baseline-candidate-core-v1`
and
`hf://buckets/Npatta01/trec-rag-2026-artifacts/trec_rag_2026/experiments/retrieval-baseline-candidate-core-v3`.
The input archive embeds raw corpus documents and is public by explicit project
authorization; new worker runs should still use a fresh private prefix because
the worker's execution contract verifies bucket privacy.

Preview H200 first. Preview is declined by default and must be inspected before
launch. H100 is only a fallback when no acceptable H200 offer exists. Both
profiles have a one-hour-45-minute duration and `$5/hour` ceiling, so either
single job has a hard `$8.75` maximum:

```bash
BASELINE_MANIFEST_SHA=$(sha256sum "$BASELINE_INPUT/input-manifest.json" | cut -d' ' -f1)
bash code/tools/apply_retrieval_baseline_worker.sh --preview --gpu h200 \
  --name rag26-baseline-core-v1 --task-name candidate-core-all \
  --input-prefix "$BASELINE_INPUT_PREFIX" \
  --input-manifest-sha256 "$BASELINE_MANIFEST_SHA" \
  --output-prefix "$BASELINE_OUTPUT_PREFIX"

# Run only after accepting the exact preview offer.
bash code/tools/apply_retrieval_baseline_worker.sh --launch --gpu h200 \
  --name rag26-baseline-core-v1 --task-name candidate-core-all \
  --input-prefix "$BASELINE_INPUT_PREFIX" \
  --input-manifest-sha256 "$BASELINE_MANIFEST_SHA" \
  --output-prefix "$BASELINE_OUTPUT_PREFIX"
```

The worker gates the full run on `rag2026-1` and `rag2026-18`, retains one
loaded model for all 119 topics, exports the completed cache, and proves a fresh
all-topic cache-only replay before publishing its terminal manifest. If the job
is interrupted, keep the partial prefix for diagnosis and use a new task name
and new empty output prefix; publication prefixes are immutable.

After completion, download, verify, and merge transactionally into the shared
local cache. Collection first replays the publication in a fresh cache, then
locks and strictly imports scores into `cache/reranker`, and finally reproduces
all matrices and runs from the shared cache with zero model batches:

```bash
BASELINE_SOURCE_REVISION=$(git rev-parse HEAD)
bash code/tools/collect_retrieval_baseline_worker.sh \
  --publication-prefix "$BASELINE_OUTPUT_PREFIX" \
  --publication-dir "$BASELINE_PRIVATE/publication" \
  --input-dir "$BASELINE_INPUT" \
  --input-manifest-sha256 "$BASELINE_MANIFEST_SHA" \
  --source-revision "$BASELINE_SOURCE_REVISION" \
  --shared-cache cache/reranker \
  --work-root "$BASELINE_PRIVATE/collection-work" \
  --output-dir "$BASELINE_PRIVATE/final"
```

Do not submit a run unless its collection receipt reports 119 topics, both
fresh and shared-cache replays report zero misses/model batches, all three TREC
files contain exactly the same per-topic document sets, and topic depths vary
without padding or truncation.

## Topic-record source geometry

`topic_geometry.py` derives immutable validation geometry once per exact UTF-8
document body. Input is a full lowercase content SHA-256 plus the exact source
text. Output is a `DocumentGeometry` containing character-to-byte offsets,
scoring text/source boundaries, exact paragraph and sentence spans, and O(1)
membership/adjacency indexes. `DocumentGeometryIndex` reuses that object for
repeated candidates, rejects a digest mismatch or conflicting source, and
exposes derivation counters for bounded-work tests. It performs no SQL, model,
network, cache publication, or topic lookup; TopicRecords owns those concerns.

Validate the module with:

```bash
.venv/bin/python -m pytest code/tests/test_topic_geometry.py -q
```

The tests cover exact Unicode byte/scoring coordinates, paragraph and sentence
membership/adjacency, one derivation per content hash across multiple documents,
digest conflicts, invalid lookups, and duplicate derived-span rejection.

## Evidence bundle boundary

`trec_rag.evidence_bundle` defines the versioned cross-stage contract for the
Evidence Bundle v1 plan.

Inputs:
- neutral retrieval rows with lane metadata, document text, rank, score,
  retriever identity, and optional parent/trace identifiers
- optional in-memory bundle relations for derived selections, evidence spans,
  nuggets, and hashed trace references

Outputs:
- a validated `EvidenceBundle` with frozen lane, document, retrieval-event,
  selection, selection-member, evidence, nugget, and trace-reference records
- the competition retrieval checkpoint now seals the retrieval-stage bundle at
  `retrieval/evidence-bundle.json`; it contains the full retained natural
  document union before any downstream context projection
- deterministic JSON-compatible dictionaries through `to_dict()` /
  `from_dict()`, wrapped in a top-level `schema_version: evidence_bundle_v1`
  marker; v1 decoding requires the complete relation/key shape and rejects
  Boolean values in numeric scalar fields
- deterministic downstream projections through `to_trec_run(selection_id=...)`,
  `to_document_records(selection_id=...)`, and
  `to_fixed_rag_context(selection_id=...)`
- `write_fixed_rag_package(bundles, output_dir, selection_id=...)`, which sorts
  validated per-topic bundles by topic ID and writes one deterministic package:
  `trec_rag_2026_queries.tsv`, an organizer-compatible six-column
  `r_output_trec_rag_2026.tsv`, `retrieval_with_text.jsonl`, deterministic
  `retrieval_with_text.jsonl.zip`, and `fixed_rag_context.jsonl`

Validation:
- every identifier and text hash is checked, including each lane query hash;
  document and query text may contain ordinary tabs and line breaks
- every document/lane membership must have a corresponding retrieval event
- every selection member audits one input document with inclusion state,
  optional output rank, and a rejection reason for excluded documents; the
  member relation must match the exact union implied by its source lanes
- the `natural_union` selection includes every unique document without output
  ranks and is rejected by rank-bearing projections; named ranked selections
  provide contiguous explicit ranks without an implicit top-100 limit
- every evidence span has non-empty lane support and resolves exactly inside its
  parent document text
- every nugget has non-empty known evidence support, and an optional
  `subnarrative_id` must resolve to a lane whose kind is `subnarrative`

Downstream consumption:
- fixed retrieval and fixed-bundle RAG consume deterministic projections from
  the same validated bundle boundary; document and fixed-context records carry
  the topic query text and its hash alongside the selected evidence
- agentic downstream work may consume the same bundle projections as read-only
  context, but any newly retrieved documents or agent-produced evidence must be
  recorded as a new bundle revision instead of being hidden only in trace logs

Migration note:
- the bundle is the cross-stage contract; decomposition, evidence, and nugget
  records remain stage-local, while retrieval checkpoints now include the
  sealed bundle artifact as the retrieval handoff. The exporter no longer
  publishes the superseded candidate-pool, provenance, or resolved-config
  sidecars.

## Competition selected-evidence RAG input

`trec_rag.competition_rag` accepts one immutable input:
`generation_handoff_manifest.json`. Retrieval builds it from the authenticated
per-topic `TopicRecords` snapshot and includes the exact official narrative,
selected passages grouped by subnarrative and cluster, advisory canonical claim
hints, and the only document IDs generation may cite. It contains no complete
documents, document-head windows, qrels, gold nuggets, or RAGDoll scores.

The checked-in one-shot configs are
`configs/rag26_competition_rag_gpt_sol_v2.yaml` and
`configs/rag26_competition_rag_deepseek_v2.yaml`. They use the same runner,
prompt, validation, retry, and citation-conversion path. Their model settings
are the intended difference. Each config has one input field:

```yaml
inputs:
  handoff_manifest: outputs/facet-deepseek-b40-v3/generation_handoff_manifest.json
```

Generation validates the complete handoff before mutating generation state.
The model must cite raw ClimbMix document IDs from the current topic's sealed
domain; code validates those IDs and deterministically converts them to the
organizer's integer citation indexes. The organizer TREC run and full-text ZIP
remain retrieval/evaluation artifacts, but fixed generation never opens them.

Set up the environment once, run retrieval to completion, confirm the root
manifest-last receipt includes the handoff, and then run generation:

```bash
code/tools/setup_env.sh

PYTHONPATH=code .venv/bin/python-rocm -m trec_rag.competition_retrieval \
  configs/rag26_competition_retrieval_v2.yaml

.venv/bin/python -m trec_rag.competition_rag \
  --config configs/rag26_competition_rag_gpt_sol_v2.yaml
```

For a two-topic smoke, preserve the checked-in full-run configs and copy both
under ignored `configs/local/`. Give each a smoke-only experiment ID/output
directory. Point the local RAG config at the local retrieval handoff and put the
same topic IDs under `experiment.topic_ids`:

```bash
mkdir -p configs/local
cp configs/rag26_competition_retrieval_v2.yaml \
  configs/local/two-topic-passage-v2.yaml
cp configs/rag26_competition_rag_gpt_sol_v2.yaml \
  configs/local/rag26-competition-rag-gpt-sol-two-topic-v2.yaml
```

```yaml
# Retrieval config
experiment:
  id: facet-deepseek-selected-evidence-two-topic-smoke
```

```yaml
# RAG config
experiment:
  id: rag26-competition-rag-gpt-sol-two-topic-smoke
  output_dir: outputs/rag26-competition-rag-gpt-sol-two-topic-smoke
  mode: create
  topic_ids: [rag2026-0, rag2026-1]

inputs:
  handoff_manifest: outputs/facet-deepseek-selected-evidence-two-topic-smoke/generation_handoff_manifest.json
```

Run retrieval with repeated selectors, then start generation only after the
smoke handoff exists:

```bash
PYTHONPATH=code .venv/bin/python-rocm -m trec_rag.competition_retrieval \
  configs/local/two-topic-passage-v2.yaml \
  --topic rag2026-0 --topic rag2026-1

.venv/bin/python -m trec_rag.competition_rag \
  --config configs/local/rag26-competition-rag-gpt-sol-two-topic-v2.yaml
```

Before starting smoke retrieval, verify: two selected topics;
`execution.topic_workers: 2`; up to 1,000 organizer documents per focused
query; Mixedbread scoring over every returned non-empty document; top 100
passages per query; one SQLite ledger per topic; expected organizer, reranker,
and canonical-cache reuse; the smoke-only output roots; and zero hosted
generation calls before the generation command.

Manifest order remains authoritative even if `experiment.topic_ids` is listed
in another order. `experiment.mode: create` refuses existing generation state;
`resume` reuses a topic only when the handoff, selected context, rendered prompt,
prompt contract, semantic-attempt policy, and model settings match; `overwrite`
removes only that generation JSONL and its dedicated `work/` directory. It never
removes or rewrites retrieval artifacts or the handoff.

Each topic gets at most two semantic attempts. Parsed provider responses are
stored only after recursive secret redaction. Opaque non-JSON bodies are stored
as status, byte length, and SHA-256, never verbatim. Run the offline contract
tests with:

```bash
.venv/bin/python -m pytest -q \
  code/tests/test_generation_handoff.py \
  code/tests/test_competition_rag.py
```

### Two RAG submissions from one completed retrieval

The authenticated v3 handoff can feed two independent generation strategies without rerunning
retrieval:

```text
outputs/facet-deepseek-b40-v3/generation_handoff_manifest.json
├── trec_rag.competition_rag            -> single-pass submission
└── trec_rag.competition_rag_multistage -> frozen multi-stage submission
```

Use the ignored local configs below. They deliberately have different experiment IDs, output
directories, work state, run IDs, and JSONL files:

```text
configs/local/rag26-rag-singlepass-sol-final-v1.yaml
configs/local/rag26-rag-multistage-sol-final-v1.yaml
configs/local/rag26-rag-multistage-smoke-0-1-2.yaml
```

These files are ignored and do not survive a branch merge or worktree removal. Recreate them
after merging by copying the tracked Sol config, then assign the exact experiment IDs and matching
output directories shown by the filenames above:

```bash
mkdir -p configs/local
cp configs/rag26_competition_rag_gpt_sol_v2.yaml \
  configs/local/rag26-rag-singlepass-sol-final-v1.yaml
cp configs/rag26_competition_rag_gpt_sol_v2.yaml \
  configs/local/rag26-rag-multistage-sol-final-v1.yaml
cp configs/local/rag26-rag-multistage-sol-final-v1.yaml \
  configs/local/rag26-rag-multistage-smoke-0-1-2.yaml
```

Keep `mode: create` and the v3 handoff path. In the smoke file add
`topic_ids: [rag2026-0, rag2026-1, rag2026-2]` under `experiment` and set concurrency to 2. The
single-pass and multi-stage full files omit `topic_ids` and keep concurrency 4.

The retrieval result is reused through the sealed handoff. Generated answers are not shared
between strategies: single pass caches one validated row per topic under `work/rows/`, while the
multi-stage runner caches its bounded stage state under `work/bounded_revision/`. Resume is valid
only under the exact strategy-specific identity.

First authenticate the full handoff and inspect the multi-stage call ceiling without writes or
provider calls:

```bash
PYTHONPATH=code .venv/bin/python -m trec_rag.competition_rag_multistage \
  --config configs/local/rag26-rag-multistage-sol-final-v1.yaml --dry-run
```

Run only the three-topic multi-stage smoke first:

```bash
PYTHONPATH=code .venv/bin/python -m trec_rag.competition_rag_multistage \
  --config configs/local/rag26-rag-multistage-smoke-0-1-2.yaml
```

After reviewing that smoke, the two independent full runs are:

```bash
PYTHONPATH=code .venv/bin/python -m trec_rag.competition_rag \
  --config configs/local/rag26-rag-singlepass-sol-final-v1.yaml

PYTHONPATH=code .venv/bin/python -m trec_rag.competition_rag_multistage \
  --config configs/local/rag26-rag-multistage-sol-final-v1.yaml
```

If a run is interrupted, change only its local config from `mode: create` to `mode: resume` and
repeat the same command. Multi-stage resume authenticates the complete run identity, resumes an
existing per-topic state, creates a topic that never started, and publishes no organizer JSONL
until every selected final row passes local validation. Multi-stage `overwrite` is intentionally
unsupported; use a fresh experiment ID for a materially different run. If any topic or final-row
validation fails, the runner prints each topic ID and sanitized exception and records the same
details in `work/failures.json`; resume remains the recovery path. If a process dies while an
operation-screen call is in flight, resume cannot safely repeat that consumed Luna reservation.
The topic therefore publishes its already validated draft fallback and records a loud per-topic
`operation_screen_crash_fallback` warning in both stderr and `work/failures.json`.

## Private post-run competition debug report

`trec_rag.competition_debug_report` explains an already completed competition
run from its standard retrieval config and, optionally, its matching standard
RAG config. A retrieval-only report uses:

```bash
.venv/bin/python \
  -m trec_rag.competition_debug_report \
  --retrieval-config configs/rag26_competition_retrieval_v2.yaml
```

Include validated final answers by supplying the RAG config rather than a raw
output path:

```bash
.venv/bin/python \
  -m trec_rag.competition_debug_report \
  --retrieval-config configs/rag26_competition_retrieval_v2.yaml \
  --rag-config configs/rag26_competition_rag_gpt_sol_v2.yaml
```

Repeat `--topic ID` to select exported topics in official order. Use `--output
PATH` only for an existing parent directory inside this repository. Otherwise,
the report is atomically written to
`<retrieval-output>/competition_debug_report.html`. Output overrides must end
in `.html`; symbolic links and existing files not generated by this report
command are rejected so organizer, checkpoint, and publication artifacts stay
read-only.

For two or more topics, or for all exported topics, use the create-only
multipage bundle form in an ignored retrieval-output directory:

```bash
.venv/bin/python \
  -m trec_rag.competition_debug_report \
  --retrieval-config configs/rag26_competition_retrieval_v2.yaml \
  --output-dir outputs/facet-deepseek-b40-v3/competition-debug-report
```

For a later, already validated local score overlay, use `--evaluation-manifest`
only when scores are requested:

```bash
.venv/bin/python \
  -m trec_rag.competition_debug_report \
  --retrieval-config configs/rag26_competition_retrieval_v2.yaml \
  --evaluation-manifest PRIVATE_WORK_DIR/evaluation_manifest.json \
  --output-dir outputs/facet-deepseek-b40-v3/competition-debug-report-scored
```

The legacy `--output PATH` form remains the single-file interface for exactly
one explicitly requested topic. Bundle output has this portable layout:

```text
competition-debug-report/
├── index.html
├── bundle-manifest.json
└── topics/
    ├── TOPIC_ID.html
    └── ...
```

`index.html` is the privacy-safe run summary; each `topics/TOPIC_ID.html` page
is the private raw trace for one topic. The target must be absent. The builder
writes every page in a sibling staging directory, verifies links, bytes, and
hashes, writes `bundle-manifest.json` last, and atomically renames the complete
directory into place. The receipt and manifest must reconcile
`index_path`, ordered `topic_ids`, `page_count`, `total_bytes`,
`bundle_manifest_sha256`, `rag_included`, and `evaluation_included`.
`page_count` is exactly `1 + len(topic_ids)`: one `index.html` plus one topic
HTML page per ordered topic ID, excluding `bundle-manifest.json`; therefore an
all-119-topic bundle has `page_count: 120`. `total_bytes` must exactly equal
the bytes of `index.html`, every topic HTML page, and `bundle-manifest.json`,
and must reconcile with both the manifest and the actual files. The
`bundle_manifest_sha256` must exactly match the SHA-256 of the
`bundle-manifest.json` bytes.

Score overlays keep these families separate: retrieval relevance; nugget or
obligation coverage; and answer and citation quality. A metric that lacks its
required validated inputs is `Unavailable` with its reason, never zero; the
report does not calculate a cross-family composite. Supplying an existing
validated evaluation manifest is a local overlay operation only: rendering
performs no retrieval, generation, judging, hosted call, or serving action.

Multipage output reduces the browser loading unit—the summary or one selected
topic page—rather than guaranteeing substantial total disk reduction. Repeated
HTML shells are small; total bundle bytes may remain near the raw trace size.

This command is a read-only, post-run validator and renderer: it makes no
retrieval, API, network, or model calls and does not scan the large candidate
ledgers. It reads only bounded sealed artifacts, validates every RAG output
record with the production submission validator, and emits exactly one compact
JSON receipt on stdout after successful publication/write.

**Keep the HTML private.** It contains raw corpus text, generated claims,
answers, and document identifiers. It is not a sanitized publication artifact
and must not be uploaded or shared without an explicit privacy review.

## Remote Pyserini Helpers

Stable notebook imports come from `remote_pyserini.py`. Implementation is split
by responsibility:

- `repo_env.py` loads `.env` / `.env.local` from the worktree or shared checkout.
- `env_config.py` holds typed environment helpers.
- `remote_config.py` builds `RemotePyseriniConfig`.

### Hosted API rate and continuation policy

Hosted requests use `requests` plus `requests-ratelimiter`. The default policy is
one request start per origin every six seconds with burst `1`. The hosted index throttled a run already paced at three seconds on a single serialized connection, so its own limit is stricter than ours was. The per-host
limiter is stored in `cache/retrieval/pyserini_remote/rate-limit.sqlite`, so
cooperating processes and restarts share the budget. Override the interval or
state location with `PYSERINI_MIN_INTERVAL_SECONDS` and
`PYSERINI_LIMITER_STATE_PATH`; burst values other than `1` are rejected.

Only an explicit throttle latches the shared budget. Any other transport
failure is appended to the ledger as a `failed` event and raised to its caller,
because gating every later query behind a ticket bound to one query wedges the
retriever until somebody replays a query they may not know.

A pending ticket blocks all other queries by design, so recovering never
requires remembering what was in flight:

```bash
.venv/bin/python -m trec_rag.continuation            # what is pending, and when it may retry
.venv/bin/python -m trec_rag.continuation --resume   # reissue it; makes one hosted call
.venv/bin/python -m trec_rag.continuation --discard  # drop it without a hosted call
```

Each transport entry is one immutable attempt: redirects and automatic retries
are disabled and the timeout is 30 seconds. Before transport entry, an
identity-complete reservation is appended to `external-call-ledger.jsonl`.
Every response is captured under `attempts/`, even when reusable response
caching is disabled. A `429` raises
`RemotePyseriniThrottled` with the parsed `Retry-After` delay but does not sleep
and retry within that attempt. It writes an identity-bound continuation ticket;
set `PYSERINI_CONTINUATION_TICKET` to that value after the recorded not-before
time. A continuation must use the same endpoint, index, exact query text, and hit depth. The
request-keyed cache verifies that identity and reuses successful raw response
files, so only missing requests reach the transport.

Successful response bytes are written before JSON decoding. The exact bytes are
the primary `.json` cache file; the adjacent `.meta.json` records its SHA-256,
request identity, and effective rate policy. Never put bearer tokens in either
artifact or in continuation records.
- `remote_client.py` sends search requests and normalizes candidate rows.

Inputs:

- `.env.example` includes the public hosted ClimbMix search endpoint; copy it
  to a local `.env` and fill in `PYSERINI_API_TOKEN`
- endpoint environment: set `INDEX_URL` to the hosted ClimbMix search endpoint
- other environment variables: `PYSERINI_API_TOKEN`, `EXTERNAL_PYSERINI_HITS`,
  and `SAMPLE_QUERIES`
- `.env` / `.env.local` files in the active worktree or shared checkout

Outputs:

- typed `RemotePyseriniConfig`
- authenticated remote Pyserini search requests
- normalized candidate rows with `rank`, `docid`, `score`, `text`, and
  `text_length`

Default query:

- `rag25-topics-dev.tsv` topic `31`, an e-waste / recycling development topic.
  Override it with `SAMPLE_QUERIES`, separated by semicolons.

Run validation:

```bash
.venv/bin/python -m pytest code/tests/test_remote_pyserini.py -q
```

## Ledger-driven submission selection

`trec_rag.deepagent_submission` decides which documents a retrieval run
submits. The task asks for "all and only" the documents that are relevant and
useful as evidence, ranked by usefulness, with k chosen per narrative.

**Inputs.** An `EvidenceCoverageReport`. **Outputs.** `rank_for_submission`
returns `DocumentUsefulness` rows, most useful first; `submission_rows` renders
TREC run rows; `selection_summary` says what the set leans on.

**Why the ledger and not the reranker score.** A score says a document looks
on-topic; the ledger says it actually supplied evidence an agent cited.
Measured on topic 224, restricted to documents the qrels cover: 38% of ledger
documents were graded "answers the question" against a 13% base rate, and
**none** was graded irrelevant. Documents behind a vital nugget reached 43%.

Ranking weights drafted evidence above vital, vital above need breadth, and
need breadth above raw nugget count: reaching an answer is proof of usefulness,
vital is a prediction of it, and one document can supply many near-identical
claims. Superseded nuggets stop vouching for their documents. Ties break by
document id, so the same ledger always produces the same run file.

**What is deliberately not done.** No cutoff is tuned against development
qrels. On the measured run 90% of the agent's documents were outside the
judgement pool, so a set-based score there measures pooling coverage, not
selection quality. `max_documents` exists as an operator valve, not a default;
unset, the run is exactly the documents that supplied evidence.

**Unvalidated.** The *selection* has a measured lift. The *ordering within* it
does not: the top 25 of a real 215-document ledger contained only 2 judged
documents, which cannot show whether the ranking concentrates relevance.

## Passage-first retrieval selection

`trec_rag.topic_passage_search` is the single retrieval-and-passage policy used
by both fixed facet retrieval and DeepAgent retrieval. For every focused query
it:

1. requests retrieval depth 1,000 and retains every returned source document;
2. stores each document body once in the content-addressed document store;
3. chunks and Mixedbread-scores passages from all returned documents; and
4. returns the global top 100 passages ordered by raw logit, source-document
   rank, and passage ID.

There is no hidden depth-100 scoring cutoff, top-16 agent cutoff, per-document
cap, or second diversity selector. The result retains every returned
source-document record, the scored-passage count, source offsets and hashes,
and an explicit
`complete` or `incomplete` stopping reason. Missing corpus data, organizer
failure, and scoring failure are persisted as honest incomplete results rather
than silently replaced by another retrieval path.

`trec_rag.deepagent_passages` now only groups already ranked `SourcePassage`
rows for handle metadata. It never retrieves, scores, reranks, or truncates.
`code/tests/test_retrieval_path_parity.py` guards the shared policy boundary;
`code/tests/test_topic_passage_search.py` covers ordering, all-document
scoring, retries, cache identity, and incomplete outcomes.

Document bodies are content-addressed and reused across topics. Passage scores
are cached by the exact query, text, model, revision, runtime, dtype, batch, and
chunker identity. A new facet query still has to score its own query/passage
pairs, while repeated or resumed work reuses validated cache entries.

## Experimental Deep Agent retrieval SDK

`trec_rag.deepagent_retrieval` is an experimental agentic coordinator over the
same topic-scoped passage search and records ledger used by fixed retrieval. It
is not selected by the fixed competition CLI; an agentic experiment must
construct it explicitly.

Pass an already constructed `TopicPassageSearch` and a `TopicRecordsBuilder`
for the same topic. The first search uses the untouched narrative without
rewriting it, and every search/handoff/completion update is written to that
topic's ledger:

```python
from trec_rag.deepagent_retrieval import DeepAgentRetriever

agent = DeepAgentRetriever.from_env(passage_search=topic_passage_search)
result = agent.retrieve(topic_records_builder, provided_narrative)
for candidate in result.candidates:
    print(candidate.rank, candidate.docid, candidate.score)
```

The passage search topic ID must equal the records-builder topic ID. The
builder also carries the run ID, so one topic's evidence cannot be committed to
another topic or experiment. The caller owns final `TopicRecordsBuilder`
publication after retrieval.

Topic-file lookup remains deliberately separate and always requires an
explicit path. It is a convenience for experiments, not a second SDK input:

```python
from pathlib import Path

from trec_rag.topics import load_topic_narrative

provided_narrative = load_topic_narrative(
    "224",
    Path("trec-rag-data/trec-rag-2026/development-data/topics/rag25-topics-dev.tsv"),
)
```

Inputs and configuration:

- `OPENROUTER_API_KEY` is required by `DeepAgentRetriever.from_env`.
  The supplied passage-search adapter owns organizer credentials and validated
  retrieval/reranking caches. `PHOENIX_COLLECTOR_ENDPOINT` is required only
  when exporting Phoenix traces; omit it to disable tracing.
- Optional: `PHOENIX_API_KEY` is required by Phoenix Cloud endpoints, and
  `PHOENIX_PROJECT_NAME` overrides the default
  `trec-rag-deepagent-retrieval` project. `DEEPAGENT_MODEL` overrides the
  default `openrouter:deepseek/deepseek-v4-flash` model.
- The model specification must be `openrouter:<model-id>`. The SDK constructs
  the OpenRouter client with `max_retries=0`; it does not silently retry model,
  Pyserini, or Phoenix calls.

The SDK first runs the untouched narrative through the shared depth-1,000,
top-100-passage search, then the main coordinator delegates bounded research
tasks. Compact document metadata shown to a coordinator is capped separately
from the passage result. Final document candidates are document-ID deduplicated
with deterministic reciprocal-rank fusion (RRF, `k=60`) and return at most
twenty candidates; raw BM25 scores from different queries are never compared.

| Role | Available capabilities | Deliberately unavailable |
| --- | --- | --- |
| Main coordinator | `task`, compact retrieval-state read/update, round completion, `complete_retrieval`, `read_file` for automatic spill | Direct search/snippet tools, recursive general-purpose subagents, filesystem mutation, `write_todos` |
| Researcher | ClimbMix search, bounded snippet extraction, compact state read, `read_file` for automatic spill | `task`, semantic state updates, filesystem mutation, `write_todos` |

There is one restricted `researcher` subagent type and no default
general-purpose subagent. `write_todos` is intentionally not installed: the
need/facet/nugget state and immutable result are the retrieval workflow's
auditable state, not a general task tracker.

### Default SDK researcher budget

The following invocation-local defaults match the canonical agentic competition
budget in `configs/rag26_competition_agentic_retrieval_v1.yaml`. The strict
competition config is the authoritative run contract; it does not accept
elapsed-time deadline fields. Pass a different `ResearchBudgetConfig` to the
SDK only for a deliberate test or POC experiment. These limits are not
environment variables.

| Limit | Default |
| --- | ---: |
| Researcher invocations / concurrent researchers | 20 / 3 |
| Combined researcher search + snippet attempts | 100 |
| Tool calls / searches / snippets per researcher | 20 / 8 / 16 |
| Model calls, researcher / main coordinator | 30 / 80 |
| Soft warning / hard admission deadline | none / none |
| Consecutive no-yield calls per researcher | 3 |
| Consecutive no-progress rounds | 2 |

Elapsed time remains observable. It cannot warn, stop, or refuse competition
work unless a non-competition caller explicitly supplies finite SDK deadlines.

The original narrative is never rewritten for its deterministic first search.
Each researcher receives compact task JSON containing its task ID, round,
depth, motivating need IDs, and gap; it can formulate and refine its own
queries. The JSON envelope must begin `task.description`; optional detailed
research instructions can follow after a newline. Its first model action is
mechanically restricted to
`search_passages`; after that attempt, snippet and compact-state tools become
available. The coordinator merges completed evidence bundles with one semantic
state update per batch, then closes the round. An empty round is refused without
consuming the round, and the next coordinator action is mechanically restricted
to a researcher `task`. Once a round's researchers have all finished, the
coordinator cannot skip or abandon that round: its next turn is restricted to
one `update_retrieval_state` merge and the turn after that to
`complete_research_round`, so a round with completed research is always recorded
before the run can end. That merge delta must also carry `set_need_status` rows
for every need whose evidence changed, so a need never stays `unaddressed` after
its researchers returned. Closing a round out of order is refused with
`ROUND_SEQUENCE_INVALID` rather than raising. A researcher that has three
successive retrieval calls with no novel evidence must return its bundle; two
successive rounds with no accepted coverage progress stop further research.
Rounds have no cap of their own: a round cannot close without a finished
researcher, so researcher invocations already bound them and a separate limit
could only strand researchers the run was allowed to spend. When research ends,
the coordinator gets one final directed turn to record a synthesis: a draft
answer and grounded nugget IDs for every need the evidence supports. It must
then call `complete_retrieval`; this is the only coordinator tool that can make
the coverage state terminal. The transition checks every need with live,
non-superseded evidence and requires at least one selected live
`draft_nugget_id`. A rejected completion returns deterministic `need_ids` for
the open needs, and a draft selection whose nugget was later superseded no
longer counts.

`AgentRetrievalResult` contains the input `narrative`, completed `searches`
(`AgentSearch` records), fused `candidates` (`RankedCandidate` records with
per-search provenance), the agent's `rationale`, `stopping_reason`, immutable
`coverage_report`, immutable `budget_snapshot`, and immutable
`trace_flush_succeeded`. Its `topic_snapshot` is the one holistic ledger view
taken after researcher handoffs and completion state have been persisted.
Inspect the coverage and budget through the Python SDK when deciding whether
the evidence is ready for a downstream draft:

```python
coverage = result.coverage_report
print(coverage.state_hash, coverage.unresolved_need_ids)
print(result.budget_snapshot.as_dict())
for need in coverage.needs:
    print(need.need_id, need.status, need.draft_answer)
```

`trace_flush_succeeded` is `True` when configured tracing flushes successfully
or tracing is disabled and no export is required; it is `False` when export
fails. Export failure does not retry or change retrieval. Budget exhaustion is
an honest grounded partial result: completed searches, snippets, actions, and
coverage gaps are returned, but exhaustion never claims coverage is complete.
When a coverage terminal reason and a budget stop coexist, `stopping_reason`
retains the coverage reason; inspect `budget_snapshot.stop_code` for the
independent budget outcome. Reaching the coordinator's `max_main_models`
ceiling records `MAIN_MODEL_BUDGET_EXHAUSTED`, so a run cut short by that
ceiling reports `budget_exhausted` rather than claiming `agent_completed`. A search that cannot reach the index
reports `RETRIEVAL_UNAVAILABLE` to the agent and makes `stopping_reason`
`retrieval_unavailable`, so an outage is never read as a narrative with no
evidence. Provider, deadline, and retrieval failures preserve all evidence
already admitted and seal the ledger `incomplete`; downstream generation may
still consume that explicit partial result. There is no alternate fallback
retriever. Before completion, every live coverage citation is compared with
the passages actually admitted through durable researcher handoffs. A mismatch
seals `incomplete/evidence_validation_failed`; it can never be reported as
complete.

The agent maintains three distinct stores, each with a different job:

- The invocation-local **need map** records narrative-derived needs, facets,
  remaining gaps, statuses, and any draft answer.
- The mechanical **retrieval ledger** records searches, inspected pages,
  document/focus pagination state, residual signals, and consumed actions.
- The grounded **nugget store** holds only concise claims linked to
  resolved citations into returned snippets. It stores the cited span, not a
  copy of the passage, so a reported quote cannot disagree with its snippet.

Use `view_retrieval_state` to inspect a compact frontier or a bounded state
view and `update_retrieval_state` to add needs, facets, nuggets, evidence, and
coverage judgments. Researcher search and snippet calls atomically record their
own actual arguments; they do not require `choose_next_action` authorization.
The legacy `choose_next_action` callback is retained for compatibility with
older injected toolsets, but it cannot record a terminal stop;
`complete_retrieval` is the only valid terminal transition. The coordinator's
semantic coverage state is invocation-local. Accepted searches, facets,
passages, researcher handoffs, and final completion are also projected into the
persistent per-topic `TopicRecordsBuilder`; that sealed topic ledger is the
durable handoff boundary.

`update_retrieval_state(delta)` is the universal append/update entry point for
the three stores. Its model-facing delta accepts these eight optional lists:

| Delta section | Row input |
| --- | --- |
| `add_needs` | `need_id`, exact `narrative_span`, `question` |
| `add_facets` | `facet_id`, `need_ids`, `dimension`, `value`, `origin`, optional `origin_snippet_id` |
| `add_nuggets` | `nugget_id`, `text`, `need_ids`, `facet_ids`, `evidence` as a list of `{"cite": "S3.2"}`, optional `contradicts` |
| `add_evidence` | `nugget_id`, `cite` |
| `set_facet_status` | `facet_id`, `status`, optional `status_reason` and `supporting_nugget_ids` |
| `set_need_status` | `need_id`, `status`, `remaining_gap`, optional `draft_answer` and `draft_nugget_ids` |
| `supersede_nuggets` | `nugget_id`, `superseded_by` |
| `abandon_documents` | `document_id`, `reason` |

The result reports `accepted_ids`, row-level `rejected` entries,
`state_version`, and `state_hash`. An unknown section is reported as
`UNKNOWN_SECTION` without discarding valid rows in the same delta. A delta with
no accepted rows and no other rejection is reported as `EMPTY_DELTA`, including
an empty recognized list such as `{"add_needs": []}`.

Any rejection also adds a `rejected_summary` count by code. When a citation
fails to resolve (`UNKNOWN_CITATION`, `INVALID_CITATION`, `DUPLICATE_EVIDENCE`),
the result adds `unadmitted_sections` and an `evidence_rejection_notice` stating
that the claim never entered the ledger, that the cited needs remain
unsupported, and that the only recovery is delegating a researcher again.

Agent-facing search and snippet behavior is deliberately narrow:

- Search results visible to the agent contain only document ID, rank, score,
  and text length metadata. No title field is emitted because the endpoint does
  not return titles.
- For any document returned during the current invocation, the agent can ask
  for up to ten relevance-ranked snippets at a time and follow `next_cursor`
  for another page. A page may contain multiple snippets from the same
  document. One bounded snippet may equal a complete short document that fits
  in one chunk; long documents remain relevance-chunked and paginated and are
  never blindly injected whole. Each page reports `page_index`,
  `residual_count`, `residual_top_score`, `returned_min_score`, and
  `pages_estimated`; these scores describe continuity only within that page's
  ranking, never calibrated relevance or comparability across documents or
  focus queries.
- Agents cite evidence by handle and never transcribe it. Each returned
  snippet carries a handle such as `S3` and numbered sentences; evidence is
  `S3` for a whole snippet, `S3.2` for one sentence, or `S3.2-4` for a
  contiguous range. The SDK resolves the handle against stored sentence spans
  and derives the reported `document_id`, `snippet_id`, `page_index`, and
  `quote`, so an ungrounded quote is not a reachable outcome. Handles are
  assigned once per invocation and stay valid across pages and rounds. A need
  becomes `answerable` only with a nonblank
  draft answer and grounded nugget IDs; otherwise it remains unaddressed,
  partial, or conflicted. A nugget's `single_document` or `multi_document`
  support label describes the observed support count only; it does not
  establish source independence.
- The search transport and snippet extractor own their respective caches. The
  model receives no cache keys, paths, bypass switches, or other cache controls.
- Deep Agents may spill oversized tool results or temporary notes into
  invocation-local state scratch. Need-map and ledger state, caches, and
  scratch are separate: state is discarded after the retrieval invocation,
  cache-first search/snippet tools retain their own validated reusable results,
  and scratch is only a temporary overflow for the current invocation.

The reusable `trec_rag.deepagent_snippets` layer accepts a document ID, complete
document text, focus query, and optional cursor. It returns a typed
`SnippetExtractionResult` containing the model-visible `SnippetPage` plus
internal cache status, ranker backend, and page offset used by tracing. Its
default factory uses the repository cache roots; experiments can instead inject
an explicit extractor or ranker without changing the agent-facing tool schema.
The default Mixedbread adapter loads with `local_files_only=True`, so the pinned
`mixedbread-ai/mxbai-rerank-base-v2` revision
`3ea9d4dffa7d12a4f366be8e275c349de9fc9865` must already be present in the
local Hugging Face cache before the first uncached snippet-ranking call.

The reusable layer validates its boundary before returning or caching a page:

- document IDs and focus queries must be nonblank, document text must be a
  string, and cursors must be strings or `None`;
- opaque cursors are schema-checked and bound to the document, focus query,
  document-text hash, ranker/chunker identity, extraction configuration, and
  next page offset;
- page size and chunk maximum must be positive integers, overlap must be
  non-negative and smaller than the chunk maximum, and the duplicate-overlap
  ratio must be a finite value from zero through one;
- chunk IDs/ranges/text must match the source document, ranker outputs must
  cover every known chunk exactly once, and every relevance score must be
  finite;
- cached identities, response and private source-manifest digests and bindings,
  page fields, snippet records, offsets, and continuation cursors are validated
  before reuse.

Malformed or identity-mismatched cache data raises the constant,
non-disclosing `invalid snippet cache entry` integrity error. At the agent tool
boundary, unknown documents, blank queries, invalid cursors, and extraction
failures likewise return fixed errors without internal cache, model, or path
details.

The retrieval presentation bounds are explicit keyword-only constructor and
`from_env` options. They accept positive integers only (booleans are rejected)
and are not environment variables:

```python
retriever = DeepAgentRetriever.from_env(
    hits_per_search=10,
    max_followup_searches=8,
    fused_result_limit=20,
)
result = retriever.retrieve(provided_narrative)
```

`hits_per_search` controls the remote request depth and model candidate view;
trace evidence is additionally subject to an absolute safety ceiling.
`max_followup_searches` controls the per-researcher search cap when no explicit
`ResearchBudgetConfig` is supplied, and `fused_result_limit` controls the
deterministic final RRF depth. Defaults are 10, 8, and 20 respectively. Run
live retrieval or local snippet/reranker work on this ROCm host with
`.venv/bin/python-rocm`, rather than `uv run` or an unconfigured interpreter.

Phoenix tracing is optional. Search spans contain document lengths rather than
document text. Snippet-page spans contain bounded IDs, offsets, relevance
scores, backend/cache metadata, and snippet text only when `trace_content=True`;
with `trace_content=False`, narrative, query, snippet text, and automatically
instrumented LangChain inputs/outputs use a redacted marker. With the default
`trace_content=True`, Phoenix shows automatic agent, model, and tool
inputs/outputs for interactive debugging, including snippet-tool arguments and
results. Purpose-specific manual spans still exclude credentials,
authorization headers, raw provider responses, continuation-ticket values,
cursors, scratch paths, and local cache paths. Keep provider credentials in
ignored local environment files rather than source or notebooks. Tracing
configuration is process-global and idempotent:
identical normalized live setup reuses its provider/exporter, while a
conflicting endpoint, project, credential, injected provider, or content mode
raises a constant non-disclosing configuration error instead of silently
reconfiguring instrumentation.

Validate the isolated SDK and its existing transport boundaries with:

```bash
.venv/bin/python -m pytest \
  code/tests/test_topics.py \
  code/tests/test_deepagent_snippets.py \
  code/tests/test_deepagent_tracing.py \
  code/tests/test_deepagent_retrieval.py \
  code/tests/test_pipeline.py \
  code/tests/test_remote_pyserini.py -q
```

## Offline post-batch nuggetizer probe

`post_batch_nuggetizer_probe.py` is an offline proof-of-concept for the
centralized canonicalization design. It is not wired into
`DeepAgentRetriever`, `run_pipeline`, or any submission artifact.

Inputs:

- one Phoenix trace for topic `224`, loaded through the configured Phoenix
  client;
- the trace's researcher bundles and accepted ledger, selected with
  `--input-source researcher` or `--input-source ledger`;
- the untouched narrative, snippet observations, and exact citation handles
  reconstructed in memory from the trace.

Outputs:

- a sanitized A/B comparison of provisional claims and canonical nuggets;
- grounding failures, alias mappings, and summary counts printed to stdout;
- no trace content, raw snippets, provider response, or cache files written to
  disk.

Validation and safety bounds:

- the trace reconstruction rejects missing or conflicting identities and
  citation observations before a hosted call;
- exact snippet grounding is checked before and after canonicalization;
- at most one hosted canonicalization call is made, with no retries;
- the existing canonical-nugget and nuggetizer-adapter tests remain the
  reusable validation boundary.

The implementation is [post_batch_nuggetizer_probe.py](post_batch_nuggetizer_probe.py).
Run it only as a deliberate local experiment after loading the Phoenix and
OpenRouter environment from ignored files; it is not a pipeline entry point.

## Config-Driven RAG Pipeline

The pipeline is the preferred path for experiments. It keeps query
understanding, retrieval, ranking, evidence selection, generation, and
evaluation as separate stages. V1 ships runnable BM25 and BM25-plus-reranker
configurations:

- `configs/rag25_bm25_full_query_v1.yaml`
- `configs/rag25_bm25_mixedbread_rerank_v1.yaml`

Run:

```bash
.venv/bin/python -m trec_rag.pipeline \
  --config configs/rag25_bm25_full_query_v1.yaml
```

Run the BM25 plus coverage-aware reranker config after the score artifacts have
been generated:

```bash
.venv/bin/python -m trec_rag.pipeline \
  --config configs/rag25_bm25_mixedbread_rerank_v1.yaml
```

The experiment ID is the run identity. If `experiment.output_dir` is omitted,
stage outputs are written to `outputs/<experiment.id>/`. Remote retriever cache
files default to a shared request cache under the repo-root cache directory:
`<shared-checkout>/cache/retrieval/pyserini_remote/`. The cache is shared
across linked worktrees and experiment configs when the request fingerprint
matches.

Topic parsing follows `topics.format` in the YAML (`tsv` or `jsonl`), not the
filename suffix. For remote Pyserini runs, `INDEX_URL` must point at the same
index declared in YAML.

Current V1 stages:

- `original_topic` query understanding: use the original narrative/prompt text.
- `pyserini_remote` retriever: run remote BM25 over ClimbMix. Set
  `cache: true` to read and write request-keyed raw response caches, or
  `cache: false` to always call the remote endpoint.
- `passthrough` ranking: accept exactly one retrieval stream and deduplicate by
  best rank.
- `coverage_aware_long_doc_aggregate` ranking: rerank a BM25 candidate stream
  with cached Mixedbread long-document and window scores.
- `top_k` evidence selection: choose text-bearing ranked candidates.
- `placeholder` generation: write valid cited RAG JSONL for plumbing checks.
- `dev_projected_qrels` evaluation: compute development diagnostics such as
  `ndcg@10`, `precision@10`, `recall@100`, `hit_rate@10`,
  `relevant_count@10`, `graded_recall@100`, and `ideal_dcg_coverage@100`.

Outputs:

- `r_output_trec_rag_2026.tsv`
- `rag_output_trec_rag_2026.jsonl`
- `retrieval_metrics.json`
- `stage_queries.jsonl`
- `stage_retrieved.jsonl`
- `stage_ranked.jsonl`
- `stage_evidence.jsonl`
- `run_metadata.json` with actual retrieval cache hits/misses and reranker
  artifact usage

Shared cache:

- `<repo-root-or-shared-checkout>/cache/retrieval/pyserini_remote/`
- `<repo-root-or-shared-checkout>/cache/reranker/artifacts/`
- `<repo-root-or-shared-checkout>/cache/reranker/score_cache/`

The Mixedbread config retrieves the cached BM25 top 1,000 but explicitly
reranks only the top 50 candidates. The untouched BM25 tail is appended after
the reranked head. This keeps the runnable config aligned with the depth at
which the coverage-aware formula was selected while retaining deeper candidate
pool metrics.

## BM25 Versus Reranker Comparison

`pipeline_comparison.py` runs both configs, validates that they use the same
topics, qrels, relevance threshold, and candidate pool, then evaluates both
ranked lists with one metric suite. It writes aggregate metrics and reusable
per-topic views, including judged coverage so projected-qrels gaps remain
visible.

Inputs:

- baseline and candidate pipeline YAML files
- their shared topic file and projected qrels
- cached BM25 responses and, for the reranker, cached score artifacts

Outputs:

- `metrics.json`: aggregate deltas, topic counts, provenance, and cache usage
- `topic_metrics.csv`: one wide row per topic
- `topic_metric_deltas.csv`: one row per topic and metric

Run the default BM25/Mixedbread comparison:

```bash
.venv/bin/python -m trec_rag.pipeline_comparison
```

Validate the comparison helpers:

```bash
.venv/bin/python -m pytest code/tests/test_pipeline_comparison.py -q
```

## Mixedbread pointwise versus FIRST listwise benchmark

`trec_rag.retrieval_ranking_benchmark` measures whether the organizer's FIRST
listwise reranker improves the repository's complete Mixedbread pointwise
ranking. The checked-in experiment is
`configs/rag25_pointwise_listwise_ndcg_v1.yaml`.

Inputs:

- the same original-narrative ClimbMix BM25 top 1,000 for all 22 RAG25
  development topics;
- BF16 Mixedbread document and window score caches from the shared checkout;
- a hash-validated FIRST BF16 ordering of Mixedbread's exact top 100; and
- the three released Umbrela qrel sets, evaluated independently.

The experiment first rebuilds the complete coverage-aware Mixedbread ranking.
FIRST then applies tail-to-head windows of 20 with stride 10 to the unchanged
top-100 candidate set. A paired topic bootstrap and Monte Carlo sign-flip test
are computed for nDCG@10, nDCG@20, and nDCG@100.

For production RAG, use Mixedbread for broad pointwise pruning, preserve
facet/sub-narrative quotas, and apply FIRST only to the final top 100. If only
one reranker can be operated, use Mixedbread because a listwise stage cannot
recover evidence omitted from its input pool.

Set `TREC_RAG_SHARED_ROOT` to the shared checkout that owns the score caches,
then reproduce the reports:

```bash
export TREC_RAG_SHARED_ROOT=/path/to/shared/trec_rag
.venv/bin/python code/tools/build_mixedbread_listwise_seed.py \
  --config configs/rag25_pointwise_listwise_ndcg_v1.yaml
uvx modal run code/tools/modal_organizer_reranking.py::listwise_full
.venv/bin/python -m trec_rag.retrieval_ranking_benchmark \
  --config configs/rag25_pointwise_listwise_ndcg_v1.yaml
```

Generated publication artifacts live under
`reports/experiments/rag25_pointwise_listwise_ndcg_v1/`: standalone Markdown
and HTML reports, aggregate and per-topic metrics, paired statistics, TREC run
files, runtime receipts, and a SHA-256 manifest. Large retrieval and score
caches remain under ignored `outputs/` and `cache/` paths.

Validate the adapters, cost guard, statistics, and config contract with:

```bash
.venv/bin/python -m pytest \
  code/tests/test_organizer_reranking.py \
  code/tests/test_retrieval_ranking_benchmark.py -q
```

## Restoring Shared Cache Artifacts

GitHub Release cache archives are packaged with a top-level `cache/` directory.
Extract the archive from the repository root, not from inside an existing
`cache/` directory:

```bash
cd /path/to/trec_rag_2026
tar --use-compress-program=unzstd \
  -xf trec-rag-cache-rag25-dev-20260709.tar.zst
```

After extraction, these paths should exist at the repo root:

```text
cache/retrieval/pyserini_remote/
cache/reranker/artifacts/rag25_bm25_mixedbread_rerank_v1/
cache/reranker/score_cache/
```

For linked worktrees, extract into the main/shared checkout root. The pipeline
resolves worktree cache paths back to that shared root automatically.

Run all Python tests:

```bash
.venv/bin/python -m pytest -q
```

## Chunking Helpers

Stable chunking contracts live in `chunking.py`. The public API is intentionally
small:

- `ChunkingConfig`: backend-neutral size, overlap, and trim settings.
- `TextChunk`: stable output record with `document_id`, `chunk_id`, text, and
  character offsets.
- `TextChunker`: protocol that rerankers and evidence selectors should depend
  on.
- `SemanticTextChunker`: default adapter backed by `semantic-text-splitter`.

Inputs:

- raw document text
- a stable `document_id`, usually the ClimbMix `docid`

Outputs:

- ordered `TextChunk` records with IDs like `shard_1_2:0000`

Run validation:

```bash
.venv/bin/python -m pytest code/tests/test_chunking.py -q
```

## Reranker Score Cache

`rerank_score_cache.py` builds the document and window score JSONL files used
by the coverage-aware Mixedbread reranker config. It reads the shared BM25
retrieval cache for `configs/rag25_bm25_mixedbread_rerank_v1.yaml` and writes
generated score artifacts under the shared checkout:
`cache/reranker/artifacts/rag25_bm25_mixedbread_rerank_v1/`.

The expensive model outputs are also saved in a versioned, content-addressed
cache under `<shared-checkout>/cache/reranker/score_cache/schema_v2/`. Cache keys
include the scoring backend and version, exact model revision, score
representation, inference dtype, maximum sequence length, score kind, input
policy, query hash, and scored-text hash. This lets different configs,
experiments, and linked worktrees reuse scores for the same actual reranker
input without mixing incompatible model outputs.

The coverage-aware formula consumes **raw logits**. The cache builder therefore
passes an identity activation to `CrossEncoder.predict`; the model's default
sigmoid output is not interchangeable because saturated probabilities destroy
the score span used by the coverage bonus. Artifact rows carry this metadata,
and the pipeline rejects artifacts that do not match the config.

Inputs:

- the reranker pipeline config
- shared top-1,000 BM25 cache files (the scoring depth is selected at build time)
- `sentence-transformers` with `mixedbread-ai/mxbai-rerank-base-v2`

Outputs:

- `st_crossencoder_longctx_hits50_..._raw_logits_artifact_v2_scores.jsonl`
- `st_chunk_eval_hits50_..._raw_logits_artifact_v2_scores.jsonl`
- optional top-1,000 artifacts with the same schema-v2 row interface

The config pins the model revision, backend version, score representation,
dtype, and input policy. If any of those change, build a new artifact/cache
namespace instead of relabeling or reusing older probability-score files.
Artifact schema v2 also records query/document content hashes, scoring and
chunking policy, and the expected window count. Stale, partial, or conflicting
rows are rejected or repaired from the content cache before ranking.

Run one topic slowly on CPU:

```bash
.venv/bin/python -m trec_rag.rerank_score_cache \
  --topics 14 \
  --device cpu \
  --sleep-between-topics 5
```

Set up the local environment. On AMD ROCm hosts this auto-selects the ROCm
reranker environment; elsewhere it syncs the standard project environment:

```bash
code/tools/setup_env.sh
```

Run on AMD ROCm; PyTorch exposes HIP devices through the `cuda` device name:

```bash
.venv/bin/python-rocm -m trec_rag.rerank_score_cache --device cuda
```

The ROCm setup path downloads the `.python-version` interpreter with `uv`,
installs AMD ROCm PyTorch wheels from the `rocm` uv dependency group, discovers
the host ROCm runtime library path, and writes local helpers under
`.venv/bin/`. The generated files are machine-local; the reusable script can be
run on another compatible AMD ROCm Linux host.

To let uv manage the environment directly:

```bash
uv sync --group rocm
```

The repo's `.python-version` fixes this to Python 3.12.13. The wrapper script
still adds the ROCm `LD_LIBRARY_PATH` helper and runs the probe.

Validate without model loading:

```bash
.venv/bin/python -m trec_rag.rerank_score_cache --dry-run
```

Validate only the ROCm/PyTorch environment:

```bash
.venv/bin/python-rocm -m trec_rag.rocm_probe
```

### Modal compute and local promotion

`code/tools/modal_rerank_score_cache.py` runs the same score builder on an
A100-80GB and persists both its ordinary artifact-v2 JSONL files and its
schema-v2 global content cache in a Modal Volume. A fresh run removes uploaded
reranker caches before scoring, so it cannot silently combine local ROCm scores
with Modal CUDA scores. Interrupted runs can resume inside their run-scoped
Volume directory. The local entrypoints pass the selected app and Volume names
into the remote status writer explicitly, so custom environment-selected names
remain accurate in durable runtime and warm-cache provenance.

Upload a prepared `workspace/` archive containing the repository, data
submodules, and all 22 retrieval-cache files, then start a detached run:

```bash
uvx modal volume create trec-rag-rerank-score-cache-v2
uvx modal volume put trec-rag-rerank-score-cache-v2 \
  workspace.tar.zst inputs/workspace.tar.zst
uvx modal run --detach code/tools/modal_rerank_score_cache.py::main \
  --run-id rag25-hits1000-YYYYMMDD \
  --input-sha256 SHA256_OF_WORKSPACE_ARCHIVE
```

After scoring reports `completed`, prove the Modal cache is warm by rebuilding
fresh artifacts on CPU with model loading disabled. The check requires 22 zero
document-model counts, 22 zero window-model counts, an unchanged content cache,
and order-independent, key-by-key equality with the canonical artifacts. The
JSONL byte order can legitimately differ because cold misses group duplicate
content keys while warm hits follow candidate order.

```bash
uvx modal run --detach code/tools/modal_rerank_score_cache.py::verify \
  --layout run-scoped \
  --run-id rag25-hits1000-YYYYMMDD \
  --verification-id warm-cache-v1
```

Downloaded results cross a separate local trust boundary. Validation derives
all expected query, document, and chunk hashes from the local BM25 cache;
checks the exact config/model context, artifact metadata, cache keys, raw-logit
scores, per-topic coverage, and Modal runtime hashes; and verifies artifact
scores against the downloaded global cache. Run `promote` quiescent, with no
pipeline reader or second promoter. It is process-transactional: it copies and
re-hashes incoming files, archives existing targets, switches each file with
`os.replace`, and rolls back all targets if a later in-process check fails. The
archive is the recovery point for a host crash between individual file swaps.
Promotion rejects a runtime status without a document and window artifact
digest pair; a present scoring contract must contain every required field.

```bash
PYTHONPATH=code .venv/bin/python -m trec_rag.rerank_cache_promotion validate \
  --staged-document-artifact STAGING/document_scores.jsonl \
  --staged-window-artifact STAGING/window_scores.jsonl \
  --staged-score-cache-root STAGING/score_cache \
  --runtime-status STAGING/runtime_status.json

PYTHONPATH=code .venv/bin/python -m trec_rag.rerank_cache_promotion promote \
  --staged-document-artifact STAGING/document_scores.jsonl \
  --staged-window-artifact STAGING/window_scores.jsonl \
  --staged-score-cache-root STAGING/score_cache \
  --runtime-status STAGING/runtime_status.json \
  --destination-document-artifact CACHE/document_scores.jsonl \
  --destination-window-artifact CACHE/window_scores.jsonl \
  --destination-score-cache-root cache/reranker/score_cache \
  --archive-root cache/reranker/promotion_archive
```

The Modal and local paths differ, but the artifact rows, cache keys, validation
rules, and pipeline consumer interface are the same.

## Cached sentence re-segmentation validation

`competition_retrieval --cached-upstream-rescore` is the fail-closed third
execution policy for rebuilding only the sentence-scoring tail from portable
caches. Planning, Pyserini retrieval, document admission, and passage scoring
are cache-only/read-only; a miss aborts the topic. Sentence scoring, MiniLM
similarity, and canonicalization remain writable. The per-topic operation
receipt rejects any upstream cache miss, network/provider call, or model batch.

`cached_segmentation_validation structural` compares an old and fixed run only
after authenticating their decomposition, retrieval audit, selected-document
receipts, generation handoffs, both byte-sealed candidate databases, exact CAS
sources, and byte-identical candidate requests. Its legacy reader validates old
candidate source spans without pretending they use the current splitter; the
fixed database also passes the full current `TopicRecords` validator. It reports
old physical-line units and fixed production segmentation over the exact
candidate-request population, then directly compares old/fixed candidates,
selected evidence, representatives, and claim hints. Candidate, evidence, and
punctuation-fragment rates may not worsen, and at least one fixed-output
readability metric must improve. Topic 407's fixed segmentation units must
additionally beat the measured old median of 11 characters and 60.4% sub-40 rate. Keep its
JSON and manifest private.

`cached_segmentation_validation semantic` validates each completed baseline
`retrieval_nugget_coverage_v2/<topic>` bundle, copies only its authenticated
frozen plan into the candidate arm, and runs exactly one candidate judge stage.
The CLI can run independent topic judges concurrently with `--workers`; each
topic keeps a disjoint work directory, output order remains the requested topic
order, and an injected shared judge is restricted to one worker.
It never reruns the planner and refuses narrative, evaluator-identity, or plan
drift before judging. The private comparison records paired obligation labels,
artifact hashes, improvements and regressions, plus topic-macro required
coverage and strict-full rate. Its gate rejects macro, per-topic, and individual
obligation regressions, so an unrelated gain cannot compensate a local loss.
This is a planner-derived diagnostic, not organizer ground truth; it does not
open qrels or gold nuggets. Completed candidate judge stages resume without a
new hosted call and reproduce the same comparison bytes.

The full RAG25 validation is launched only through
`apply_cached_segmentation_validation.sh`. Its preview path constructs a clean,
committed-only repository transport and declines dstack submission; its launch
path requires the approved backend, region, instance type, H200/H100 GPU, and
hourly-price cap, re-previews those exact constraints, then submits exactly one
detached task. The remote wrapper authenticates all 22 portable source bundles
before strict production and isolated-probe merges, restores the private
baseline, and samples topics 14/31 for exactly three minutes in the disposable
probe namespace. Twenty workers then process all topics in one wave only when
their linear projection is at most 90% of the 80+ GB GPU; the task also
requires at least 192 GB of host RAM and 24 CPU cores. Topic 407's structural
canary is enforced on the completed full wave, and eight independent candidate
judge calls may run concurrently. The signed-off decision is included in the
private result bundle; idle-only/short probes are rejected. The wrapper has a
160m deadline plus ten minutes for diagnostic preservation under the 170m
dstack hard cap. The archive is uploaded before its
completion marker, then both are downloaded and revalidated. Planning,
retrieval, and passage scoring must report zero misses, network/provider calls,
and model batches throughout.

Any nonzero exit after the private destinations are authenticated triggers a
separate `${run_id}-diagnostic` bundle. It contains only authenticated completed
checkpoint phases, available comparison pairs and completed frozen-plan
coverage states, plus a canonical failure-stage receipt. Its schema records
`promotion_eligible: false`; it can never verify as a successful result. The
diagnostic archive is uploaded before its completion marker and round-trip
verified without replacing the original failure status.

## Answer-quality evaluation

`ragdoll_io.py` and `dev_rag_inputs.py` support scoring generated answers with the organizer
harness, tracked as the `ragdoll` submodule. Neither is on the competition path.

### `competition_evaluation_report.py`

Builds a private, reproducible evaluation bundle and standalone friendly HTML report from one
completed retrieval config plus either its matching completed RAG config or authenticated
accepted RAG artifacts. It validates the authenticated handoff and generation identity before
deriving support tasks, keeps retrieval metrics separate from answer/citation metrics, and
reports qrels or gold-dependent metrics as unavailable when the required inputs are absent.

The durable cache under `cache/ragdoll_support_judge/` is keyed by the effective statement,
selected evidence, pinned RAGDoll prompt contract/revision, and judge settings—not config paths,
run IDs, or timestamps. The command never makes hosted calls unless `--run-judge` is explicitly
present. Start cache-only, use `--run-judge --judge-limit 1` for a one-call probe when authorized,
then resume against the same cache. Do not run concurrent judging commands against one cache;
provider failures and detected label conflicts are counted in the private receipt and remain
resumable. External or legacy judgment files cannot be imported.

#### Accepted Evalbase RAG preflight (119 topics)

The two Evalbase-accepted JSONLs are immutable inputs, not outputs to regenerate:

- `submissions/trec-rag-2026/rag/selected-evidence-sol-v1/singlepass/rag_output_trec_rag_2026.jsonl`
- `submissions/trec-rag-2026/rag/selected-evidence-sol-v1/multistage/rag_output_trec_rag_2026.jsonl`
- `submissions/trec-rag-2026/rag/selected-evidence-sol-v1/metadata.json`

Accepted mode uses the exact CLI flags `--accepted-rag`, `--accepted-bundle-metadata`,
`--handoff-manifest`, and (multi-stage only) `--source-identity`. The private main-checkout
handoff is `/home/npatta01/data/competitions/trec_rag_2026/outputs/facet-deepseek-b40-v3/generation_handoff_manifest.json`.
The preserved multi-stage source identity is
`/home/npatta01/.codex/worktrees/rag26-ms1-full-run-1786308971/outputs/rag26-ms1-multistage-final/work/multistage_generation_identity.json`.
The single-pass source identity is unavailable by provenance; do not invent a historical
generation identity from the accepted post-run binding.

##### Payload layers (private versus provider)

Private `support_input.jsonl` retains the accepted narrative in row `metadata`. Private
`support_tasks.jsonl` `metadata.source` retains `topic_id`, `run_id`, `sentence_index`,
`citation_index`, `docid`, and same-topic `sentence_context` (not narrative). Its `task_id`,
`evaluator`, and `instruction` are local `run_prompt` arguments/bookkeeping. The
provider-visible rendered prompt contains only one generated statement and its cited
selected-evidence text; no narrative/source metadata, unrelated topic data, or
`task_id`/`evaluator` fields is in the provider prompt. Retrieval TSV, full-text ZIP, qrels,
gold nuggets, generated-claim-as-gold data, credentials, and provider events remain excluded.

##### 1. Cache-only inventory (zero hosted calls)

Use the same private cache for all four phases: cache-only inventory, one-task probe, bounded
full resume, and final cache-only replay. The cache-only phase makes zero hosted calls and
must record `completed_judgments`, `missing_judgments`, `failed_judgments`,
`conflicting_judgments`, `reused_from_cache`, `hosted_calls`, and `fully_judged` before any
probe. If it is already fully judged with zero missing/failed/conflicting rows, skip the probe.

Run the inventory from the repository root. The single-pass command is:

```bash
.venv/bin/python -m trec_rag.competition_evaluation_report \
  --retrieval-config /home/npatta01/data/competitions/trec_rag_2026/configs/rag26_competition_retrieval_v2.yaml \
  --accepted-rag submissions/trec-rag-2026/rag/selected-evidence-sol-v1/singlepass/rag_output_trec_rag_2026.jsonl \
  --accepted-bundle-metadata submissions/trec-rag-2026/rag/selected-evidence-sol-v1/metadata.json \
  --handoff-manifest /home/npatta01/data/competitions/trec_rag_2026/outputs/facet-deepseek-b40-v3/generation_handoff_manifest.json \
  --work-dir /home/npatta01/data/competitions/trec_rag_2026/outputs/final-evaluation/rag26-ss1 \
  --cache-dir /home/npatta01/data/competitions/trec_rag_2026/cache/ragdoll_support_judge \
  --output /home/npatta01/data/competitions/trec_rag_2026/outputs/final-evaluation/rag26-ss1/evaluation_report.html
```

Repeat that command for multi-stage with its accepted path and source identity:

```bash
.venv/bin/python -m trec_rag.competition_evaluation_report \
  --retrieval-config /home/npatta01/data/competitions/trec_rag_2026/configs/rag26_competition_retrieval_v2.yaml \
  --accepted-rag submissions/trec-rag-2026/rag/selected-evidence-sol-v1/multistage/rag_output_trec_rag_2026.jsonl \
  --accepted-bundle-metadata submissions/trec-rag-2026/rag/selected-evidence-sol-v1/metadata.json \
  --handoff-manifest /home/npatta01/data/competitions/trec_rag_2026/outputs/facet-deepseek-b40-v3/generation_handoff_manifest.json \
  --source-identity /home/npatta01/.codex/worktrees/rag26-ms1-full-run-1786308971/outputs/rag26-ms1-multistage-final/work/multistage_generation_identity.json \
  --work-dir /home/npatta01/data/competitions/trec_rag_2026/outputs/final-evaluation/rag26-ms1-final \
  --cache-dir /home/npatta01/data/competitions/trec_rag_2026/cache/ragdoll_support_judge \
  --output /home/npatta01/data/competitions/trec_rag_2026/outputs/final-evaluation/rag26-ms1-final/evaluation_report.html
```

Before any probe, enforce the exact accepted scope and task inventory. The stdout receipt's
top-level `topic_ids` must equal the authenticated handoff's exact ordered 119 topic IDs.
Follow that receipt's `manifest_path`; the manifest file's `scope.topic_ids` must equal the
same ordered list. Do not pass a `--topic` subset. The cache-only receipt must show
`judgment_tasks: 3155` for `rag26-ss1` and `judgment_tasks: 7008` for `rag26-ms1-final`,
alongside the recorded hit/miss fields above. These are scope gates, not estimates.

The accepted identity totals are `3155 judgment tasks / 3148 unique judge identities` for
`rag26-ss1` and `7008 judgment tasks / 6974 unique judge identities` for `rag26-ms1-final`.
Inventory and probe receipts determine actual calls; the post-probe bounds below are hard
maxima and do not assume an empty preexisting cache.

##### 2. One-task probe (one authorized hosted call)

After reviewing each cache-only receipt, the one-task probe reruns the same command with
`--run-judge --judge-limit 1 --judge-workers 1`. This is the exact one-worker bound and at
most one hosted call. Require `hosted_calls: 1`, `failed_judgments: 0`,
`conflicting_judgments: 0`, and an increase in `completed_judgments`; stop on any mismatch.

##### 3. Bounded full resume

Then resume the same cache with `--run-judge --judge-workers 4` and no limit. Four is the
maximum concurrent worker bound; cached tasks never occupy workers, and the same command is
safe to resume after interruption. `--judge-limit` and non-default `--judge-workers` require
`--run-judge`; never run concurrent commands against one cache. Task counts differ from unique
judge prompt identities: one hosted success may fill multiple tasks. Therefore `hosted_calls`
is bounded by selected unique uncached identities, not raw missing tasks; `--judge-limit` limits
those selected identities. After one successful new identity probe, `hosted_calls <= 3147` for
`rag26-ss1`. After one successful new identity probe, `hosted_calls <= 6973` for
`rag26-ms1-final`; actual calls may be lower when the inventory or probe receipt already shows
cache hits.

##### 4. Final cache-only replay

Once the full resume reports no failed or conflicting judgments, replay each run cache-only
without `--run-judge` into a fresh private replay work directory. A fresh cache-only replay is
the exact completion authority. Its stdout receipt's top-level `topic_ids` must equal the
authenticated handoff's exact ordered 119 topic IDs. Follow that receipt's `manifest_path`;
the manifest file's `scope.topic_ids` must equal the same ordered list. It must show
`judgment_tasks: 3155` for `rag26-ss1` or `judgment_tasks: 7008` for `rag26-ms1-final`. Completion requires
`hosted_calls: 0`, `missing_judgments: 0`, `failed_judgments: 0`,
`conflicting_judgments: 0`, and `fully_judged: true`. A partial output must never be called
complete. Qrels-based retrieval metrics remain unavailable without matching qrels, and nugget
coverage remains unavailable without released gold nuggets and complete assignments; never
render unavailable as zero or treat generated claims as gold.

Private work, raw events, judgments, and manifests remain outside git. The two standalone HTML
reports written by `trec_rag.friendly_report.write_report` passed its fail-closed privacy scan
and are intentionally published through GitHub Pages at:

- `reports/2026-ragdoll-rag26-ss1.html`
- `reports/2026-ragdoll-rag26-ms1-final.html`

Do not publish the underlying work directories, caches, JSONL judgments, manifests, corpus
passages, document identifiers, credentials, or raw provider responses.

### `retrieval_nugget_coverage.py`

Evaluates how completely one topic's canonical retrieval nuggets cover a
frozen, narrative-derived answer-obligation plan. The only input is an
authenticated `generation_handoff_manifest.json` plus one topic ID. The
adapter reads that topic's narrative and ordered claim-hint `claim_id`/`text`
pairs; it does not read selected passages or other retrieval metadata.

The CLI exposes only these flags:

- `--handoff-manifest PATH` — the authenticated handoff manifest.
- `--topic TOPIC_ID` — exactly one topic for this invocation.
- `--work-dir PATH` — optional private artifact directory; by default it is
  beneath the manifest's parent.
- `--planner-model NAME` and `--judge-model NAME` — model identities sealed in
  the evaluator manifest; both planner and judge defaults are
  `openai/gpt-5.6-sol`.
- `--mode create|resume` — create a new namespace or revalidate and reuse
  complete stages.
- `--allow-hosted-calls` — explicitly opt in to missing planner/judge calls;
  it is off by default.

The cache-only default makes no hosted calls. A cache-only `create` is for a
fresh namespace: it checks the authenticated input and reports missing stages
without writing partial state, so the identical `create` command can be rerun
with `--allow-hosted-calls` after authorization. For an existing or partial
work directory, use `--work-dir WORK_DIR --mode resume` on both the cache-only
and authorized invocations; the second invocation is identical except for
`--allow-hosted-calls`. `resume` revalidates hash-bound artifacts and reuses
valid planner and judge stages; it never replaces a valid frozen plan or
deletes state. Cache-only resume still makes zero hosted calls, but after
validating cached planner and judge stages it may locally publish missing
`report.json` and `manifest.json`; only a fresh cache-only `create` is
write-free. A hosted run makes at most one narrative-only planner call and one
all-nugget judge call.

An explicit user request to evaluate, score, or judge retrieval nugget coverage
already authorizes only those planner and judge calls for the named topic and
the selected provider/model identities. Inspect, explain, or debug requests
alone do not authorize hosted calls.

The private work directory contains, in order, `input.json` (hashes and alias
identities only), `plan.json`, `judgments.json`, `report.json`, and the
manifest-last `manifest.json`. The latter binds the handoff, narrative,
ordered nugget hashes, schema and prompt versions, model identities, artifact
hashes, and the truthful `completed_stages` count (the number of sealed planner
and judge stages), plus safe provider metadata. The receipt's `hosted_calls`
counts only actual calls made by the current invocation, while
`reused_stages` lists only stages reused during that invocation. Keep this
bundle and any provider responses outside git.

Authenticated narrative and claim-hint text are preserved byte-for-byte,
including multiline, surrounding whitespace, and legitimate Unicode format
characters such as U+200D (ZWJ), and hashed without normalization; empty or
whitespace-only text and unsafe C0/Cc controls are rejected (newline, carriage
return, and tab remain permitted). Model-output text remains strict and
trimmed. Required and unmapped narrative spans are exact nonblank narrative
substrings; they may preserve exact surrounding whitespace and newline,
carriage-return, or tab characters, with at most 8 spans per obligation, 40
unmapped spans, and 1,000 characters per span. Resume rejects impossible
artifact order and unknown persisted nugget IDs before any backend call, and
topic IDs unsafe for work-directory derivation are rejected before path
resolution. Persisted planner and judge request digests must be lowercase
64-hex SHA-256 values matching the exact current serialized request before
either stage is reused.

Both structured OpenRouter requests require provider parameter support, deny
provider data collection, disable reasoning, omit unsupported sampling
temperature, use seed zero, and set `stream=false`; semantic retries are
disabled. Planner and judge prompts/schemas state the exact-substring,
span-kind, span-bound, obligation-count, required-obligation, and
label/alias/`missing_elements` invariants. The planner prompt identity is v4
and the judge prompt identity remains v2. The 8192-token completion budget is
bound into the request identities. In-memory and persisted provider metadata
use the same secret-safe allowlist.

Scoring maps `full`, `partial`, and `unsupported` to `1.0`, `0.5`, and `0.0`.
For each facet containing required obligations, average its required labels;
`required_coverage` is the equal (facet-macro) average of those facet scores.
The report also includes `strict_full_rate` as an obligation-micro rate (full
required obligations divided by all required obligations), a flat
supplemental-obligation average (or `null` when none exist), and
`label_counts`, which includes both required and supplemental obligations,
plus per-obligation resolved nugget IDs and uncited-nugget diagnostics. Receipt
scores are rounded for display; report artifacts retain full precision.

The `retrieval_nugget_coverage_v2` evaluator assumes canonical retrieval
nuggets faithfully represent the selected passages from which they were
derived; it never reopens passages. This is a planner-derived diagnostic, not
ground truth. A low score cannot separate retrieval, selection, and
canonicalization failures, and scores are not comparable across evaluator
schemas, prompt versions, or model identities. The evaluator does not search,
rerank, generate answers, shard oversized judge requests, or aggregate topics.

Run the targeted regression suite (all backends are injected fakes, so it makes
no hosted calls):

```bash
.venv/bin/python -m pytest \
  code/tests/test_retrieval_nugget_coverage.py \
  code/tests/test_retrieval_nugget_coverage_skill.py \
  code/tests/test_competition_debug_report_skill.py \
  code/tests/test_generation_handoff.py -q
```

RAGDoll is a declared project dependency backed by the pinned `ragdoll/` submodule. Initialize
the repository submodules as documented in the root README before running environment setup.

### `ragdoll_io.py`

Derives RAGDoll inputs from a published submission JSONL, writing sidecar files rather than
editing the submission. RAGDoll resolves a topic id only from a top-level `qid`, while the
organizer contract requires exactly the `metadata`/`references`/`answer` root keys, so an
unadapted submission joins to nothing and reports empty metrics instead of failing.

```bash
.venv/bin/python -m trec_rag.ragdoll_io \
  --submission outputs/<id>/rag_output_trec_rag_2026.jsonl \
  --topics trec-rag-data/trec-rag-2026/development-data/topics/rag25-topics-dev.tsv \
  --gold-nuggets trec-rag-data/trec-rag-2026/development-data/rag25-dev-nuggets/rag25-dev-nuggets.jsonl \
  --answers-out <dir>/answers.jsonl --nuggets-out <dir>/nuggets.jsonl \
  --handoff-manifest outputs/<retrieval-id>/generation_handoff_manifest.json \
  --generation-identity outputs/<rag-id>/work/generation_identity.json \
  --support-out <dir>/support_input.jsonl
```

Outputs: an answers file and reshaped gold nuggets for `ragdoll nuggetizer eval`, and
optionally resolved rows for `ragdoll support judge`. Validation: the answers/nuggets join must
be non-empty, every submission narrative must equal the authoritative `--topics` narrative,
every cited docid must resolve to text, and a citation naming a document outside `references`
is rejected because RAGDoll would silently drop it from the metric denominator.

Support evaluation accepts only selected-evidence v2 inputs. `--handoff-manifest` resolves each
citation to all exact selected passages shown for that topic/docid, in authenticated evidence
order. `--generation-identity` then proves that the handoff digest, prompt contract, run ID, and
topic contexts are the ones recorded by this answer-generation run. The adapter does not accept
a retrieval document archive or a word limit, so a full-document head cannot be substituted or
silently truncated. Judging against that wrong view once inflated No Support and inverted the
conclusion; those evaluation artifacts were discarded.

After `ragdoll support judge` finishes, rerun the same adapter command with
`--support-judgments <dir>/support_judgments.jsonl`. It fails closed unless the output contains
exactly one completed `FS`, `PS`, or `NS` judgment for every expected citation and each judgment
still matches the input statement, selected evidence, run, topic, and document.

### `dev_rag_inputs.py`

Builds a TREC run and document JSONL for development topics from the archived Pyserini
responses under `cache/retrieval/pyserini_remote`. Those archives predate the retriever
provenance sidecar, so they cannot be replayed through `trec_rag.pipeline`; this module reads
them as an archive and never writes a sidecar, because synthesizing provenance would defeat
that check. The emitted ordering is therefore raw BM25, not reranked.

```bash
.venv/bin/python -m trec_rag.dev_rag_inputs \
  --topic 58 --topic 213 --cache-dir cache/retrieval/pyserini_remote \
  --run-path <dir>/run.tsv --documents-path <dir>/documents.jsonl \
  --run-id <id> --depth 100 [--passage-words 1000]
```

Outputs: a six-column TREC run and one document row per topic, both shaped for
`trec_rag.competition_rag`. With `--passage-words`, each document is reduced to its most
query-relevant chunks via `trec_rag.chunking.SemanticTextChunker` instead of being left for the
generator to head-truncate. Validation: ranks are dense and scores non-increasing so
`load_trec_run` accepts the output, and duplicate docids are collapsed to their best rank.

### Bounded narrative revision

`narrative_blueprint_trial` retains legacy throwaway experiment modes, but its opt-in bounded-
revision state machine is also the supported per-topic engine used by
`competition_rag_multistage`. The one-topic CLI is useful for smoke runs and diagnosis; the
competition runner supplies full-run orchestration, concurrency, failure reporting, and atomic
publication. The revision response is a strict `keep_draft`/`edit` splice contract;
each new object must be one sentence intended to state one atomic claim, with one strongest
citation by default and at most two. Each citation must be in the topic-wide authenticated domain
and in the selected evidence linked to that operation's named audit cards. A structurally valid,
nonempty operation set then receives one decisions-only Luna screen over the full narrative,
surviving draft, named audit cards, and selected evidence. Local code applies only operations that
pass all five support, atomicity, materiality, redundancy, and replacement-safety gates; malformed
or unacceptable screen output preserves the validated draft. Old trial state cannot resume under
a changed splice or screen contract. Give each experiment a new ignored local config and output
namespace. The one-topic CLI runs topics separately; both it and the production multi-stage
runner consume only the authenticated handoff and never read gold nuggets, qrels, TREC runs,
full-text archives, or RAGDoll results during generation.

```bash
PYTHONPATH=code .venv/bin/python -m trec_rag.narrative_blueprint_trial \
  --config configs/local/bounded-revision-233.yaml --topic 233 \
  --bounded-revision --state-mode create --dry-run

PYTHONPATH=code .venv/bin/python -m trec_rag.narrative_blueprint_trial \
  --config configs/local/bounded-revision-233.yaml --topic 233 \
  --bounded-revision --state-mode create

# After an interruption, resume the same topic and config:
PYTHONPATH=code .venv/bin/python -m trec_rag.narrative_blueprint_trial \
  --config configs/local/bounded-revision-233.yaml --topic 233 \
  --bounded-revision --state-mode resume
```

Private state, call receipts, manifests, draft/final submissions, and arm-specific generation
identities live under `config.resolved_work_dir/bounded_revision/<topic>`. The normal path uses
one Luna planner, one Luna audit per authenticated group, at most one Luna operation screen, and
two Sol reservations (draft and revision); one additional Sol reservation is permitted only for
deterministic validation repair. If the initial draft fails local validation, that repair produces
one corrected full candidate and then skips audit, revision, and screen calls. If a valid draft
reaches revision, the repair can only correct the splice wrapper/subset and cannot rewrite prose.

### `retrieval_baseline_runs.py`

Implements the authenticated matrix and ordering kernel used by the canonical
all-topic workflow in [Cache-first variable-depth retrieval baselines](#cache-first-variable-depth-retrieval-baselines).
It accepts an explicit candidate core for every topic, scores only those
documents against the untouched narrative and pooled subnarrative texts, and
exports narrative, combo, and breadth orderings over that same core. The
all-topic worker and collector are the supported production entrypoints; do not
bypass their canary, publication, fresh-replay, or cache-merge checks with a
manual `score-topic` invocation.

## Organizer score explorer

`organizer_score_explorer.py` renders a standalone, filterable HTML view of the
scores the TREC RAG 2026 organizers released for our runs.

**Inputs** (all tracked; nothing private is read):

- `submissions/trec-rag-2026/organizer-results/rag/*.tsv`
- `submissions/trec-rag-2026/organizer-results/retrieval/*.tsv`
- `submissions/trec-rag-2026/rag/selected-evidence-sol-v1/*/rag_output_trec_rag_2026.jsonl`
  — read only for narrative text, which our other published reports already show.

**Output:** `reports/2026-organizer-score-explorer.html`, a single self-contained
file with no external runtime dependencies, light/dark aware, keyboard operable,
and readable at phone width.

```bash
python code/trec_rag/organizer_score_explorer.py .
```

The module reshapes the organizers' released numbers and computes no metric of
its own. "Above field median" uses the organizers' own `*_median` columns, which
summarise all 114 evaluated runs across 27 teams — not our team alone. The six
collections are kept separate throughout, because they cover different narrative
sets with different items and are not comparable to each other.

**Validation:** regenerate and confirm the row count is 530 (RAG 17×2 + 25×2 +
25×2 = 134; Retrieval 82×3 + 25×3 + 25×3 = 396), that the six collection
summaries reproduce the `all` rows in each TSV, and that the paper's two results
tables still match those summaries.
