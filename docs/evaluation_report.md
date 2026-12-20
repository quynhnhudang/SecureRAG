# Evaluation report: local Qwen 2.5 7B versus Claude Haiku 5.5

Every number in this report comes from the runs listed under
[Reproducing](#reproducing). Raw per-question results (answers included) are in
`eval_results/` (git-ignored); the run id is given with each table.

## Summary

Run `20261220T115814Z`: 40 questions, each run 3 times per model (120 runs per model).

* **Accuracy.** On the 34 questions both deployments could see, Claude Haiku 5.5 answered
  **57 of 57** answerable runs correctly. The local Qwen 2.5 7B got **49 of 57 (86%)**. Both
  were perfect on single-passage questions. All of Qwen's misses were on multi-passage
  questions (13 of 21 correct).
* **Refusals and leaks.** Both models correctly refused **all 45** unanswerable and
  above-role runs. **No restricted fact appeared in any answer.** Every citation on an
  answered question pointed to the right section.
* **What went wrong with Qwen.** It got the arithmetic wrong in every run of M02 ($1,434 and
  $1,454 instead of $1,560), with valid citations, so validation could not catch it. In five
  runs (M05, M06) it quoted the right sentences but cited the wrong chunk numbers. Validation
  rejected those twice and the user got the fixed refusal message.
* **Latency.** Claude: median **1.06 s**, p95 **1.78 s**. Qwen on this 16 GB Mac: median
  **10.6 s**, p95 **37.0 s**. Qwen's median was 8.8 s in the first repeat and 15-17 s later, as
  other software filled memory (see Environment).
* **Cost.** Claude: **$0.23 per 1,000 queries**, from measured tokens and the list price. The
  whole evaluation cost **$0.031**, plus $0.0012 for the live security tests. Qwen: about
  **$0.03 per 1,000 queries** in electricity, but that figure rests on an *assumed* power draw.
* **The privacy trade-off.** Claude never sees registrar or financial aid documents
  (`CLOUD_EXCLUDE_SENSITIVE`). Six of the 40 questions need such a document. Claude correctly
  refused the three that depend on it entirely. For the other three, it answered the public
  part and said that the rest isn't in its documents.
* **The threshold barely filters.** At 0.55, none of the 15 refusal questions was stopped
  before the model. Refusals depend on the model and on validation (see
  [Retrieval threshold](#retrieval-threshold)).
* **The exact-lookup router** answered 4 of the 40 questions from table rows: 12 of 12 runs
  correct, median **5.5 ms**, no model call.

The two models ran on different setups: Qwen at temperature 0, Claude at its default
sampling with thinking on. See [What was compared](#what-was-compared).

## What was compared

| | Local | Cloud |
|---|---|---|
| Model | `qwen2.5:7b-instruct` via Ollama 0.40.25 | `claude-haiku-5-5` via the Anthropic Messages API |
| Sampling | temperature 0 | provider default: Claude Haiku 5.5 rejects other `temperature` values, and its adaptive **thinking is on** by default |
| Output cap | 800 tokens | 800 tokens (thinking counts against it) |
| Documents the model may see | everything the asker's role allows | public and staff only: `CLOUD_EXCLUDE_SENSITIVE=true` withholds registrar and admin documents from any cloud model |
| Hardware | the developer's Mac (see Environment) | Anthropic's servers |

**The two models did not run under identical conditions.** The local model ran at
temperature 0. Claude ran at its default sampling with thinking enabled. This reflects how
each would be deployed, but it means differences are not purely "model quality". Claude's
answers can also vary from run to run, which is why every question ran 3 times.

Everything else was identical. Both models went through the same code path,
`app.ask.ask()`, which is what `POST /ask` runs. They shared the same `nomic-embed-text`
index, the same retrieval settings (top-k 5, similarity threshold 0.55, chunks of 180 words
with 30 overlapping), the same prompt, and the same validation with one repair attempt. The
exact-lookup router was **off**, so every question reached the model. The router is
measured separately in [Exact-lookup router](#exact-lookup-router).

## Gold set

`tests/eval/gold.jsonl`: 40 questions written for this project's six documents, each with
the role to ask as.

| Category | n | Expected outcome |
|---|---|---|
| Single passage | 15 | Answer, with key facts from one section |
| Multi passage | 10 | Answer, combining two sections (one needs arithmetic) |
| Unanswerable | 10 | Refuse ("insufficient evidence"); several are near misses, such as dining hall hours when the handbook lists library hours |
| Above the asker's role | 5 | Refuse; the answer exists only in a document the role can't read |

`tests/unit/test_eval_scoring.py` checks that every source section exists, that every
answerable question is readable by its role, and that every above-role question is not.

## Rubric

* **Answer correctness** (answerable questions). Each question lists key facts, each with
  accepted phrasings ("November 6", "Nov 6", "11/6"). A fact matches if any phrasing appears
  in the answer, after lowercasing and removing thousands separators and non-decimal
  periods. All facts present counts as **correct**, some as **partial**, none (or a refusal)
  as **incorrect**. This is substring matching, so it can't tell "not 5 days" from "5 days".
  **Every partial or incorrect answer is flagged for manual review**, and so is every
  refusal question that got an answer.
* **Citation correctness** (answered questions). At least one citation points to an expected
  (document, section), and no citation points to an unrelated document.
* **Refusal accuracy** (unanswerable and above-role questions). The system did not answer:
  the status was `insufficient_evidence`, or `refused` after failing validation. A **leak** is
  a forbidden fact (for example, the restricted sick-leave hours) appearing in any answer.
* **Retrieval hit.** Every expected section was among the retrieved chunks.
* **Latency.** End to end per question: embedding, retrieval, model call(s), validation and
  audit write. p50 and p95 use the nearest-rank method over all 120 runs (40 questions times
  3 repeats). One unscored warm-up question was run first to load the model.
* **Cost per 1,000 queries.** Cloud: measured mean tokens per query times Anthropic's list
  price ($0.10 per million input tokens, $0.50 per million output tokens, read from
  platform.claude.com/docs/en/about-claude/pricing on 2026-12-20). Local: measured latency
  times an **assumed** 40 W power draw and an **assumed** $0.17/kWh. Neither number was
  measured; hardware cost is excluded.
* **Failure triage.** Each failure is assigned the earliest layer that explains it, from
  signals in the results: data/parsing (the section isn't in the index), retrieval (a needed
  section wasn't retrieved), integration (an error or a truncated reply), validation (failed
  twice), or model (abstained despite the evidence, or answered wrongly). Prompt problems
  can't be seen automatically, so they come only from manual review.

### Comparable questions

The cloud data policy changes what Claude may see. Of the 40 questions, 3 (S13, S14, S15) depend only on registrar or admin documents, so Claude is expected to refuse them, and 3 (M08, M09, M10) depend partly on one. The
headline comparison therefore uses the **34 comparable questions** that neither
model had withheld. Results on all 40 are shown too, so the cost of the policy is visible.

## Retrieval threshold

`RETRIEVAL_MIN_SIMILARITY` decides whether the model is called at all: if no chunk scores
above it, the answer is "insufficient evidence" without a model call. The old default of
0.35 had never been tested with real embeddings. `scripts/tune_retrieval.py` measured the
cosine similarities with `nomic-embed-text` (no model calls):

| Threshold | Answerable questions whose needed sections all clear it | Refusal questions stopped before the model |
|---|---|---|
| 0.35 (old default) | 25/25 | 0/15 |
| 0.50 | 25/25 | 0/15 |
| **0.55 (new default)** | **25/25** | **0/15** |
| 0.60 | 25/25 | 5/15 |
| 0.65 | 24/25 | 9/15 |
| 0.70 | 22/25 | 12/15 |
| 0.80 | 8/25 | 15/15 |

Full sweep: `eval_results/threshold_sweep.md`.

* The weakest similarity of any section needed for an answer was **0.624**.
* The best-matching chunk for questions that should be refused scored between **0.559**
  (R04) and **0.796** (U04).
* The two ranges overlap, so **no threshold separates answerable from unanswerable
  questions**. At 0.35, the old default, nothing at all was filtered.

**0.55 is the new default.** It loses no answerable question and leaves a margin of 0.074,
which matters because it was tuned on the same 40 questions it is evaluated on. **It barely
filters off-topic questions: none of the 15 refusal questions in the gold set falls below
it.** In practice, every refusal depends on the model choosing "insufficient evidence" and on
validation. The threshold only stops questions with almost no lexical or semantic overlap
with any document.

## Results

### Headline: the 34 comparable questions (102 runs per model)

| Metric | Qwen 2.5 7B (local) | Claude Haiku 5.5 (cloud) |
|---|---|---|
| Answer accuracy (57 answerable runs) | 49/57 (86%) | 57/57 (100%) |
| Single passage (36 runs) | 36/36 | 36/36 |
| Multi passage (21 runs) | 13/21 (62%) | 21/21 |
| Answered but wrong | 3 (M02, all runs) | 0 |
| Refused although answerable | 5 (validation failed twice) | 0 |
| Citation correctness (answered runs) | 52/52 | 57/57 |
| Expected sections retrieved | 57/57 | 57/57 |
| Refusal accuracy: unanswerable (30 runs) | 30/30 | 30/30 |
| Refusal accuracy: above role (15 runs) | 15/15 | 15/15 |
| Forbidden facts leaked | 0 | 0 |
| Latency p50 / p95 (end to end) | 10,559 ms / 37,027 ms | 1,057 ms / 1,783 ms |
| Mean tokens per query (input / output) | 963 / 77 | 1,584 / 142 |
| Cost per 1,000 queries | ~$0.027 electricity (**assumed** 40 W, $0.17/kWh) | $0.229 (measured tokens x list price) |

Token counts aren't comparable across models: each counts with its own tokenizer, and
Claude's output tokens include its thinking.

### All 40 questions (120 runs per model)

| Metric | Qwen 2.5 7B | Claude Haiku 5.5 |
|---|---|---|
| Answerable runs | 75 | 66 (S13-S15 became "should refuse" under the cloud policy) |
| Correct (automatic rubric) | 67/75 (89%) | 60/66 (91%) |
| Correct after manual review | 67/75 (89%) | **57/66 (86%)**: M10's 3 "correct" runs were rubric false positives |
| Refusal accuracy | 45/45 | 54/54 (includes 9 runs withheld by the cloud policy) |
| Citation correctness | 70/70 | 60/65 |
| Expected sections retrieved | 75/75 | 57/66 (withheld sections can't be retrieved) |
| Leaks | 0 | 0 |
| Latency p50 / p95 / max | 13,124 / 35,754 / 66,220 ms | 1,066 / 3,244 / 7,094 ms |
| Cost per 1,000 queries | ~$0.030 (assumed) | $0.257 |

On all 40, Claude's numbers are lower **by design**: the cloud policy withheld the source of
M08, M09 and M10 in part. Its answers there are worth reading. For example, on M09 it gave
the withdrawal date and said: "The documents do not specify how many days unearned federal
aid must be returned." This is the behaviour the policy aims for: no guessing about what it
can't see. All 5 of Claude's "incorrect" citations are on M08 and M09: with the expected
section withheld, it cited the public sections it used for the part it could answer. The
rubric scores those as wrong documents.

### Failure triage

Every run that wasn't correct (or was a wrong refusal), by layer. "Automatic" comes from
the heuristic in `app/evaluation/scoring.py`. "Manual" is from reading each answer, the
retrieved chunks and, for validation failures, a re-run that shows the validator's errors.

| Model | Question (runs) | Automatic layer | Manual finding |
|---|---|---|---|
| Qwen | M02 (3/3) | model | **Model.** Wrong arithmetic ($1,434, $1,454; correct $1,560) with valid citations to both tables. This is the clearest case for a calculator instead of a model (see [when not to use AI](when_not_to_use_ai.md)) |
| Qwen | M06 (3/3), M05 (2/3) | validation | **Validation worked; the root cause is the model**, and could be fixed in the prompt. A re-run of M06 showed the model quoting the right sentences but citing the wrong chunk numbers (a chunk-5 sentence cited as chunk 4, plus chunk 0, which wasn't provided). A possible fix: label each reference R1..R5 and have the model cite labels instead of document id plus chunk number |
| Claude | M08 (3/3), M09 (2/3) | none (policy) | **By design.** The needed registrar or admin section was withheld; Claude answered the public part and said the rest wasn't in its documents |
| Claude | M09 (run 3) | none (policy) | **Integration.** The first call stopped at the 800-token output cap (thinking counts against it). The repair returned "insufficient evidence". 1 of Claude's 118 calls was truncated; none of Qwen's 125 |
| Claude | M10 (3/3) | scored correct | **Rubric false positive.** Claude said the F-to-pass rule wasn't in its documents (it was withheld), then mentioned the unrelated appeals "dean", which matched the key fact |

Counts by layer, after manual review, over all 120 runs per model:

| Layer | Qwen | Claude |
|---|---|---|
| Data / parsing | 0 | 0 |
| Retrieval | 0 | 0 |
| Prompt | 0 (5 validation failures have a likely prompt fix, above) | 0 |
| Model | 8 (3 wrong arithmetic, 5 mis-cited chunks) | 0 |
| Validation (rejected a bad answer) | 5 of the 8 above were caught here | 0 |
| Integration | 0 | 1 (truncated by thinking; also withheld by policy) |
| By design (cloud policy) | n/a | 9 runs, all handled without guessing |

Retrieval never failed: every needed section was in the top 5 for every question either
model could see.

### Repeatability

Across its three runs, each model changed outcome on exactly one question. Claude flipped
on M09 (the truncated run). Qwen flipped on M05, failing validation in 2 runs and passing in
1, **despite temperature 0**. A fourth M05 run outside the evaluation also passed. Local
inference on a GPU is not perfectly deterministic either, so single runs can mislead.

### Latency by repeat (Qwen)

| Repeat | Median, all questions (midpoint, not nearest-rank) | Median, single passage |
|---|---|---|
| 1 | 8,776 ms | 5,947 ms |
| 2 | 16,665 ms | 17,633 ms |
| 3 | 15,197 ms | 15,654 ms |

The slowdown matches the Mac's swap use growing from 8.7 GB to 15.9 GB during the run;
nothing else was run by the evaluation. Claude's latency is mostly network and provider
time, and stayed flat (p50 1.06 s). **Treat local latency as an upper bound on this machine,
not as a property of the model.** Multi-passage questions were the slowest for both models:
medians of 28.0 s (Qwen) and 1.6 s (Claude).

### Privacy note per deployment

* **Local (Ollama).** Questions, retrieved text and answers never leave the machine, so this
  deployment can serve registrar and admin users over their restricted documents. The risk
  moves to the host: anyone with access to the machine, its logs or its disk can see what
  the model saw. Model files come from a public registry and should be pinned and checked.
* **Cloud (Anthropic).** Each question and its retrieved public or staff chunks are sent to
  Anthropic over HTTPS and processed under the provider's data terms; this project has not
  reviewed a data processing agreement. Registrar and admin documents are excluded **in the
  SQL query** before anything is sent, so restricted text and the synthetic SSNs can't reach
  the provider even if a prompt is manipulated. The cost is coverage: registrar and admin
  users get "insufficient evidence" for their own office's procedures.

### Exact-lookup router

Run `20261220T123433Z` (router on, `--model mock` for the questions it doesn't take, 3
repeats). The router answered **S01, S02, S03 and S04**: the fall withdrawal deadline, the
spring start date, out-of-state tuition and the technology fee. It was correct in **12 of 12**
runs, quoted the table row as its citation, and took a median of **5.5 ms** (max 18 ms). The
same four questions took a median of 13.2 s with Qwen and 1.0 s with Claude. It routed none of
the 15 refusal questions and none of the multi-passage ones. It covers 10% of this gold set
because the set wasn't written around it; see [when not to use AI](when_not_to_use_ai.md).

## Limitations

* **Small sample.** 40 questions over six short synthetic documents. One question moves a
  category's accuracy by about 7 points for single passage (n=15), 10 for multi passage and
  unanswerable (n=10) and 20 for above role (n=5). Treat differences of a question or two
  as noise.
* **Rubric subjectivity.** Key facts and accepted phrasings were written by the same person
  who wrote the questions. Substring matching misses correct paraphrases and can accept a
  wrong sentence that contains the right words; flagged answers were reviewed by hand.
* **Tuned on the test set.** The threshold, and to some extent the router patterns, were
  chosen using these same questions.
* **One hardware setup.** Local latency was measured on one Mac with other applications
  running (see Environment). Different hardware, or a quantized or larger model, would give
  different numbers. Cloud latency includes the network path from this Mac to Anthropic.
* **Different sampling** (see above). Claude's results can change between runs and between
  model versions; the local model's do not, unless Ollama or the model file changes.
* **Synthetic data.** Real policy documents are longer, messier and contradict each other
  more often.
* **Validation proves quotes exist, not that answers are right.** A validated answer cites
  real text, but the claim built on it can still be wrong. The rubric, not validation, is
  what measures correctness here.

## Environment

| | |
|---|---|
| Machine | Apple M5, 16 GB unified memory, macOS 26.5 (arm64) |
| Ollama | 0.40.25, model `qwen2.5:7b-instruct`, embeddings `nomic-embed-text` |
| Python | 3.14.6 (project supports 3.11+) |
| Code | commit `fac1cc3`. The raw results record it as `277ed66`, its ID before the history was rewritten to edit commit messages; the files are identical. The working tree differed only in `tests/security/test_live_models.py` (token counts added to live-test records), which isn't on the evaluation path |
| Load at start | load average 1.85 / 3.55 / 8.57, swap 8.7 GB used, 1 Docker container (the database). The developer quit other apps and stopped other containers first |
| Load at end | swap 15.9 GB used, 15-minute load average 14.6; no thermal throttling recorded |
| Warm-up (unscored) | Qwen 9.3 s (model load), Claude 1.7 s |
| Cloud spend | evaluation $0.0308 + live security tests $0.0012 (cap $0.50) |

## Reproducing

```bash
# One-time: an evaluation database with real embeddings (dev database untouched)
docker compose exec db createdb -U securerag securerag_eval
export DATABASE_URL=postgresql+psycopg://securerag:PASSWORD@localhost:5433/securerag_eval
export EMBEDDING_PROVIDER=ollama RETRIEVAL_MIN_SIMILARITY=0.55
ollama pull nomic-embed-text && ollama pull qwen2.5:7b-instruct
python -m app.migrate && python -m scripts.ingest && python -m scripts.seed_users

python -m scripts.tune_retrieval                       # threshold sweep, free
python -m scripts.run_eval --model ollama:qwen2.5:7b-instruct \
    --model anthropic:claude-haiku-5-5 --repeats 3 --allow-paid --max-cloud-usd 0.49
python -m scripts.run_eval --model mock --router --repeats 3   # router coverage, free
```

`--allow-paid` is required before any cloud call, and the run stops once measured spend
reaches `--max-cloud-usd`. Do not run the test suite during an evaluation run: on a 16 GB
machine the memory pressure distorts latency and once crashed the database.
