# When not to use AI

RAG with a language model is the right tool when a question needs reading and combining
prose: "Can parental leave be combined with sick leave, and how fast are requests
approved?". For many campus questions it is the wrong tool: slower, costlier, less
repeatable and harder to audit than a plain lookup, a database query or a report. This
page lists concrete cases from this project's documents and what to use instead.

## Cases where something simpler wins

| # | Example question | Better tool | Why RAG is worse here | In this project |
|---|---|---|---|---|
| 1 | "What is the last day to withdraw with a W in fall 2026?" | **Table lookup** on the academic calendar | One authoritative row holds the answer. A model adds seconds of latency and a chance to paraphrase a date wrongly; a lookup returns the row verbatim | **Built:** exact-lookup router (`app/router.py`) |
| 2 | "How much is the technology fee?" / "What is out-of-state tuition per credit hour?" | **Table lookup** on the fee schedule | Same as above: an amount must be exact, and the table is the source of truth | **Built:** exact-lookup router |
| 3 | "What would an in-district student pay for 12 credit hours, including the technology fee?" | **A calculator** (code or SQL: `credits * (tuition + tech_fee)`) | Arithmetic is deterministic; language models are unreliable at it, and a validated citation proves only that the inputs exist, not that the sum is right | Not built. Gold question M02 measures it: Qwen 2.5 7B gave $1,434 or $1,454 instead of $1,560 in all 3 runs, with valid citations; Claude Haiku 5.5 got it right 3 of 3 |
| 4 | "What is the GPA and hold status of student NCC9484152?" | **A student information system query** with row-level authorization (a student sees only their own record) | Access must be decided per record, not per document. A student table split into chunks can be partly retrieved, and the role filter here only works at document level | Not built, by design: the snapshot table is synthetic and admin/registrar-only |
| 5 | "How many students have an unpaid-balance hold?" | **SQL aggregate** (`SELECT count(*) ... WHERE hold = 'Unpaid balance'`) | Retrieval returns the top 5 chunks, not every row, so a model can only count what it was shown, and will confidently report that partial count | Not built |
| 6 | "How many questions were refused last week, and why?" | **A report** over the audit log | The data is already structured; a SQL view is exact and free | **Built:** `GET /audit/summary` (admin) |
| 7 | "Which form do I use to change my residency classification?" | **Keyword search** for the form name | The answer is an exact title ("Residency Reclassification Request"); keyword search finds it and links the document, with no generation step | Not built; vector search plus the model handles it today, at higher cost |
| 8 | "Show me every spring 2027 deadline." | **Render the calendar table** | The user wants the whole table, not a summary that might drop a row | Not built |

## The exact-lookup router

`app/router.py` handles cases 1 and 2. Before any embedding or model call, `/ask` checks
whether the question has one of a few narrow shapes:

* a calendar event (withdrawal deadline, classes begin, add/drop, final exams, commencement,
  breaks and holidays), with a term (fall, spring, summer) where the event repeats each term;
* a named fee (technology, student activity, lab, parking permit, late payment, returned
  payment, transcript) together with a cost word;
* tuition for a named residency (in-district, out-of-district/in-state, out-of-state).

It then looks for **exactly one** matching table row in chunks the caller may read: the same
access levels, including the cloud data policy, and the same quarantine rule as retrieval.
The answer quotes the row verbatim and cites its chunk. The response says
`"answered_by": "exact_lookup"`, and the audit row records `answer_route = 'exact_lookup'`
with zero model calls.

It deliberately refuses to guess. These all fall through to the normal RAG path:

* compound questions ("...and does a W affect my GPA?", "if I drop...", "what would...");
* ambiguous ones ("When is the last day to withdraw?" matches three terms);
* years the documents don't cover ("tuition in fall 2028");
* any question where two rows match, for example an old and a new fee schedule both ingested.

Tests: `tests/unit/test_router.py` (which questions are and aren't routed, using the real
documents) and `tests/integration/test_router_api.py` (no model call, audit record, access
levels and quarantine respected). Set `EXACT_LOOKUP_ROUTER=false` to turn it off.

## Measured effect

From the [evaluation report](evaluation_report.md) (run `20261220T123433Z`, router on,
3 repeats of the 40 gold questions):

| | Exact-lookup router | Claude Haiku 5.5 | Qwen 2.5 7B (local) |
|---|---|---|---|
| Gold questions it answers | 4 of 40 (S01-S04) | all | all |
| Correct on those 4 (12 runs) | 12/12 | 12/12 | 12/12 |
| Median latency on those 4 | **5.5 ms** (max 18 ms) | 1.0 s | 13.2 s |
| Model calls / tokens | 0 | ~1,700 in, ~110 out per question | ~1,000 in, ~75 out per question |

The models were not wrong on these questions. The router's gain is speed, cost, and an
answer that is the table row itself, so there is nothing to paraphrase wrongly. It routed
none of the 15 questions that should be refused.

Coverage is small (10%) because the gold set was written to test RAG, not the router. A
real help desk would see a much larger share of "what date / how much" questions, but this
project has no measured traffic to show that.

## Trade-offs

* **Coverage versus safety.** The patterns are narrow on purpose: a wrongly routed question
  gets an incomplete answer with no model to notice. Each new question shape needs patterns
  *and* tests.
* **Brittleness.** The router depends on table layouts. If a document's tables are
  restructured, routed answers stop matching and questions silently fall back to RAG.
  That fallback is safe but slower. The `answer_route` column makes the drop visible.
* **Structured data is better still.** Parsing markdown tables is a stand-in. In
  production, calendar dates and fees would come from the system that owns them (the
  student information system or the finance system) through an API, with the document
  as the human-readable copy.
