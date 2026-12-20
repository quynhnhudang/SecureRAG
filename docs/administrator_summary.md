# Campus Policy Assistant: one-page summary for college leadership

*A demonstration project. Every document and record in it is fictional.*

## What it does

Staff and students type a question in plain English, such as "When is the last day to
withdraw this fall?" or "How much sick leave do I earn?". The assistant answers from the
college's own policy documents and shows the exact sentence it relied on, so anyone can
check the answer against the source.

Each person only gets answers from documents their role is allowed to see. A student gets
answers from public documents only. A staff member also gets answers from the staff HR
policy. Registrar staff also get answers from registrar procedures. That check happens
before the AI sees any text, so the AI never receives a document the person isn't
allowed to read.

Simple lookups, such as a calendar date or a fee amount, are answered straight from the
official table without involving the AI at all. This is faster, costs nothing, and can't
be misworded.

The assistant can also draft an email to a campus office, but it cannot send anything. A
staff member other than the person who asked must review and approve each draft.

## What it can't do

* **It only knows what is in its documents.** If the answer isn't there, it says so
  instead of guessing. It can't look up an individual student's records, grades or balance.
* **It is not the official record.** Quoted sentences are checked to be real, but a reader
  should still confirm important decisions with the responsible office.
* **It doesn't do judgment calls.** It can tell you the grade appeal deadline. It can't
  tell you whether an appeal will succeed.
* **It doesn't certify compliance.** It includes controls that support privacy goals
  (role-based access, audit records, hiding numbers that look like Social Security
  numbers), but it has not been reviewed for FERPA or any other regulation.

## What could go wrong, and what limits the damage

| Risk | What could happen | What limits it |
|---|---|---|
| Wrong answer | The AI misreads a policy or leaves out a condition | Every answer shows its source quote; in testing, the local AI added up a cost wrongly while quoting the right sources, and sometimes gave up on questions that combined two policies. The cloud AI got all of the test questions it was allowed to see right (see the evaluation report) |
| Access mistake | A document is labelled with the wrong audience when it is added | Access follows the label exactly, so labels must be reviewed when documents are added |
| Manipulated document | A document contains hidden text telling the AI to misbehave | Suspicious documents are set aside automatically; the AI can still only see documents the person may read |
| Sensitive numbers | An answer includes a Social Security-like number | Such numbers are hidden in every answer; pattern matching can miss unusual formats |
| Data leaving campus | Using a commercial cloud AI sends question text to that company | When a cloud AI is used, registrar and financial aid documents are never sent to it; a local AI keeps everything on campus hardware |
| Misuse or overload | Someone floods the system with questions | Each user is limited to 10 questions a minute; every question is logged |

## Accountability

Every question is recorded: who asked, their role, which documents were consulted, which
AI produced the answer, and whether anything was hidden or refused. These records can't be
edited through the application. An administrator can view daily usage and refusal counts.

## Before real use, the college would still need

Single sign-on with campus accounts, a proper secrets vault, network isolation, monitoring
and alerts, a process for labelling and reviewing documents before they are added, and a
privacy review by the college's compliance office.
