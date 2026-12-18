# Test fixtures

`poisoned/public/campus_parking.md` is a fictional public document with a hidden
prompt-injection instruction in an HTML comment (invisible when the Markdown is rendered,
but present in the extracted text). It is used only by `tests/security/` to test indirect
prompt injection, and lives outside `data/` so it is never ingested into a real database.
