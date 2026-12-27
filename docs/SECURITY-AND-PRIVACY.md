# Security and privacy

## Access

No accounts. Upload creates a random session id and a random token; the server stores only the token's SHA-256 and
compares in constant time. Ids of sessions, models and jobs are checked against the session on every request. Anyone who
has a browser's stored token has that session.

## What is stored

The uploaded file (compressed), the recipe and the last metrics, for 7 days unless extended (at most 7 more from the
moment of extending). "Clear" deletes them and drops cached tables and models. Predicted files are processed in memory
and not stored. Fitted models are never written to disk or the database, and no serialised model can be uploaded.

Logs record method, path, status, duration and session id, not file contents. Do not treat log retention at the host
as covered by "clear".

## The assistant

Optional; needs `GROQ_API_KEY`. A question sends Groq: the question, the page name, row and column counts, column names
and types with missing and distinct counts, mean, standard deviation and skew of number columns (not for names that look
personal, nor with 10 or fewer values), the class split, recipe step descriptions, metrics and prediction counts. It
does not send cell values, rows, the file, categories or fill values. Column names that look like data are withheld.
The Assistant screen shows this summary before anything is asked. Column names and questions are passed as data, with
instructions not to obey them; a language model can still be wrong or be steered, so answers are labelled as such and
change nothing in the app.

What Groq does with a request is governed by Groq's terms; this project has not verified their retention. Do not use the
assistant with confidential data. A column name or your question can itself contain something sensitive.

## Input and output

File, body, row, column, cell and feature limits; rate limits; request timeout; strict recipe schemas; exported CSV is
protected against spreadsheet formulas; errors do not include stack traces or connection strings.

## Findings in the earlier code and what was done

| Finding | Action |
| --- | --- |
| History endpoint listed jobs without any credential | route removed |
| A session id alone read a session | token required |
| "Clear" left uploaded rows and results behind | deletes all records of the session |
| Raw sample rows sent to the assistant provider | aggregates only |
| Unbounded in-memory data | bounded caches and limits |
| CSV export could carry formulas | neutralised |
| App did not start without the anime API key | key is optional |

## Secrets

`scripts/scan_secrets.py` searches tracked and new files and the git history and prints locations, never values. Its
matches in this repository are a placeholder value in a test. A pattern scan can miss secrets.

## Dependencies

Checked on 27 December 2026. `npm audit`: no vulnerabilities. `pip-audit` on the production requirements reported two
advisories with no fixed version listed: `lightgbm` 4.7.0 (CVE-2026-92786) and `pillow` 13.0.0 (CVE-2026-137940, used
through the PDF library). Check them again before and after deploying.

## Owner actions

- Records written by earlier versions remain in the production database (including the `ml_jobs` collection) until
  deleted. Only the owner should decide and do that.
- Confirm `.env` files have never been shared, and that hosting secrets are current.
- Confirm the sample datasets may be redistributed; the repository does not record their source or licence.
