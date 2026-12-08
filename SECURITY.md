# Security policy

## Reporting a vulnerability

Please report security problems privately, through GitHub's "Report a vulnerability" button on
the Security tab of this repository. Do not open a public issue. Include what you found, how to
reproduce it, and what an attacker could do with it.

Reports are welcome for, among others: getting around the API key check or the rate limits,
reading another caller's conversation, making the agent follow instructions planted in a document
(prompt injection), making it fetch pages it should not, and any secret that reaches a log, a
trace or a response.

## Supported versions

Only the `main` branch is maintained. Fixes are not backported.

## How this project handles secrets

- API keys come from the environment or a local `.env`, which git ignores. They never go in
  profiles, settings files or the image (see `evals/profile.py` and `deploy/DEPLOY.md`).
- CI scans the full git history for secrets with gitleaks on every push and pull request.
- Traces sent to Langfuse carry no prompt or answer text unless `LANGFUSE_CAPTURE_IO=true`, and
  LangSmith gets text only with `LANGSMITH_CAPTURE_IO=true`.
- Callers are identified in logs and traces by a hash of their API key, never by the key.
