# EPM0309 — not reached by any case

**Site:** `epm/src/Fetcher.ev`, `Fetcher.listTags` — two places: a tags page whose body is not
valid UTF-8, and one `appendTags` cannot parse as JSON (`JsonRead.parseText` fails).

**To reach it:** GitHub's tags API must answer HTTP 200 with a body that is not JSON (or not
UTF-8). Any other status is EPM0305; no answer is EPM0315.

**Why no case:** the request goes only to GitHub — `listTags` builds
`https://api.github.com/repos/<user>/<repo>/tags?per_page=100` itself, and `nextPageUrl`
follows only a `Link` target on `https://api.github.com/` — so a case cannot point epm at a
stand-in server, and GitHub answers that endpoint with a JSON array.
