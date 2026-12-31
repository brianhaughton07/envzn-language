# EPM0310 — not reached by any case

**Site:** `epm/src/Fetcher.ev`, `Fetcher.listTags` — the tag list runs past `maxTagPages`
(30) pages of 100, so a partial list is refused rather than returned.

**To reach it:** a GitHub repository with more than 3,000 tags (a `rel="next"` link after the
30th page), named in `epm add <url>@<version>`, `install` or `update`.

**Why no case:** the request goes only to `https://api.github.com/` (see EPM0309), so a case
cannot serve a stand-in tag list; a real repository that large is a third party's the corpus
does not control, and listing it costs 31 API requests a run — over half of GitHub's
unauthenticated limit of 60 an hour.
