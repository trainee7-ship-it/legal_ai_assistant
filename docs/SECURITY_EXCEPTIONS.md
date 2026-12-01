# Security exceptions register

Time-bounded, owner-accepted exceptions to the "no Critical/High finding" gate.
CI blocks Critical/High findings **that have an available fix**
(`trivy --ignore-unfixed`); findings with no upstream fix are tracked here.

## EX-1 -- Debian OS packages without an upstream fix (image `python:3.12-slim`)

* Scanner: Trivy 0.75; re-scanned 2026-10-07 after `apt-get upgrade`, a runtime
  rebuild from the pinned base digest, and removal of ClamAV from the image.
* Result: **88 findings (1 Critical, 87 High), 0 with an available fix** (was 118;
  the 30 ClamAV findings are gone because virus scanning now runs in the
  `clamav` sidecar). Python dependencies: 0 (`pip-audit` on `uv.lock`).
* Critical: `CVE-2026-6653`, libxml2 use-after-free (denial of service on crafted
  XML). Remaining High findings cluster in libxml2, Tesseract, util-linux, curl
  libraries and libexpat.
* Why it cannot be removed: `apt-get -s purge libxml2` also removes Tesseract
  (OCR) and gdk-pixbuf/shared-mime-info (WeasyPrint PDF export). Both are core
  features. No alternative base was adopted: the findings are Debian packages and
  a different distro would need a full re-validation of OCR/PDF output.
* Exposure: libxml2 is reached only through Tesseract (image -> text; hOCR/ALTO
  output, not user-supplied XML parsing) and gdk-pixbuf/shared-mime-info (the
  system MIME database). The app does not feed user XML to these libraries;
  uploaded `.docx/.odt` are parsed by Python libraries with their own wheels.
  Impact is availability only (crash of one worker), not code execution.
* Mitigations: upload size/type/content-signature checks and a clamd scan before
  any parsing; non-root user, `cap_drop: ALL`, `no-new-privileges`; API bound to
  loopback behind a proxy; per-IP rate limiting.
* Monitoring: `.github/workflows/image-rescan.yml` rebuilds without cache and
  rescans every Monday. It fails on any Critical/High **with** a fix, so the
  moment Debian ships one this exception shrinks automatically. Workflow actions
  and scanner images are pinned to immutable commit SHAs/digests.
* Owner: **unassigned -- a named person must accept this before go-live**
  (`<security owner>`). Deadline: **2026-11-06**. If unfixed Critical findings
  remain then, move OCR into a separate worker image so the API image no longer
  carries Tesseract/libxml2.

**Hard-blocker note:** the release rubric treats an unresolved Critical/High as a
blocker. This exception is documented, bounded and monitored, but is not
"resolved" until the owner signs it.

## EX-2 — Secret scan allow-list (`.gitleaks.toml`)

72 default-ruleset hits triaged 2026-10-06, all false positives
(`document_key` identifier fields; one synthetic redaction fixture; old QA log
dumps with model/URL strings). No value from the live `.env` appears in tracked
history. Re-triage if the allow-list grows.
