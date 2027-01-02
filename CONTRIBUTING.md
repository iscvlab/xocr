# Contributing to XOCR (`iscvlab/xocr`)

Thank you for contributing to **XOCR**. All contributions to `xocr` `v3.0.0+` are governed by our **Dual-Licensing Model** (`GNU AGPL-3.0-or-later` in [`LICENSE`](./LICENSE) or Commercial License in [`COMMERCIAL.md`](./COMMERCIAL.md)) and require acceptance of the **Individual & Corporate Contributor License Agreement (CLA)** below.

> **Prior Releases (`<= v2.4.0`)**: Releases and git tags up to and including `v2.4.0` remain irrevocably licensed under the **MIT License**.

---

## 1. Mandatory Individual & Corporate Contributor License Agreement (CLA)

By submitting a pull request, patch, issue attachment, or other contribution ("Contribution") to `iscvlab/xocr`, you ("You", either as an Individual or on behalf of a Legal Entity / Corporate Contributor) agree to the following legally binding terms:

1. **Definitions**:
   - **"Licensor / Maintainers"** means **ISCV | Isocurve Research Lab (`@iscvlab`)** and **Napat Phasundhiae (`@napattan`)**, together with their successors and assigns.
   - **"Contribution"** means any original work of authorship, including source code, tests, documentation, calibrated schemas, or modifications/additions to an existing work, that is intentionally submitted by You to the Licensor for inclusion in XOCR.
2. **Grant of Copyright License (Dual-Licensing Rights)**:
   - Subject to the terms of this CLA, You hereby grant to **ISCV | Isocurve Research Lab (`@iscvlab`)** and **Napat Phasundhiae (`@napattan`)**, and to recipients of software distributed by the Licensor, an **irrevocable, perpetual, worldwide, non-exclusive, no-charge, royalty-free, transferable, and sublicensable copyright license** to reproduce, prepare derivative works of, publicly display, publicly perform, sublicense, and distribute Your Contributions and such derivative works under:
     - **GNU Affero General Public License v3.0 or later (`AGPL-3.0-or-later`)**; **AND**
     - **Commercial Licenses** offered by ISCV | Isocurve Research Lab (`@iscvlab`) & Napat Phasundhiae (`@napattan`) (including proprietary distribution and commercial network/SaaS licensing without AGPL-3.0 copyleft obligations).
3. **Grant of Patent License**:
   - Subject to the terms of this CLA, You hereby grant to the Licensor and to recipients of software distributed by the Licensor an **irrevocable, perpetual, worldwide, non-exclusive, no-charge, royalty-free patent license** to make, have made, use, offer to sell, sell, import, and otherwise transfer the Work, where such license applies only to those patent claims licensable by You that are necessarily infringed by Your Contribution(s) alone or by combination of Your Contribution(s) with the Work.
4. **Representations & Corporate Authority**:
   - **Original Work**: You represent that each of Your Contributions is Your original creation and that You have full legal right and authority to grant the licenses above.
   - **Corporate / Employer Authorization**: If You are submitting on behalf of a company, university, or employer, or if Your employment agreement assigns intellectual property rights to Your employer, You represent that an authorized representative of that organization has approved this Corporate CLA grant and authorized You to submit the Contribution.
   - **Third-Party Materials**: Should Your Contribution include or depend on any third-party code or data, You must disclose its exact source and compatible open-source license (`Apache-2.0`, `MIT`, `BSD-3-Clause`, etc.; never introduce incompatible GPL-only or proprietary blobs without prior written approval).
5. **No Obligation & As-Is Warranty**:
   - You retain ownership of copyright in Your Contributions (subject to the non-exclusive grants above). Contributions are provided on an **"AS IS"** basis without warranties of any kind. The Licensor is under no obligation to accept or merge any Contribution.

### CLA Sign-Off in Pull Requests

Include the following confirmation line in your Pull Request description:

```text
I have read and agree to the XOCR Individual & Corporate Contributor License Agreement (CLA) in CONTRIBUTING.md, granting ISCV | Isocurve Research Lab (@iscvlab) & Napat Phasundhiae (@napattan) dual-licensing rights under AGPL-3.0-or-later and Commercial Licenses.
```

---

## 2. Pull Request & Engineering Hygiene Rules

Every PR MUST satisfy these deterministic checks before review:

1. **Test Execution (No Cache Debris)**:
   ```bash
   python -B -m pytest -p no:cacheprovider -q tests
   ```
   - Ensure `tests/test_xocr_v23.py`, `tests/test_xocr_v24.py`, and `tests/test_xocr_v30_apache_backend.py` pass 100%.
   - Ensure `python -B ocr_runner.py --self-test --backend apache --profile nano` passes with zero `fitz`, `pymupdf`, or `torch` imports.
2. **Code Style (`flake8`)**:
   ```bash
   python -B -m flake8 .
   ```
   - Adhere strictly to [`.flake8`](./.flake8) (`max-line-length = 120`, `extend-ignore = E203, W503`).
3. **Encoding & Line Endings**:
   - All source, test, skill, and documentation files MUST use **UTF-8** encoding with strict **LF (`\n`)** line endings (zero `CRLF` `\r\n`).
4. **Commercial-Clean Backend Firewall (`backends/`)**:
   - `backends/__init__.py`, `backends/types.py`, `backends/apache_adapter.py`, `backends/apache_tables.py`, and `backends/pdf_writer_stdlib.py` MUST NEVER `import fitz` or `import pymupdf` (neither top-level nor lazily).
   - Keep `ocr_runner.py` ↔ `skills/xocr/scripts/ocr_runner.py` and `backends/*.py` ↔ `skills/xocr/scripts/backends/*.py` byte-identical (LF).
5. **Zero Private Data, PDFs, or Hardcoded User Paths**:
   - Never commit private/client/confidential PDFs, benchmark `.tar`/`.parquet`/`.arrow` caches, or `.pdf` fixtures (enforced by [`.gitignore`](./.gitignore)).
   - Never commit machine-specific paths or credentials/API keys.
   - Route all benchmark caches and outputs externally via `XOCR_BENCH_DIR` outside the repository root.
