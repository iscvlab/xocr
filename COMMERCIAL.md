# Commercial Licensing (`XOCR`)

## 1. Dual-Licensing Model

First-party **XOCR** (`v3.0.0` and later) source code is dual-licensed under your choice of:

1. **GNU Affero General Public License v3.0 or later (`AGPL-3.0-or-later`)**, as set forth verbatim in [`LICENSE`](LICENSE); **OR**
2. **A separate Commercial License** granted by ISCV | Isocurve Research Lab (`@iscvlab`) & Napat Phasundhiae (`@napattan`).

If you comply with all obligations of `AGPL-3.0-or-later` (including source disclosure for conveyed works and network/SaaS interaction under AGPLv3 §13), you may use, modify, and distribute the first-party software under [`LICENSE`](LICENSE) without a commercial fee. If you wish to incorporate XOCR `v3.0.0+` into proprietary products, distribute closed-source binaries, or operate commercial network/SaaS services without AGPL-3.0 copyleft obligations, you must obtain a Commercial License prior to distribution or deployment.

## 2. Prior Releases & Contributor License Agreement (CLA)

- **Prior Releases (`<= v2.4.0`)**: All prior releases and git tags up to and including `v2.4.0` (including the frozen `v2.4.0` skill mirror in `iscvlab/xboost`) remain irrevocably licensed under the **`MIT License`** as originally published.
- **Inbound CLA**: All contributions to `XOCR v3.0.0+` require acceptance of the Individual & Corporate Contributor License Agreement (CLA) in [`CONTRIBUTING.md`](CONTRIBUTING.md), granting ISCV | Isocurve Research Lab (`@iscvlab`) & Napat Phasundhiae (`@napattan`) dual-licensing rights under both `AGPL-3.0-or-later` and Commercial Licenses.

## 3. Commercial-Clean Runtime Backend & Third-Party Carve-Out

- **Primary Commercial-Clean Backend (`--backend apache`)**: XOCR's primary C++ vector/raster backend runs on **`pypdfium2`** (`Apache-2.0` / `BSD-3-Clause`) with pure-Python `apache_tables.py` and optional `pdfminer.six` (`MIT`) / `pypdf` (`BSD-3-Clause`) — failing closed under `--backend apache` with zero `PyMuPDF` (`fitz`) imports (`"fitz" not in sys.modules`).
- **Optional `PyMuPDF` Backend (`--backend pymupdf`)**: `PyMuPDF` (`fitz`) is strictly optional and remains governed by `GNU AGPL-3.0` (or a separate commercial Artifex license). Commercial XOCR licensees deploying without an Artifex license MUST run `--backend apache`.
- **Third-Party Attributions**: See [`NOTICE`](NOTICE) for full third-party component licenses (`pypdfium2`, `pdfminer.six`, `pypdf`, `Pillow`, optional `PyMuPDF`, `typhoon-ocr`, `RapidOCR`, `EasyOCR`, `pytesseract`, and `Unlimited-OCR`). Third-party components remain governed exclusively by their respective upstream licenses.

## 4. Licensing Inquiries

For commercial licensing terms, OEM integration, or enterprise support, contact:

- **Email**: `tanfasantia@gmail.com`
- **Maintainer**: Napat Phasundhiae (`@napattan`) — ISCV | Isocurve Research Lab (`@iscvlab`)
