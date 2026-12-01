# UniOMR Model Weight License (Proprietary / Non-Redistributable)

Copyright (c) 2026 Gregor Eesmaa. All rights reserved.

This license governs the pre-trained neural network weights, quantized inference artifacts (`.onnx`, `.pt`, `.safetensors`), and associated vocabulary/tokenizer files ("Model Weights") distributed for use with `sheet-music-converter`. Source code in this repository is licensed separately under [LICENSE](LICENSE).

## 1. Permitted Use
Subject to your compliance with these terms, you are granted a limited, non-exclusive, non-transferable, revocable license to use the Model Weights **locally on your own computer** solely to transcribe sheet music images into symbolic notation (`.mscz`, `.musicxml`, or intermediate representations) for your own lawful personal, educational, archival, or commercial music workflow.

## 2. Restrictions (No Extraction, Redistribution, or Competitive Training)
You may **NOT**, directly or indirectly:
1. **Redistribute, resell, sublicense, or host** the Model Weights (in whole or in part) as a standalone file, library, hosted API, or cloud service.
2. **Extract, wrap, or embed** the Model Weights into any competing optical music recognition (OMR) product, service, or software package.
3. **Train, fine-tune, or distill** a competing machine learning model using the Model Weights or outputs systematically harvested from the Model Weights.
4. Remove or alter this license notice or any embedded provenance/attribution metadata.

## 3. Local-Only Operation & User Responsibility
- The Model Weights are designed to run **100% locally on the user's device**, with no server-side image processing or data transmission.
- **You are solely responsible** for ensuring that you have the legal right or authorization to scan, digitize, or convert any sheet music you process with the software (e.g., your own handwritten compositions, public-domain works, or licensed/authorized arrangements).
- Do not use this software to circumvent digital rights management (DRM) or password-protected/encrypted PDFs.

## 4. Assistive Tool — No Accuracy Guarantees & Limitation of Liability
- **Assistive Drafting Tool:** The Model Weights perform automated optical music recognition. Transcriptions **may contain notation, rhythm, pitch, clef, accidental, or layout errors** and must be proofread by a human before rehearsal, performance, recording, or publication.
- **No Warranty:** To the maximum extent permitted by applicable law, the Model Weights are provided **"AS IS"** and **"AS AVAILABLE"**, without warranty of any kind, express or implied, including without limitation any warranty of transcription accuracy, completeness, merchantability, fitness for a particular purpose, or non-infringement.
- **Limitation of Liability:** To the maximum extent permitted by applicable law, the author shall not be liable for any indirect, incidental, consequential, special, or punitive damages, or any loss of revenue, data, or profits arising from use of the Model Weights. Where liability cannot be excluded by law, total aggregate liability is capped at the amount paid by you (if any) for the license in the preceding 12 months. Nothing in this section limits liability for willful misconduct, gross negligence, fraud, or mandatory consumer rights under applicable EU/local law.

## 5. Trademarks
MuseScore is a registered trademark of Muse Group. This project is an independent, clean-room implementation of `.mscz` file-format interoperability and is not affiliated with, endorsed by, or sponsored by Muse Group.
