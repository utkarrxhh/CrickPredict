# Third-party attribution and release review

The source data, project code, and generated artifacts have separate release considerations.

| Material | Verified provenance | Release treatment |
|---|---|---|
| IPL ball-by-ball data | The local Cricsheet IPL JSON download contains `LICENSE.txt` and a source README. Both identify ODC-By. | Retain the original copyright and license notices. Keep raw files out of the initial public commit and verify terms for the proposed distribution. |
| Player identity registry | The Cricsheet People Register identifies ODC-By 1.0. The local attribution file records the source and license. | Track the attribution text. Hold the full registry and external identifiers outside the proposed public repository. |
| Official IPL references | IPL schedule and squad documents were used as references for the manual import workflow. | Link to source pages. The repository proposal contains no copies of official documents or automated feed claims. |
| Fantasy scoring references | The historical scoring contract records the source and rule date from the prepared configuration. | Publish methodology and aggregate results after review. The reconstructed labels are scenario-based and do not confer endorsement or a license to use publisher branding. |
| Generated datasets and model bundles | Project transformations derive from the above data. Models were fitted locally and the release bootstrap preserves their existing bytes. | Keep row-level outputs and serialized models outside Git. Review the intended external distribution, upstream attribution and project ownership before providing a downloadable bundle. |
| UI assets, pilot fixtures and screenshots | The CrickPredict mark and styling are project-authored. The browser captures show the labelled illustrative MI–RCB workflow and aggregate model results. | Propose the project assets and reviewed screenshots for tracking. The fixtures use illustrative contest inputs with public cricket identities and are attributed to the underlying match source. |

Suggested attribution for public materials:

> Contains information from Cricsheet IPL match data and the Cricsheet People Register, made available under the Open Data Commons Attribution License. Credit: Cricsheet and its contributors. CrickPredict transforms those inputs into historical features and reconstructed scoring scenarios.

The private runtime archive includes the original IPL license text, source notice, and local Register attribution. Retain them with any approved bundle distribution. The data license addresses database rights. Review other rights in material or marks before reuse. [Cricsheet licensing](https://cricsheet.org/licensing/) · [People Register](https://cricsheet.org/register/) · [ODC-By 1.0 text](https://opendatacommons.org/licenses/by/1-0/)

**Source-code license.** The project-owned source code is released under the [MIT License](../LICENSE), Copyright (c) 2026 Utkarsh Rai. Third-party data, model bundles, marks, and other materials retain their existing rights, attribution requirements, and redistribution restrictions.
