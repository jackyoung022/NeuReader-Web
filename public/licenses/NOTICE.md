# NeuReader-Web — license and attribution

The independently authored NeuReader-Web application, build tooling and documentation are licensed under the MIT License (MIT.txt). This does not relicense NeuTTS models, upstream source, compiled runtime, voices, or third-party materials.

NeuTTS: Copyright 2025–2026 Neuphonic Limited. NeuTTS Mini 1 weights, and NeuTTS-derived runtime components, retain the **NeuTTS Open License v1.1** (neutts/LICENSE, dated 22 December 2026). Read sections 4 and 5, including the commercial-use revenue threshold. Public distribution is subject to those terms; this project does not grant a separate commercial model license.

* Model: https://huggingface.co/neuphonic/neutts-mini-1/tree/0d00c58515ae2063ef41a9781a64005a0bab6ed0
* Runtime: https://github.com/neuphonic/neutts/tree/508ae30ef672c0c523365d1671fbbd29851ada4d (v2.0.1)
* Model weights are unmodified, SHA-256 verified copies of the official backbone and decoder Q8_0 files. The standalone voice encoder and Japanese dictionary are not distributed as R2 weights.
* Modification notice: NeuReader-Web adapts the upstream runtime for Emscripten/WebAssembly (single-threaded and pthread builds), packages frontend assets and stock voices, exposes browser interoperability APIs, and implements experimental WebGPU operations. See the project's wasm/ and scripts/ directories for port/build details. The port is not an official Neuphonic release.
* Original attribution: neutts/THIRD_PARTY_NOTICES.md; neutts/runtime/THIRD_PARTY_NOTICES.md; neutts/runtime/licenses/; neutts/neutts/voices/VOICES.md.
* Qwen3-TTS portions inside backbone and decoder: Copyright 2026 Alibaba Cloud, Apache License 2.0 (Apache-2.0.txt). The remainder of each weight retains the NeuTTS license.
* FLEURS voice recordings (Google), including encoded/processed excerpts: CC BY 4.0, https://creativecommons.org/licenses/by/4.0/ . FLoRes transcripts (Meta): CC BY-SA 4.0, https://creativecommons.org/licenses/by-sa/4.0/ . Common Voice recordings: CC0 1.0, https://creativecommons.org/publicdomain/zero/1.0/ . Exact voice attribution and transformations are in the preserved upstream VOICES.md.
* For any additional upstream materials, their original copyright and license notices prevail.

NeuReader-Web is independent and not endorsed by Neuphonic.
