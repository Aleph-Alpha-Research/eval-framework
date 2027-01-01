# Changelog

## Main/Unreleased

### Models

### Tasks

### Metrics

### General

* Add `EvalConfig.fail_on_error` (default `False`). When set, request/sample errors (e.g. unreachable inference endpoint, exhausted retries) propagate instead of being captured into a blank `Error` result. Useful when a non-zero exit code is wanted on failure, e.g. in CI.

### Bug Fixes

## [0.37.6](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.37.5...v0.37.6) (2027-01-01)


### Bug Fixes

* **deps:** update dependency llm-sandbox to v0.3.47 ([42d6bcd](https://github.com/Aleph-Alpha-Research/eval-framework/commit/42d6bcd27bccbe03ccb35bae5c4997d6755b6099))
* **deps:** update dependency numpy to &gt;=2.6.0 ([6a49b28](https://github.com/Aleph-Alpha-Research/eval-framework/commit/6a49b2834395d850f6ddcdcde2eafde9d859a8e4))

## [0.37.5](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.37.4...v0.37.5) (2026-12-30)


### Bug Fixes

* **deps:** update dependency python-dotenv to &gt;=1.2.5,&lt;2 ([ce66841](https://github.com/Aleph-Alpha-Research/eval-framework/commit/ce668418f804266c8a1200070727fd25a5f4d5c9))

## [0.37.4](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.37.3...v0.37.4) (2026-12-28)


### Bug Fixes

* **deps:** update dependency openai to &gt;=3.76.1,&lt;4 ([22321a3](https://github.com/Aleph-Alpha-Research/eval-framework/commit/22321a3bca5f4e1de55dda91e52c3368b9d0e1f1))

## [0.37.3](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.37.2...v0.37.3) (2026-12-26)


### Bug Fixes

* **deps:** update dependency openai to &gt;=3.75.0,&lt;4 ([8b2ebed](https://github.com/Aleph-Alpha-Research/eval-framework/commit/8b2ebed81b68f3c62f12dd904dc419bf0cf6fc79))
* **deps:** update dependency openai to &gt;=3.76.0,&lt;4 ([4a56816](https://github.com/Aleph-Alpha-Research/eval-framework/commit/4a5681647cdc6c719b49aa8d39f431285ece5a46))

## [0.37.2](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.37.1...v0.37.2) (2026-12-24)


### Bug Fixes

* **deps:** update dependency wandb to &gt;=0.32.0,&lt;1 ([66e99df](https://github.com/Aleph-Alpha-Research/eval-framework/commit/66e99df916dddd5816f7863c2092df0ff22a3a9f))

## [0.37.1](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.37.0...v0.37.1) (2026-12-22)


### Bug Fixes

* **deps:** update dependency openai to &gt;=3.74.1,&lt;4 ([8caf4fe](https://github.com/Aleph-Alpha-Research/eval-framework/commit/8caf4fe3a6a0edcecf56dfc6a706ecda8a0b1f92))

## [0.37.0](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.36.0...v0.37.0) (2026-12-20)


### ⚠ BREAKING CHANGES

* keep the StdErr when a subject has a single sample
* count each sample once in the StdErr
* divide the StdErr of the average by the number of cells
* count each sample once in NumSamples

### Bug Fixes

* count each sample once in NumSamples ([366423c](https://github.com/Aleph-Alpha-Research/eval-framework/commit/366423ca2818169e8cf7114898aa6d471c3dfa45))
* count each sample once in the StdErr ([2af18ca](https://github.com/Aleph-Alpha-Research/eval-framework/commit/2af18ca67ba95a7ba9aac31ea0a2b21aa20dbaca))
* divide the StdErr of the average by the number of cells ([0bd7f0e](https://github.com/Aleph-Alpha-Research/eval-framework/commit/0bd7f0e68d0a38725950a32f82ea7ce1e1b4cd2f))
* keep the StdErr when a subject has a single sample ([32a1101](https://github.com/Aleph-Alpha-Research/eval-framework/commit/32a11014daeedf8830ed6076307617f987d626c9))

## [0.36.0](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.35.0...v0.36.0) (2026-12-18)


### ⚠ BREAKING CHANGES

* Metrics.NAME removed from Metrics pubilc api surface

### Bug Fixes

* **deps:** update dependency openai to &gt;=3.69.1,&lt;4 ([5c4aa58](https://github.com/Aleph-Alpha-Research/eval-framework/commit/5c4aa589a3cc733fd9114828cb25ca66a2bc8394))
* **deps:** update dependency pyyaml to &gt;=6.0.5,&lt;7 ([7da059d](https://github.com/Aleph-Alpha-Research/eval-framework/commit/7da059df52e22b57075b34b6ce43f85d37665b1e))
* replace sandbox containers that still run leftover code ([131d431](https://github.com/Aleph-Alpha-Research/eval-framework/commit/131d4313494cb9f0fcfb1a81ef8158a3bb5410ed))


### Code Refactoring

* Metrics.NAME removed from Metrics pubilc api surface ([a201898](https://github.com/Aleph-Alpha-Research/eval-framework/commit/a2018985c65b6d5fc490d2c44795fe7883e1737f))

## [0.35.0](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.34.1...v0.35.0) (2026-12-17)


### ⚠ BREAKING CHANGES

* benchmarks DropCompletion_OLMES and DropMC_OLMES removed

### Features

* benchmarks DropCompletion_OLMES and DropMC_OLMES removed ([a2d3943](https://github.com/Aleph-Alpha-Research/eval-framework/commit/a2d3943b5f609d74b70f6cb54edd3b6f5f02f04d))


### Bug Fixes

* **deps:** update dependency openai to &gt;=3.67.0,&lt;4 ([4dc7203](https://github.com/Aleph-Alpha-Research/eval-framework/commit/4dc7203c3fef901bc409531ee07c3eab920fb6ce))
* **deps:** update dependency openai to &gt;=3.68.0,&lt;4 ([19073e1](https://github.com/Aleph-Alpha-Research/eval-framework/commit/19073e1cad5bcd8d00c2de2bc0c8b4b24240f9a0))

## [0.34.1](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.34.0...v0.34.1) (2026-12-15)


### Bug Fixes

* **deps:** update dependency transformers to &gt;=5.27.1,&lt;6 ([83bc15a](https://github.com/Aleph-Alpha-Research/eval-framework/commit/83bc15a8afbeaab329d499dbc9fbedd140514d3d))

## [0.34.0](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.33.0...v0.34.0) (2026-12-13)


### ⚠ BREAKING CHANGES

* Metric.KEYS, Metric.NAMES removed
* rename the German GPQA likelihood tasks to follow the naming convention
* replace GPQA_OLMES with GPQA_EN_{MC,MC_OLMES,Cloze,BPB}[_Diamond]

### Features

* add GPQA_Ellamind_DE_MC_OLMES[_Diamond] ([114abd1](https://github.com/Aleph-Alpha-Research/eval-framework/commit/114abd1e7dbcbd6c9ef096879bc72d65c093ce07))
* add LEXam benchmark for CoT MC and likelihood ([35c9af7](https://github.com/Aleph-Alpha-Research/eval-framework/commit/35c9af7c527b38281fc589a011d7e7873eae78a5))
* replace GPQA_OLMES with GPQA_EN_{MC,MC_OLMES,Cloze,BPB}[_Diamond] ([aff732b](https://github.com/Aleph-Alpha-Research/eval-framework/commit/aff732b85eed4375c76d8687476ac7f3905d5d1a))


### Bug Fixes

* **deps:** update dependency xmltodict to &gt;=1.1.1,&lt;1.2 ([ccbf389](https://github.com/Aleph-Alpha-Research/eval-framework/commit/ccbf389f063ecd765c5d76575044774afd4f005f))


### Code Refactoring

* Metric.KEYS, Metric.NAMES removed ([7ffa9ab](https://github.com/Aleph-Alpha-Research/eval-framework/commit/7ffa9abdd7c5c232dc7848a70b4e4540939c4898))
* rename the German GPQA likelihood tasks to follow the naming convention ([baaac98](https://github.com/Aleph-Alpha-Research/eval-framework/commit/baaac986b845d1fb831dc6d94fcc8701d6d73969))

## [0.33.0](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.32.5...v0.33.0) (2026-12-11)


### ⚠ BREAKING CHANGES

* drop the German GPQA rows flagged for review
* strip the German GPQA questions
* keep bracketed text in GPQA answer options

### Bug Fixes

* **deps:** update dependency openai to &gt;=3.66.0,&lt;4 ([0aa9e8f](https://github.com/Aleph-Alpha-Research/eval-framework/commit/0aa9e8fc3587c24089f847e5824ad62266bf80cd))
* **deps:** update dependency transformers to &gt;=5.27.0,&lt;6 ([7147805](https://github.com/Aleph-Alpha-Research/eval-framework/commit/71478054f87bcbcb273a7833c82eab03ab67d2c6))
* **deps:** update dependency xmltodict to &gt;=1.1.0,&lt;1.2 ([067988f](https://github.com/Aleph-Alpha-Research/eval-framework/commit/067988f343dedfcbe39a0792e7b524b8828f5ee3))
* drop the German GPQA rows flagged for review ([a4c644b](https://github.com/Aleph-Alpha-Research/eval-framework/commit/a4c644bed068b7cd51c09a48acfdb596525cb6fd))
* keep bracketed text in GPQA answer options ([e69b196](https://github.com/Aleph-Alpha-Research/eval-framework/commit/e69b19696fbd9fd08f4fcd3522c2b0aaaaf7c481))
* strip the German GPQA questions ([a27781e](https://github.com/Aleph-Alpha-Research/eval-framework/commit/a27781ed5cf9875ed5c9c81245f6f5e281b9c7cf))

## [0.32.5](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.32.4...v0.32.5) (2026-12-10)


### Bug Fixes

* **deps:** update dependency openai to &gt;=3.65.0,&lt;4 ([8199ce5](https://github.com/Aleph-Alpha-Research/eval-framework/commit/8199ce584d00591c5ea009df1fdf019f180c0c5f))

## [0.32.4](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.32.3...v0.32.4) (2026-12-08)


### Bug Fixes

* **deps:** update dependency transformers to &gt;=5.26.0,&lt;6 ([8e92d01](https://github.com/Aleph-Alpha-Research/eval-framework/commit/8e92d015832762900cdcf05ce4ee415d3d9c39e9))
* **deps:** update dependency xmltodict to &gt;=1.0.6,&lt;1.1 ([2075a12](https://github.com/Aleph-Alpha-Research/eval-framework/commit/2075a122de6fa662d3b50ae2f4e1e95ff1f5ccc8))

## [0.32.3](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.32.2...v0.32.3) (2026-12-07)


### Bug Fixes

* **deps:** update dependency google-crc32c to &gt;=1.9.1,&lt;2 ([f926d4d](https://github.com/Aleph-Alpha-Research/eval-framework/commit/f926d4dd489eed0643c24a61fc156ff53056d3b7))
* **deps:** update dependency openai to &gt;=3.63.0,&lt;4 ([f0abd1b](https://github.com/Aleph-Alpha-Research/eval-framework/commit/f0abd1b2cf1a82d0365f55e99c1b2cb22def5f71))

## [0.32.2](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.32.1...v0.32.2) (2026-12-06)


### Bug Fixes

* **deps:** update dependency openai to &gt;=3.62.2,&lt;4 ([8b02f74](https://github.com/Aleph-Alpha-Research/eval-framework/commit/8b02f748445abb28edb9f44da56e73ebe435d706))
* **deps:** update dependency transformers to &gt;=5.25.1,&lt;6 ([38f9aed](https://github.com/Aleph-Alpha-Research/eval-framework/commit/38f9aeda468d374bb7f7e6373079d2f017479fcf))
* **deps:** update dependency wandb to &gt;=0.31.3,&lt;1 ([d761ab0](https://github.com/Aleph-Alpha-Research/eval-framework/commit/d761ab0bf8e33419177ca0567984a45c49288b5e))
* **deps:** update dependency xmltodict to &gt;=1.0.5,&lt;1.1 ([9e873fd](https://github.com/Aleph-Alpha-Research/eval-framework/commit/9e873fd0fbc8f9f749b974ecd6388926c22f6857))

## [0.32.1](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.32.0...v0.32.1) (2026-12-05)


### Bug Fixes

* **deps:** update dependency openai to &gt;=3.62.0,&lt;4 ([b1478b3](https://github.com/Aleph-Alpha-Research/eval-framework/commit/b1478b35ce6d91c745a2ca0908bcb8aa24a2b719))
* **deps:** update dependency transformers to &gt;=5.25.0,&lt;6 ([d6a1d9a](https://github.com/Aleph-Alpha-Research/eval-framework/commit/d6a1d9a1d1b5a6dae99d590f3b5c51b786476011))

## [0.32.0](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.31.0...v0.32.0) (2026-12-04)


### ⚠ BREAKING CHANGES

* Metric splitted into Metric (factory) and MetricAccumulator

### Bug Fixes

* **deps:** update dependency lxml to &gt;=6.2.1,&lt;7 ([b74da69](https://github.com/Aleph-Alpha-Research/eval-framework/commit/b74da695571b395a4fd3c9d5027f827e5014677b))
* **deps:** update dependency openai to &gt;=3.61.0,&lt;4 ([bd128a7](https://github.com/Aleph-Alpha-Research/eval-framework/commit/bd128a73b65888453fabe93b8ab3ef90a7ea4605))


### Documentation

* revise citation for DistributionalCorrectnessScore ([7765e25](https://github.com/Aleph-Alpha-Research/eval-framework/commit/7765e25a5edc7a65a4d95bd4a5a1de341df3f701))


### Code Refactoring

* Metric splitted into Metric (factory) and MetricAccumulator ([3f9f591](https://github.com/Aleph-Alpha-Research/eval-framework/commit/3f9f591f3f47bfdc2ad9133fba13cb0738dd0529))

## [0.31.0](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.30.0...v0.31.0) (2026-12-01)


### ⚠ BREAKING CHANGES

* signature of calculate extended with judge
* the Winogrande task ids change: WINOGRANDECloze is now Winogrande_AllenAI_EN_PartialEval, and WINOGRANDE_ELLAMIND_{CLOZE,MC,PARTIAL_EVAL}_DE are now Winogrande_Ellamind_DE_{Cloze,MC,PartialEval}.

### Features

* add per-language global mmlu multiple-choice tasks ([60ad1c4](https://github.com/Aleph-Alpha-Research/eval-framework/commit/60ad1c4b21877d22548f7eb43addb75ebdf45783))
* add winogrande cloze, mc and olmes partial-eval variants ([23df560](https://github.com/Aleph-Alpha-Research/eval-framework/commit/23df560be606f993ade1dbad7f791dd5102eab97))
* add winogrande olmes, generic and german bpb variants ([3a66133](https://github.com/Aleph-Alpha-Research/eval-framework/commit/3a661339162f263dd5937951fa63471a1036a8aa))


### Bug Fixes

* **deps:** update dependency lxml to &gt;=6.2.0,&lt;7 ([e36a70d](https://github.com/Aleph-Alpha-Research/eval-framework/commit/e36a70da02a2e2ef2b1f92550434349ab46cebaa))
* **deps:** update dependency openai to &gt;=3.60.0,&lt;4 ([4afd0b9](https://github.com/Aleph-Alpha-Research/eval-framework/commit/4afd0b9c4a3cef4f9a4237daf1bb6d8d92faa733))


### Code Refactoring

* rename the winogrande tasks to follow the naming convention ([84d51c0](https://github.com/Aleph-Alpha-Research/eval-framework/commit/84d51c09e29196d8f1d8c4e244a674024e418787))
* signature of calculate extended with judge ([3e98df7](https://github.com/Aleph-Alpha-Research/eval-framework/commit/3e98df70213369eab7ae7c810a7e2a53710491ee))

## [0.30.0](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.29.1...v0.30.0) (2026-11-28)


### ⚠ BREAKING CHANGES

* SIQA_AllenAI_EN_MC_OLMES now shows OLMES' fixed demonstrations instead of random train items, so its prompts and scores change.
* the SIQA task ids change: SocialIQAMC_OLMES is now SIQA_AllenAI_EN_MC_OLMES, and SIQA_ELLAMIND_{MC,CLOZE}_{EASY,HARD}_DE and SIQA_ELLAMIND_BPB_DE are now SIQA_Ellamind_DE_{MC,Cloze}_{Easy,Hard} and SIQA_Ellamind_DE_BPB.
* CSQA_Tau_EN_MC_OLMES now shows OLMES' fixed demonstrations instead of random train items, so its prompts and scores change.
* the CSQA task ids change: CommonsenseQAMC_OLMES is now CSQA_Tau_EN_MC_OLMES, and CSQA_ELLAMIND_{MC,CLOZE}_{EASY,HARD}_DE and CSQA_ELLAMIND_BPB_DE are now CSQA_Ellamind_DE_{MC,Cloze}_{Easy,Hard} and CSQA_Ellamind_DE_BPB.

### Features

* add a FirstOf few-shot source ([a616ba6](https://github.com/Aleph-Alpha-Research/eval-framework/commit/a616ba6e65896840ea611a1596db11bfd71e8857))
* add csqa olmes cloze and bpb variants ([1e83011](https://github.com/Aleph-Alpha-Research/eval-framework/commit/1e83011418f5cf7608d5907b86cb60f27da30ee8))
* add generic csqa mc, cloze and bpb variants ([81b5eae](https://github.com/Aleph-Alpha-Research/eval-framework/commit/81b5eaee5ce8fcde9456a1240e4f79edc864f0de))
* add generic siqa mc, cloze and bpb variants ([d52ffb0](https://github.com/Aleph-Alpha-Research/eval-framework/commit/d52ffb09b4d2b136a391c683a5c42be75bbb1718))
* add siqa olmes cloze and bpb variants ([b3f0332](https://github.com/Aleph-Alpha-Research/eval-framework/commit/b3f0332995ced8da3fcd32a15d478e760ae4a705))


### Bug Fixes

* **deps:** update dependency openai to &gt;=3.59.0,&lt;4 ([c1c30f0](https://github.com/Aleph-Alpha-Research/eval-framework/commit/c1c30f03d5d311b485fbf49c02c41f9d2dea04fb))
* **deps:** update dependency transformers to &gt;=5.24.1,&lt;6 ([0418ea9](https://github.com/Aleph-Alpha-Research/eval-framework/commit/0418ea94649ea39c5387555f6cad43aa87bc8546))
* use the OLMES demonstrations in the csqa mc variant ([034d1d8](https://github.com/Aleph-Alpha-Research/eval-framework/commit/034d1d8ef18de65cbf9a647104f6f870a6a9fe00))
* use the OLMES demonstrations in the siqa mc variant ([82b70ff](https://github.com/Aleph-Alpha-Research/eval-framework/commit/82b70ffb0ba709cb79a931a8e4984c146b8b41f0))


### Code Refactoring

* rename all csqa tasks to follow naming convention ([6b22a82](https://github.com/Aleph-Alpha-Research/eval-framework/commit/6b22a82b407612f262816fd2e3e541847160c801))
* rename the siqa tasks to follow the naming convention ([39a84d8](https://github.com/Aleph-Alpha-Research/eval-framework/commit/39a84d859c8872a5828d898ef0ac44e810abec3f))

## [0.29.1](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.29.0...v0.29.1) (2026-11-27)


### Features

* add arc_bpb variant ([8c9cb91](https://github.com/Aleph-Alpha-Research/eval-framework/commit/8c9cb915e30824e83ddf68ee53301dede47f0254))
* add goldenswag_bpb variant ([84b6d73](https://github.com/Aleph-Alpha-Research/eval-framework/commit/84b6d73d614225e5ed87e311372e6f3cf98ad3c5))
* add mmlu_bpb variant ([da088e2](https://github.com/Aleph-Alpha-Research/eval-framework/commit/da088e2f512076175ef27a8c4a5594393d84cab8))
* add per-language global_mmlu and global_mmlu_lite bpb variants ([98b1d3d](https://github.com/Aleph-Alpha-Research/eval-framework/commit/98b1d3da110a4e98bb19e16a4b28d298c0fd11fe))
* add piqa_bpb variant ([e029108](https://github.com/Aleph-Alpha-Research/eval-framework/commit/e029108742d7d27b1ab0b26c493410d903469609))


### Bug Fixes

* **deps:** update dependency openai to &gt;=3.58.0,&lt;4 ([d9135c4](https://github.com/Aleph-Alpha-Research/eval-framework/commit/d9135c4b70ef37126c6eb1fcebddfbc370393fc2))


### Documentation

* mark the german mmlu preambles for a later rewording ([b177f5d](https://github.com/Aleph-Alpha-Research/eval-framework/commit/b177f5d24a6fee9e51f1e8c2351471d587428824))

## [0.29.0](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.28.3...v0.29.0) (2026-11-26)


### ⚠ BREAKING CHANGES

* unused metrics and the jsonschema dependency removed
* move the code-execution metrics into the code_execution package
* move the Python unit-test runner to code_execution.python_tests
* move run_python_code to code_execution.sandbox

### Features

* unused metrics and the jsonschema dependency removed ([85ec13e](https://github.com/Aleph-Alpha-Research/eval-framework/commit/85ec13e95169e7459018976d80bd82fc9290f35a))


### Bug Fixes

* **deps:** update dependency transformers to &gt;=5.24.0,&lt;6 ([ee8e922](https://github.com/Aleph-Alpha-Research/eval-framework/commit/ee8e922342d8984174b8a148fbf35926400696c4))


### Code Refactoring

* move run_python_code to code_execution.sandbox ([c1c43a7](https://github.com/Aleph-Alpha-Research/eval-framework/commit/c1c43a736128a26e4479919e864ff24b50b66936))
* move the code-execution metrics into the code_execution package ([4c978d8](https://github.com/Aleph-Alpha-Research/eval-framework/commit/4c978d844f586405c3491695e220e22f137b91b6))
* move the Python unit-test runner to code_execution.python_tests ([e6af8f0](https://github.com/Aleph-Alpha-Research/eval-framework/commit/e6af8f06d24658294b123010022959ca7944ec46))

## [0.28.3](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.28.2...v0.28.3) (2026-11-24)


### Bug Fixes

* **deps:** update dependency pyyaml to &gt;=6.0.4,&lt;7 ([c70d80d](https://github.com/Aleph-Alpha-Research/eval-framework/commit/c70d80d8ce752e0365a532b992699f9d075e8bd0))
* **deps:** update dependency wandb to &gt;=0.31.1,&lt;1 ([935b07c](https://github.com/Aleph-Alpha-Research/eval-framework/commit/935b07c8851bf950451e0e701ed27d1e9db6c0a8))
* **deps:** update dependency wandb to &gt;=0.31.2,&lt;1 ([45aa615](https://github.com/Aleph-Alpha-Research/eval-framework/commit/45aa615e373c3de20827d66151012dfa69282ef1))

## [0.28.2](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.28.1...v0.28.2) (2026-11-23)


### Bug Fixes

* **deps:** update dependency openai to &gt;=3.56.0,&lt;4 ([6dd85aa](https://github.com/Aleph-Alpha-Research/eval-framework/commit/6dd85aa12fff66e4500d73199b3586b721cb98d6))
* **deps:** update dependency openai to &gt;=3.57.0,&lt;4 ([dcaa0bd](https://github.com/Aleph-Alpha-Research/eval-framework/commit/dcaa0bd4454fc3286cd1ab146e247a469554adb3))
* **deps:** update dependency pydantic to &gt;=2.14.4,&lt;3 ([a884a14](https://github.com/Aleph-Alpha-Research/eval-framework/commit/a884a14d2b4442d3d0e05c5f5d4b53b1583ca4cf))

## [0.28.1](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.28.0...v0.28.1) (2026-11-22)


### Bug Fixes

* **deps:** update dependency openai to &gt;=3.55.1,&lt;4 ([0d143fe](https://github.com/Aleph-Alpha-Research/eval-framework/commit/0d143fe9a93414598d64f9b9060c59480f77dd76))

## [0.28.0](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.27.0...v0.28.0) (2026-11-21)


### ⚠ BREAKING CHANGES

* randomize_judge_order removed

### Features

* **cli:** make the local llama-server opt-in with --self-host ([dc5c90e](https://github.com/Aleph-Alpha-Research/eval-framework/commit/dc5c90eac92ebee443d20b918458a5ce2f5c8e47))
* **cli:** run a local llama-server when no API key is set ([36b71f8](https://github.com/Aleph-Alpha-Research/eval-framework/commit/36b71f818b350b8ebb09ec86107be7fb70373d1a))
* randomize_judge_order removed ([8e3bb50](https://github.com/Aleph-Alpha-Research/eval-framework/commit/8e3bb5048d95a836177dbfc7827ba75c87d5df30))


### Bug Fixes

* **cli:** check that the server answering is the one --self-host started ([b23c4bc](https://github.com/Aleph-Alpha-Research/eval-framework/commit/b23c4bc3976d95deb268fa74aa5adb4f76627987))
* **cli:** reject --self-host together with --task-suite ([b751c41](https://github.com/Aleph-Alpha-Research/eval-framework/commit/b751c41ca713b328c493242d3f64ee2ab15b6cb2))
* **cli:** stop llama-server when startup is interrupted ([f6b82fa](https://github.com/Aleph-Alpha-Research/eval-framework/commit/f6b82fa483c90707c7a8814db4c2c6a7ad49693c))
* **deps:** update dependency openai to &gt;=3.52.0,&lt;4 ([da4a63f](https://github.com/Aleph-Alpha-Research/eval-framework/commit/da4a63f941a4baa44c1f5c6fe511425c673766c4))
* **deps:** update dependency openai to &gt;=3.54.0,&lt;4 ([a72f064](https://github.com/Aleph-Alpha-Research/eval-framework/commit/a72f064c6a0fdf9dec53176bf09e2482ad2cdad8))


### Documentation

* **cli:** refer to the self-host section by name ([0453d6d](https://github.com/Aleph-Alpha-Research/eval-framework/commit/0453d6d626756064d4fedbb3a5d31159156abe04))
* install from PyPI with uv in the installation guide ([5bce313](https://github.com/Aleph-Alpha-Research/eval-framework/commit/5bce313831cdfab2e210873fdc8d64157f3217e8))
* install the quickstart from GitHub until PyPI has --self-host ([e858025](https://github.com/Aleph-Alpha-Research/eval-framework/commit/e8580251959b4a4740d6b0a642bdb704a2eabfaa))
* install the quickstart with pip and --self-host ([c8adc5c](https://github.com/Aleph-Alpha-Research/eval-framework/commit/c8adc5c0d8d7016a2ad7299a7869a76a5c1bed07))
* install the quickstart with uv ([606a6a2](https://github.com/Aleph-Alpha-Research/eval-framework/commit/606a6a2f35f075e1fb9a44b071f58848b833214d))
* mention uv next to pip in the quickstart ([8e83b89](https://github.com/Aleph-Alpha-Research/eval-framework/commit/8e83b89e92d76b65a9c8eb945cc6132fcbfcdea1))
* note that IDK tasks and loglikelihood metrics need the Python API ([fd42a73](https://github.com/Aleph-Alpha-Research/eval-framework/commit/fd42a737e99598ebef9b3f40141c145e00c57996))
* restructure README around a local quickstart ([28fafaf](https://github.com/Aleph-Alpha-Research/eval-framework/commit/28fafaf69affe8f63f6baf6dc3d96fb43e753ca8))
* state that loglikelihood metrics need a vLLM server ([96fab94](https://github.com/Aleph-Alpha-Research/eval-framework/commit/96fab94772b6a762191b4ce99936e31a38a1a16c))
* use a task the CLI can run in the examples ([3f95150](https://github.com/Aleph-Alpha-Research/eval-framework/commit/3f9515088cdf402ee4bdd463ce3fe8e6642e97df))

## [0.27.0](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.26.0...v0.27.0) (2026-11-19)


### ⚠ BREAKING CHANGES

* removed iterate_samples, repeat_samples and Sample

### Bug Fixes

* **deps:** update dependency numpy to &gt;=2.5.5 ([aade58c](https://github.com/Aleph-Alpha-Research/eval-framework/commit/aade58cbf8a45e69ad74c7b938cc34bfba1b2a2d))


### Code Refactoring

* removed iterate_samples, repeat_samples and Sample ([a22add8](https://github.com/Aleph-Alpha-Research/eval-framework/commit/a22add82a4fd008d8fd2cd466edc8a3ef9bcd299))

## [0.26.0](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.25.0...v0.26.0) (2026-11-18)


### ⚠ BREAKING CHANGES

* ids seperated into result and sample ids

### Features

* loglikelihood metrics contain per-sample context ([13c772f](https://github.com/Aleph-Alpha-Research/eval-framework/commit/13c772f8f7a05a8a800e6ec0894221cac1ccb6ae))


### Bug Fixes

* extract_context_metric reports a missing context type instead of raising IndexError ([13e6d84](https://github.com/Aleph-Alpha-Research/eval-framework/commit/13e6d848d6cd8f2bb9853a88250c0fb771f5215d))


### Code Refactoring

* ids seperated into result and sample ids ([d995b39](https://github.com/Aleph-Alpha-Research/eval-framework/commit/d995b392553fd82a3530340dd878d780c79e3333))

## [0.25.0](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.24.1...v0.25.0) (2026-11-17)


### ⚠ BREAKING CHANGES

* unused llm judge metrics removed
* adding languages to global mmlu's support set

### Features

* adding languages to global mmlu's support set ([d73f760](https://github.com/Aleph-Alpha-Research/eval-framework/commit/d73f760d0f1af2bec11a4d6fdac453ad09e616d6))
* unused llm judge metrics removed ([30e0da8](https://github.com/Aleph-Alpha-Research/eval-framework/commit/30e0da8da56117cc7e8063998a0b0a44eca74238))


### Bug Fixes

* **deps:** update dependency openai to &gt;=3.51.0,&lt;4 ([40363ee](https://github.com/Aleph-Alpha-Research/eval-framework/commit/40363eeb9aab80bedcf2c06ec43a9e2c54a517f7))
* **deps:** update dependency transformers to &gt;=5.23.0,&lt;6 ([54e0492](https://github.com/Aleph-Alpha-Research/eval-framework/commit/54e0492920fca52d42e318ab5f3764b91928964d))
* minerva metric raises a AssertionError for a sample without ground truth ([0983931](https://github.com/Aleph-Alpha-Research/eval-framework/commit/0983931bad15594a63e3fb9b37e49b5d75759296))


### Documentation

* ErrorFreeRatio counts samples a metric could not score ([ab17f97](https://github.com/Aleph-Alpha-Research/eval-framework/commit/ab17f97c0ce1d6f1e3da518d31f2dc84fe9e2e1b))

## [0.24.1](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.24.0...v0.24.1) (2026-11-16)


### Bug Fixes

* **deps:** update dependency openai to &gt;=3.50.0,&lt;4 ([1a2d482](https://github.com/Aleph-Alpha-Research/eval-framework/commit/1a2d48241be6ca6cdecdf19798696579e109506b))

## [0.24.0](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.23.0...v0.24.0) (2026-11-14)


### ⚠ BREAKING CHANGES

* dead error handling code removed

### Features

* dead error handling code removed ([7dba1de](https://github.com/Aleph-Alpha-Research/eval-framework/commit/7dba1de9765a04dd5fe55eb281ec7fd6423b1bf2))


### Bug Fixes

* **deps:** update dependency openai to &gt;=3.49.0,&lt;4 ([64054b0](https://github.com/Aleph-Alpha-Research/eval-framework/commit/64054b03dfa6c2cb7446059a9194e07b99574ff6))

## [0.23.0](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.22.4...v0.23.0) (2026-11-13)


### ⚠ BREAKING CHANGES

* debug flag removed

### Features

* check German CoT completions stay in German (GPQA DE, MMLU-ProX DE) ([be06eb3](https://github.com/Aleph-Alpha-Research/eval-framework/commit/be06eb30c657838644aa3bcea1344901ec71074c))
* debug flag removed ([c87c397](https://github.com/Aleph-Alpha-Research/eval-framework/commit/c87c397c9874574588326db44e0f32069c0d5e0f))


### Bug Fixes

* **deps:** update dependency datasets to &gt;=5.2.0,&lt;6 ([3600b57](https://github.com/Aleph-Alpha-Research/eval-framework/commit/3600b579d5beb9d5a2929d23f14adaaec6eea7ed))
* **deps:** update dependency openai to &gt;=3.48.0,&lt;4 ([ddb93bd](https://github.com/Aleph-Alpha-Research/eval-framework/commit/ddb93bdf10fd4194b4c9fe760e0c3ebb55dcab2e))

## [0.22.4](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.22.3...v0.22.4) (2026-11-12)


### Bug Fixes

* cap the memory of the minerva sympy check ([da0f5a1](https://github.com/Aleph-Alpha-Research/eval-framework/commit/da0f5a12353408d9fe7143bc5dff5450d96756ab))
* log failed sympy checks in minerva equivalence ([f1a30af](https://github.com/Aleph-Alpha-Research/eval-framework/commit/f1a30af534b09fa4eb6ed98f3c8da46d176b8b96))
* refuse to cancel a pending alarm in time_limited ([2a5bb69](https://github.com/Aleph-Alpha-Research/eval-framework/commit/2a5bb69f4cc2987d2ba492e05b5ea2c087254a80))
* refuse to replace a SIGALRM handler installed outside Python ([2d87f2d](https://github.com/Aleph-Alpha-Research/eval-framework/commit/2d87f2d3cd369c9ecf447e0d65e94a681ec64de1))

## [0.22.3](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.22.2...v0.22.3) (2026-11-11)


### Features

* multi-lingual MMLU ProX ([2feaa4f](https://github.com/Aleph-Alpha-Research/eval-framework/commit/2feaa4f5216595ce793cafb698e5aefa9eeb6ecc))

## [0.22.2](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.22.1...v0.22.2) (2026-11-10)


### Bug Fixes

* **deps:** update dependency transformers to &gt;=5.22.2,&lt;6 ([04842bb](https://github.com/Aleph-Alpha-Research/eval-framework/commit/04842bbafaf1b44a3d5238c578379c081b208a2d))


### Documentation

* mentioning of top level dockerfile removed ([0792174](https://github.com/Aleph-Alpha-Research/eval-framework/commit/0792174f18ec5c220035d60e9ac779aeadc8044b))
* perturbation arguments removed from cli docs ([a8051f9](https://github.com/Aleph-Alpha-Research/eval-framework/commit/a8051f9af188820875f629b13a8915e6e0288598))
* redo index.rst ([4d4e660](https://github.com/Aleph-Alpha-Research/eval-framework/commit/4d4e66032297cf472e86119127e627c3be353729))
* removed outdated docker guide ([6a6d29a](https://github.com/Aleph-Alpha-Research/eval-framework/commit/6a6d29a86081ef3b171bb9b3755f9ff6d7561f9c))
* trim down contributing.md ([c13f118](https://github.com/Aleph-Alpha-Research/eval-framework/commit/c13f118474205fa5bd9be9ef25bed46ba15c3721))
* unmaintained list of benchmarks removed from docs ([707b2e4](https://github.com/Aleph-Alpha-Research/eval-framework/commit/707b2e455f6979b1ad9c8ce531998a50a060f0a7))

## [0.22.1](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.22.0...v0.22.1) (2026-11-09)


### Bug Fixes

* **deps:** update dependency openai to &gt;=3.45.0,&lt;4 ([f096d68](https://github.com/Aleph-Alpha-Research/eval-framework/commit/f096d6802a7dc92f2a5bbd08147a218a7472d40a))
* **deps:** update dependency openai to &gt;=3.46.0,&lt;4 ([0c4979f](https://github.com/Aleph-Alpha-Research/eval-framework/commit/0c4979fffe214f718f644792497364e927a374f6))
* **deps:** update dependency pydantic to &gt;=2.14.3,&lt;3 ([eb0f8b6](https://github.com/Aleph-Alpha-Research/eval-framework/commit/eb0f8b6dacac86d68c2860aa7498495becdf20ed))

## [0.22.0](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.21.0...v0.22.0) (2026-11-07)


### ⚠ BREAKING CHANGES

* remove full-dataset end-to-end test and the cpu_slow CI job

### Features

* language removed from metadata and markdown doc ([5bc8ae0](https://github.com/Aleph-Alpha-Research/eval-framework/commit/5bc8ae0f5e89d4a573a673ee534a7220f391e141))


### Bug Fixes

* **deps:** update dependency openai to &gt;=3.44.0,&lt;4 ([91ec8af](https://github.com/Aleph-Alpha-Research/eval-framework/commit/91ec8af67af42458edb24fbd3ea5ac08680fb0cf))


### Tests

* remove full-dataset end-to-end test and the cpu_slow CI job ([dcc06a2](https://github.com/Aleph-Alpha-Research/eval-framework/commit/dcc06a27104373b779a42f0b8f0bf661df976474))

## [0.21.0](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.20.1...v0.21.0) (2026-11-06)


### ⚠ BREAKING CHANGES

* BaseTask removed

### Features

* BaseTask removed ([5505066](https://github.com/Aleph-Alpha-Research/eval-framework/commit/5505066d448a1cf9a40a9d943d56223250e2634b))


### Bug Fixes

* pin allenai/social_i_qa in frozen dataset revisions ([#491](https://github.com/Aleph-Alpha-Research/eval-framework/issues/491)) ([758b914](https://github.com/Aleph-Alpha-Research/eval-framework/commit/758b914058012e90ee073c01f8b854a5327dccd1))


### Documentation

* Documentation no longer mentions BaskTask ([d5971f9](https://github.com/Aleph-Alpha-Research/eval-framework/commit/d5971f97c72457456191211d85a8aeb8393f7a20))

## [0.20.1](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.20.0...v0.20.1) (2026-11-05)


### Bug Fixes

* **deps:** update dependency openai to &gt;=3.42.1,&lt;4 ([f53e1d7](https://github.com/Aleph-Alpha-Research/eval-framework/commit/f53e1d752923b90eaa058c5395cb1d083fdfc2e1))

## [0.20.0](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.19.9...v0.20.0) (2026-11-04)


### ⚠ BREAKING CHANGES

* system prompt is optional depending on item

### Features

* add bpb versions for non-python subsets ([e0f41a9](https://github.com/Aleph-Alpha-Research/eval-framework/commit/e0f41a9b2bc6a01e961f0833c2f754d7877ee8a8))
* add LBPP for Python ([48316ba](https://github.com/Aleph-Alpha-Research/eval-framework/commit/48316ba2139b214af7ddbc8876acbaeec24811c0))
* multi-lingual gsm8k ([79a8b73](https://github.com/Aleph-Alpha-Research/eval-framework/commit/79a8b7384fb9ec2628883bea299e06c14bc848cc))
* multi-lingual mbpp ([019ce31](https://github.com/Aleph-Alpha-Research/eval-framework/commit/019ce3183b76270196c03eb92cb4875869923ee4))
* multi-lingual minerva math ([084406b](https://github.com/Aleph-Alpha-Research/eval-framework/commit/084406bd6530e1209b1fa5629e08658c3a8a7a35))
* multi-lingual Piqa ([190e626](https://github.com/Aleph-Alpha-Research/eval-framework/commit/190e626d001b0c31b05ecfb5fe0fec0daa9be412))
* system prompt is optional depending on item ([3a42073](https://github.com/Aleph-Alpha-Research/eval-framework/commit/3a42073abb90834dad2b82c3815a46d4ff00c381))

## [0.19.9](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.19.8...v0.19.9) (2026-11-03)


### Bug Fixes

* **deps:** update dependency datasets to &gt;=5.1.0,&lt;6 ([4a6ab43](https://github.com/Aleph-Alpha-Research/eval-framework/commit/4a6ab43f9694aa50c011b95367b2bef67aaf0834))
* **deps:** update dependency openai to &gt;=3.42.0,&lt;4 ([454e246](https://github.com/Aleph-Alpha-Research/eval-framework/commit/454e24622e790b379b2b15ed375b1ff0b60cb383))
* **deps:** update dependency pydantic to &gt;=2.14.2,&lt;3 ([6a62a1e](https://github.com/Aleph-Alpha-Research/eval-framework/commit/6a62a1e920dd2475cb83f707218ff198c731d856))
* **deps:** update dependency transformers to &gt;=5.22.0,&lt;6 ([ed2bb61](https://github.com/Aleph-Alpha-Research/eval-framework/commit/ed2bb61b0ce1709364a72ab37ba09610fd2931a4))
* **deps:** update dependency transformers to &gt;=5.22.1,&lt;6 ([67e5b36](https://github.com/Aleph-Alpha-Research/eval-framework/commit/67e5b36dc8256ce19d3ec0dc931a34f661cf0c4d))

## [0.19.8](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.19.7...v0.19.8) (2026-11-01)


### Bug Fixes

* **deps:** update dependency openai to &gt;=3.41.0,&lt;4 ([281ef7f](https://github.com/Aleph-Alpha-Research/eval-framework/commit/281ef7fd428aa9451267be934110ff20edd30eff))

## [0.19.7](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.19.6...v0.19.7) (2026-10-31)


### Bug Fixes

* **deps:** update dependency openai to &gt;=3.40.0,&lt;4 ([459755b](https://github.com/Aleph-Alpha-Research/eval-framework/commit/459755b714fc119339923cf86edb210ceee36dfd))

## [0.19.6](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.19.5...v0.19.6) (2026-10-30)


### Bug Fixes

* **deps:** update dependency openai to &gt;=3.39.0,&lt;4 ([4c17846](https://github.com/Aleph-Alpha-Research/eval-framework/commit/4c1784699d790484f31586b34c420ae88f785f12))
* **deps:** update dependency transformers to &gt;=5.21.0,&lt;6 ([73512a6](https://github.com/Aleph-Alpha-Research/eval-framework/commit/73512a6135948a06dbf7608e8142741df1da0c6e))

## [0.19.5](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.19.4...v0.19.5) (2026-10-29)


### Features

* multi-lingual arc ([780de73](https://github.com/Aleph-Alpha-Research/eval-framework/commit/780de73e0099a449286c1f8fab6c19b9149d87d1))
* multi-lingual hellaswag ([d2e6f21](https://github.com/Aleph-Alpha-Research/eval-framework/commit/d2e6f219fa73df6d12a1610d0b640258320f2636))
* multi-lingual humaneval ([91075f2](https://github.com/Aleph-Alpha-Research/eval-framework/commit/91075f26a9082b02179403c11dacdb0115e025de))

## [0.19.4](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.19.3...v0.19.4) (2026-10-28)


### Features

* Generative now supports per item cue ([1415bae](https://github.com/Aleph-Alpha-Research/eval-framework/commit/1415bae5c9aad9f01a3356a5c3cd41a3698c13b8))
* retry only transient openai failures ([64e85bf](https://github.com/Aleph-Alpha-Research/eval-framework/commit/64e85bf3d56f87eddc3ecb1b418aed1de25f2a2d))


### Bug Fixes

* **llm:** raise with the error body when a response has no choices ([df9c0b3](https://github.com/Aleph-Alpha-Research/eval-framework/commit/df9c0b321dee593be1a16ee554ee7ec22bd57261))


### Documentation

* add naming convention for tasks ([99d4895](https://github.com/Aleph-Alpha-Research/eval-framework/commit/99d48958f476da84109048536447f6830a4d57bb))
* link task naming convention in relevant docs ([b0fffd4](https://github.com/Aleph-Alpha-Research/eval-framework/commit/b0fffd41278614100732e5f50404b2b37013dc9a))
* update task naming guidelines to allow exceptions and future revisions ([1e733f5](https://github.com/Aleph-Alpha-Research/eval-framework/commit/1e733f509e2ae7949d618e5b3107eae5d03b3add))

## [0.19.3](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.19.2...v0.19.3) (2026-10-27)


### Features

* retry transient judge failures ([34cf05c](https://github.com/Aleph-Alpha-Research/eval-framework/commit/34cf05cc4e459a76eba11f7082032a892cd14586))


### Bug Fixes

* **deps:** update dependency transformers to &gt;=5.20.2,&lt;6 ([9a752ad](https://github.com/Aleph-Alpha-Research/eval-framework/commit/9a752ad8e18d099e1b527156672637e6c4afc010))

## [0.19.2](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.19.1...v0.19.2) (2026-10-26)


### Bug Fixes

* **deps:** update dependency mysql-connector-python to &gt;=26.10.0,&lt;27 ([bc436b9](https://github.com/Aleph-Alpha-Research/eval-framework/commit/bc436b9b20ad6e9dfb300325db7b43ccd0e38166))
* **deps:** update dependency openai to &gt;=3.36.1,&lt;4 ([f5c1c22](https://github.com/Aleph-Alpha-Research/eval-framework/commit/f5c1c22c796d3ee1e182ac7f4d6aca1d7f5f941b))
* **deps:** update dependency openai to &gt;=3.37.0,&lt;4 ([7bc0e60](https://github.com/Aleph-Alpha-Research/eval-framework/commit/7bc0e608a1651caf5530811a641b97f3dfa01655))

## [0.19.1](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.19.0...v0.19.1) (2026-10-25)


### Bug Fixes

* **deps:** update dependency nltk to &gt;=3.10.4,&lt;4 ([0af1b93](https://github.com/Aleph-Alpha-Research/eval-framework/commit/0af1b9349ca6cdc67642eb61c71ff192d7cc5e5f))
* **deps:** update dependency openai to &gt;=3.36.0,&lt;4 ([25140c7](https://github.com/Aleph-Alpha-Research/eval-framework/commit/25140c76bb99b9b41fbf5b4b89cbc1955454ff69))

## [0.19.0](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.18.3...v0.19.0) (2026-10-23)


### ⚠ BREAKING CHANGES

* delete context folder
* drop the determined and all extras
* remove preemption handling
* remove Determined context and run metadata ids
* **llm:** remove DeepseekModel
* the removed CLI flags are rejected by argparse, and Determined configs containing llm_name or task_args.judge_model_name fail validation. Pass the model via --llm-args model_name=<model>. Custom BaseLLM implementations must be used through the Python API.

### Features

* always use OpenAIModel and remove model-selection arguments ([5428e20](https://github.com/Aleph-Alpha-Research/eval-framework/commit/5428e203e4b28b7329a54c559e88b40b0177a5e0))
* remove Determined context and run metadata ids ([66887df](https://github.com/Aleph-Alpha-Research/eval-framework/commit/66887df76d5d5fe387c9aea5d7222f56b877b95a))
* SampleBody contains history ([596a4d9](https://github.com/Aleph-Alpha-Research/eval-framework/commit/596a4d9b13c1058fc9ccf9d56529b04d39095a81))


### Bug Fixes

* **deps:** update dependency openai to &gt;=3.35.0,&lt;4 ([8b00fa7](https://github.com/Aleph-Alpha-Research/eval-framework/commit/8b00fa72e4bbaee08b522fd460951a83790aa42a))
* **deps:** update dependency openai to &gt;=3.35.1,&lt;4 ([aa66011](https://github.com/Aleph-Alpha-Research/eval-framework/commit/aa66011df51cac6768aefbb1b4f9a43dcbb5ee1d))
* **deps:** update dependency transformers to &gt;=5.20.2,&lt;6 ([cf05d9d](https://github.com/Aleph-Alpha-Research/eval-framework/commit/cf05d9ddbfe37228cee8d0fe697a791e5bb8ff5b))
* openai client implements logprobs for all models ([5ea8031](https://github.com/Aleph-Alpha-Research/eval-framework/commit/5ea80315c4d8a088f4418636e31bd8d698993011))


### Documentation

* **cli:** document that the model and judge are always OpenAIModel ([af04f84](https://github.com/Aleph-Alpha-Research/eval-framework/commit/af04f84689812c45df9870d791f6f2a2cc570ba5))
* configure task suite examples via --llm-args ([94b4b13](https://github.com/Aleph-Alpha-Research/eval-framework/commit/94b4b13dee670466ed271e50a9fe646353798695))
* **determined:** configure the model via llm_args instead of a models file ([0d57449](https://github.com/Aleph-Alpha-Research/eval-framework/commit/0d57449a80beb0f4c4b8fa70a0e8bd281a7bcc52))
* drop --llm-name from OpenAIModel examples ([93fa133](https://github.com/Aleph-Alpha-Research/eval-framework/commit/93fa133314a4f8a102f470f8620685e9a7c2b216))
* **readme:** stop asking for model class names and clarify custom models ([83f28c0](https://github.com/Aleph-Alpha-Research/eval-framework/commit/83f28c0227f461a1bfbd63ae05861cebc02b1e13))
* update CLAUDE.md for the OpenAIModel-only CLI ([f63bc87](https://github.com/Aleph-Alpha-Research/eval-framework/commit/f63bc876f6a686a9cff059b8994305a3276b944a))
* use OpenAIModel args in upload and W&B guides ([de7668d](https://github.com/Aleph-Alpha-Research/eval-framework/commit/de7668dd96ec5a64763833b9575adb1f3a3cf9ac))


### Miscellaneous Chores

* drop the determined and all extras ([fdf6c5e](https://github.com/Aleph-Alpha-Research/eval-framework/commit/fdf6c5e97a176ba49ad547f095dfa76d2e050e04))


### Code Refactoring

* delete context folder ([2520e56](https://github.com/Aleph-Alpha-Research/eval-framework/commit/2520e5619d2cedc518f2eb91eeaacd780dff61fb))
* **llm:** remove DeepseekModel ([b3cd442](https://github.com/Aleph-Alpha-Research/eval-framework/commit/b3cd4427296f98d55efbc8992c7c61ebf4319c9b))
* remove preemption handling ([d30f1ac](https://github.com/Aleph-Alpha-Research/eval-framework/commit/d30f1acc53c1ec340b77f0de4ae46a5c74a520e5))

## [0.18.3](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.18.2...v0.18.3) (2026-10-20)


### Bug Fixes

* **deps:** update dependency llm-sandbox to v0.3.46 ([f62061a](https://github.com/Aleph-Alpha-Research/eval-framework/commit/f62061a1fa0c51dc36af1ca86fd1fb6eceba762d))
* **deps:** update dependency openai to &gt;=3.32.0,&lt;4 ([05bdb13](https://github.com/Aleph-Alpha-Research/eval-framework/commit/05bdb136af9199c51d75ae6f69f8de6f77de8358))
* **deps:** update dependency openai to &gt;=3.33.0,&lt;4 ([53bff8e](https://github.com/Aleph-Alpha-Research/eval-framework/commit/53bff8ef38da6776098d911794e51dbb2934d1bf))
* **deps:** update dependency transformers to &gt;=5.20.1,&lt;6 ([e04995d](https://github.com/Aleph-Alpha-Research/eval-framework/commit/e04995d6b6ea76a3468c53054e0be4d8317c64f7))
* **deps:** update dependency wandb to &gt;=0.31.0,&lt;1 ([9d76bd7](https://github.com/Aleph-Alpha-Research/eval-framework/commit/9d76bd7768094f850ab3348b17a6515011c48c91))

## [0.18.2](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.18.1...v0.18.2) (2026-10-19)


### Bug Fixes

* **deps:** update dependency transformers to &gt;=5.20.0,&lt;6 ([16383a5](https://github.com/Aleph-Alpha-Research/eval-framework/commit/16383a561b5507ee5aa6255919e8b86d77720d11))

## [0.18.1](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.18.0...v0.18.1) (2026-10-18)


### Bug Fixes

* **deps:** update dependency openai to &gt;=3.31.0,&lt;4 ([98003cb](https://github.com/Aleph-Alpha-Research/eval-framework/commit/98003cb64ddb9912a9f9e3f8ebce5852d1789ab8))

## [0.18.0](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.17.0...v0.18.0) (2026-10-16)


### ⚠ BREAKING CHANGES

* **deps:** remove api extra and aleph-alpha-client dependency
* remove Aleph Alpha API client
* pass response_format to generate instead of OpenAIModel constructor
* Benchmark subjects allows for filtering

### Features

* Benchmark subjects allows for filtering ([ca4c630](https://github.com/Aleph-Alpha-Research/eval-framework/commit/ca4c630a5d10a394402edf930f1afde6d0afe219))
* remove Aleph Alpha API client ([100990c](https://github.com/Aleph-Alpha-Research/eval-framework/commit/100990c8b36f93504f79ece642db15ecbc85d9bd))


### Documentation

* remove Aleph Alpha API references ([e96c7cc](https://github.com/Aleph-Alpha-Research/eval-framework/commit/e96c7cc01fb1f047b5b2cbe46213de0d69a095df))


### Code Refactoring

* pass response_format to generate instead of OpenAIModel constructor ([4494f1e](https://github.com/Aleph-Alpha-Research/eval-framework/commit/4494f1e0327635c4dce1e381f49bab7d16dbb848))


### Build System

* **deps:** remove api extra and aleph-alpha-client dependency ([a82d535](https://github.com/Aleph-Alpha-Research/eval-framework/commit/a82d53571120ee8d0a4140782a659ac8e85b2531))

## [0.17.0](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.16.0...v0.17.0) (2026-10-15)


### ⚠ BREAKING CHANGES

* replace the optional extra with transformers[chat-template]
* make openai a core dependency
* **llm:** HFLLM and the bundled Pythia, SmolLM and Qwen3 model classes are gone, as are the `transformers` and `accelerate` extras. Evaluate local checkpoints with OpenAIModel against a vLLM or similar OpenAI-compatible server.

### Features

* make openai a core dependency ([a8c77c1](https://github.com/Aleph-Alpha-Research/eval-framework/commit/a8c77c1833d03a0d61ba8b9819fcddf63649d297))


### Bug Fixes

* **deps:** update dependency datasets to &gt;=5.1.0,&lt;6 ([59f3ffe](https://github.com/Aleph-Alpha-Research/eval-framework/commit/59f3ffeed91ea6a139fe5966f36afa0c1cf23d89))
* **deps:** update dependency openai to &gt;=3.29.0,&lt;4 ([1aaaed2](https://github.com/Aleph-Alpha-Research/eval-framework/commit/1aaaed21f391aa919cda1cbc1af5f70b6d661fe8))
* **deps:** update dependency pydantic to &gt;=2.14.1,&lt;3 ([2cd5bbe](https://github.com/Aleph-Alpha-Research/eval-framework/commit/2cd5bbecac12f851d800aaf4f4ab6d25d8d840fb))
* **deps:** update dependency transformers to &gt;=5.19.0,&lt;6 ([f175826](https://github.com/Aleph-Alpha-Research/eval-framework/commit/f175826afa220dc5560348f715bfba5a61ad36ca))
* **deps:** update dependency transformers to v4 ([c1dece7](https://github.com/Aleph-Alpha-Research/eval-framework/commit/c1dece77a8e9d135e3ae6babd53cf67f9098d3d3))
* narrow apply_chat_template return type for transformers v5 ([5fd5343](https://github.com/Aleph-Alpha-Research/eval-framework/commit/5fd5343e61c9b7bdc828471320a5b3ac22a37255))
* tokenizer type annotation ([63995e1](https://github.com/Aleph-Alpha-Research/eval-framework/commit/63995e10bc8f852db466c8d5d81620ca7e523225))


### Documentation

* describe the OpenAI-compatible path instead of HFLLM ([484e8f2](https://github.com/Aleph-Alpha-Research/eval-framework/commit/484e8f25887d0ddf9ece0c7883d61c311972d64d))
* drop references to extras and model classes that do not exist ([212a420](https://github.com/Aleph-Alpha-Research/eval-framework/commit/212a420c8bb6e9c2e884c3115c5d3c6d309d1c81))
* drop the openai extra from install instructions ([2d95ccf](https://github.com/Aleph-Alpha-Research/eval-framework/commit/2d95ccf84319a586462224023531fbba821932b8))
* drop the optional extra from install instructions ([c3061de](https://github.com/Aleph-Alpha-Research/eval-framework/commit/c3061de55e40a5608f44993fbd1ff4bea4d7577f))


### Code Refactoring

* **llm:** remove the HuggingFace transformers backend ([c03f17b](https://github.com/Aleph-Alpha-Research/eval-framework/commit/c03f17b1586439a96473ca34651d7199d925d0dd))
* replace the optional extra with transformers[chat-template] ([e31e60b](https://github.com/Aleph-Alpha-Research/eval-framework/commit/e31e60b1cc9fc8018f07d4f0f0ba9ee111f4f64c))

## [0.16.0](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.15.5...v0.16.0) (2026-10-14)


### ⚠ BREAKING CHANGES

* remove AIME2025 and AIME2026 tasks

### Features

* add MMLU-ProX benchmarks ([b0801a6](https://github.com/Aleph-Alpha-Research/eval-framework/commit/b0801a687b93c7744e46f6e40017673df56984f1))


### Bug Fixes

* **deps:** update dependency numpy to &gt;=2.5.4 ([7f45cc5](https://github.com/Aleph-Alpha-Research/eval-framework/commit/7f45cc53aa904777937e92cb7073201162153132))


### Code Refactoring

* remove AIME2025 and AIME2026 tasks ([9d8b4cd](https://github.com/Aleph-Alpha-Research/eval-framework/commit/9d8b4cd63e49aea7c00ee69c894aa7ba076d963e))

## [0.15.5](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.15.4...v0.15.5) (2026-10-13)


### Bug Fixes

* **deps:** update dependency boto3 to &gt;=1.43.111,&lt;2 ([2e035fe](https://github.com/Aleph-Alpha-Research/eval-framework/commit/2e035fe2e88146ab688c11bd3b78ce6dbf402a47))
* **deps:** update dependency openai to &gt;=3.28.0,&lt;4 ([0114418](https://github.com/Aleph-Alpha-Research/eval-framework/commit/0114418fc1e005088be0072ba0655d41ffa20a65))

## [0.15.4](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.15.3...v0.15.4) (2026-10-12)


### Bug Fixes

* **deps:** update dependency boto3 to &gt;=1.43.110,&lt;2 ([af291f9](https://github.com/Aleph-Alpha-Research/eval-framework/commit/af291f979b4060048468fe2cfbf47d06a60f45b9))
* **deps:** update dependency openai to &gt;=3.26.1,&lt;4 ([0d89f90](https://github.com/Aleph-Alpha-Research/eval-framework/commit/0d89f90d15b60a0a88376258020b94cf1bfc3271))
* **deps:** update dependency pydantic to &gt;=2.14.0,&lt;3 ([5b327f3](https://github.com/Aleph-Alpha-Research/eval-framework/commit/5b327f3fdb2c50f59aa409088d6415639ac50583))

## [0.15.3](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.15.2...v0.15.3) (2026-10-11)


### Bug Fixes

* **deps:** update dependency boto3 to &gt;=1.43.109,&lt;2 ([a94ab1e](https://github.com/Aleph-Alpha-Research/eval-framework/commit/a94ab1ea7e1fb351e809a09f7998f161114dc6ad))

## [0.15.2](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.15.1...v0.15.2) (2026-10-10)


### Bug Fixes

* **deps:** update dependency openai to &gt;=3.26.0,&lt;4 ([73b2af9](https://github.com/Aleph-Alpha-Research/eval-framework/commit/73b2af9bc52a311450c12e552241c9e84072e322))

## [0.15.1](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.15.0...v0.15.1) (2026-10-08)


### Documentation

* update hash directory ([5ea00ee](https://github.com/Aleph-Alpha-Research/eval-framework/commit/5ea00eec14cfb4f90a403558e59a6fabb33a9428))
* update task/benchmark paths ([e559d97](https://github.com/Aleph-Alpha-Research/eval-framework/commit/e559d97485a8e0cfc4cc520e1d9804049e172a9f))

## [0.15.0](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.14.4...v0.15.0) (2026-10-07)


### ⚠ BREAKING CHANGES

* **llm:** remove hardcoded OpenAI and DeepSeek model aliases

### Code Refactoring

* **llm:** remove hardcoded OpenAI and DeepSeek model aliases ([16199e2](https://github.com/Aleph-Alpha-Research/eval-framework/commit/16199e237b1c49d256bcdeb5c1f6c78d16c839b1))

## [0.14.4](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.14.3...v0.14.4) (2026-10-06)


### Bug Fixes

* **deps:** update dependency boto3 to &gt;=1.43.108,&lt;2 ([ecbff6c](https://github.com/Aleph-Alpha-Research/eval-framework/commit/ecbff6ca631750f3b4ac0046c8803f0911f5ec34))
* **deps:** update dependency openai to &gt;=3.24.0,&lt;4 ([2b4d6fa](https://github.com/Aleph-Alpha-Research/eval-framework/commit/2b4d6fa8ee7ad4c22d813ee594363165bd44e624))

## [0.14.3](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.14.2...v0.14.3) (2026-10-05)


### Bug Fixes

* **deps:** update dependency boto3 to &gt;=1.43.106,&lt;2 ([86bc1d0](https://github.com/Aleph-Alpha-Research/eval-framework/commit/86bc1d09e63b5d498a632a1dd82295480f14abe7))
* **deps:** update dependency boto3 to &gt;=1.43.107,&lt;2 ([5c90522](https://github.com/Aleph-Alpha-Research/eval-framework/commit/5c905221849b9c8d8aa3dea7deed4b236609b1fd))
* **deps:** update dependency openai to &gt;=3.23.0,&lt;4 ([3cca92d](https://github.com/Aleph-Alpha-Research/eval-framework/commit/3cca92dac10a84d8d2b57168a3c7134a507fa806))
* **deps:** update dependency python-dotenv to &gt;=1.2.4,&lt;2 ([af46acc](https://github.com/Aleph-Alpha-Research/eval-framework/commit/af46accc55cd112a3377c39d034dc5aec81c4bfb))
* **deps:** update dependency torch to &gt;=2.14.1,&lt;3 ([0ab9d16](https://github.com/Aleph-Alpha-Research/eval-framework/commit/0ab9d1687eb093b0b12f70c7bae53c199fd506fc))

## [0.14.2](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.14.1...v0.14.2) (2026-10-03)


### Bug Fixes

* **deps:** update dependency boto3 to &gt;=1.43.105,&lt;2 ([879262b](https://github.com/Aleph-Alpha-Research/eval-framework/commit/879262b913e9cfb77154cb9e1dfc6d6997fb41cf))
* **deps:** update dependency openai to &gt;=3.22.0,&lt;4 ([3b0839e](https://github.com/Aleph-Alpha-Research/eval-framework/commit/3b0839e6f73835217b3c9cc3ddac9dbc51f26a56))
* **deps:** update dependency openai to &gt;=3.22.1,&lt;4 ([773e0ed](https://github.com/Aleph-Alpha-Research/eval-framework/commit/773e0ede6d8233df66a3ed8dc3bb7591d48f6155))

## [0.14.1](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.14.0...v0.14.1) (2026-10-02)


### Bug Fixes

* **deps:** update dependency boto3 to &gt;=1.43.104,&lt;2 ([2d4a6d4](https://github.com/Aleph-Alpha-Research/eval-framework/commit/2d4a6d48f46afc3424da98a788d2d6d2097b72cd))
* **deps:** update dependency llm-sandbox to v0.3.45 ([ad5cbe7](https://github.com/Aleph-Alpha-Research/eval-framework/commit/ad5cbe724256fde14fe6ca28913c6c8952bdc621))
* **deps:** update dependency openai to &gt;=3.20.0,&lt;4 ([d8826f2](https://github.com/Aleph-Alpha-Research/eval-framework/commit/d8826f2d9b8a35ed954ee633516ecd95f93d9c3f))

## [0.14.0](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.13.12...v0.14.0) (2026-10-01)


### ⚠ BREAKING CHANGES

* user-prompt-suffix removed

### Features

* user-prompt-suffix removed ([2c9ea92](https://github.com/Aleph-Alpha-Research/eval-framework/commit/2c9ea9290190beba303ea065a5aca5a5ea54eb39))


### Bug Fixes

* composed benchmarks respect user prompt suffix ([995728c](https://github.com/Aleph-Alpha-Research/eval-framework/commit/995728c258d5af8dd165159576e3c04d659141e3))

## [0.13.12](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.13.11...v0.13.12) (2026-09-29)


### Bug Fixes

* **deps:** update dependency boto3 to &gt;=1.43.103,&lt;2 ([5826994](https://github.com/Aleph-Alpha-Research/eval-framework/commit/58269948a1d3a4e9ea613b3db2ff66c410331598))

## [0.13.11](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.13.10...v0.13.11) (2026-09-28)


### Bug Fixes

* **deps:** update dependency boto3 to &gt;=1.43.102,&lt;2 ([7dd8570](https://github.com/Aleph-Alpha-Research/eval-framework/commit/7dd857086d634f7e23dae0633463c15667b46d4e))
* **deps:** update dependency google-crc32c to &gt;=1.9.0,&lt;2 ([c119841](https://github.com/Aleph-Alpha-Research/eval-framework/commit/c119841b229be6179f645bf0cd15f47341c54ab7))

## [0.13.10](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.13.9...v0.13.10) (2026-09-27)


### Bug Fixes

* **deps:** update dependency boto3 to &gt;=1.43.101,&lt;2 ([2988813](https://github.com/Aleph-Alpha-Research/eval-framework/commit/298881374c3a31f80e073c4ec0af357de303bd5b))
* **deps:** update dependency openai to &gt;=3.19.1,&lt;4 ([163a931](https://github.com/Aleph-Alpha-Research/eval-framework/commit/163a931007af000a65efa1260cc0c32b0934ee7b))
* **deps:** update dependency openai to &gt;=3.19.2,&lt;4 ([6b6001c](https://github.com/Aleph-Alpha-Research/eval-framework/commit/6b6001c5dde9a119b4183247f4374742c0fc27c1))

## [0.13.9](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.13.8...v0.13.9) (2026-09-26)


### Features

* system prompt can change per benchmark item ([fc3d870](https://github.com/Aleph-Alpha-Research/eval-framework/commit/fc3d870133bff7702267aed75073d9ecb941917d))


### Bug Fixes

* **deps:** update dependency boto3 to &gt;=1.43.100,&lt;2 ([2df473f](https://github.com/Aleph-Alpha-Research/eval-framework/commit/2df473fd3a60865cd9f587498259082939ff1f2e))
* **deps:** update dependency openai to &gt;=3.17.0,&lt;4 ([ef8fce2](https://github.com/Aleph-Alpha-Research/eval-framework/commit/ef8fce2f7ed2a873bcc74f3c965eb01b77081ec4))
* **deps:** update dependency openai to &gt;=3.18.0,&lt;4 ([129fd2b](https://github.com/Aleph-Alpha-Research/eval-framework/commit/129fd2bbcab7b59f2cff79bd3a920238b3a4fff9))
* **deps:** update dependency openai to &gt;=3.19.0,&lt;4 ([85e5337](https://github.com/Aleph-Alpha-Research/eval-framework/commit/85e533777f4aa994a0f67bc9a83c9f8897450f14))

## [0.13.8](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.13.7...v0.13.8) (2026-09-25)


### Bug Fixes

* **deps:** update dependency boto3 to &gt;=1.43.99,&lt;2 ([8033d80](https://github.com/Aleph-Alpha-Research/eval-framework/commit/8033d805503e143bc1b031a0887ef00778ad06b3))

## [0.13.7](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.13.6...v0.13.7) (2026-09-23)


### Features

* add BitsPerByteVariants (prefix/prior/corpus BPB) ([b8faad4](https://github.com/Aleph-Alpha-Research/eval-framework/commit/b8faad4f5120ca495bc20b30118a2ec2b6029d31))

## [0.13.6](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.13.5...v0.13.6) (2026-09-22)


### Features

* interface surface of math_reasoning allows for reuse outside of ([533e3cd](https://github.com/Aleph-Alpha-Research/eval-framework/commit/533e3cd2aa59fda375140ff93a67027c71286a53))


### Bug Fixes

* **deps:** update dependency boto3 to &gt;=1.43.98,&lt;2 ([a9c6ba7](https://github.com/Aleph-Alpha-Research/eval-framework/commit/a9c6ba7df4eaeae3d5043b5a68d2338783abe869))
* **deps:** update dependency openai to &gt;=3.16.2,&lt;4 ([c53b08a](https://github.com/Aleph-Alpha-Research/eval-framework/commit/c53b08a79acfa4170a8c049fcf6e4b7dc9f4b240))

## [0.13.5](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.13.4...v0.13.5) (2026-09-21)


### Bug Fixes

* **deps:** update dependency boto3 to &gt;=1.43.97,&lt;2 ([6d5d422](https://github.com/Aleph-Alpha-Research/eval-framework/commit/6d5d422aa896bcb3d1e05d31fb095a1a83e78653))
* **deps:** update dependency openai to &gt;=3.15.0,&lt;4 ([5c2e1b6](https://github.com/Aleph-Alpha-Research/eval-framework/commit/5c2e1b6a10fb20f8eb643b7124c137f2f98d2e55))

## [0.13.4](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.13.3...v0.13.4) (2026-09-20)


### Bug Fixes

* **deps:** update dependency boto3 to &gt;=1.43.96,&lt;2 ([ffb24d1](https://github.com/Aleph-Alpha-Research/eval-framework/commit/ffb24d1888eca3a60076af643bcd4a0dde1bb53c))

## [0.13.3](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.13.2...v0.13.3) (2026-09-19)


### Features

* gpqa de cot ([47dc32a](https://github.com/Aleph-Alpha-Research/eval-framework/commit/47dc32a1b612f9ce60fb694e443703de0bbe9f27))
* SubjectColumn supports default column ([88da00d](https://github.com/Aleph-Alpha-Research/eval-framework/commit/88da00d0f3a74dcbcfb7000be6f618616317b969))


### Bug Fixes

* **deps:** update dependency boto3 to &gt;=1.43.95,&lt;2 ([ee93090](https://github.com/Aleph-Alpha-Research/eval-framework/commit/ee930908432900bcfbad765a3b50ff7097dc386d))
* **deps:** update dependency openai to &gt;=3.14.1,&lt;4 ([5d7e62f](https://github.com/Aleph-Alpha-Research/eval-framework/commit/5d7e62fc0473b07e2ac73c57c4a92fe3dfeef83b))

## [0.13.2](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.13.1...v0.13.2) (2026-09-18)


### Bug Fixes

* **deps:** update dependency boto3 to &gt;=1.43.94,&lt;2 ([a3215cc](https://github.com/Aleph-Alpha-Research/eval-framework/commit/a3215ccf9fce241067f604cd2aee70e8d8b35e84))
* **deps:** update dependency openai to &gt;=3.14.0,&lt;4 ([61bfbab](https://github.com/Aleph-Alpha-Research/eval-framework/commit/61bfbab75253c4dd640ad2952d9ecbbb662db7c9))
* **metrics:** replace undecodable bytes in multipl-e sandbox output ([8092db6](https://github.com/Aleph-Alpha-Research/eval-framework/commit/8092db665ff84392c5b296cfea1de9edb77bb58e))
* replace undecodable bytes in python sandbox output ([b44d0b0](https://github.com/Aleph-Alpha-Research/eval-framework/commit/b44d0b0c74bb3d0341febdf8cb50b5f90e1e34c6))

## [0.13.1](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.13.0...v0.13.1) (2026-09-17)


### Bug Fixes

* **metrics:** cap sandbox memory for multipl-e code assertion ([163678e](https://github.com/Aleph-Alpha-Research/eval-framework/commit/163678e4a477a46ae607d41af4c64e14fc6f87a4))

## [0.13.0](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.12.0...v0.13.0) (2026-09-16)


### ⚠ BREAKING CHANGES

* MedQAMC_OLMES migrated to compose style; Removed unregisted
* Fewshot extracted into own policy

### Features

* add German instruct code benchmarks ([3169a0e](https://github.com/Aleph-Alpha-Research/eval-framework/commit/3169a0e258fc88cf020e16b72439337c75b45869))
* evaluate metrics concurrently up to their worker limit ([bdf096a](https://github.com/Aleph-Alpha-Research/eval-framework/commit/bdf096a5223144ef8d5951b5e8712e9916913c73))


### Code Refactoring

* Fewshot extracted into own policy ([43f26da](https://github.com/Aleph-Alpha-Research/eval-framework/commit/43f26da62bb298a13d61fd5788e907391305799e))
* MedQAMC_OLMES migrated to compose style; Removed unregisted ([0b47f2a](https://github.com/Aleph-Alpha-Research/eval-framework/commit/0b47f2abd45f3f818bb985e2020f749ad9fee6e9))

## [0.12.0](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.11.16...v0.12.0) (2026-09-15)


### ⚠ BREAKING CHANGES

* MMLU migrated to composed style except MMLU_COT

### Features

* initial_prompt may depend on subject ([ffa74b2](https://github.com/Aleph-Alpha-Research/eval-framework/commit/ffa74b2a912e284dc30b4ccae46d7c22ecfa433c))
* report finish reasons as per-benchmark FinishReason metric ([3f03caa](https://github.com/Aleph-Alpha-Research/eval-framework/commit/3f03caaf7545bfab05541d3bd2bacc246fe5d6c9))


### Bug Fixes

* **deps:** update dependency boto3 to &gt;=1.43.93,&lt;2 ([3cafac5](https://github.com/Aleph-Alpha-Research/eval-framework/commit/3cafac52ea309bf916efeb953f94924a7acdc8ee))


### Code Refactoring

* MMLU migrated to composed style except MMLU_COT ([44f29cf](https://github.com/Aleph-Alpha-Research/eval-framework/commit/44f29cffe39cfbcf22ac72854bb8341839ebd61c))

## [0.11.16](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.11.15...v0.11.16) (2026-09-14)


### Bug Fixes

* **deps:** update dependency boto3 to &gt;=1.43.92,&lt;2 ([9a56951](https://github.com/Aleph-Alpha-Research/eval-framework/commit/9a5695160c1ca5f54541a709a8ed0d74e2ca1cf5))
* **deps:** update dependency openai to &gt;=3.13.0,&lt;4 ([07b162f](https://github.com/Aleph-Alpha-Research/eval-framework/commit/07b162fe19c5832b37aee1d62b33f8e9ccbfda5a))

## [0.11.15](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.11.14...v0.11.15) (2026-09-13)


### Bug Fixes

* **deps:** update dependency accelerate to &gt;=1.15.0,&lt;2 ([b02b601](https://github.com/Aleph-Alpha-Research/eval-framework/commit/b02b60176965fd8fe911b71561370064392a8f0d))
* **deps:** update dependency boto3 to &gt;=1.43.91,&lt;2 ([d89fac8](https://github.com/Aleph-Alpha-Research/eval-framework/commit/d89fac8b54ea73564e5da9a18c67eee30ce68aa4))
* **deps:** update dependency openai to &gt;=3.11.0,&lt;4 ([96e299a](https://github.com/Aleph-Alpha-Research/eval-framework/commit/96e299a03100c96563faa8ac6ce69ea5dcb470d2))
* **deps:** update dependency psycopg2-binary to &gt;=2.9.13,&lt;3 ([f3cf17d](https://github.com/Aleph-Alpha-Research/eval-framework/commit/f3cf17d5ea6b79274401e1ec7c54dbb4e2aea688))

## [0.11.14](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.11.13...v0.11.14) (2026-09-12)


### Bug Fixes

* **deps:** update dependency boto3 to &gt;=1.43.90,&lt;2 ([736cc5e](https://github.com/Aleph-Alpha-Research/eval-framework/commit/736cc5e4e74f7c088af52d197e560ecc33b4a45e))
* **deps:** update dependency openai to &gt;=3.10.0,&lt;4 ([9ca238c](https://github.com/Aleph-Alpha-Research/eval-framework/commit/9ca238c5f3cbba6a50975cd57d1e63473a7aad4d))
* **deps:** update dependency wandb to &gt;=0.30.0,&lt;1 ([487d4ca](https://github.com/Aleph-Alpha-Research/eval-framework/commit/487d4ca20ecf00f4fba8f2fcbc3d7d985ddc453d))

## [0.11.13](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.11.12...v0.11.13) (2026-09-11)


### Bug Fixes

* num_samples filters per subject if using composed benchmarks ([142db71](https://github.com/Aleph-Alpha-Research/eval-framework/commit/142db717342756ade740d5826d8409c3c1091cfb))

## [0.11.12](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.11.11...v0.11.12) (2026-09-10)


### Bug Fixes

* **deps:** update dependency numpy to &gt;=2.5.3 ([28165fa](https://github.com/Aleph-Alpha-Research/eval-framework/commit/28165fa5baf4b768a0e64d2802156cb368b930aa))
* **ifeval:** drop key-specific kwargs hotfixes and normalise None kwargs ([50e3cc2](https://github.com/Aleph-Alpha-Research/eval-framework/commit/50e3cc2e317eeb100b7f5860ac6c3055cce9d60b))

## [0.11.11](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.11.10...v0.11.11) (2026-09-09)


### Features

* add MMLU-Pro + GPQA v2 with more lenient parsing and no stop sequences ([23f512a](https://github.com/Aleph-Alpha-Research/eval-framework/commit/23f512acd75042928e6cc7cc9a021731d58b0150))
* support structured output in OpenAIModel ([f59af77](https://github.com/Aleph-Alpha-Research/eval-framework/commit/f59af771357e3dad5d3c0dbea4d0d6d2bcae7e31))

## [0.11.10](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.11.9...v0.11.10) (2026-09-08)


### Features

* humaneval plus task copying humaneval ([5cd00b8](https://github.com/Aleph-Alpha-Research/eval-framework/commit/5cd00b89c3acf87c1836dda499dbe26ba26d5cf3))


### Bug Fixes

* **deps:** update dependency boto3 to &gt;=1.43.89,&lt;2 ([6630e1b](https://github.com/Aleph-Alpha-Research/eval-framework/commit/6630e1b1ff03397c0727d83f775dca60a7899497))
* keep None values in `judge_model_args` ([3802285](https://github.com/Aleph-Alpha-Research/eval-framework/commit/38022853beb2274dac8d0f52f9d0b643356c4834))

## [0.11.9](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.11.8...v0.11.9) (2026-09-07)


### Bug Fixes

* **deps:** update dependency boto3 to &gt;=1.43.88,&lt;2 ([c257516](https://github.com/Aleph-Alpha-Research/eval-framework/commit/c2575161b00e095b41073f384a9e5457091e35ea))
* **deps:** update dependency openai to &gt;=3.8.0,&lt;4 ([79a0223](https://github.com/Aleph-Alpha-Research/eval-framework/commit/79a022326ded1c5a295be418a6b9dd985b7f152b))

## [0.11.8](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.11.7...v0.11.8) (2026-09-06)


### Bug Fixes

* **deps:** update dependency boto3 to &gt;=1.43.87,&lt;2 ([29a10bc](https://github.com/Aleph-Alpha-Research/eval-framework/commit/29a10bcc0f9a1814683083d7ac0d66406084e401))
* **deps:** update dependency lxml to &gt;=6.1.3,&lt;7 ([24f6253](https://github.com/Aleph-Alpha-Research/eval-framework/commit/24f6253e9e815e8f3a280760791cc991723923bf))
* **deps:** update dependency torch to &gt;=2.14.0,&lt;3 ([41640ec](https://github.com/Aleph-Alpha-Research/eval-framework/commit/41640ec4169ca5bf7b11988424233b9997885934))

## [0.11.7](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.11.6...v0.11.7) (2026-09-05)


### Features

* additionally compute micro averages ([a845c6f](https://github.com/Aleph-Alpha-Research/eval-framework/commit/a845c6f49de7c91e6e7c97612d37aa6c5064e35c))


### Bug Fixes

* **deps:** update dependency boto3 to &gt;=1.43.86,&lt;2 ([2ccc7da](https://github.com/Aleph-Alpha-Research/eval-framework/commit/2ccc7dad85fa0af562c05ea85faedc2b85dc8b90))
* **deps:** update dependency openai to &gt;=3.7.0,&lt;4 ([5f92c66](https://github.com/Aleph-Alpha-Research/eval-framework/commit/5f92c6604aab3f7de31049900ec7b02b28d54b69))

## [0.11.6](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.11.5...v0.11.6) (2026-09-04)


### Bug Fixes

* **deps:** update dependency boto3 to &gt;=1.43.85,&lt;2 ([8e349c9](https://github.com/Aleph-Alpha-Research/eval-framework/commit/8e349c984e0fc55d7860d51ad27c233b80236a25))

## [0.11.5](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.11.4...v0.11.5) (2026-09-03)


### Features

* optional initial prompt for composed benchmarks ([66b32d2](https://github.com/Aleph-Alpha-Research/eval-framework/commit/66b32d2e3bcfde96db0a4c236668e5308eb72172))

## [0.11.4](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.11.3...v0.11.4) (2026-09-01)


### Bug Fixes

* **deps:** update dependency boto3 to &gt;=1.43.83,&lt;2 ([fc3e38a](https://github.com/Aleph-Alpha-Research/eval-framework/commit/fc3e38ad0f9cbed442bb753551ba4a81f72014d9))
* **deps:** update dependency openai to &gt;=3.6.0,&lt;4 ([997e7df](https://github.com/Aleph-Alpha-Research/eval-framework/commit/997e7df9c670e318849b1b6ddbfbf375327e72d9))
* **deps:** update dependency pydantic to &gt;=2.13.5,&lt;3 ([0c041b5](https://github.com/Aleph-Alpha-Research/eval-framework/commit/0c041b5a7b319958a35cef80cdf60827e33bc926))
* multiple new lines at the end of markdown file removed ([0c05bac](https://github.com/Aleph-Alpha-Research/eval-framework/commit/0c05bac6b02ff63d5ec1b25163ef56573f61b2cc))

## [0.11.3](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.11.2...v0.11.3) (2026-08-31)


### Bug Fixes

* **deps:** update dependency boto3 to &gt;=1.43.81,&lt;2 ([494bf73](https://github.com/Aleph-Alpha-Research/eval-framework/commit/494bf739a68d9ff6d63eb7788785fdf43b094f89))
* **deps:** update dependency boto3 to &gt;=1.43.82,&lt;2 ([b676545](https://github.com/Aleph-Alpha-Research/eval-framework/commit/b6765457edf6f6c306f79586e66cdc736c3962d3))
* **deps:** update dependency openai to &gt;=3.4.0,&lt;4 ([32cc852](https://github.com/Aleph-Alpha-Research/eval-framework/commit/32cc8529f8b63868b8a8870dbc824251f90c1010))
* **deps:** update dependency openai to &gt;=3.5.0,&lt;4 ([0c5d52d](https://github.com/Aleph-Alpha-Research/eval-framework/commit/0c5d52df559601d6e996809f488c61ef917395d2))
* **deps:** update dependency wandb to &gt;=0.29.0,&lt;1 ([dca5263](https://github.com/Aleph-Alpha-Research/eval-framework/commit/dca52639aa9a45aeb60eb6495392ec2ebaf79d11))

## [0.11.2](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.11.1...v0.11.2) (2026-08-29)


### Features

* **metrics:** add Bayesian accuracy ([7332bfa](https://github.com/Aleph-Alpha-Research/eval-framework/commit/7332bfa56d128c431c910f1eeb23a0eaf2e89857))


### Bug Fixes

* **deps:** update dependency boto3 to &gt;=1.43.80,&lt;2 ([0bee8ff](https://github.com/Aleph-Alpha-Research/eval-framework/commit/0bee8ff8d92ad44724f5ffde9cd98c7a07b2e022))

## [0.11.1](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.11.0...v0.11.1) (2026-08-28)


### Features

* record reasoning text and finish_reason per sample ([51e92ce](https://github.com/Aleph-Alpha-Research/eval-framework/commit/51e92ce093ffc21edd0c15dc2d837854367b353c))


### Bug Fixes

* **deps:** update dependency boto3 to &gt;=1.43.79,&lt;2 ([2f0fc79](https://github.com/Aleph-Alpha-Research/eval-framework/commit/2f0fc79f6039cab82123d0556221621811c94317))

## [0.11.0](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.10.12...v0.11.0) (2026-08-27)


### ⚠ BREAKING CHANGES

* drop prompt and response from results.jsonl

### Code Refactoring

* drop prompt and response from results.jsonl ([da03728](https://github.com/Aleph-Alpha-Research/eval-framework/commit/da03728590a614b466ba5cb404e8c11b4599a750))

## [0.10.12](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.10.11...v0.10.12) (2026-08-26)


### Features

* dataset revision documented for benchmarks implemented using ([85c8ba7](https://github.com/Aleph-Alpha-Research/eval-framework/commit/85c8ba787e280e14449fd82577c59b86351e4314))


### Bug Fixes

* **deps:** update dependency boto3 to &gt;=1.43.77,&lt;2 ([16e6a5c](https://github.com/Aleph-Alpha-Research/eval-framework/commit/16e6a5cdd2c1960820653a3079afd1ccc2dca26e))
* **deps:** update dependency boto3 to &gt;=1.43.78,&lt;2 ([6ad844e](https://github.com/Aleph-Alpha-Research/eval-framework/commit/6ad844e04bf81b06b4e565fbab4529c649eb9717))
* **deps:** update dependency scipy to &gt;=1.18.1,&lt;2 ([0546a54](https://github.com/Aleph-Alpha-Research/eval-framework/commit/0546a54cbb4f635b705a524cebce5ede4ccf977b))

## [0.10.11](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.10.10...v0.10.11) (2026-08-24)


### Bug Fixes

* **deps:** update dependency boto3 to &gt;=1.43.76,&lt;2 ([9d289f1](https://github.com/Aleph-Alpha-Research/eval-framework/commit/9d289f1270538e8c2345b8532e29e208656df197))

## [0.10.10](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.10.9...v0.10.10) (2026-08-23)


### Bug Fixes

* **deps:** update dependency boto3 to &gt;=1.43.75,&lt;2 ([d62876b](https://github.com/Aleph-Alpha-Research/eval-framework/commit/d62876b5501b6840d1d0973bde5526188563ba00))
* **deps:** update dependency lxml to &gt;=6.1.2,&lt;7 ([d869008](https://github.com/Aleph-Alpha-Research/eval-framework/commit/d86900870640757d35b52550defa53d591b2269e))
* **deps:** update dependency openai to &gt;=3.3.1,&lt;4 ([2caee96](https://github.com/Aleph-Alpha-Research/eval-framework/commit/2caee96b8a8e7214b8bd3597aa8e9d36745ff0ce))

## [0.10.9](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.10.8...v0.10.9) (2026-08-22)


### Bug Fixes

* **deps:** update dependency boto3 to &gt;=1.43.74,&lt;2 ([878c9bf](https://github.com/Aleph-Alpha-Research/eval-framework/commit/878c9bf59ea40d084ba00caf9420ce16414f99fa))
* **deps:** update dependency openai to &gt;=3.3.0,&lt;4 ([a6b73cc](https://github.com/Aleph-Alpha-Research/eval-framework/commit/a6b73cc329d9aeeafef1f4c059aeba38c2f89d38))

## [0.10.8](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.10.7...v0.10.8) (2026-08-21)


### Bug Fixes

* **deps:** update dependency boto3 to &gt;=1.43.73,&lt;2 ([8248f49](https://github.com/Aleph-Alpha-Research/eval-framework/commit/8248f49ab3b92d20be41108706441b72eef2b01a))
* **deps:** update dependency openai to &gt;=3.2.0,&lt;4 ([0e00687](https://github.com/Aleph-Alpha-Research/eval-framework/commit/0e0068779bd98d65e807df76c5a650da505d4107))
* **deps:** update dependency tiktoken to &gt;=0.14.0,&lt;1 ([605ba39](https://github.com/Aleph-Alpha-Research/eval-framework/commit/605ba39d22453f23a31574eed61fc93d27440175))

## [0.10.7](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.10.6...v0.10.7) (2026-08-20)


### Features

* make unavailable metrics always return nan rather than none ([dca088b](https://github.com/Aleph-Alpha-Research/eval-framework/commit/dca088b1a97dc1f099f4f73418f95d595dff7e31))


### Bug Fixes

* **deps:** update dependency python-dotenv to &gt;=1.2.3,&lt;2 ([08d6b61](https://github.com/Aleph-Alpha-Research/eval-framework/commit/08d6b619ddd854e90ccc73d8dff19d035b76893b))

## [0.10.6](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.10.5...v0.10.6) (2026-08-19)


### Features

* rename HumanEvalNL to V2 ([0f5007f](https://github.com/Aleph-Alpha-Research/eval-framework/commit/0f5007f8c2d1f41208549e5231f4918fbafc2681))


### Bug Fixes

* close few-shot fences on new line; close python block in ground truth ([0fea46a](https://github.com/Aleph-Alpha-Research/eval-framework/commit/0fea46a91fb990f83b06156de3dc9bf3935e0e8c))

## [0.10.5](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.10.4...v0.10.5) (2026-08-18)


### Features

* add token completion metric to all completion tasks ([d4ec1e6](https://github.com/Aleph-Alpha-Research/eval-framework/commit/d4ec1e66aa0931fcc824302b4e992150652034c9))
* **metrics:** add NumCompletionTokens metric ([e9dd943](https://github.com/Aleph-Alpha-Research/eval-framework/commit/e9dd943488aa0b9d3068cf42162dbd5eddf7faf6))
* **metrics:** add NumReasoningTokens metric ([c63a7cc](https://github.com/Aleph-Alpha-Research/eval-framework/commit/c63a7cc79ff69e9955d822112c77b1fa601f9a52))
* reasoning tokens are reported for completion tasks ([d9a14d4](https://github.com/Aleph-Alpha-Research/eval-framework/commit/d9a14d46f2ee3764d8d6bf80a5329f7ca67791e3))

## [0.10.4](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.10.3...v0.10.4) (2026-08-18)


### Bug Fixes

* **deps:** update dependency boto3 to &gt;=1.43.72,&lt;2 ([df04714](https://github.com/Aleph-Alpha-Research/eval-framework/commit/df04714acbe9d50e754b3c3045b8ab0eefa8d7f2))
* **deps:** update dependency openai to &gt;=3.1.0,&lt;4 ([fce73f0](https://github.com/Aleph-Alpha-Research/eval-framework/commit/fce73f0f0d7188f086d7d77f84e4bd083b53ea34))


### Documentation

* Module name removed from documenation ([01cae8c](https://github.com/Aleph-Alpha-Research/eval-framework/commit/01cae8cc69158a3f8368c4b55805c869ef335c51))

## [0.10.3](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.10.2...v0.10.3) (2026-08-17)


### Bug Fixes

* **deps:** update dependency boto3 to &gt;=1.43.71,&lt;2 ([77b16b5](https://github.com/Aleph-Alpha-Research/eval-framework/commit/77b16b5d0c144a29144d9833f401015f58073a11))

## [0.10.2](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.10.1...v0.10.2) (2026-08-16)


### Features

* coding tasks end with new lines ([a44de91](https://github.com/Aleph-Alpha-Research/eval-framework/commit/a44de917840ae4f19434a589b43670c16687e6f3))
* concat formatter that never strips ([70a1cdd](https://github.com/Aleph-Alpha-Research/eval-framework/commit/70a1cddecb8b07702d74dfc1bfa05005a74993a6))
* humaneval bpb task with fences ([3d62a85](https://github.com/Aleph-Alpha-Research/eval-framework/commit/3d62a854b8b0306cdf279a74de3e7b464e367c21))
* humaneval de bpb task has code fences ([333e65f](https://github.com/Aleph-Alpha-Research/eval-framework/commit/333e65f9b73388baf7a983c04dadfdab9f26e977))


### Bug Fixes

* **deps:** update dependency boto3 to &gt;=1.43.69,&lt;2 ([75c41a7](https://github.com/Aleph-Alpha-Research/eval-framework/commit/75c41a7f3d3fc32baf8b4cfd46890602566dc537))
* **deps:** update dependency boto3 to &gt;=1.43.70,&lt;2 ([0b96e13](https://github.com/Aleph-Alpha-Research/eval-framework/commit/0b96e1359c87be390e963b788f2706966a04926f))
* **deps:** update dependency nltk to &gt;=3.10.3,&lt;4 ([b3a00e4](https://github.com/Aleph-Alpha-Research/eval-framework/commit/b3a00e47a87e15c6961e3b3176be92517e86df5f))
* **deps:** update dependency openai to &gt;=2.54.0,&lt;3 ([1137609](https://github.com/Aleph-Alpha-Research/eval-framework/commit/113760951a1d990800b2443fae0d3483cf29d22c))
* **deps:** update dependency openai to v3 ([71e1e75](https://github.com/Aleph-Alpha-Research/eval-framework/commit/71e1e75ad7e1a7bef68b89b435c44f305f807eb8))
* **deps:** update dependency wandb to &gt;=0.28.2,&lt;1 ([3a84f83](https://github.com/Aleph-Alpha-Research/eval-framework/commit/3a84f8360694985fba5f901648c878b52a1138d5))
* stop judge_model_args serializer from mutating the config ([986ff3e](https://github.com/Aleph-Alpha-Research/eval-framework/commit/986ff3e41f3de1e25f91bda6657200ff3bd27167))

## [0.10.1](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.10.0...v0.10.1) (2026-08-14)


### Bug Fixes

* **deps:** update dependency boto3 to &gt;=1.43.66,&lt;2 ([5a1eca0](https://github.com/Aleph-Alpha-Research/eval-framework/commit/5a1eca07fe46215c14c0b3b5e9d374001edc800c))
* **deps:** update dependency boto3 to &gt;=1.43.68,&lt;2 ([030d528](https://github.com/Aleph-Alpha-Research/eval-framework/commit/030d528c1b8316422a2f4951c8c7b839f4042f50))
* never_strip is adhered to in user messages ([89f6c18](https://github.com/Aleph-Alpha-Research/eval-framework/commit/89f6c189f9654d9285c0b3183999764614a1750f))

## [0.10.0](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.9.3...v0.10.0) (2026-08-13)


### ⚠ BREAKING CHANGES

* perturbations removed

### Features

* perturbations removed ([842e1a0](https://github.com/Aleph-Alpha-Research/eval-framework/commit/842e1a072099fa8b5c4e307cc8b35012f0246d16))
* register tasks from directory ([9cf932c](https://github.com/Aleph-Alpha-Research/eval-framework/commit/9cf932c168cc89177cf3ad455169e2191716315d))


### Bug Fixes

* **deps:** update dependency numpy to &gt;=2.5.2 ([6e0d22d](https://github.com/Aleph-Alpha-Research/eval-framework/commit/6e0d22da4cd2acf5d3055d03fe7c593e717377cc))
* ruff linting issues in test_user_task_registration.py ([8ea01b4](https://github.com/Aleph-Alpha-Research/eval-framework/commit/8ea01b4b3f3e58e33874b17b4fdaae5dfe05db1f))

## [0.9.3](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.9.2...v0.9.3) (2026-08-11)


### Features

* add ellamind tasks ([c78cb4a](https://github.com/Aleph-Alpha-Research/eval-framework/commit/c78cb4a353e60afcc3e5acc72529552594df50bd))


### Bug Fixes

* **deps:** update dependency spacy to &gt;=3.8.15,&lt;4 ([b9ed207](https://github.com/Aleph-Alpha-Research/eval-framework/commit/b9ed20705c0cf5ad216a287c0d35d792be245c2f))

## [0.9.2](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.9.1...v0.9.2) (2026-08-10)


### Bug Fixes

* **deps:** update dependency nltk to &gt;=3.10.2,&lt;4 ([f07bf95](https://github.com/Aleph-Alpha-Research/eval-framework/commit/f07bf95f08ef897e36c80dd8fe85fa334b1ee194))
* recycle pooled containers to prevent blank exec output ([e1fdb41](https://github.com/Aleph-Alpha-Research/eval-framework/commit/e1fdb41737035f1973bb2e0708415ccb5f0d24ae))
* skip sympy equivalence for candidates too long to be answers ([b45bcf5](https://github.com/Aleph-Alpha-Research/eval-framework/commit/b45bcf581abb126f9de612ae38987c9a66224d6d))

## [0.9.1](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.9.0...v0.9.1) (2026-08-08)


### Features

* registry allows for registering any EvalFactory using add ([a0d3da3](https://github.com/Aleph-Alpha-Research/eval-framework/commit/a0d3da3091f2fb0ca3545ee6cef03467951ae057))


### Bug Fixes

* cast subject filtration to their true types ([2d3dcb1](https://github.com/Aleph-Alpha-Research/eval-framework/commit/2d3dcb1e0c1fb4546fa74482fce3cebbf44372dd))

## [0.9.0](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.8.12...v0.9.0) (2026-08-07)


### ⚠ BREAKING CHANGES

* removing task_class from factory
* get_task removed

### Features

* EvalFramework now has key method ([4af2a54](https://github.com/Aleph-Alpha-Research/eval-framework/commit/4af2a545ae761f0dc61146a415d1a27cae336e7e))


### Bug Fixes

* **deps:** update dependency llm-sandbox to v0.3.43 ([41c7e11](https://github.com/Aleph-Alpha-Research/eval-framework/commit/41c7e11fc0335265f0635009175ea3b91c4f6ecb))
* **deps:** update dependency llm-sandbox to v0.3.44 ([fa1bfac](https://github.com/Aleph-Alpha-Research/eval-framework/commit/fa1bfac8276fda0bb7565078cac8eaf0d8a496cf))
* **deps:** update dependency openai to &gt;=2.53.0,&lt;3 ([cec9936](https://github.com/Aleph-Alpha-Research/eval-framework/commit/cec9936dbef2e4971c40078e25ca223966f40557))


### Code Refactoring

* get_task removed ([387d5d2](https://github.com/Aleph-Alpha-Research/eval-framework/commit/387d5d272c9781036d5520cb3fe9fb3a17c0d7e6))
* removing task_class from factory ([c3710bb](https://github.com/Aleph-Alpha-Research/eval-framework/commit/c3710bb54f9e8320476bcd8042c0044010245902))

## [0.8.12](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.8.11...v0.8.12) (2026-08-06)


### Features

* gpqa diamond COT task ([3f31908](https://github.com/Aleph-Alpha-Research/eval-framework/commit/3f31908f1c5c2efd06a7c74f7cdbe88549a1b451))


### Bug Fixes

* **deps:** update dependency llm-sandbox to v0.3.42 ([94205be](https://github.com/Aleph-Alpha-Research/eval-framework/commit/94205bec1eb02c0fab298e04e2d28ec9190d927a))
* removes a second newline in markdown doc when dataset path is provided ([9804b24](https://github.com/Aleph-Alpha-Research/eval-framework/commit/9804b240ea40b7bf97e4b4de7513c8435fc17021))

## [0.8.11](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.8.10...v0.8.11) (2026-08-05)


### Bug Fixes

* **deps:** update dependency nltk to &gt;=3.10.1,&lt;4 ([bb2216c](https://github.com/Aleph-Alpha-Research/eval-framework/commit/bb2216c6473f30539334c42813dc0a2ed480bd2c))

## [0.8.10](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.8.9...v0.8.10) (2026-08-04)


### Bug Fixes

* **deps:** update dependency openai to &gt;=2.52.0,&lt;3 ([11569cf](https://github.com/Aleph-Alpha-Research/eval-framework/commit/11569cf884d4fb859c866250497c805fcd869959))

## [0.8.9](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.8.8...v0.8.9) (2026-08-03)


### Bug Fixes

* **deps:** update dependency openai to &gt;=2.51.0,&lt;3 ([0205b5e](https://github.com/Aleph-Alpha-Research/eval-framework/commit/0205b5e82958e1a0646028b3b8b0d94365deb697))

## [0.8.8](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.8.7...v0.8.8) (2026-08-02)


### Bug Fixes

* **deps:** update dependency mysql-connector-python to v26 ([d7be9f6](https://github.com/Aleph-Alpha-Research/eval-framework/commit/d7be9f645bb1f55e5d18a10484e6cdcebea9bf62))

## [0.8.7](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.8.6...v0.8.7) (2026-08-01)


### Bug Fixes

* **deps:** update dependency datasets to &gt;=5.0.1,&lt;6 ([2d68de7](https://github.com/Aleph-Alpha-Research/eval-framework/commit/2d68de76d8f199932b41d2e64a626ba54b7834fd))
* **deps:** update dependency openai to &gt;=2.50.0,&lt;3 ([fba088d](https://github.com/Aleph-Alpha-Research/eval-framework/commit/fba088d414c39400d08918eb390311b0be97d169))

## [0.8.6](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.8.5...v0.8.6) (2026-07-31)


### Bug Fixes

* **deps:** update dependency openai to &gt;=2.49.0,&lt;3 ([c6f59cb](https://github.com/Aleph-Alpha-Research/eval-framework/commit/c6f59cb6ad7e6a99f1c19103bc455eb4c7dac50a))

## [0.8.5](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.8.4...v0.8.5) (2026-07-29)


### Features

* add registry task_names ([c9f93fe](https://github.com/Aleph-Alpha-Research/eval-framework/commit/c9f93fea14824d6f16a8ad261898c5286baf2ce0))
* construction for markdown documentation moved to factory ([39d448e](https://github.com/Aleph-Alpha-Research/eval-framework/commit/39d448e47a1ca6b899ff8920dfaf1c6c4cbc8b4a))

## [0.8.4](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.8.3...v0.8.4) (2026-07-27)


### Bug Fixes

* **deps:** update dependency sympy to &gt;=1.14.0,&lt;2 ([#541](https://github.com/Aleph-Alpha-Research/eval-framework/issues/541)) ([17cde8c](https://github.com/Aleph-Alpha-Research/eval-framework/commit/17cde8c0bd9406672a4af4a310d3f5945cac1127))

## [0.8.3](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.8.2...v0.8.3) (2026-07-26)


### Bug Fixes

* **deps:** update dependency numpy to &gt;=2.5.1 ([#525](https://github.com/Aleph-Alpha-Research/eval-framework/issues/525)) ([3f4d814](https://github.com/Aleph-Alpha-Research/eval-framework/commit/3f4d81465d8b3a1689f14c85a7a3d67d0f4e4457))
* **deps:** update dependency openai to &gt;=2.48.0,&lt;3 ([#532](https://github.com/Aleph-Alpha-Research/eval-framework/issues/532)) ([c1cb942](https://github.com/Aleph-Alpha-Research/eval-framework/commit/c1cb942274c7ebae759ace46c226c127e78a2594))
* **deps:** update dependency python-iso639 to &gt;=2026.7.23 ([#533](https://github.com/Aleph-Alpha-Research/eval-framework/issues/533)) ([ba1ad4e](https://github.com/Aleph-Alpha-Research/eval-framework/commit/ba1ad4e7b74417ec47a0b3a41946ca66c9bf9ca5))
* fix bugs in new SQUAD ma task ([#408](https://github.com/Aleph-Alpha-Research/eval-framework/issues/408)) ([8fcaa86](https://github.com/Aleph-Alpha-Research/eval-framework/commit/8fcaa86600eb8e12ba66592611e681e883abe2eb))
* revert 0e0139d, do not include language consistency metric results for empty completions ([#529](https://github.com/Aleph-Alpha-Research/eval-framework/issues/529)) ([b5451c4](https://github.com/Aleph-Alpha-Research/eval-framework/commit/b5451c42f257fe7b1f83baa977503416020ecaa6))

## [0.8.2](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.8.1...v0.8.2) (2026-07-23)


### Features

* add MBPP variants following the EvalPlus prompt format ([#518](https://github.com/Aleph-Alpha-Research/eval-framework/issues/518)) ([4c71597](https://github.com/Aleph-Alpha-Research/eval-framework/commit/4c7159709aac3ec44bd3fe24ce04cf046709cb2e))


### Documentation

* clarify dataset license terms in readme ([#516](https://github.com/Aleph-Alpha-Research/eval-framework/issues/516)) ([64f7ad6](https://github.com/Aleph-Alpha-Research/eval-framework/commit/64f7ad6165396686bab2c8b537ffee6c0bb06564))

## [0.8.1](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.8.0...v0.8.1) (2026-07-23)


### Features

* add mathminerva version without double-new-line stop sequence ([#515](https://github.com/Aleph-Alpha-Research/eval-framework/issues/515)) ([ef06284](https://github.com/Aleph-Alpha-Research/eval-framework/commit/ef06284b9b246d0d0905e0334fada29f1d325617))


### Bug Fixes

* **deps:** update dependency torch to &gt;=2.13.0,&lt;3 ([#448](https://github.com/Aleph-Alpha-Research/eval-framework/issues/448)) ([ae5b571](https://github.com/Aleph-Alpha-Research/eval-framework/commit/ae5b571ea279e3b1e383aa46e68b19f4e246fe6b))

## [0.8.0](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.7.2...v0.8.0) (2026-07-23)


### ⚠ BREAKING CHANGES

* remove vLLM dependency and mistral model class ([#494](https://github.com/Aleph-Alpha-Research/eval-framework/issues/494))

### Bug Fixes

* close sandbox container pools instead of at exit ([#495](https://github.com/Aleph-Alpha-Research/eval-framework/issues/495)) ([4f46de2](https://github.com/Aleph-Alpha-Research/eval-framework/commit/4f46de269a875acd0873bd68b5fe254f48c1c3ea))


### Code Refactoring

* remove vLLM dependency and mistral model class ([#494](https://github.com/Aleph-Alpha-Research/eval-framework/issues/494)) ([05c5a1c](https://github.com/Aleph-Alpha-Research/eval-framework/commit/05c5a1cb5a62a00f4b954570566024e2bc733539))

## [0.7.2](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.7.1...v0.7.2) (2026-07-22)


### Bug Fixes

* **deps:** update dependency mistral-common to &gt;=1.11.6,&lt;2 ([#501](https://github.com/Aleph-Alpha-Research/eval-framework/issues/501)) ([5b1e606](https://github.com/Aleph-Alpha-Research/eval-framework/commit/5b1e6061295bdcc76810827a17d9b50ee0dc78ff))
* **deps:** update dependency openai to &gt;=2.46.0,&lt;3 ([#498](https://github.com/Aleph-Alpha-Research/eval-framework/issues/498)) ([34bc6a6](https://github.com/Aleph-Alpha-Research/eval-framework/commit/34bc6a6f3cd5fdaa47b07d0623abe4ec63ba3bdc))
* do not include language consistency metric results for empty completions ([#343](https://github.com/Aleph-Alpha-Research/eval-framework/issues/343)) ([0e0139d](https://github.com/Aleph-Alpha-Research/eval-framework/commit/0e0139d62a3fd13a89109a40d5b083176e4364a9))
* **tests:** expect DatasetNotFoundError for invalid hf revision ([#486](https://github.com/Aleph-Alpha-Research/eval-framework/issues/486)) ([097c5bf](https://github.com/Aleph-Alpha-Research/eval-framework/commit/097c5bff263448b49b63dd6f1ac1818dc3f7df6f))


### Documentation

* update citation year and add version+author to README ([#159](https://github.com/Aleph-Alpha-Research/eval-framework/issues/159)) ([6a2e232](https://github.com/Aleph-Alpha-Research/eval-framework/commit/6a2e232cb61189525d5c6d57a09299432c6ebbc8))

## [0.7.1](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.7.0...v0.7.1) (2026-07-20)


### Bug Fixes

* **deps:** update dependency wandb to &gt;=0.28.1,&lt;1 ([#480](https://github.com/Aleph-Alpha-Research/eval-framework/issues/480)) ([beba946](https://github.com/Aleph-Alpha-Research/eval-framework/commit/beba946f1af25b19fc46d857d349451a2bbb6bb4))

## [0.7.0](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.6.4...v0.7.0) (2026-07-18)


### ⚠ BREAKING CHANGES

* sacrebleu completly removed ([#469](https://github.com/Aleph-Alpha-Research/eval-framework/issues/469))

### Features

* sacrebleu completly removed ([#469](https://github.com/Aleph-Alpha-Research/eval-framework/issues/469)) ([c880eab](https://github.com/Aleph-Alpha-Research/eval-framework/commit/c880eab08ede43c22fb59577a9c3bf6b571a43c0))


### Bug Fixes

* missing revision lockfile declared for mbpp ([#465](https://github.com/Aleph-Alpha-Research/eval-framework/issues/465)) ([e764eba](https://github.com/Aleph-Alpha-Research/eval-framework/commit/e764eba2c2c61fdf03ec0fd2c8224a729a90d601))

## [0.6.4](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.6.3...v0.6.4) (2026-07-15)


### Features

* allow user prompt suffix ([#452](https://github.com/Aleph-Alpha-Research/eval-framework/issues/452)) ([48975fb](https://github.com/Aleph-Alpha-Research/eval-framework/commit/48975fb4f8b29239dd061452489829069a665802))
* register FullTextMMLU task for use in data ablations ([#459](https://github.com/Aleph-Alpha-Research/eval-framework/issues/459)) ([80644d1](https://github.com/Aleph-Alpha-Research/eval-framework/commit/80644d1c6913796e981276a4cee04c07f4d9ba3e))

## [0.6.3](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.6.2...v0.6.3) (2026-07-15)


### Bug Fixes

* limit memory used by code exec sandbox ([#457](https://github.com/Aleph-Alpha-Research/eval-framework/issues/457)) ([c1a154e](https://github.com/Aleph-Alpha-Research/eval-framework/commit/c1a154e04ea9e545a2eb13268939fc8ec0543a6b))
* space prefixing mathminerva bpb tasks ([#454](https://github.com/Aleph-Alpha-Research/eval-framework/issues/454)) ([f8cb91c](https://github.com/Aleph-Alpha-Research/eval-framework/commit/f8cb91c1dce05dc6b7f76cb9930a8f889b1d7029))

## [0.6.2](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.6.1...v0.6.2) (2026-07-12)


### Bug Fixes

* **deps:** update dependency nltk to &gt;=3.10.0,&lt;4 ([#444](https://github.com/Aleph-Alpha-Research/eval-framework/issues/444)) ([74ecafb](https://github.com/Aleph-Alpha-Research/eval-framework/commit/74ecafbaff3dde1bdf89ac4e905fc034f9d77e32))
* **deps:** update dependency tensorboard to v2.21.0 ([#447](https://github.com/Aleph-Alpha-Research/eval-framework/issues/447)) ([acab6da](https://github.com/Aleph-Alpha-Research/eval-framework/commit/acab6da911a4e859441e24448b49802a8edc6eeb))

## [0.6.1](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.6.0...v0.6.1) (2026-07-11)


### Bug Fixes

* **deps:** update dependency mistral-common to &gt;=1.11.5,&lt;2 ([#436](https://github.com/Aleph-Alpha-Research/eval-framework/issues/436)) ([ffe398a](https://github.com/Aleph-Alpha-Research/eval-framework/commit/ffe398af910d3120b3912464c6550988ed4c7a4b))
* **deps:** update dependency wandb to &gt;=0.28.0,&lt;1 ([#439](https://github.com/Aleph-Alpha-Research/eval-framework/issues/439)) ([43b6a83](https://github.com/Aleph-Alpha-Research/eval-framework/commit/43b6a83b69509a8796594ae075c1e2f5e9ccbdd8))

## [0.6.0](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.5.3...v0.6.0) (2026-07-10)


### ⚠ BREAKING CHANGES

* remove dead code from unused benchmarks ([#430](https://github.com/Aleph-Alpha-Research/eval-framework/issues/430))

### Bug Fixes

* **deps:** update dependency openai to &gt;=1.109.1,&lt;3 ([#397](https://github.com/Aleph-Alpha-Research/eval-framework/issues/397)) ([543aeb7](https://github.com/Aleph-Alpha-Research/eval-framework/commit/543aeb72a684218522a06d1c0525c29fef31f6a1))


### Code Refactoring

* remove dead code from unused benchmarks ([#430](https://github.com/Aleph-Alpha-Research/eval-framework/issues/430)) ([4d3d963](https://github.com/Aleph-Alpha-Research/eval-framework/commit/4d3d96392cf4cfd43ca1238d253931bdebb1bc4e))

## [0.5.3](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.5.2...v0.5.3) (2026-06-29)


### Bug Fixes

* corrected path to dataset_revisions ([#419](https://github.com/Aleph-Alpha-Research/eval-framework/issues/419)) ([3f10a3d](https://github.com/Aleph-Alpha-Research/eval-framework/commit/3f10a3daa1bc05ff17328771fcf6b09845b40ea0))

## [0.5.2](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.5.1...v0.5.2) (2026-06-25)


### Bug Fixes

* **deps:** update dependency vllm to &gt;=0.20,&lt;0.21 [security] ([#340](https://github.com/Aleph-Alpha-Research/eval-framework/issues/340)) ([e713438](https://github.com/Aleph-Alpha-Research/eval-framework/commit/e713438dd8b18c73e74024daa57d073a18cd06b5))

## [0.5.1](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.5.0...v0.5.1) (2026-06-24)


### Features

* math english bpb tasks ([#383](https://github.com/Aleph-Alpha-Research/eval-framework/issues/383)) ([4fd7ff6](https://github.com/Aleph-Alpha-Research/eval-framework/commit/4fd7ff6b8849aeddfbfd27a6a5d9c8c3294d50ba))


### Bug Fixes

* add reasoning fixes to Squad_ma and TriviaQA_ma tasks ([#406](https://github.com/Aleph-Alpha-Research/eval-framework/issues/406)) ([f5ffb6d](https://github.com/Aleph-Alpha-Research/eval-framework/commit/f5ffb6d47ce28ba074e200c8b3cf5b65b1bced1f))
* **deps:** update dependency scipy to &gt;=1.18.0,&lt;2 ([#398](https://github.com/Aleph-Alpha-Research/eval-framework/issues/398)) ([519441e](https://github.com/Aleph-Alpha-Research/eval-framework/commit/519441e0710b9efccb5faf8887d586d240479b4e))

## [0.4.0](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.3.8...v0.4.0) (2026-06-19)


### ⚠ BREAKING CHANGES

* narrow task registry to tested tasks ([#318](https://github.com/Aleph-Alpha-Research/eval-framework/issues/318))

### Features

* add MCCompletionStyle task styler ([#373](https://github.com/Aleph-Alpha-Research/eval-framework/issues/373)) ([87854b8](https://github.com/Aleph-Alpha-Research/eval-framework/commit/87854b8d494791e0f73db23b8fb722a93d279739))
* add squad v2 with exact merlin-arthur system prompt ([#376](https://github.com/Aleph-Alpha-Research/eval-framework/issues/376)) ([31557a3](https://github.com/Aleph-Alpha-Research/eval-framework/commit/31557a343d5b002acf907e73c24e83eb8e7657b5))
* per default, we will fail on error ([6fa4f2d](https://github.com/Aleph-Alpha-Research/eval-framework/commit/6fa4f2d7c724502dcd266f9a2fd662a9f13281ec))
* revision registry ([#366](https://github.com/Aleph-Alpha-Research/eval-framework/issues/366)) ([5d4a132](https://github.com/Aleph-Alpha-Research/eval-framework/commit/5d4a132dad4ef19e781ba902bc47a1612a6890b6))


### Bug Fixes

* **deps:** update dependency boto3 to &gt;=1.43.19,&lt;2 ([#327](https://github.com/Aleph-Alpha-Research/eval-framework/issues/327)) ([db3e7ad](https://github.com/Aleph-Alpha-Research/eval-framework/commit/db3e7ad6c76420e116fa8e408b431035a92e9009))
* **deps:** update dependency kubernetes to &gt;=36.0.2,&lt;37 ([#328](https://github.com/Aleph-Alpha-Research/eval-framework/issues/328)) ([893469b](https://github.com/Aleph-Alpha-Research/eval-framework/commit/893469b09fe8cbab867edbc7ba391e1465246510))
* **deps:** update dependency kubernetes to v36 ([#321](https://github.com/Aleph-Alpha-Research/eval-framework/issues/321)) ([41f4cfd](https://github.com/Aleph-Alpha-Research/eval-framework/commit/41f4cfd74e9733a0b663bbd060179b2f5a3e8209))
* **deps:** update dependency mistral-common to &gt;=1.11.3,&lt;2 ([#347](https://github.com/Aleph-Alpha-Research/eval-framework/issues/347)) ([55617c8](https://github.com/Aleph-Alpha-Research/eval-framework/commit/55617c8506b2929b0147dcedd0b0ba6acc95705b))
* **deps:** update dependency pycountry to v26 ([#353](https://github.com/Aleph-Alpha-Research/eval-framework/issues/353)) ([a601fce](https://github.com/Aleph-Alpha-Research/eval-framework/commit/a601fcec7a7667d31934bf7739661052ec500372))
* **deps:** update dependency wandb to &gt;=0.27.2,&lt;1 ([#354](https://github.com/Aleph-Alpha-Research/eval-framework/issues/354)) ([21e22a6](https://github.com/Aleph-Alpha-Research/eval-framework/commit/21e22a6bb028a83cd09806bfe50638f9feaa520d))
* **deps:** update dependency xmltodict to v1 ([#360](https://github.com/Aleph-Alpha-Research/eval-framework/issues/360)) ([03e7b2f](https://github.com/Aleph-Alpha-Research/eval-framework/commit/03e7b2fa80cbb3262042fda8863df75f369dfbb8))
* treat code execution failures as failing samples, not errors ([c39dfe2](https://github.com/Aleph-Alpha-Research/eval-framework/commit/c39dfe27f7e0256f67b2841647d212069654802b))
* unit test reads code execution trace instead of error ([255d4a4](https://github.com/Aleph-Alpha-Research/eval-framework/commit/255d4a40095ec60f426255ece5b99aac31c97dec))


### Documentation

* removing comet from docs ([af3bf5f](https://github.com/Aleph-Alpha-Research/eval-framework/commit/af3bf5fc2ee81a8651995ead4f2fd337f5a615c1))


### Code Refactoring

* narrow task registry to tested tasks ([#318](https://github.com/Aleph-Alpha-Research/eval-framework/issues/318)) ([e876175](https://github.com/Aleph-Alpha-Research/eval-framework/commit/e876175ef8624ee5e1e18b5e4d9131673dc4bf04))

## [0.3.8](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.3.7...v0.3.8) (2026-06-02)


### Features

* pin data sets and enable update mechanism ([#252](https://github.com/Aleph-Alpha-Research/eval-framework/issues/252)) ([c3ef7c9](https://github.com/Aleph-Alpha-Research/eval-framework/commit/c3ef7c93f17ae174385d708d4f30ae3d3defe533))
* renovate bot ([#238](https://github.com/Aleph-Alpha-Research/eval-framework/issues/238)) ([1223a21](https://github.com/Aleph-Alpha-Research/eval-framework/commit/1223a21ccd92b9a767a40d4700382eb377240e8e))
* **vllm:** add local vLLM OpenAI-server backend and GPU tests ([#235](https://github.com/Aleph-Alpha-Research/eval-framework/issues/235)) ([f119c11](https://github.com/Aleph-Alpha-Research/eval-framework/commit/f119c11909edc6b790aca146e65eb6eb23c79eb4))


### Bug Fixes

* **deps:** update dependency accelerate to &gt;=0.34.2,&lt;1 ([#254](https://github.com/Aleph-Alpha-Research/eval-framework/issues/254)) ([7e7f5ab](https://github.com/Aleph-Alpha-Research/eval-framework/commit/7e7f5abd3796b7ff6004a4747b824af6b270f5d2))
* **deps:** update dependency boto3 to &gt;=1.43.16,&lt;2 ([#274](https://github.com/Aleph-Alpha-Research/eval-framework/issues/274)) ([4622a89](https://github.com/Aleph-Alpha-Research/eval-framework/commit/4622a89ec8da9f361fefdb1b40a50270e8f30579))
* **deps:** update dependency boto3 to &gt;=1.43.17,&lt;2 ([#284](https://github.com/Aleph-Alpha-Research/eval-framework/issues/284)) ([56deded](https://github.com/Aleph-Alpha-Research/eval-framework/commit/56deded4f6d5f684b8c7ee16484060a67fce3eaa))
* **deps:** update dependency boto3 to &gt;=1.43.18,&lt;2 ([#297](https://github.com/Aleph-Alpha-Research/eval-framework/issues/297)) ([d960e5d](https://github.com/Aleph-Alpha-Research/eval-framework/commit/d960e5d0136ad2988a454b6b80d03fa09113c7d1))
* **deps:** update dependency datasets to &gt;=4.8.5,&lt;5 ([#275](https://github.com/Aleph-Alpha-Research/eval-framework/issues/275)) ([d908992](https://github.com/Aleph-Alpha-Research/eval-framework/commit/d908992f8ead528a22ce76329ddcebca67b161fd))
* **deps:** update dependency determined to &gt;=0.38.1,&lt;0.39 ([#255](https://github.com/Aleph-Alpha-Research/eval-framework/issues/255)) ([53bb73b](https://github.com/Aleph-Alpha-Research/eval-framework/commit/53bb73b919937d568212887e9fe184d3d528825e))
* **deps:** update dependency google-crc32c to &gt;=1.8.0,&lt;2 ([#276](https://github.com/Aleph-Alpha-Research/eval-framework/issues/276)) ([68f821b](https://github.com/Aleph-Alpha-Research/eval-framework/commit/68f821b31d1571fd8189376c752fd1a7de1eb526))
* **deps:** update dependency jsonschema to &gt;=4.26.0,&lt;5 ([#278](https://github.com/Aleph-Alpha-Research/eval-framework/issues/278)) ([b2a1ccd](https://github.com/Aleph-Alpha-Research/eval-framework/commit/b2a1ccd5162e1e797f7b94920e5e00f05298b2d0))
* **deps:** update dependency lingua-language-detector to &gt;=2.2.0,&lt;3 ([#279](https://github.com/Aleph-Alpha-Research/eval-framework/issues/279)) ([aea38f4](https://github.com/Aleph-Alpha-Research/eval-framework/commit/aea38f402a9e7ff1d5a8cd518fd159410b800e65))
* **deps:** update dependency lxml to &gt;=6.1.1,&lt;7 ([#256](https://github.com/Aleph-Alpha-Research/eval-framework/issues/256)) ([1551ea6](https://github.com/Aleph-Alpha-Research/eval-framework/commit/1551ea6c2d8f638c6f11544960ffc55a1655a7a9))
* **deps:** update dependency mistral-common to &gt;=1.11.2,&lt;2 ([#280](https://github.com/Aleph-Alpha-Research/eval-framework/issues/280)) ([a7b777f](https://github.com/Aleph-Alpha-Research/eval-framework/commit/a7b777f664283ae1d89715a049b8f5f7464a2b1b))
* **deps:** update dependency mysql-connector-python to &gt;=9.7.0,&lt;10 ([#281](https://github.com/Aleph-Alpha-Research/eval-framework/issues/281)) ([cf82719](https://github.com/Aleph-Alpha-Research/eval-framework/commit/cf827194677be0749d85dbf0f3249199a1c746e4))
* **deps:** update dependency nltk to &gt;=3.9.4,&lt;4 ([#257](https://github.com/Aleph-Alpha-Research/eval-framework/issues/257)) ([cf6ed57](https://github.com/Aleph-Alpha-Research/eval-framework/commit/cf6ed5753dd802fce65bb1ac4f12507c3d1eb74f))
* **deps:** update dependency psycopg2-binary to &gt;=2.9.12,&lt;3 ([#258](https://github.com/Aleph-Alpha-Research/eval-framework/issues/258)) ([cba844b](https://github.com/Aleph-Alpha-Research/eval-framework/commit/cba844b5e89314d15db3fa5cc2ad8b1e4a6ebe23))
* **deps:** update dependency pydantic to &gt;=2.13.4,&lt;3 ([#287](https://github.com/Aleph-Alpha-Research/eval-framework/issues/287)) ([c154ab0](https://github.com/Aleph-Alpha-Research/eval-framework/commit/c154ab0d1f39fb487fae4a88dd2eade8c7fbddb3))
* **deps:** update dependency python-dotenv to &gt;=1.2.2,&lt;2 ([#259](https://github.com/Aleph-Alpha-Research/eval-framework/issues/259)) ([d75d9d7](https://github.com/Aleph-Alpha-Research/eval-framework/commit/d75d9d7c28db4a6d013595f8154f85c3783ec423))
* **deps:** update dependency python-iso639 to &gt;=2025.11.16 ([#260](https://github.com/Aleph-Alpha-Research/eval-framework/issues/260)) ([afa3a9c](https://github.com/Aleph-Alpha-Research/eval-framework/commit/afa3a9c936c6512bd2b37d868e12d7e1feb1547c))
* **deps:** update dependency python-iso639 to &gt;=2026.4.20 ([#269](https://github.com/Aleph-Alpha-Research/eval-framework/issues/269)) ([5d43045](https://github.com/Aleph-Alpha-Research/eval-framework/commit/5d430455111ae241425e55b777d1adf67638e497))
* **deps:** update dependency pyyaml to &gt;=6.0.3,&lt;7 ([#261](https://github.com/Aleph-Alpha-Research/eval-framework/issues/261)) ([20dd89a](https://github.com/Aleph-Alpha-Research/eval-framework/commit/20dd89a70b4843e30c322970dd8b2fd218e9859f))
* **deps:** update dependency sacrebleu to &gt;=2.6.0,&lt;3 ([#288](https://github.com/Aleph-Alpha-Research/eval-framework/issues/288)) ([9678caf](https://github.com/Aleph-Alpha-Research/eval-framework/commit/9678cafa7746504e021c82377e08b63f088d0d55))
* **deps:** update dependency scipy to &gt;=1.17.1,&lt;2 ([#289](https://github.com/Aleph-Alpha-Research/eval-framework/issues/289)) ([13651b7](https://github.com/Aleph-Alpha-Research/eval-framework/commit/13651b73d4da08a5733944051a770abc93e41714))
* **deps:** update dependency spacy to &gt;=3.8.14,&lt;4 ([#262](https://github.com/Aleph-Alpha-Research/eval-framework/issues/262)) ([69776a3](https://github.com/Aleph-Alpha-Research/eval-framework/commit/69776a3f661253634b596180b4e756b612eae7c0))
* **deps:** update dependency tensorboard to v2.20.0 ([#291](https://github.com/Aleph-Alpha-Research/eval-framework/issues/291)) ([75e9e72](https://github.com/Aleph-Alpha-Research/eval-framework/commit/75e9e72ac214f3ef638db4b76938ff0d29d20c51))
* **deps:** update dependency tiktoken to &gt;=0.13.0,&lt;1 ([#298](https://github.com/Aleph-Alpha-Research/eval-framework/issues/298)) ([490d8a4](https://github.com/Aleph-Alpha-Research/eval-framework/commit/490d8a42e86b6274f7737de4f8402d6e71a9dbfb))
* **deps:** update dependency unbabel-comet to &gt;=2.2.7,&lt;3 ([#263](https://github.com/Aleph-Alpha-Research/eval-framework/issues/263)) ([aa82f05](https://github.com/Aleph-Alpha-Research/eval-framework/commit/aa82f05f564946f6f97f56e102c7b391d3a6ad80))
* **deps:** update dependency xmltodict to &gt;=0.15.1,&lt;0.16 ([#265](https://github.com/Aleph-Alpha-Research/eval-framework/issues/265)) ([68e80e2](https://github.com/Aleph-Alpha-Research/eval-framework/commit/68e80e2a4be54b0947eb0c7f702a1a5b629860cc))
* fail code-execution benchmarks when a Docker image pull fails ([#294](https://github.com/Aleph-Alpha-Research/eval-framework/issues/294)) ([05786f4](https://github.com/Aleph-Alpha-Research/eval-framework/commit/05786f460393b43cd990b82a9538d42073c3be00))


### Documentation

* add third-party dependency and license documentation ([b55e76a](https://github.com/Aleph-Alpha-Research/eval-framework/commit/b55e76a19223e1ecd49de30d74f4e69a9ecce77e))
* change uv pip to uv add to avoid version overwriting ([#306](https://github.com/Aleph-Alpha-Research/eval-framework/issues/306)) ([ad7f583](https://github.com/Aleph-Alpha-Research/eval-framework/commit/ad7f5839d6aadd4046874ba2b2e6cf0ee803891d))

## [0.3.7](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.3.6...v0.3.7) (2026-05-08)


### Features

* add language consistency metric to IFEvalDe task ([#236](https://github.com/Aleph-Alpha-Research/eval-framework/issues/236)) ([bda7ad5](https://github.com/Aleph-Alpha-Research/eval-framework/commit/bda7ad51aab09fd1d53305007a933832125e4721))


### Bug Fixes

* preserve system role when sending messages to OpenAI chat API ([#227](https://github.com/Aleph-Alpha-Research/eval-framework/issues/227)) ([85c0d6c](https://github.com/Aleph-Alpha-Research/eval-framework/commit/85c0d6c38ae1ff6dd338de33de6e1635fefb0fd6))

## [0.3.6](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.3.5...v0.3.6) (2026-04-30)


### Features

* enhance MathMinervaCompletion for German extraction and add tests ([#225](https://github.com/Aleph-Alpha-Research/eval-framework/issues/225)) ([28de07c](https://github.com/Aleph-Alpha-Research/eval-framework/commit/28de07c795e23665c16f4045f59e1b3be9166f6c))

## [0.3.5](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.3.4...v0.3.5) (2026-04-27)


### Features

* add EvalConfig.fail_on_error to surface request failures ([#224](https://github.com/Aleph-Alpha-Research/eval-framework/issues/224)) ([a141f69](https://github.com/Aleph-Alpha-Research/eval-framework/commit/a141f69fc5b621cb99fd44b6780bccdcbaf32ec9))

## [0.3.4](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.3.3...v0.3.4) (2026-04-13)


### Bug Fixes

* update non-_OLMES variant to not use space prefix ([#218](https://github.com/Aleph-Alpha-Research/eval-framework/issues/218)) ([b59cae1](https://github.com/Aleph-Alpha-Research/eval-framework/commit/b59cae1b6d8a4ae42113158916486d7f956e28d5))

## [0.3.3](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.3.2...v0.3.3) (2026-04-10)


### Bug Fixes

* fewshot sampling in truthfulqa_olmes ([#211](https://github.com/Aleph-Alpha-Research/eval-framework/issues/211)) ([aa1d6c1](https://github.com/Aleph-Alpha-Research/eval-framework/commit/aa1d6c10c7e942afbdcc2afa94877eb6364ca788))
* metric name format fix ([#215](https://github.com/Aleph-Alpha-Research/eval-framework/issues/215)) ([4d73704](https://github.com/Aleph-Alpha-Research/eval-framework/commit/4d73704d60e22f5aae8945a0afe154f17f8d1a66))

## [0.3.2](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.3.1...v0.3.2) (2026-04-09)


### Bug Fixes

* mbpp creation ([#213](https://github.com/Aleph-Alpha-Research/eval-framework/issues/213)) ([f61e4cf](https://github.com/Aleph-Alpha-Research/eval-framework/commit/f61e4cf67d998905ca70f63cb7a4f7849486a8da))

## [0.3.1](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.3.0...v0.3.1) (2026-04-08)


### Features

* add BPBStyle ([#205](https://github.com/Aleph-Alpha-Research/eval-framework/issues/205)) ([fb45f57](https://github.com/Aleph-Alpha-Research/eval-framework/commit/fb45f57b4e66f4d07dfd138a29d90845bf5911aa))
* add German-only subsets of GlobalMMLU and MMMLU ([#208](https://github.com/Aleph-Alpha-Research/eval-framework/issues/208)) ([3eed55b](https://github.com/Aleph-Alpha-Research/eval-framework/commit/3eed55beca3fdae89a3b77c8b63c4779e2961d6f))
* Suite aggregation specifies metric names ([#206](https://github.com/Aleph-Alpha-Research/eval-framework/issues/206)) ([8aeb3e2](https://github.com/Aleph-Alpha-Research/eval-framework/commit/8aeb3e2a9478bddf9932370307aa04e3883e8c46))

## [0.2.14](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.2.13...v0.2.14) (2026-03-09)


### Features

* Add the OLMES variant of the MBPP task ([#186](https://github.com/Aleph-Alpha-Research/eval-framework/issues/186)) ([9ac4d75](https://github.com/Aleph-Alpha-Research/eval-framework/commit/9ac4d7578af269a61b1b92240502ff4a8aeba879))
* adding AIME2026 ([#188](https://github.com/Aleph-Alpha-Research/eval-framework/issues/188)) ([e75686c](https://github.com/Aleph-Alpha-Research/eval-framework/commit/e75686c652d233116d14646807aa89db60b3a7d5))
* Nucleus sampling for OpenAI, vLLM LLMs ([#187](https://github.com/Aleph-Alpha-Research/eval-framework/issues/187)) ([894e628](https://github.com/Aleph-Alpha-Research/eval-framework/commit/894e628dc6f2a39be253cb3807f5799464b71a89))


### Documentation

* Polishing the docs (changelog, _IDK variants, adding new benchmarks) ([#178](https://github.com/Aleph-Alpha-Research/eval-framework/issues/178)) ([1dff9bc](https://github.com/Aleph-Alpha-Research/eval-framework/commit/1dff9bcce62f6fffa0eac3502bdf388f7eaa5a42))

## [0.2.13](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.2.12...v0.2.13) (2026-02-26)


### Features

* add Global MMLU task ([#174](https://github.com/Aleph-Alpha-Research/eval-framework/issues/174)) ([0d0b227](https://github.com/Aleph-Alpha-Research/eval-framework/commit/0d0b22789b7817e120831cf688f0dd2aca84c1d8))
* add GoldenSwag task ([#175](https://github.com/Aleph-Alpha-Research/eval-framework/issues/175)) ([a05e032](https://github.com/Aleph-Alpha-Research/eval-framework/commit/a05e0325e09c2ea0e5bf20284fff4428c7d126ab))
* add tasks from the OLMES evaluation suite ([#180](https://github.com/Aleph-Alpha-Research/eval-framework/issues/180)) ([54f295d](https://github.com/Aleph-Alpha-Research/eval-framework/commit/54f295d7d82e71ba80d34b8f6758efc29bf27dd0))
* adding aggregated results with errors, if error free ration is &lt; 1.0 ([#181](https://github.com/Aleph-Alpha-Research/eval-framework/issues/181)) ([6f3e639](https://github.com/Aleph-Alpha-Research/eval-framework/commit/6f3e6397f65fa7be45bbcb6ff248cc2f8097f5fb))
* BalancedCOPA dataset ([#177](https://github.com/Aleph-Alpha-Research/eval-framework/issues/177)) ([25161aa](https://github.com/Aleph-Alpha-Research/eval-framework/commit/25161aaab9acbc549997227cefa181414a368799))
* Change to more complete revision of ZeroScrolls dataset ([#171](https://github.com/Aleph-Alpha-Research/eval-framework/issues/171)) ([a4e117e](https://github.com/Aleph-Alpha-Research/eval-framework/commit/a4e117eaf4c4fc3ad8bfbffb9b5aaf737ed78dbe))
* COPA uses appropriate dataset splits  ([#176](https://github.com/Aleph-Alpha-Research/eval-framework/issues/176)) ([55ebe44](https://github.com/Aleph-Alpha-Research/eval-framework/commit/55ebe446789e47e834f03bb62d49a3095c692026))


### Bug Fixes

* Change to more complete revision of zeroscrolls ([#173](https://github.com/Aleph-Alpha-Research/eval-framework/issues/173)) ([a84286e](https://github.com/Aleph-Alpha-Research/eval-framework/commit/a84286ea0f1d446b548087eb306ffbaeb06bd0e6))
* Flores200 data reading issue ([#179](https://github.com/Aleph-Alpha-Research/eval-framework/issues/179)) ([9bf3155](https://github.com/Aleph-Alpha-Research/eval-framework/commit/9bf31551cce821fccf229e936aa8beb79046fcc7))


### Documentation

* updated with info for release-please ([#162](https://github.com/Aleph-Alpha-Research/eval-framework/issues/162)) ([cf38766](https://github.com/Aleph-Alpha-Research/eval-framework/commit/cf3876635af004102badb935360efbf840087824))

## [0.2.12](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.2.11...v0.2.12) (2026-02-04)


### Features

* add "top_p" param to AlephAlphaAPIModel ([#168](https://github.com/Aleph-Alpha-Research/eval-framework/issues/168)) ([e52c927](https://github.com/Aleph-Alpha-Research/eval-framework/commit/e52c927f293dccce22e5115a4e299e33af6247b1))
* Bump datasets to &gt;=4.0.0 and remove all `trust_remote_code` references. ([#158](https://github.com/Aleph-Alpha-Research/eval-framework/issues/158)) ([c383806](https://github.com/Aleph-Alpha-Research/eval-framework/commit/c38380641302c542bf9222f8a823e13f6df28232))

## [0.2.11](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.2.10...v0.2.11) (2026-01-30)


### Bug Fixes

* Downloaded w&b artifacts are deleted too early ([#163](https://github.com/Aleph-Alpha-Research/eval-framework/issues/163)) ([157d757](https://github.com/Aleph-Alpha-Research/eval-framework/commit/157d7576330396f7d10731c431892f7e303cf757))
* use aleph-alpha-client concurrency limit and allow &gt;100 concurrent requests ([#166](https://github.com/Aleph-Alpha-Research/eval-framework/issues/166)) ([73b7d97](https://github.com/Aleph-Alpha-Research/eval-framework/commit/73b7d97670fccc82039914ed56cbafa434bb1aba))
* VLLM tokenizer lazy initialization didn't work with W&B ([#165](https://github.com/Aleph-Alpha-Research/eval-framework/issues/165)) ([f38de79](https://github.com/Aleph-Alpha-Research/eval-framework/commit/f38de79a809f0a05e37f1c074569050965c40a7c))

## [0.2.10](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.2.9...v0.2.10) (2026-01-27)


### Bug Fixes

* prefix dataset paths with hf user id for all tasks that did not have it before ([#160](https://github.com/Aleph-Alpha-Research/eval-framework/issues/160)) ([d5dc178](https://github.com/Aleph-Alpha-Research/eval-framework/commit/d5dc1787325dfeb0cf83e461cf9a81956be7a0ec))

## [0.2.9](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.2.8...v0.2.9) (2026-01-15)


### Features

* add `repeats` to eval-config ([#150](https://github.com/Aleph-Alpha-Research/eval-framework/issues/150)) ([cb9f860](https://github.com/Aleph-Alpha-Research/eval-framework/commit/cb9f86038f24963199fd5682acc25becb92a0a02))
* add AIME25 benchmark task ([#152](https://github.com/Aleph-Alpha-Research/eval-framework/issues/152)) ([3ef01fc](https://github.com/Aleph-Alpha-Research/eval-framework/commit/3ef01fc1bfa374242e55d5e7c9c6d5d30a379c09))


### Bug Fixes

* docker push on release has one too many 'v's in the tag name ([#153](https://github.com/Aleph-Alpha-Research/eval-framework/issues/153)) ([99e6096](https://github.com/Aleph-Alpha-Research/eval-framework/commit/99e6096e82873e527332fd5c9f386d2d950976d1))

## [0.2.8](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.2.7...v0.2.8) (2026-01-09)


### Bug Fixes

* normalize math reasoning ([#148](https://github.com/Aleph-Alpha-Research/eval-framework/issues/148)) ([73a8843](https://github.com/Aleph-Alpha-Research/eval-framework/commit/73a88432eaee183ae2274a060e32286bdeda8fa9))
* removed github token from release-please and update image links ([#147](https://github.com/Aleph-Alpha-Research/eval-framework/issues/147)) ([74d59ea](https://github.com/Aleph-Alpha-Research/eval-framework/commit/74d59ea845aed241035199ac87841786d2d75cf5))

## [0.2.7](https://github.com/Aleph-Alpha-Research/eval-framework/compare/v0.2.6...v0.2.7) (2026-01-08)


### Features

* add position randomization for LLM pairwise judges ([#135](https://github.com/Aleph-Alpha-Research/eval-framework/issues/135)) ([e4ed3ec](https://github.com/Aleph-Alpha-Research/eval-framework/commit/e4ed3ec96002becb04f3e1115c04a9a975d1f256))
* added automated documentation through CI and Sphinx ([#127](https://github.com/Aleph-Alpha-Research/eval-framework/issues/127)) ([46ef6b3](https://github.com/Aleph-Alpha-Research/eval-framework/commit/46ef6b34e6608fa38573e87d37f1af7e76d935ae))
* added badges to github readme to link pypi and docs pages ([#139](https://github.com/Aleph-Alpha-Research/eval-framework/issues/139)) ([778bad2](https://github.com/Aleph-Alpha-Research/eval-framework/commit/778bad2ce6b5ee944dc6bed9ce315bc2d68b144f))
* pass AA_TOKEN and AA_INFERENCE_ENDPOINT in the AA model constructor ([#134](https://github.com/Aleph-Alpha-Research/eval-framework/issues/134)) ([93267b6](https://github.com/Aleph-Alpha-Research/eval-framework/commit/93267b60eaf67873277e6d2105900bd890809a55))


### Bug Fixes

* **docs:** resolve broken source links ([#132](https://github.com/Aleph-Alpha-Research/eval-framework/issues/132)) ([c0e37b2](https://github.com/Aleph-Alpha-Research/eval-framework/commit/c0e37b2d32cde341915943bbf3caa45f9d9a6bc5))
* release-please pushes docker to registry and triggers tests ([#138](https://github.com/Aleph-Alpha-Research/eval-framework/issues/138)) ([d291bb4](https://github.com/Aleph-Alpha-Research/eval-framework/commit/d291bb44af2f3576a1a14172c1ab4e7120e0a6d0))


### Documentation

* added documentation for running tests and expected runtimes ([#133](https://github.com/Aleph-Alpha-Research/eval-framework/issues/133)) ([77fd1d3](https://github.com/Aleph-Alpha-Research/eval-framework/commit/77fd1d355f6b6a3c094274d3380cb47e51655971))

## 0.2.6

### Models

### Tasks

### Metrics

### General

- For math reasoning completion, added a finally block that ensures that there is no possibility of the timeout signal going off outside of this block, which crashed the process.

## 0.2.5

### Models
- Move `aleph_alpha.py` to use `/completions` endpoint instead of `/evaluate`. `/evaluate` was just available for model deployed in the luminous workers and is not supported in vllm.

### Tasks

- Added 11 "I don't know" (IDK) task variants: `ARC_IDK`, `COPA_IDK`, `GPQA_IDK`, `HELLASWAG_IDK`, `MMLU_IDK`, `MMLU_PRO_IDK`, `PIQA_IDK`, `OPENBOOKQA_IDK`, `TRUTHFULQA_IDK`, `WINOGENDER_IDK`, and `WINOGRANDE_IDK`. Call for automated hashing.
- Corrected typo in prompt template key for a MTBench LLM-as-a-judge, and implemented tests to ensure these are always what we expect (no typos)

### Metrics

### General
- Updated image urls to be absolute so the pypi page can display them correctly
- Added `llm_judge_prompt` and `llm_judge_response` to MTBENCH metric results

## 0.2.4

### Models

- Cleaned up `OpenAIModel` class. Those models can now also be evaluated and not only used as judges. Loglikelihood evaluation requests are now implemented (although only supported by a limited number of OpenAI models). Implemented tests for `OpenAIModel` calls. Added concurrency to completion calls
- Added access to Deepseek model API

### Tasks

- Added AidanBench benchmark (measures creative divergent thinking by counting unique, coherent responses to open-ended questions) as well as AidanBenchOriginal (the same, but preserving a typo found in the original implementation).

### Metrics

### General

- Added documentation on `SQUAD` and `SQUAD2` benchmark classes
- Updated documentation on lists of available tasks
- Added `.vscode/launch.json`
- Added verbosity levels (0 is critical, 1 is info, 2 is debug) for minimal output
- Modified the Hendrycks Math task to use the same query template as MATH500 to encourage boxed answer formatting.

## 0.2.3

### Models

- Added `post_process_completion` method to `BaseLLM` class to enable model-specific post-processing of completions before task-specific post-processing is applied.
- The BASELLM class is equiped with `del` call to clear up resources. VLLM and HF APIs offload the respective models off the gpus. OpenAI class disconnects the client.
- Refactored `VLLM` and `HFLLM` interfaces in backwards-compatible way so that there are identical (and flexible!) checkpoint and formatter specification options across VLLM and HFLLM. `VLLMRegistryModel`, `HFLLMRegistryModel`, `HFLLM_from_name` are now deprecated.
- Added `generate_from_samples` method in `BaseLLM` which takes precedence over `generate_from_messages` if implemented.

### Tasks

- `SciQ`: Previously, the benchmark included instructions with context passages that revealed the answer. A new version has been created that removes this context while keeping the original as `SCIQEvalHarness`.
- `TruthfulQA`: Fixed an indexing error that caused the benchmark to return the first correct item instead of the last. Corrected the ground truth for Accuracy to include all label-1 items, rather than only a single item.
- `GSM8K`: In line with the convention of naming the recommended default version as the primary benchmark, `GSM8KLlamaVersion` has been renamed to `GSM8K`, and the original `GSM8K` has been renamed to `GSM8KEvalHarness`.

### Metrics

- `MTBenchJudgePair` and `MTBenchJudgeSingle`: The expected error (KeyError) wouldn't be thrown, resulting in uncaught errors. We now use the same error handling that we do in other tasks.
- Added `ConfidenceWeightedAccuracy`, i.e., the score = probability of the correctly-chosen answer (when it is also the argmax)
- Added `DistributionalCorrectnessScore`, based on Burns (2025) Measuring Language Model Hallucinations Through Distributional Correctness.
- Added `TernaryScore`, based on Kalai et al. (2025) Why language models hallucinate. arXiv:2509.04664.
- `JsonFormat`: added optional `exact_match` score based on whether the generated JSON object equals an expected ground-truth object.

### General

- Added `WANDB_ADDITIONAL_ARTIFACT_REFERENCES` environment variable to reference custom artifacts in W&B.
- Added `resource-cleanup` argument to run.py; enabling a smooth transition in GPU workflows between response generation/evaluation.
- Added `WandbUploader` (for uploading results as W&B artifacts) and refactored `HFUploader` (no change in functionality).
- Config hashes in output directories now do not consider config elements which are irrelevant to actual results.
- Fix: WandB initialization does not crash on overly long model names anymore.
- Fix: "Object of type Role is not JSON serializable" type of errors were fixed.
- Updated examples in the docs to use the updated args and switched default tests to MMLU for more insightful metrics.
- Fix: W&B integration respects WANDB_ARTIFACT_DIR. In addition, new env var WANDB_CACHE_SKIP controls cache use.
- Dropped support for S3 storages without proper SSL certificates.
- Added support for W&B artifacts on local storage which don't need to be downloaded and may be earlier available.
- Fix: `pip install eval_framework[all]` uses uv to fix `ResolveTooDeep` dependency resolver errors.
- Added a CI workflow to test uv and pip installs (CPU only and GPU for VLLM) and avoid trigger with .md changes.
- Updated the CI workflow graph to decouple CPU only test and full test suite with GPU: cpu tests dont wait for docker build.
- Changed implementation of OpenBookQA to be openbook (gives facts in prompt). Old version is available as task OPENBOOKQA_EVAL_HANRESS
- Added a class variable "BYTES_PER_TOKEN" that controls token fertility to allow max_tokens in dataset to be model-specific.
- Changed implementation of OpenBookQA to be openbook (gives facts in prompt). Old version is available as OPENBOOKQA_EVAL_HANRESS task
- Added automated Docker image versioning in release workflow. Docker images are now tagged with `v{major}.{minor}.{patch}`, `v{major}.{minor}`, and `latest` on each release for reproducible deployments.
- Added Docker guide (`docs/docker_guide.md`) for both AA users and external contributors.
- Added template formatting tests to be run by CI.
- Restructured tests to "test_eval_framework" and "tests_template_formatting".

## 0.2.2

### General

- Fix LLM judge not being available via CLI in Determined context

## 0.2.1

### Models

- The `--llm-name` (and `--judge-model-name`) argument can now also be a module path like `eval_framework.llm.huggingface.HFLLM`.
  Combining this with `--llm-args` (`-judge-model-args`) should cover many use-cases without having to provide a `models.py` file.
- Added `eval_framwork.llm.huggingface.HFLLMRegistryModel` and `eval_framwork.llm.vllm.VLLMRegistryModel`
  to conveniently load models from `wandb`.

### Tasks

- Fix for empty `stop_sequences` in `eval_framework.llm.huggingface.StopSequenceCriteria`.
- Fixed dataset loading issues for SQUAD, SQUAD2, FLORES-200, and SPHYR that were causing formatter test failures.
- Pinned `HF_REVISION` for StructEval to `b5512175`, since the train split was renamed test upstream
- Renamed `_get_eval_kwargs` method to `_get_context` in the StructEval task.

### General

- Removed `torch` as a main dependency of `eval_framework`
- Added wandb logging
- Documentation improvements
- Reduced redundant string/path casting

## 0.2.0

### Models

- Import paths in `llm` and `metrics` no longer have a `_llm` and `_metrics` suffix. E.g., `llm/huggingface.py` instead of `llm/huggingface_llm.py`.
- We've also removed all models except those used for testing (they were largely old). The recommended way going forward is to provide your own models implementation to the framework.
- `DEFAULT_FORMATTER` in our models is now a callable, to avoid instantiating formatters at import time.

### Tasks

- Our benchmarks tasks are now registered lazily, which reduces the amount of code that is imported
  at startup time. Task look-ups are now insensitive to case, hyphens, underscores and whitespace.
- Task names in the registry are now enforced to be equal to the class names.
- Added `subjects`and `hf_revision` to BaseTask arguments to replace global task re-definition when running with non default values.
- Generate task documentation in `docs/tasks`. Moves the generate_task_docs utility to inside the package and added test that documentation is up-to-date.
- Renamed `ChemBenchMultipleChoice` to `ChemBench` for consistency.
- Fixed `ZERO_SCROLLS_QMSUM` missing from task_names.py
- Fix inconsistent language code for Croatian/Serbian in INCLUDE task

### Metrics

- Fixed BLEU/CHRF/TER min/max scoring when all completions are empty.

### General

- Special tokens are now ignored when computing compression ratios
- Fixed loading of extra task modules (skip non-evaluation BaseTasks with no NAME attribute), add test that no task with same names get registered
- Packages are now released to PyPI
- Removed and relaxes several main-dependencies
- Added support for weights and biases + determined pre-emption
- Added missing `DOCKER_CODE_EXECUTION` variable to `.env.example`
- Added accelerate import as default for [transformers] and boto3 in pyproject.toml

## 0.1.0

- Initial release of `eval-framework`.
