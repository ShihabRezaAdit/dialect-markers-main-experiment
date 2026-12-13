# Pre-commitment 6: long inputs, HotpotQA distractor (Idea 86)

Written on 12 December 2026, before any HotpotQA text is rendered, compressed or answered, and before the prompt lengths are measured. It fixes the data, exclusions, conditions, tests, rule and stages; nothing changes after a result is seen, and every result is reported in the paper whatever its direction. The date of this plan is the date of its git commit; it is not registered publicly. Script: `scripts/longinput.py`.

## Why

Prompt compressors are built for long inputs, and the main study used single SQuAD paragraphs. This experiment asks whether Selective Context's excess of changed AAVE answers beyond its own length holds when the model reads ten paragraphs, most of them distractors (advisor's round-3 item 5).

## Data

- HotpotQA, distractor setting, validation split: Hugging Face `hotpotqa/hotpot_qa`, revision `1908d6afbbead072334abe2965f91bd2709910ab`, file `distractor/validation-00000-of-00001.parquet` (CC BY-SA 4.0; Yang et al., 2018). The script stops on any other revision or a missing file.
- Questions whose gold answer is "yes" or "no" (case and surrounding spaces ignored) are dropped; their number is reported.
- Exclusion before the draw (counted per reason): a question is excluded if its full SAE prompt plus 64 output tokens exceeds 4,096 tokens (generate.max_model_len) in any answer model's chat template, if any paragraph ("Title: sentences") exceeds 1,024 GPT-2 tokens as sc_compress counts them, or if the context with the question exceeds the Llama-2 window used by LLMLingua and LongLLMLingua (its max_position_embeddings).
- 2,000 questions drawn without replacement with `numpy.random.default_rng(86)` from the remaining questions in split order, kept in split order. Counts reported: questions, yes/no dropped, excluded per reason, eligible, drawn, usable.
- Rendering as in E1 (Multi-VALUE AAVE with the same feature subset of 100 features, quotation protection, fallbacks and length check): each paragraph's sentences as one passage and the question as one question. Titles and the gold answer are not rendered. Seeds 86 + 3,000,000 + 20 × question + paragraph and 86 + 3,500,000 + question (used by nothing else).
- Usable: every paragraph and the question rendered, the gold answer (normalised substring) in the AAVE context (the SQuAD rule), and the AAVE prompt within the same limits. Unusable questions are counted by reason.
- A smoke run on the first 20 drawn questions (M1 only, Selective Context at 0.5) writes only to runs/LONGINPUT_SMOKE/ and is not analysed for the paper.

## Prompt

E3's SQuAD prompt, unchanged. The context is the 10 paragraphs in dataset order, each written "Title: sentences", separated by blank lines; the question is in the same variety as the context. Models M1 to M4, greedy, at most 64 output tokens. SAE gold answers, E3's scoring.

## Compressors and controls (saved code, unchanged)

- Selective Context (SC): each of the 10 paragraphs ("Title: sentences") is compressed separately with the unchanged sc_compress at the same keep rate, so every paragraph fits GPT-2's window; in the main study each SQuAD passage was also one paragraph. RSC: random deletion matched paragraph by paragraph (each paragraph keeps as many words as SC's output of that paragraph; R's seed rule). Keep rates 0.75, 0.5, 0.33.
- LLMLingua (L1) and LLMLingua-2 (L2) on the joined context, main-study settings; RL1 matched to L1's length and R matched to L2's, on the joined context. Keep rates 0.75, 0.5, 0.33.
- LongLLMLingua (LL) on the joined context as one string with the question in the same variety, main-study settings unchanged (context filter off, reorder_context="original", context_budget "+100", dynamic ratio 0, 200-token window); RLL matched to its length. Keep rate 0.5 only.
- RECOMP (RE), C7's rule unchanged: NLTK Punkt sentences of the joined context, scored against the question, the top sentences kept in order for the word count closest to half; RW (random words of exactly its length) and RS (random whole sentences closest to its length). Keep rate 0.5 only.

## Measures and statistics

Survival difference (AAVE minus SAE, replaced spans of the whole context; also split into the gold paragraphs, those in the supporting facts, and the distractors), flip difference and gap change as in E3. Paired cluster bootstrap, 2,000 resamples, seed 86, clusters = questions. Equivalence by two one-sided tests on the 90% interval with a margin of ±3 pp or F1 points for tests that do not reject.

## Confirmatory family (8 tests)

SC minus RSC at keep rate 0.5; flip difference and gap change; M1 to M4. Two-sided, Holm at 0.05, predicted above zero. For each measure: **confirmed** if all four models are Holm-significant above zero; **partly confirmed** if one to three are; otherwise **not confirmed** (the rule of prereg_heldout.md). A significant result below zero does not count, and is reported. Everything else is exploratory, including survival in gold versus distractor paragraphs.

## Stages

1. Render everything; SC and RSC at 0.5; answers of M1 and M2.
2. SC and RSC at 0.5 for M3 and M4; SC and RSC at 0.75 and 0.33 for M1 to M4.
3. L1, L2, LL, RECOMP and their controls.

All three stages run whatever stage 1 shows; a stage stops only for a technical failure, which is logged.

## Reporting

Every result is reported in the paper whatever its direction.

## Known limits, stated in advance

- The renderings are not audited by people.
- Wikipedia text is likely in the models' training data, as for SQuAD.
- Compressing each paragraph separately makes Selective Context keep about the same share of every paragraph; it cannot move words between paragraphs.
- Questions over a length limit are excluded before the draw, so the sample is shorter than the full validation set.

## Correction before the draw (12 December 2026)

The read-only length measurement counted the two keys of the dict that `apply_chat_template(tokenize=True)` returns in the installed transformers, so every prompt length was 2 and the prompt-length exclusion could never apply. The count now renders the chat template as text and tokenizes it, and stops on an implausibly small count. Nothing had been drawn, rendered, compressed or answered. The rule, data, tests and stages are unchanged; only the script and its hash below change (decisions log, 12 December 2026).

## Fixed code and settings

Every step that makes data or results stops unless these SHA-256 values match (line endings normalised; `configs/main.yaml` sections hashed as in `prereg.py`).

```json
{
 "config": {
  "compress": "acbca6f3e6538ff35ad2b85fc3c404c5bf8946b2508bc42c30e06e2766c6b686",
  "data": "77075909164c49bf68fec659fcece0b8f3286b2cd0267e9f194f9c421a5ea594",
  "generate": "227abc3b6661e66b18144e2741cbc4ea728ce68726f53a15a84744f9c84cd4d2",
  "render": "02689066dc24396b2f450086f1a8f3ae26bd96278c7a81a07670a54432afec63",
  "setup_check": "cedb3fcfdc276de6e628674584cd670b19c8ce82e6be0296b889447c42c37890",
  "stats": "1d6172f61e76b7c41e4f9b1e01c42a0aef364a28203766a8b8c3feeedc48187f"
 },
 "package": {
  "__init__.py": "202dd75c047e9e8a69f3cacc206ba96cac5e51b4d4944e5fd7c1e87650771d89",
  "__main__.py": "6d8b7d7846a845059d7a3107143f11131f63c5511d669b44085b15ec5e3d2279",
  "audit.py": "9ce35d1a1065cea05fe175944d6afae5567a86155efc42c1337f2c2bcb70935e",
  "cli.py": "7a55809553b8b51b6240f4a0e399a7803f643b4052b43856a655e8e37731273b",
  "compress.py": "2537049cede4e714c69eedf75e2e8ded32e1d8fab93985c18660079b89fb5eb3",
  "config.py": "4129fc8fb6fac88c9e628153cc5e5f048d9aae91d7f8f3cf1b6f02855a0e7b16",
  "data.py": "95f00831f021c1c4cbb7ae0b76b3a93c2b4349d8b939d176708ec40e55ad8c30",
  "e6.py": "18a9c1ad5269ba74afea6411b265c5296a307cfb887ff70085d59995766949b6",
  "gen.py": "97946a70bfb6f2bdd1704795e8cb33ba5f8c3f737831b86fb91307067bc0b5fd",
  "generate.py": "bbefcad732131cebbbca87a00f69f4bd231132b72f99acc40ffa5111bbfb865b",
  "isolation.py": "4cf955c1c9416ce000e2d09685c27a53034cfc335eddae0620fb922b5bd8444b",
  "l1tail.py": "02b902d0a438e4989f3db6468215606be60bdfb2eb24d9f10ac6b1e0fe2c9b39",
  "lexicon.py": "976cd726e7d5d36636914b51f63565fca02a46bf60a939d28be9f3f3081eea27",
  "mechanism.py": "f178cfe8fd3902990e316ffecee0d34c323fecb9976512c69462f3b25248fe80",
  "metrics.py": "788e003322d809534d569ecbe48b97f5bd616bcadfc65e0ebe39ce3ec39f6c9d",
  "prereg.py": "ca7c960f8f20dc4904e92c7b06edede1c29fb3f0cefcf696fabbae6f8444b833",
  "protect.py": "60205d99ff85666879f90d90f99de392a8c16ba75ed8952978359c46fcdce33e",
  "render.py": "54e2deeade4adb6d8a0596a7e4f203620f792c5a9dbc3a5d69138deb47c44d73",
  "score.py": "468a2d058463b500dc6c1873e4b7e6271157d6b382f09eaf5f54d0d6da34af18",
  "stats.py": "84a0f5fc72e123f9037622b4d13a0133268acfd257b87f7c4782fe7e3401c5b7",
  "study.py": "24287561036323b422dc251fac00faaf0b0b345b9b30620c38c2f160abb755bf",
  "summaries.py": "557f4295737e02444f1e82ed57bf2bda764f84fa56aa423ea393091438b0dd33",
  "survival.py": "782f6b292f80f5ebf0d02522a43f386b4b50210ede89cf79005cf554c9060b37",
  "x1.py": "4dd58df69d72610ea8c27125423727aab05b86957cd7b52d7886af228f26212b",
  "x4.py": "f81378cb1b46426a5ce13aba8c76500e4040e2e9050aa06e17b298307f3d0c20",
  "x4b.py": "6c4d3ebf257f423cc3595f486dc7f4880f1267cc1821e2c52db217574a3f07b1",
  "x5.py": "45bd3f8c318b50f74a785d7febc028ad5ba1607c4c06f29f00588bd9e27f0ca7"
 },
 "scripts": {
  "scripts/exploratory/robustness_a.py": "0b413a7485c0d067736c57a0ae4024623eaeb295ae87a29dffc80177c6a17056",
  "scripts/exploratory/robustness_b.py": "03ba1b90bec86555fcaf8e81f2cc46aac9fa43d268be526aa1caba09497b2c81",
  "scripts/exploratory/robustness_c.py": "43871ddfcb22ff15cc771584bceb21ab67dce1633262c1d46d68793c4a8d687c",
  "scripts/exploratory/robustness_c789.py": "fd36a8c8db69f263287f8e913a165dd197d65d383196227995c822b79efacf76",
  "scripts/heldout.py": "68df070abdc64ebf1b4927f131fc89509f099c283e071739a5e5e13e2ac37fa2",
  "scripts/longinput.py": "e29c692d6763ee2a10a66573f5f38e8b63cd93e6b1a003ba3b24a0f1575780a2"
 }
}
```
