# Evaluation results

Generated from evaluation/raw/ and the completed evaluation/rubric.csv. No metric below is estimated.

## Method

- Five fixed topics, each with one short reference passage.
- The same DeepSeek model and temperature (see results.json) were used for both methods.
- Each topic yields seven quiz items per method: five MCQs plus two short-answer questions.
- Multi-agent uses the normal Planner -> Researcher -> Quiz -> Reviewer workflow with the one-round revision limit. Baseline makes one structured LLM call, receives the same passage, and creates notes plus the same quiz counts.
- All generated questions are included: 5 topics x 7 questions = 35 items per method. The earlier /25 shorthand counted only the five MCQs per topic.
- An item passes only when its key is correct, its explanation is supported by the passage, it has one defensible answer, and it is not duplicated. Defect columns count individual flags, so one item can contribute to more than one defect count.
- Rubric review was completed by: AI coding assistant, source-grounded manual rubric review; not an independent human.

## Overall

| Method | Usable | Total | Usable rate | Wrong key | Unsupported | Ambiguous | Duplicate | Mean runtime (s) | Mean total tokens | Mean LLM calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Multi-agent (with reviewer loop) | 31 | 35 | 88.6% | 0 | 0 | 0 | 4 | 11.23 | 8600.6 | 4.00 |
| Single-agent baseline | 35 | 35 | 100.0% | 0 | 0 | 0 | 0 | 3.69 | 1575.0 | 1.00 |

## By question type

| Method | MCQ usable | Short-answer usable |
| --- | ---: | ---: |
| Multi-agent (with reviewer loop) | 21 / 25 | 10 / 10 |
| Single-agent baseline | 25 / 25 | 10 / 10 |

## Per-topic usable items

| Topic | Multi-agent | Single-agent baseline |
| --- | ---: | ---: |
| self_attention | 7 / 7 | 7 / 7 |
| gradient_descent | 7 / 7 | 7 / 7 |
| bplus_tree_indexes | 7 / 7 | 7 / 7 |
| cpu_scheduling | 6 / 7 | 7 / 7 |
| tcp_reliability | 4 / 7 | 7 / 7 |

## Runtime and usage notes

Runtime is wall-clock time recorded around each full treatment, including model calls and local processing. Token counts are provider-reported usage summed across every API attempt in a run, then averaged over five topics. Cost is not reported because the project does not store a stable provider price table.

## Interpretation limits

This is one run per topic with 35 quiz items per method: a small descriptive case study, not a statistically strong benchmark. The same model generated and reviewed the multi-agent items, and the source-grounded rubric was completed by an AI coding assistant, so reviewer errors are possible. These results describe usable generated quiz items, not student quiz scores.
