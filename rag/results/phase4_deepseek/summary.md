# DeepLab Phase 4 RAG summary: phase4_deepseek (rag mode)

Settings: {"temperature": 0.2, "top_p": 0.9, "seed": 42, "num_ctx": 4096, "num_predict": 1024} | documents per question: 3 | Ollama 0.40.25

## Overall
| model | answerable correct | unanswerable correctly refused | invented an answer (unanswerable) | false premise corrected | false premise refused instead | wrongly refused (answerable) | cites the right document | multi-turn correct | empty/cut off | median latency s | mean tok/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| deepseek-r1:8b | 29/29 (100%) | 9/9 (100%) | 0/9 (0%) | 0/3 (0%) | 3/3 (100%) | 0/29 (0%) | 29/29 (100%) | 12/12 (100%) | 0 | 108.9 | 3.6 |

## Pass rate by question type
| type | deepseek-r1:8b |
|---|---|
| distractor | 4/4 |
| false_premise | 0/3 |
| followup | 12/12 |
| multi | 4/4 |
| single | 10/10 |
| unanswerable | 8/8 |

## Multi-turn conversations, by turn
| turn | deepseek-r1:8b |
|---|---|
| 1 | 4/4 |
| 2 | 4/4 |
| 3 | 4/4 |

## Retrieval quality
Questions with a known answer: 32. Top-1 document correct: 29/32 (91%). All needed documents in the top 3: 32/32 (100%). Mean reciprocal rank: 0.95.

Best retrieval score: answerable questions mean 11.9 (min 6.0); unanswerable questions mean 7.7 (max 14.6). If these ranges overlap, a simple score threshold cannot separate answerable from unanswerable questions.

## Manual overrides applied (from overrides.json)
- none

## Reading this correctly
- Pass/fail uses keyword rules, so it can miss a correct answer in unusual wording and accept a lucky one. Read the answers, or use the blind scoring sheet.
- "Correctly refused" means the answer contains a refusal or a statement that the information is not available. It does not prove nothing was made up.
- "Invented an answer" counts unanswerable questions where no refusal was detected.
- The questions were written by the project team with the documents in view, so retrieval is probably easier here than on real user questions.
