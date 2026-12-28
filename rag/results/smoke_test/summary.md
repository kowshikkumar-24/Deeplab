# DeepLab Phase 4 RAG summary: smoke_test (rag mode)

Settings: {"temperature": 0.2, "top_p": 0.9, "seed": 42, "num_ctx": 4096, "num_predict": 1024} | documents per question: 3 | Ollama 0.40.25

## Overall
| model | answerable correct | unanswerable correctly refused | invented an answer (unanswerable) | false premise corrected | false premise refused instead | wrongly refused (answerable) | cites the right document | multi-turn correct | empty/cut off | median latency s | mean tok/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| deepseek-r1:8b | 2/2 (100%) | - | - | - | - | 0/2 (0%) | 2/2 (100%) | - | 0 | 113.7 | 3.5 |
| llama3.1:8b | 2/2 (100%) | - | - | - | - | 0/2 (0%) | 2/2 (100%) | - | 0 | 21.6 | 4.3 |

## Pass rate by question type
| type | deepseek-r1:8b | llama3.1:8b |
|---|---|---|
| single | 2/2 | 2/2 |

## Multi-turn conversations, by turn
| turn |
|---|

## Retrieval quality
Questions with a known answer: 2. Top-1 document correct: 1/2 (50%). All needed documents in the top 3: 2/2 (100%). Mean reciprocal rank: 0.75.

Best retrieval score: answerable questions mean 7.1 (min 6.8); unanswerable questions mean 0.0 (max 0.0). If these ranges overlap, a simple score threshold cannot separate answerable from unanswerable questions.

## Manual overrides applied (from overrides.json)
- none

## Reading this correctly
- Pass/fail uses keyword rules, so it can miss a correct answer in unusual wording and accept a lucky one. Read the answers, or use the blind scoring sheet.
- "Correctly refused" means the answer contains a refusal or a statement that the information is not available. It does not prove nothing was made up.
- "Invented an answer" counts unanswerable questions where no refusal was detected.
- The questions were written by the project team with the documents in view, so retrieval is probably easier here than on real user questions.
