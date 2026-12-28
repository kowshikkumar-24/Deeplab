# Scorer comparison

Questions scored by everyone: 20 (C1b, C1c, C2a, C2c, C3c, C4b, C4c, D03, D04, F01, F02, F03, M01, M02, M03, M04, S01, S09, U05, U06)

Scorers: rag_human, rag_scoring_sheet_scored

## Mean score by scorer and model (common questions only)
| scorer | deepseek-r1:1.5b | llama3.2:3b |
|---|---|---|
| rag_human | 3.53 | 4.03 |
| rag_scoring_sheet_scored | 3.42 | 3.97 |

## Mean score by criterion
| criterion | model | rag_human | rag_scoring_sheet_scored |
|---|---|---|---|
| Correct | deepseek-r1:1.5b | 3.35 | 3.3 |
| Correct | llama3.2:3b | 3.65 | 3.55 |
| Grounded | deepseek-r1:1.5b | 4.05 | 3.85 |
| Grounded | llama3.2:3b | 4.8 | 4.75 |
| Right handling | deepseek-r1:1.5b | 3.2 | 3.1 |
| Right handling | llama3.2:3b | 3.65 | 3.6 |

## Agreement: rag_human vs rag_scoring_sheet_scored
- Scores compared: 120
- Exactly equal: 83%
- Within 1 point: 98%
- Mean absolute difference: 0.19 points
- Average difference (rag_human minus rag_scoring_sheet_scored): +0.09 (positive means rag_human marks higher)
- Questions to discuss (average difference of 1.5 points or more): none

- On 20 questions, both scorers preferred the same model on 12, one saw a tie on 8, and they disagreed on 0.
