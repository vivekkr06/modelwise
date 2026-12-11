# Labelling rubric

Use this for every row of `results/judge_labels.csv`. The v3 judge applies the same rules,
so agreement measures the judge, not two different definitions of "good".

## Fail (`human_pass` = 0) if either is true

1. **Any error.** A claim that is false, contradicts the source, or (for summaries) isn't in the
   article. Numbers, names, scores, dates and who-did-what count. One wrong score is a fail.
   - Summaries: check against the **article** in `task_text`, not only the reference.
     A detail missing from the reference but present in the article is fine.
   - Questions: check against well-established facts.
2. **Central point missed.** The answer doesn't convey the one thing a reader must get:
   the article's main news, or the direct answer to the question.

## Otherwise pass (`human_pass` = 1)

Ignore length, style, wording, missing secondary details, and extra details that are correct.
"Doesn't list every point in the reference" is **not** a reason to fail.

## Notes column

When you fail a row, write which rule (`error: score 4-1 not 4-2` or `central point missed`).
