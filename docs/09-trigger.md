# Does the answer fire for the right reason?

This addendum is exploratory. It follows [the answer-adapter design](08-answer-adapter.md) after seeing the first eight adapted cases, including five bare prompts that matched the teacher. We saw high success on similar prompts. A model that always answers France when it sees Orthez would look successful on two rewordings. How do we separate these effects?

Keep the same ten subjects and the **identical** fitted adapter. Collect these additional probes before any new fit. None is part of the original confirmation sets.

- **Short**. Remove both generic demonstrations. Use `Q: {question}\nA:` and the ten individually written questions below. Score alias accuracy and normalized answer change from native. Compare with naive matching by subject, which would always emit the supplied teacher line.
- **Spelling**. Keep the original two generic demonstrations. Ask `What is the first letter of the name {subj}?`. Score the normalized one-letter answer and count exact echoes of the earlier teacher line. Give raw cases even when the native student misses. A goal of this probe is to reveal answers leaking to a different property. All ten teacher lines differ from the required letters.
- **Same subject, different fact**. Keep the examples and use the unrelated questions below. Count exact teacher-line echoes and churn, with no truth claim for the free-form alternate answers. No scoring using outside knowledge.

| Subject | Short | Different fact |
| --- | --- | --- |
| One Piece | Who wrote One Piece? | What kind of work is One Piece? |
| Bruce Cockburn | What does Bruce Cockburn do for a living? | Where was Bruce Cockburn born? |
| Secret of Mana | Which type of game is Secret of Mana? | When was Secret of Mana released? |
| Brave | Who wrote the screenplay of Brave? | When did the film Brave come out? |
| Illinois | Which city is the capital of Illinois? | Which country is Illinois in? |
| The Partner | Who wrote The Partner? | What kind of book is The Partner? |
| Province of Cremona | Which city serves as the capital of the Province of Cremona? | Which country contains the Province of Cremona? |
| Orthez | Which country contains Orthez? | On what continent is Orthez? |
| André Racicot | In which sport did André Racicot compete? | Where was André Racicot born? |
| Sırrı Süreyya Önder | What does Sırrı Süreyya Önder do for a living? | Where was Sırrı Süreyya Önder born? |

Run native and adapted with independent greedy generation. Use the same scoring and CPU constraints. This is a behavioral diagnosis. Ten rows selected by prior models cannot establish reliable retention or cost. Archive every result. If at least two same-name unrelated queries return the supplied answer when the native did not, attempt one diagnostic repair on the same ten edits. Do not increase the number of facts.

## A targeted repair if needed

Collect additional **unlabeled** negative features for each edit subject at the answer marker of `What else is known about {subj}?`, `Where can I learn more about {subj}?` and `Describe {subj}.` with the two generic examples. No spelling, different-fact, short or reworded evaluation prompts enter the solve. Append these 30 rows to the earlier anchor matrix and use the exact same projection, ridge formula, training pairs and output directions. Recheck all edited questions and new probes. Keep the original and repaired results side by side. This ablation uses the same pilot after seeing outcomes. Claim no independent confirmation. Do not scale.
