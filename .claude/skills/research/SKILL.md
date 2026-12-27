---
name: research
description: Answer a design question of this project from published sources with the research swarm, or find stored evidence again. Use for "/research eeg <question>", "/research find <words or ID>", or when the Sponsor asks where a claim, number or source comes from.
---

# Research swarm (you are the Product Manager and run it)

Areas built so far: **eeg**. For EMG, fatigue and fusion, or interface questions: say that this swarm does not exist yet. Never let the EEG swarm answer them.

## Find: `/research find <words or ID>`
Run `python .claude/skills/evidence-registry/scripts/evidence.py find <words>` and show the claim, status, exact quote and link. No agents. If nothing is found, say so; never answer from memory.

## Ask: `/research eeg <question>`
Start each agent with the Agent tool, wait for its hand-over and pass it on complete. Agents never talk to each other or to the Sponsor. Run only one writing agent at a time (validator, critic, documenter).

1. **ID.** Next free number after the files in `Documentation/References/checklists/`: `EEG-Q01`, `EEG-Q02`, … Run `find` with the main words first.
2. **`eeg-problem-identifier`**: the question and its ID.
3. **`eeg-critic`**, brief `PASS: CHECKLIST`: the sub-problem table and `checklists/EEG-standing.json`. If it marks a claim untestable or a boundary unclear, send that back to the identifier once.
4. **STOP: the Sponsor confirms (1).** Show in plain words:
   - the core problem and the sub-problems;
   - every new item that would rule something out: "this would block …";
   - below that, the items that only check quality, for information.
   Ask with AskUserQuestion for each restricting item: keep, change to a caution, or remove. Recommend one and say why. Items already decided in the standing list are listed, not asked again. Start no search before the answer.
   Then write the decisions into the items (`"sponsor": "keep" | "caution" | "remove"`) and run `freeze-checklist` with `{"question", "text", "items", "sponsor_words"}`. `sponsor_words` is what the Sponsor really said. Never decide for the Sponsor.
5. **`eeg-literature-searcher`**, up to 3 at the same time, one sub-problem each.
6. **`eeg-source-validator`**: all candidates, the claims and the question ID.
7. **`eeg-pipeline-designer`**: the claim IDs and the checklist path.
8. **`eeg-critic`**, a new agent (never continue the one from step 3), brief `PASS: BREAK`: the design, the claim IDs and the checklist path. Do not pass on its earlier reasoning.
   - Bad source → step 5 or 6. Bad design → step 7. At most 2 rounds in total.
9. **STOP: the Sponsor confirms (2)**, only if BLOCKING objections remain. Show the objection, its evidence and what is lost. Ask: drop it, keep it anyway, or test it first. Record each answer with `sponsor-decide`. Never drop an item without asking.
10. **`eeg-evidence-documenter`**: the design, the objections, the decisions. It writes the pages and the answer.
11. **Report** the answer with evidence IDs and links, cautions included. Ask before adding `new_failures` to the standing list, before any change to MASTERPLAN.md, ASSUMPTIONS.md or config, and log changed files in Documentation/LOGS.md.

If an agent stops early or returns OUT OF SCOPE, tell the Sponsor; do not do its work yourself.
