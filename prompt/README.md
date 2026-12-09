# Prompts for each team member

Paste your prompt into your AI coding assistant (Claude, Gemini in Colab, Cursor, …) at the start of your work block. **Attach or paste the repo's main `README.md` along with it.** The "Shared contract" section of the README is the single source of truth for every JSON format and function signature. The prompts point to it rather than repeat it, so the formats can never drift apart.

| File | Who | When |
|---|---|---|
| [`00_kickoff.md`](00_kickoff.md) | everyone, together | Day 1, 09:00–09:30 |
| [`person_A_symbolic.md`](person_A_symbolic.md) | Person A | Day 1 Block 1 + Block 2, Day 2 |
| [`person_B_optimize.md`](person_B_optimize.md) | Person B | Day 1 Block 1 + Block 2, Day 2 |
| [`person_C_llm_eval_demo.md`](person_C_llm_eval_demo.md) | Person C | Day 1 Block 1 + Block 2, Day 2 |

How the prompts avoid overlap:

- **One owner per file.** Each prompt lists the files that person may edit and tells the assistant not to touch anything else.
- **Stub-first.** At kickoff everyone pushes a stub of their module with the exact signatures, so imports work from minute one and nobody waits.
- **Handoffs are explicit.** Each prompt says what that person receives from whom, what they deliver, and when (before lunch, Sync 1 at 15:30, Day 2 integration).
- **The contract is frozen.** If an assistant thinks the format must change, it has to stop and ask you. You then raise it with the team.
