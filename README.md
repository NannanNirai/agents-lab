# agents-lab

Learning and building AI agents with Python and Gemini: tool calling, agent loops,
structured output, memory, human-in-the-loop approval, and real deployed bots.

## Project 1: Job Scout (Telegram bot)

An AI job-screening workflow with an agent layer. It screens freelance job posts,
scores them against my priorities, drafts proposals in my own style, and answers
questions about my saved jobs.

**How it works**

1. I paste a job post into the Telegram bot.
2. Gemini extracts it into a structured form (title, pay, client details, proposals).
3. Hard filters in code skip jobs below my minimum budget or rate, or that contain words like "unpaid".
4. Jobs that pass are scored 0–10 with a reason and red flags, using my priorities:
   skill fit 35% · low competition 25% · pay 20% · client quality 12% · clarity 8%.
5. The bot replies with the score and **Draft proposal / Skip** buttons.
6. `/ask` lets an AI agent answer questions about my saved jobs (for example, "which jobs should I apply to first?"), choosing its own read-only tools in a loop.

**Commands:** `/recent` (last 5 jobs) · `/add` (attach extra text to the last job) · `/ask` (agent mode) · `/reset` (clear chat memory)

**Design principles**

- **The model judges, code decides.** Exact rules (filters, competition lookup, weighted totals) run in code. Only fuzzy judgement goes to the model.
- **Workflow where steps are fixed, agent where they aren't.** Pasted jobs run a fixed pipeline; `/ask` lets the model plan its own tool calls.
- **Least privilege.** The agent has read-only tools plus draft-only writing. It cannot delete, change status or send anything.
- **Unknown is flagged, never guessed.** Missing client details are shown as warnings, not invented.
- **Grounded drafting.** Proposals use only facts from my profile; every draft is reviewed by me before sending.
- **Human in the loop.** Nothing is ever sent automatically.
- **Persistent memory.** Jobs, scores, statuses and drafts are stored in SQLite, with duplicate detection.
- **Locked to its owner.** The bot answers only one Telegram chat ID, for messages and button presses.
- **Prompt-injection and SQL-injection aware.** Job text is treated as data; database queries use parameters.
- **No secrets in code.** Tokens and keys are read from environment variables.

**Run it**

```bash
pip install -r requirements.txt
export TELEGRAM_BOT_TOKEN=...
export GEMINI_API_KEY=...
export ALLOWED_CHAT_ID=...
python job_scout/bot.py
```

**Status:** v0.5: extraction, filters, scoring, buttons, proposal drafting, persistent memory and agent mode work. Next: deployment on Render.

## Built with

Python · Gemini API (google-genai) · Pydantic · SQLite · Telegram Bot API
