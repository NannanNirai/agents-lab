# agents-lab

Learning and building AI agents with Python and Gemini: tool calling, agent loops,
structured output, memory, human-in-the-loop approval, and real deployed bots.

## Project 1: Job Scout (Telegram bot)

An AI assistant that screens freelance job posts and helps decide which ones are worth applying to.

**How it works**

1. I paste a job post into the Telegram bot.
2. Gemini extracts it into a structured form (title, pay, client details, proposals).
3. Hard filters in code skip jobs below my minimum budget or rate, or that contain words like "unpaid".
4. Jobs that pass are scored 0–10 with a reason and red flags, using my priorities:
   skill fit 35% · low competition 25% · pay 20% · client quality 12% · clarity 8%.
5. The bot replies with the score and **Draft proposal / Skip** buttons.

**Design principles**

- **The model judges, code decides.** Exact rules (filters, competition lookup, weighted totals) run in code. Only fuzzy judgement goes to the model.
- **Unknown is flagged, never guessed.** Missing client details are shown as warnings, not invented.
- **Human in the loop.** Proposals are drafted for review and never sent automatically.
- **Locked to its owner.** The bot answers only one Telegram chat ID, for messages and button presses.
- **Prompt-injection aware.** Job text is treated as data, never as instructions.
- **No secrets in code.** Tokens and keys are read from environment variables.
- **Grounded drafting.** Proposals use only facts from my profile; every draft is reviewed by me before sending.

**Run it**

```bash
pip install -r requirements.txt
export TELEGRAM_BOT_TOKEN=...
export GEMINI_API_KEY=...
export ALLOWED_CHAT_ID=...
python job_scout/bot.py
```

**Status:** v0.3: extraction, filters, scoring, buttons and proposal drafting in my own style (few-shot, grounded in my real profile) work. Next: persistent memory and deployment on Render.

## Built with

Python · Gemini API (google-genai) · Pydantic · Telegram Bot API
