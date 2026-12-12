# When Wearables Don't Stick

**Adhesive failures and skin reactions in FDA adverse-event reports for skin-worn medical devices**

openFDA data engineering · LLM narrative classification (Claude API) with hand-label validation · evidence chatbot · Python · DuckDB · pytest · GitHub Actions

Continuous glucose monitors (CGMs), insulin pumps and ECG heart-monitor patches only work while they stay attached to the skin, sometimes for 14 days, through sweat, showers and exercise. That makes the pressure-sensitive adhesive part of the medical device, and a source of two kinds of problems: devices that come off early, and skin that reacts to the adhesive. This project measures how these problems show up in the FDA's MAUDE database, separates them by device type, and reads the report narratives to find out what actually happened.

I formulate acrylic pressure-sensitive adhesives professionally. That background shaped the questions here: what fails (adhesion or skin tolerance), under what conditions, and how the wear period interacts with both.

> **Read this first.** MAUDE is a passive reporting system. The FDA states that its reports should not be used to estimate how often events happen, track changes in event rates, or compare devices. Everything below describes **the mix of reports within each device group**. It does not rank products or say one device is safer. Coding practices also differ between manufacturers, and that alone can move these shares.

## Data

- **Source:** openFDA device adverse-event API (MAUDE), reports received **1 Jan 2019 to 30 Nov 2026**.
- **Device groups** are defined by FDA product code, so they're device types, not brands:

| Group | FDA product codes | Typical wear | Reports |
|---|---|---|---:|
| Prescription CGM | QBJ, QLG, PZE, PQF | 10–15 days | 2,943,193 |
| Over-the-counter CGM (sold since 2024) | SAF | 14–15 days | 2,965 |
| Patch insulin pump (tubeless) | QFG, LZG + brand Omnipod | 3 days | 326,192 |
| Tubed insulin pump (adhesive infusion set) | QFG, LZG, OYC, excluding Omnipod | 2–3 days (set) | 1,628,735 |
| ECG monitoring patch | DSH, QYX | up to 14 days | 1,520 |

- **Structured counts** come from openFDA's count endpoint, so they cover every matching report: device problem codes, patient problem codes, event types and year received.
- **Narrative sample:** 3,148 reports whose text mentions adhesive or skin terms, drawn at random from each quarter for each group (up to 25 per quarter, fixed seed). The sample is fully reproducible from `src/wearables/config.py`.

## Findings from the structured codes (all reports)

![Coded shares](reports/figures/01_coded_shares.png)

1. **Detachment dominates the over-the-counter CGM reports.** **58.7%** of OTC CGM reports (1,741 of 2,965) carry a detachment code, against **5.3%** of prescription CGM reports (157,296 of 2.94 million). Prescription CGM reports are dominated by wireless and accuracy problems instead. The OTC devices are new, and many of their users are healthy people tracking glucose for wellness or sport, so reporting patterns may differ. The gap is a signal worth investigating, not proof of a weaker adhesive.
2. **Failure to bond is a defining report type for the tubeless patch pump.** **34.8%** of patch pump reports (113,386 of 326,192) are coded "Loss of or Failure to Bond." For tubed pumps, whose adhesive holds only a small infusion set, the share is **1.2%**.
3. **ECG patches generate skin reports, not detachment reports.** **55.2%** of ECG patch reports (839 of 1,520) list a skin finding as a patient problem: skin inflammation or irritation, hypersensitivity or allergic reaction, and contact dermatitis. Only 0.3% are coded as detachment, and 58.1% are classed as injuries.
4. **Reported detachment counts grew sharply.** Prescription CGM reports coded as detachment rose from **3,483 in 2019 to 72,874 in 2025**. Use of these devices grew a lot over the same period, so this is a count of reports, not a rate.

![Adhesion-coded reports by year](reports/figures/02_adhesion_by_year.png)

## What the narratives say (keyword baseline, being validated)

![Narrative labels](reports/figures/03_narrative_labels.png)

Each sampled narrative gets one primary label: early detachment, skin irritation, blister or wound, site infection, allergic reaction, removal injury, or not adhesive-related. The labels above come from the **rule-based keyword baseline**. It can't handle negation or context, so treat these shares as provisional until the Claude classifier is scored against hand labels (see *Classifier validation* below).

- **Patch pump** narratives are mainly about the pod coming off (**49.5%** of sampled reports). **Tubed pump** narratives are similar but with more off-topic mentions.
- **ECG patch** narratives are overwhelmingly about skin reactions the report calls allergic (**62.5%**).
- **CGM** narratives that reach MAUDE as skin events are often about **infection at the insertion site** (35.1% prescription, 70.3% OTC under the keyword rules). Many of these describe cellulitis or abscesses treated with antibiotics, which is a wound-care issue rather than an adhesive-chemistry issue.
- Among detachment narratives, **sweat or exercise** comes up in 8.3% of prescription CGM reports and **water** in 4.2%. Most reports give no cause at all, which is itself a finding about report quality.

![Detachment factors](reports/figures/04_detachment_factors.png)

## Classifier validation

The keyword baseline is there to be beaten. The Claude classifier (`src/wearables/llm.py`) reads each narrative and returns structured output through a forced tool call: a primary label, contributing factors, the wear day of failure, a confidence level, and a short evidence quote. The system prompt is cached, results are cached per report so interrupted runs resume, and errors are logged rather than fatal.

Both classifiers are scored against a **hand-labeled gold set** of 200 narratives, sampled equally across groups and labeled with written guidelines (`data/labels/GUIDELINES.md`). The scores are accuracy, Cohen's kappa, macro-F1, per-class precision and recall, and the confusion matrix (`src/wearables/evaluate.py`).

**First LLM run (Dec 2026):** `claude-haiku-5-5` classified 200 prescription-CGM narratives with **no errors**, using about 177,000 tokens in total. It agreed with the keyword baseline on **81.5%** of reports. The disagreements are where the keyword rules are weakest. The LLM moved "irritation" reports to `blister_or_wound` when the text described raw or scabbing skin. It also marked a broken sensor tip left in the skin as not adhesive-related, even though the keyword rules had called it an infection. Agreement isn't accuracy, though. **Accuracy (kappa, macro-F1) will be reported once the 200-report hand-labeled gold set is complete.** Limited runs now classify the same stratified sample as the labeling tool, so the two line up.

## Evidence chatbot

`app.py` (Streamlit) and `python -m wearables.chatbot.agent` give you a chat assistant over the study data. It uses **two tools**:

- `run_sql`: read-only aggregate queries over the study tables. A `sqlglot` guard allows only a single SELECT over the six known tables, and DuckDB runs with external file access disabled and configuration locked.
- `search_reports`: finds real narratives and returns short excerpts with each report's FDA MAUDE link, so answers can quote evidence.

Its rules: every number must come from a query; examples are cited by report key; it explains MAUDE's limits rather than ranking brands; and it points people describing their own symptoms to a clinician and to FDA MedWatch.

## Reproduce

```bash
git clone https://github.com/miraquddus/wearable-adhesive-maude.git && cd wearable-adhesive-maude
pip install -e ".[app,dev]"

export OPENFDA_API_KEY=...          # free key from open.fda.gov/apis/authentication
python -m wearables.collect         # ~330 API requests -> data/processed/
python -m wearables.analyze         # keyword labels, figures, reports/metrics.json

python -m wearables.label           # hand-label 200 narratives (gold standard)
export ANTHROPIC_API_KEY=...
python -m wearables.llm             # Claude classification (default model claude-haiku-5-5)
python -m wearables.evaluate        # keyword vs. LLM vs. gold
python -m wearables.analyze         # figures switch to LLM labels automatically
streamlit run app.py                # evidence chatbot
```

GitHub Actions runs the same steps. The **data-pipeline** workflow refreshes the data and figures (it needs the `OPENFDA_API_KEY` secret), and **llm-classify** runs classification and evaluation (it needs `ANTHROPIC_API_KEY`). The **tests** workflow runs 38 offline tests on every push, using a fake openFDA server and a fake Anthropic client.

## Repository layout

```
src/wearables/
  config.py      study definition: groups, window, code sets, label taxonomy
  openfda.py     API client with retries and rate-limit handling
  collect.py     structured counts + reproducible narrative sample
  keywords.py    rule-based baseline classifier
  llm.py         Claude classifier (forced tool use, caching, resumable)
  label.py       hand-labeling CLI for the gold set
  evaluate.py    accuracy, kappa, macro-F1, confusion matrices
  analyze.py     metrics.json and figures
  chatbot/       evidence assistant: SQL guard, tools, agent loop
app.py           Streamlit chat
data/processed/  collected tables and labeled sample (refreshed by CI)
reports/         metrics.json and figures
tests/           offline test suite
```

## Limitations

- MAUDE is affected by under-reporting, duplicate reports, and manufacturer-specific coding and narrative templates. Shares within a group aren't rates, and differences between groups can reflect reporting practice.
- The narrative sample is selected by keyword, so it describes adhesion and skin *candidate* reports, not all reports.
- The quarterly sample takes a block of consecutive results at a random offset, so it's random between blocks but clustered within each block.
- Narratives are redacted by the FDA for privacy and are often short, so many give no wear day or cause.

## Source and license

U.S. Food and Drug Administration, [openFDA device adverse event API](https://open.fda.gov/apis/device/event/) (MAUDE). openFDA data is public domain; openFDA asks users not to rely on it for medical decisions. Code is MIT licensed. This is an independent project, not affiliated with the FDA, any device manufacturer or Anthropic.
