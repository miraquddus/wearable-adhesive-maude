# Labeling guidelines (gold standard)

The gold labels are the reference that both classifiers are scored against, so they must be applied the same way every time. Label with `python -m wearables.label`. It shows 200 narratives, sampled equally across device groups in a fixed random order.

## Primary label: choose one

| Label | Use when the narrative says... | Examples |
|---|---|---|
| `early_detachment` | The device lifted, loosened or fell off before its intended wear period ended, and no skin injury is described. | "sensor fell off on day 4", "pod came off in the shower", "patch would not stay on" |
| `skin_irritation` | Redness, itching, rash, bumps or irritation at the site, with no blisters or open skin. | "red itchy rash under the adhesive" |
| `blister_or_wound` | Blisters, open wounds, raw or torn skin, burns or scarring at the site. | "blistered skin", "open sore where the patch was" |
| `site_infection` | Infection at the insertion or wear site: cellulitis, abscess, pus, or antibiotics given for the site. | "pus at the sensor site, prescribed antibiotics" |
| `allergic_reaction` | The report itself calls it allergic: allergy, contact dermatitis, hives, or swelling attributed to allergy. | "allergic reaction to the adhesive" |
| `removal_injury` | Pain or skin damage caused while taking the device or its adhesive off. | "skin came off when removing the sensor" |
| `not_adhesive_related` | The adhesive or skin words appear, but the problem is something else: sensor readings, needle, software, insertion or packaging. | "sensor inaccurate; skin was fine" |

### Tie-break rules
1. **Skin outcome beats detachment.** If the device fell off *and* the skin was injured, label the skin outcome.
2. **Most severe skin outcome wins:** site_infection > allergic_reaction (only if stated) > blister_or_wound > removal_injury > skin_irritation.
3. **Don't infer allergy.** A rash is `skin_irritation` unless the text says allergy or contact dermatitis.
4. **Manufacturer boilerplate** ("investigation is ongoing", "no conclusion can be drawn") doesn't change the label. Use what the event description says.
5. If the narrative is too vague to decide, choose the closest label and note the report key. Don't skip it, because skipping biases the gold set.

## Factors: choose all that are stated
`sweat_or_exercise`, `water`, `heat_or_humidity`, `overpatch_or_barrier`, `clothing_snag`. Mark a factor only when the text says it, never because it seems likely.

## Recording agreement (optional, recommended)
If a colleague labels 50 of the same reports independently, `evaluate.py` can report the agreement between the two of you (Cohen's kappa). That shows how hard the task is and sets a ceiling for any classifier.
