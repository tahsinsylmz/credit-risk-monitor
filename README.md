# Credit Risk Monitor 🏦

**PD (Probability of Default) modelling dashboard — an IFRS 9 / ECL-inspired educational project.**
Logistic Regression as the regulator-friendly baseline vs. LightGBM as the AI benchmark, with WoE/IV feature analysis, plain-language reason codes and an illustrative macro stress-test module.

> 🎓 Built by a final-year Information Systems Engineering student as a
> 2-week deep-dive into credit risk modelling. Honest scope: PD only —
> LGD and EAD are deliberately out of scope.

## Why these choices (the story)
- **ECL = PD × LGD × EAD.** This project models the PD component.
- **WoE / IV feature analysis** — the classic banking approach; variables with IV < 0.02 are dropped and the decision is documented.
- **Logistic Regression** stays fully explainable for regulatory review (BDDK / ECB); **LightGBM** (`scale_pos_weight` for class imbalance) shows the AI headroom. Evaluated with **AUC-ROC and Gini**, never accuracy.
- **Reason codes:** every decision comes with plain-language drivers — a recommendation nobody understands is a recommendation nobody trusts.
- **Stress test:** FX / inflation / unemployment sliders apply *illustrative* PD multipliers. **These elasticities are NOT calibrated** — the module demonstrates the mechanism, not a forecast.

## Quickstart
```bash
pip install -r requirements.txt
# Optional: download Kaggle "Give Me Some Credit" cs-training.csv into /data
# (without it, a realistic synthetic fallback is used automatically)
streamlit run app.py
```

## Structure
```
src/data.py   # loading + documented cleaning decisions
src/woe.py    # WoE / IV computation
src/train.py  # LR + LightGBM benchmark, reason codes
app.py        # Streamlit dashboard
```

## Roadmap
- [x] End-to-end pipeline (data → WoE/IV → LR vs LightGBM → dashboard)
- [ ] Real Kaggle data swap-in + updated benchmark
- [ ] Calibration curve & threshold analysis
- [ ] 🇮🇹 Italian summary (Sintesi in italiano — in arrivo)

## Author
**Ahmet Tahsin Söylemez** — [LinkedIn](https://www.linkedin.com/in/tahsinsoylemez/) · [GitHub](https://github.com/tahsinsylmz)
