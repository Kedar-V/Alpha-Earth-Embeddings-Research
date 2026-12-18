# Joint training across the US, India and Africa: results and economic indicators

![Headline results](https://raw.githubusercontent.com/Kedar-V/Alpha-Earth-Embeddings-Research/master/docs/reports/figures/headline.png)

Soft MAE is the error of the predicted residential and non-residential fractions per tile (lower is better). Macro F1 scores the majority class (higher is better).

## Setup

![The 10 folds](https://raw.githubusercontent.com/Kedar-V/Alpha-Earth-Embeddings-Research/master/docs/reports/figures/folds.png)

The model is a vision transformer on OlmoEarth embeddings, Sentinel-2 imagery and surrounding-ring context, trained with L1 loss.

<details>
<summary>Table view</summary>

| Fold | Held-out cities | Held-out tiles (validation + test) | Test tiles |
| --- | --- | --- | --- |
| 1 | San Francisco, Lucknow, Cape Town | 435,842 | 346,531 |
| 2 | Chicago, Jaipur, Johannesburg | 417,647 | 334,059 |
| 3 | Los Angeles, Kolkata, Durban | 507,872 | 407,593 |
| 4 | New York, Chennai, Cairo, Ibadan | 356,807 | 283,565 |
| 5 | Denver, Hyderabad, Luxor, Bloemfontein | 393,141 | 317,223 |
| 6 | Houston, Ahmedabad, Aswan, Nairobi | 350,192 | 277,990 |
| 7 | Boston, Delhi, Port Said, Accra | 404,391 | 322,729 |
| 8 | Phoenix, Pune, Kano, Gqeberha | 405,504 | 325,830 |
| 9 | Seattle, Bengaluru, Abuja, Lagos | 583,428 | 467,402 |
| 10 | Atlanta, Mumbai, Alexandria, Port Harcourt | 409,616 | 327,214 |

Comparison models, scored on the same test tiles: the fine-tuned model is a US model fine-tuned for 5 epochs on validation tiles from the other cities in the region. The zero-shot model is the same US model without fine-tuning. The US-only model is trained, for each US city, on the other 9 US cities.

</details>

## Joint model vs fine-tuned models

![Results by region](https://raw.githubusercontent.com/Kedar-V/Alpha-Earth-Embeddings-Research/master/docs/reports/figures/region_results.png)

The joint model lowers soft MAE by 0.013 in India and 0.011 in Africa, and is 0.001 higher than the US-only model in the US.

<details>
<summary>Table view</summary>

| Region | Test tiles | Joint model | Comparison model | Zero-shot from US | GHSL |
| --- | --- | --- | --- | --- | --- |
| India | 1,190,721 | **0.167 / 0.837** | 0.179 / 0.814 (fine-tuned) | 0.221 / 0.789 | 0.254 / 0.613 |
| Africa | 1,290,274 | **0.141 / 0.854** | 0.153 / 0.832 (fine-tuned) | 0.192 / 0.794 | 0.226 / 0.672 |
| US | 929,141 | 0.160 / 0.871 | **0.158 / 0.877** (US-only) |  | 0.215 / 0.821 |
| All 37 cities | 3,410,136 | **0.155 / 0.853** |  |  | 0.233 / 0.699 |

Cells show soft MAE / macro F1. Bold marks the better model.

</details>

![Per-city change in soft MAE and macro F1, joint model vs comparison model](https://raw.githubusercontent.com/Kedar-V/Alpha-Earth-Embeddings-Research/master/docs/reports/figures/city_gains.png)

The joint model has lower soft MAE in 25 of 27 Indian and African cities, by up to 0.133 in Aswan, while the US cities split 5 and 5.

### By settlement type

![Joint model vs GHSL by settlement type](https://raw.githubusercontent.com/Kedar-V/Alpha-Earth-Embeddings-Research/master/docs/reports/figures/settlement.png)

In rural tiles, GHSL macro F1 is only 0.506, against 0.829 for the joint model.

<details>
<summary>Table view</summary>

| Settlement type | Test tiles | Joint model | GHSL |
| --- | --- | --- | --- |
| Rural | 191,857 | 0.143 / 0.829 | 0.278 / 0.506 |
| Semi-urban | 269,247 | 0.140 / 0.860 | 0.231 / 0.631 |
| Urban | 2,949,028 | 0.157 / 0.853 | 0.230 / 0.716 |

Cells show soft MAE / macro F1.

</details>

## Economic indicators

| Indicator | Source | Resolution | Cities | Test tiles with a value | Used for |
| --- | --- | --- | --- | --- | --- |
| GDP per capita (PPP), 2022 | [Kummu et al. 2025](https://doi.org/10.1038/s41597-025-04487-x) | 5 arc-min grid (about 9 km), admin-2 values | 37 | 99.9% or more in every country | Across cities, global fifths |
| Human Development Index, 2015 | [Kummu et al. 2018](https://doi.org/10.1038/sdata.2018.4) | 5 arc-min grid (about 9 km) | 37 | 99.9% or more in every country | Across cities, global fifths |
| Relative Wealth Index | Meta, [dataset](https://data.humdata.org/dataset/relative-wealth-index) and [Chi et al. 2022](https://doi.org/10.1073/pnas.2113658119) | About 2.4 km cells | 27 (India and Africa) | 90–100% per country | Fifths inside each country |
| Median household income, 2014–2018 | [US Census ACS](https://data.census.gov/table/ACSDT5Y2018.B19013) | Census tract | 10 (US) | 98.7% | Fifths US-wide and inside each city |

### Across cities: GDP per capita and HDI

![Macro F1 against city GDP per capita, joint model and GHSL](https://raw.githubusercontent.com/Kedar-V/Alpha-Earth-Embeddings-Research/master/docs/reports/figures/f1_vs_gdp.png)

The fitted lines are farthest apart in the poorest cities and closest in the richest cities.

![Spearman correlation between city wealth and accuracy](https://raw.githubusercontent.com/Kedar-V/Alpha-Earth-Embeddings-Research/master/docs/reports/figures/spearman.png)

Only GHSL macro F1 correlates with GDP per capita and HDI, and no correlation with the joint model is significant.

<details>
<summary>Table view</summary>

| Indicator (cities) | Joint soft MAE | Joint macro F1 | GHSL soft MAE | GHSL macro F1 |
| --- | --- | --- | --- | --- |
| GDP per capita (37) | 0.04 (p = 0.83) | 0.25 (p = 0.14) | −0.07 (p = 0.69) | **0.60 (p = 0.0001)** |
| HDI (37) | 0.15 (p = 0.39) | 0.19 (p = 0.25) | 0.10 (p = 0.57) | **0.42 (p = 0.009)** |
| Relative Wealth Index, city median (27) | −0.02 (p = 0.92) | 0.02 (p = 0.92) | −0.10 (p = 0.62) | 0.35 (p = 0.075) |

Cells show Spearman ρ (p). Bold marks p < 0.05.

</details>

![Non-residential recall per city](https://raw.githubusercontent.com/Kedar-V/Alpha-Earth-Embeddings-Research/master/docs/reports/figures/nres_recall.png)

GHSL's dependence on wealth comes from non-residential tiles, which it finds far less often outside the US.

![Macro F1 by global wealth fifth](https://raw.githubusercontent.com/Kedar-V/Alpha-Earth-Embeddings-Research/master/docs/reports/figures/global_fifths.png)

The richest GDP fifth is almost all US tiles. Most Delhi tiles have an HDI value of 1.0, which is possibly a data error.

<details>
<summary>Table view</summary>

| Fifth | GDP per capita (2022 $) | Joint | GHSL | HDI | Joint | GHSL |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 1,500–11,492 | 0.159 / 0.825 | 0.233 / 0.655 | 0.497–0.667 | 0.150 / 0.837 | 0.221 / 0.685 |
| 2 | 11,522–16,400 | 0.147 / 0.862 | 0.248 / 0.631 | 0.677–0.715 | 0.167 / 0.827 | 0.249 / 0.617 |
| 3 | 16,835–19,113 | 0.160 / 0.846 | 0.235 / 0.662 | 0.741–0.776 | 0.148 / 0.867 | 0.241 / 0.658 |
| 4 | 19,569–59,032 | 0.131 / 0.884 | 0.213 / 0.751 | 0.777–0.950 | 0.151 / 0.865 | 0.242 / 0.716 |
| 5 | 62,411–164,093 | 0.181 / 0.848 | 0.235 / 0.801 | 0.951–1.000 | 0.160 / 0.868 | 0.213 / 0.801 |

Cells show soft MAE / macro F1.

</details>

### Within countries: Relative Wealth Index

![Macro F1 by Relative Wealth Index fifth in six countries](https://raw.githubusercontent.com/Kedar-V/Alpha-Earth-Embeddings-Research/master/docs/reports/figures/rwi_fifths.png)

- The joint model is better than GHSL in 28 of 30 combinations of country and fifth, and both exceptions are in Accra.
- Inside countries, joint model macro F1 falls from 0.867 in the poorest fifth to 0.812 in the richest, and we did not test the cause.

### Within the US: household income

![Macro F1 by household income fifth, US-wide, within cities and per city](https://raw.githubusercontent.com/Kedar-V/Alpha-Earth-Embeddings-Research/master/docs/reports/figures/us_income_fifths.png)

Data: median household income of the census tract that contains each tile ([US Census ACS, 2014–2018](https://data.census.gov/table/ACSDT5Y2018.B19013)), with 98.7% of US tiles matched.

- With US-wide fifths, joint model macro F1 falls from 0.885–0.895 in the three poorest fifths to 0.832–0.844 in the two richest.
- New York, San Francisco and Boston make up 43% of the richest fifth, and richer cities have lower joint model macro F1 (ρ = −0.88).
- With fifths inside each city, joint model macro F1 stays between 0.856 and 0.882, with no clear trend.

## Economic stratified sampling

![Share of training draws per GDP band, natural and stratified](https://raw.githubusercontent.com/Kedar-V/Alpha-Earth-Embeddings-Research/master/docs/reports/figures/strat_sampling.png)

We retrained the joint model on the same folds, drawing poorer tiles more often: the under-$5k band rises from 2.8% to 7.3% of training draws.

![Change in macro F1 and soft MAE by GDP band, city wealth fifth and US income fifth](https://raw.githubusercontent.com/Kedar-V/Alpha-Earth-Embeddings-Research/master/docs/reports/figures/strat_bands.png)

Overall accuracy does not change (macro F1 0.853 in both runs), and only the under-$5k band moves by more than 0.01.

![Per-city change in macro F1 and soft MAE with stratified sampling](https://raw.githubusercontent.com/Kedar-V/Alpha-Earth-Embeddings-Research/master/docs/reports/figures/strat_cities.png)

A few African cities gain the most (Aswan, Abuja, Accra), while Luxor and Chicago lose the most.
