# Joint training across the US, India and Africa: results and economic indicators

The charts are interactive and appear only in the [live doc](https://claude.ai/artifact/XkePb9cpU4p9Jy2uavH1Y4). Here each chart is shown by its title.

## Summary

A joint model trained on 37 cities is better than the fine-tuned models in India and Africa and equal to the US-only model in the US.

- **India:** The joint model lowers soft MAE from 0.179 to 0.167 and raises macro F1 from 0.814 to 0.837, and is better in 9 of 10 cities.
- **Africa:** The joint model lowers soft MAE from 0.153 to 0.141 and raises macro F1 from 0.833 to 0.854, with lower soft MAE in 16 of 17 cities.
- **US:** The joint model and the US-only model are equal (soft MAE 0.160 and 0.158, macro F1 0.871 and 0.877).
- **GHSL:** The joint model has lower soft MAE than GHSL in 36 of 37 cities (0.155 and 0.233 over all tiles).
- **Wealth:** GHSL accuracy increases with city GDP per capita (ρ = 0.60), but joint model accuracy does not (ρ = 0.25, p = 0.14).

Soft MAE is the error of the predicted residential and non-residential fractions per tile (lower is better), macro F1 scores the majority class (higher is better), and all scores come from held-out cities.

## Setup

We split the 37 cities into 10 folds by city, trained a new model for each fold on the other cities, and scored the held-out cities (3.41 million test tiles).

| Fold | Held-out cities | Held-out tiles |
| --- | --- | --- |
| 1 | San Francisco, Lucknow, Cape Town | 435,842 |
| 2 | Chicago, Jaipur, Johannesburg | 417,647 |
| 3 | Los Angeles, Kolkata, Durban | 507,872 |
| 4 | New York, Chennai, Cairo, Ibadan | 356,807 |
| 5 | Denver, Hyderabad, Luxor, Bloemfontein | 393,141 |
| 6 | Houston, Ahmedabad, Aswan, Nairobi | 350,192 |
| 7 | Boston, Delhi, Port Said, Accra | 404,391 |
| 8 | Phoenix, Pune, Kano, Gqeberha | 405,504 |
| 9 | Seattle, Bengaluru, Abuja, Lagos | 583,428 |
| 10 | Atlanta, Mumbai, Alexandria, Port Harcourt | 409,616 |

**Model:** a vision transformer on OlmoEarth embeddings, Sentinel-2 imagery and surrounding-ring context, trained with L1 loss and stopped early on the validation tiles of the held-out cities.

**Comparison models,** scored on the same test tiles:

- **Fine-tuned model (India, Africa):** a US model fine-tuned for 5 epochs on validation tiles from the other cities in the region.
- **Zero-shot model (India, Africa):** the same US model without fine-tuning.
- **US-only model (US):** for each US city, a model trained on the other 9 US cities.
- **GHSL:** the GHS-BUILT-S residential and non-residential split.

## Joint model vs fine-tuned models

The joint model lowers soft MAE by 0.013 in India and 0.012 in Africa, and is within 0.001 of the US-only model in the US.

| Region | Test tiles | Joint model | Comparison model | Zero-shot from US | GHSL |
| --- | --- | --- | --- | --- | --- |
| India | 1,190,721 | **0.167 / 0.837** | 0.179 / 0.814 (fine-tuned) | 0.221 / 0.789 | 0.254 / 0.613 |
| Africa | 1,290,274 | **0.141 / 0.854** | 0.153 / 0.833 (fine-tuned) | 0.192 / 0.794 | 0.226 / 0.672 |
| US | 929,141 | 0.160 / 0.871 | **0.158 / 0.877** (US-only) |  | 0.215 / 0.821 |
| All 37 cities | 3,410,136 | **0.155 / 0.853** |  |  | 0.233 / 0.699 |

Cells show soft MAE / macro F1, and bold marks the better model.

*Chart: Joint training lowers error in most held-out cities (held-out test tiles, 37 cities, one model per fold)*

The joint model has lower soft MAE in 25 of 27 Indian and African cities, by up to 0.133 in Aswan, while the US cities split 5 and 5.

### By settlement type

The gain over GHSL is largest in rural tiles, where GHSL macro F1 is only 0.506.

| Settlement type | Test tiles | Joint model | GHSL |
| --- | --- | --- | --- |
| Rural | 191,857 | 0.143 / 0.829 | 0.278 / 0.506 |
| Semi-urban | 269,247 | 0.140 / 0.860 | 0.231 / 0.631 |
| Urban | 2,949,028 | 0.157 / 0.853 | 0.230 / 0.716 |

## Economic indicators

GHSL accuracy depends on city wealth, but joint model accuracy does not.

**Data:** GDP per capita 2022 (Kummu et al. 2025) and HDI 2015 (Kummu et al. 2018) compared across cities, and Meta's Relative Wealth Index (about 2.4 km, Indian and African cities only) compared inside each country.

### Across cities: GDP per capita and HDI

*Chart: GHSL accuracy increases with city wealth, but joint model accuracy does not (held-out test tiles, 37 cities; GDP per capita from Kummu et al. 2025)*

The fitted lines are farthest apart in the poorest cities and closest in the richest cities.

Spearman ρ (p) between the indicator value and the accuracy of each city:

| Indicator (cities) | Joint soft MAE | Joint macro F1 | GHSL soft MAE | GHSL macro F1 |
| --- | --- | --- | --- | --- |
| GDP per capita (37) | 0.04 (p = 0.83) | 0.25 (p = 0.14) | −0.07 (p = 0.69) | **0.60 (p = 0.0001)** |
| HDI (37) | 0.15 (p = 0.39) | 0.19 (p = 0.25) | 0.10 (p = 0.57) | **0.42 (p = 0.009)** |
| Relative Wealth Index, city median (27) | −0.02 (p = 0.92) | 0.02 (p = 0.92) | −0.10 (p = 0.62) | 0.35 (p = 0.075) |

Outside the US, GHSL finds only 6–55% of non-residential tiles, against 47–98% for the joint model.

In global fifths of tiles, GHSL macro F1 reaches 0.80 only in the richest fifth, and the richest GDP fifth is almost all US tiles.

| Fifth | GDP per capita (2022 $) | Joint | GHSL | HDI | Joint | GHSL |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 1,500–11,492 | 0.159 / 0.825 | 0.233 / 0.655 | 0.497–0.667 | 0.150 / 0.837 | 0.221 / 0.685 |
| 2 | 11,522–16,400 | 0.147 / 0.862 | 0.248 / 0.631 | 0.677–0.715 | 0.167 / 0.827 | 0.249 / 0.617 |
| 3 | 16,835–19,113 | 0.160 / 0.846 | 0.235 / 0.662 | 0.741–0.776 | 0.148 / 0.867 | 0.241 / 0.658 |
| 4 | 19,569–59,032 | 0.131 / 0.884 | 0.213 / 0.751 | 0.777–0.950 | 0.151 / 0.865 | 0.242 / 0.716 |
| 5 | 62,411–164,093 | 0.181 / 0.848 | 0.235 / 0.801 | 0.951–1.000 | 0.160 / 0.868 | 0.213 / 0.801 |

Cells show soft MAE / macro F1, and the Delhi HDI value of 1.0 is possibly a data error.

### Within countries: Relative Wealth Index

*Chart: Within countries, the joint model does slightly worse in richer neighborhoods (held-out test tiles in 27 Indian and African cities; wealth fifths computed within each country from Meta's Relative Wealth Index)*

The joint model is better than GHSL in 28 of 30 combinations of country and fifth, and both exceptions are in Accra.

Inside countries, joint model macro F1 falls from 0.867 in the poorest fifth to 0.812 in the richest, and we did not test the cause.

### Within the US: household income

Inside the US, the joint model is less accurate in the richest fifths, but most of this drop comes from differences between cities.

**Data:** median household income of the census tract that contains each tile (US Census ACS, 2014–2018), with 98.7% of US tiles matched.

*Chart: US-wide, joint model F1 falls in the richest fifths. Inside each city, it changes little (held-out test tiles in the 10 US cities; median household income from the US Census American Community Survey, 2014–2018)*

With US-wide fifths, joint model macro F1 falls from 0.885–0.895 in the three poorest fifths to 0.832–0.844 in the two richest.

New York, San Francisco and Boston make up 43% of the richest fifth, and richer cities have lower joint model macro F1 (ρ = −0.88).

With fifths inside each city, joint model macro F1 stays between 0.856 and 0.882, with no clear trend.
