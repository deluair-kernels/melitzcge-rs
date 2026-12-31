# ICIO 2020 SAM extract

**VERIFIED on 2026-12-30** against the three supplied files in `/tmp/sota-data/`. These CSVs are byte-for-byte copies, including headers. The files identify 2020 as the reference year and use trillions of USD. Counts exclude header rows. The [OECD Inter-Country Input-Output tables](https://www.oecd.org/en/data/datasets/inter-country-input-output-tables.html) are the named source series.

| Supplied file | Rows | Columns | SHA-256 |
| --- | ---: | ---: | --- |
| oecd_icio_2020_sam_bilateral.csv | 216 | 5 | `cfed737c84b0fb15d48238a2fec5e2150dc99b8edbd231bad2ccc16006853e2d` |
| oecd_icio_2020_sam_factors_fd.csv | 36 | 6 | `3b5733e2811e5735516a87c51a308263439dcaac72c8cf81d107a486ce683153` |
| oecd_icio_2020_sam_intermediate.csv | 216 | 4 | `421696b8fe5cc9fc7c81f57b47f43e2ccf3508db3da8b26a995edece4b013b4b` |

**COULD NOT CONFIRM** the upstream OECD release edition, country and industry concordances, balancing adjustments or labor/capital split methodology. No generator or original disaggregated tables accompanied the staged files. Cite the supplied aggregation when using these figures. Retain the group codes verbatim.

**VERIFIED from the supplied tables**. Each key occurs once. The six regions are USA, CHN, EUR, IND, EAP and ROW. Each contains AGR, ENE, HMF, LMF, TRN and SRV. Bilateral flows include domestic sales. All tariff powers equal one. At the displayed source precision, maximum absolute differences in trillion USD are 2e-15 for output versus costs, 2e-15 for output versus sales and 3e-15 for purchases versus use. Consumption and investment are combined in the extract. Their split, the elasticities, depreciation, participation calibration and policy shocks are model assumptions described in the [README](../README.md).
