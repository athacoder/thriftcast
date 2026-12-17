# Data

Three stores, all in the same format (`values.bin` float32 + `series.jsonl`), all
git-ignored under `data/`. Rebuild them with the commands below.

## Real pretraining corpus: GiftEvalPretrain sample

```bash
python -m thriftcast.corpus plan     # preview
python -m thriftcast.corpus build    # resumable; raw shards are deleted after conversion
```

- **Source:** [Salesforce/GiftEvalPretrain](https://huggingface.co/datasets/Salesforce/GiftEvalPretrain),
  the LOTSA collection with GIFT-Eval's test data removed. 975 GB in 152 folders and 6,376
  Arrow shards (listed 2026-12-12).
- **Sample:** folders that differ only by a year (era5_1989 ... era5_2018, cmip6_*,
  largest_*) form one group: 87 groups. Each group gets at most 4 GB of raw shards, picked
  by seed 20261212, so small datasets come in whole and the giants are sampled: 200 shards,
  36.2 GB raw.
- **Conversion:** each row's `target` becomes one series; multivariate rows (ERA5 has 45
  variables, CMIP6 53) become one series per variable. Covariates are dropped. Series with
  fewer than 20 finite points are dropped. Missing values stay as NaN.
- **Result (built 2026-12-12):** 1,272,069 series, 7.05 billion points, 27 GB on disk, in
  87 groups; 135 series dropped as too short. The four largest groups (cmip6,
  buildings_900k, era5, largest) hold about 1 billion points each.

### Validation groups

`python -m thriftcast.data validation` holds out 8 whole groups, spread over frequencies,
for validation loss and checkpoint choice; they never enter training. Written once to
`configs/validation_groups.json`:

| Group | Frequency | Series | Points |
|---|---|---|---|
| wind_power | 4S | 1 | 7.4M |
| wind_farms_with_missing | T | 337 | 172.2M |
| PEMS08 | 5T | 510 | 9.1M |
| kdd2022 | 10T | 134 | 4.7M |
| taxi_30min | 30T | 67,984 | 55.0M |
| lcl | H | 713 | 9.5M |
| m5 | D | 30,490 | 58.3M |
| project_tycho | W | 1,258 | 1.4M |

That is 318M points held out and 6.73 billion left for training.

### Licence

- The collection is tagged **Apache-2.0** on Hugging Face, and its card says: "This
  release is for research purposes only in support of an academic paper." Same for LOTSA
  (`Salesforce/lotsa_data`) and the uni2ts repository.
- **No per-dataset licences are published** by Salesforce: not on either dataset card, not
  in the Moirai paper's LOTSA tables (appendix A, tables 8-17, which have no licence
  column), not in the uni2ts README. Checked 2026-12-12.
- So the upstream terms of each of the 87 sources are unknown. Training and private
  evaluation are within the stated research use. **Before publishing weights** (Phase 9),
  check each upstream source's own terms; if that cannot be done, publish code and results
  only (`PLAN.md` section 9).

### Per-source check (2026-12-17)

Upstream terms of the training groups, largest first. Share is of the 6.73 billion
training points. Groups under 0.5% are summarised by family.

| Group | Share | Upstream terms | Source |
|---|---|---|---|
| cmip6 | 14.7% | CC BY 4.0 by default since Oct 2022; some modelling groups keep CC BY-NC-SA in the file's `license` attribute (not checked per file) | [PCMDI terms](https://pcmdi.llnl.gov/CMIP6/TermsOfUse/TermsOfUse6-2.html) |
| buildings_900k | 14.7% | CC BY 4.0 | [OEDI 5859](https://data.openei.org/submissions/5859) |
| era5 | 14.5% | CC BY 4.0 (replaced the Copernicus licence, July 2025) | [ECMWF forum](https://forum.ecmwf.int/t/cc-by-licence-to-replace-licence-to-use-copernicus-products-on-02-july-2025/13464) |
| largest (LargeST) | 13.4% | **CC BY-NC 4.0**, non-commercial | [LargeST README](https://github.com/liuxu77/LargeST) |
| residential_load_power, residential_pv_power | 12.1% | CC BY 4.0, if the source is Monash/SwitchDin Zenodo 8219786 (source match and licence unverified on the record itself) | [Zenodo 8219786](https://zenodo.org/records/8219786) |
| extended_web_traffic, kaggle_web_traffic_weekly, wiki-rolling_nips | 6.4% | Wikipedia pageviews are CC0; Monash copies are CC BY 4.0 | [Wikimedia](https://download.wikipedia.com/legal.html) |
| azure_vm_traces | 4.8% | CC BY 4.0 | [AzurePublicDataset](https://github.com/Azure/AzurePublicDataset) |
| borg_cluster_data | 4.2% | CC BY 4.0 | [google/cluster-data](https://github.com/google/cluster-data) |
| Q-TRAFFIC | 3.9% | **None found** (Baidu Map data, KDD 2018 paper) | [BaiduTraffic](https://github.com/JingqingZ/BaiduTraffic) |
| alibaba_cluster_trace | 2.8% | **None found**; "for study or research purposes" | [alibaba/clusterdata](https://github.com/alibaba/clusterdata) |
| london_smart_meters (Monash) | 2.5% | CC BY 4.0 | [Monash archive](https://huggingface.co/datasets/Monash-University/monash_tsf) |
| favorita_sales, favorita_transactions | 2.1% | **Kaggle competition data**; rules not readable without login | Kaggle |
| subseasonal, subseasonal_precip | 1.0% | **None found** (SubseasonalRodeo, Harvard Dataverse) | [Microsoft Research](https://microsoft.com/en-us/research/?p=563532) |
| PEMS03/04/07, PEMS_BAY | 1.0% | **None found** (Caltrans PeMS via LibCity) | [LibCity datasets](https://www.github.com/AI4CTS/Bigscity-LibCity-Datasets) |
| weather, china_air_quality, smaller traffic, building and Monash sets | ~2% | Monash sets CC BY 4.0; the rest not checked one by one | |

Validation groups (m5, taxi_30min, etc.) never enter training and are left out.

What this means:
- About 70% of training points carry permissive terms (CC BY 4.0 or CC0, with credit).
- 13.4% is non-commercial (LargeST), and about 10% has no terms found, so the weights
  cannot be released under a permissive licence on this evidence.
- Precedent: Salesforce released Moirai 1.0 and 2.0 weights, trained on the same
  collection, as **CC BY-NC 4.0** and "for research purposes only" (model cards on
  Hugging Face, read 2026-12-17). Amazon's Chronos-Bolt is Apache-2.0 but was trained
  on different data.
- Whether trained weights are a derivative of their training data is legally unsettled.
  This table records upstream terms; it is not legal advice.

## Synthetic pool

```bash
python -m thriftcast.synth build     # 1M KernelSynth + 1M structural series, 1,024 points each
```

Own data. Generators described in `src/thriftcast/synth.py`; seeded by chunk, so a rebuild
reproduces it. About 0.07% of KernelSynth draws fail Cholesky even with extra jitter and
are dropped. Built 2026-12-12: 999,283 KernelSynth + 1,000,000 structural series, 2.05
billion points, 7.9 GB.

## Loading speed

The training loader reads windows of 1,040 points with 32 threads of plain file reads
(see `thriftcast/data.py` for why not a memory map). Measured 2026-12-12 on the full
stores, 75% real windows, one process: about 15,300 windows/s = 980k tokens/s, while
other jobs were loading the CPU. The plan's bar is twice the training speed of the
smallest IsoFLOP model.

## Indian held-out set (frozen)

```bash
python -m thriftcast.indian fetch
python -m thriftcast.indian verify   # must pass before any evaluation
```

Frozen 2026-12-12; the SHA-256 of every raw file and of the store is in
`configs/indian_manifest.json`, and `build` refuses to run again. **Never used for
training, tuning, early stopping or picking a model.**

| Group | Frequency | Series | Points | Source | Terms |
|---|---|---|---|---|---|
| electricity | daily | 129 | 551,061 | Grid-India (POSOCO) daily power supply reports, 2013-01-02 to 2026-12-02, compiled by Robbie Andrew ([robbieandrew.github.io/india](https://robbieandrew.github.io/india/), `POSOCO_data.csv`) | No licence stated on the compilation; the page asks for a citation (Andrew, R., "Indian Energy and Emissions Data"). Underlying reports are public Grid-India publications |
| food_prices | monthly | 1,140 | 157,941 | WFP food prices for India ([HDX](https://data.humdata.org/dataset/wfp-food-prices-for-india)), copied from Nowcaster's raw folder | CC BY 3.0 IGO, attribution: World Food Programme |
| cpi | monthly | 15 | 2,700 | MoSPI CPI, base 2012, All India (MoSPI open API), copied from Nowcaster | No licence text found on the API (Nowcaster's `docs/data-sources.md`) |

Rules applied:
- Electricity: every column except PeakShortage and EnergyShortage (zero almost every
  day, so scaled errors are undefined). Series need at least 365 finite days.
- Food prices: one series per market, commodity, price type and unit, on a monthly grid
  with gaps as NaN. Five months that WFP filled by copying the month before (2024-11,
  2024-12, 2026-04, 2026-07, 2026-08; found in Nowcaster) are set to missing. Series need
  at least 48 finite months; 2,474 of 3,614 are shorter and dropped.
- Leading and trailing missing values are trimmed.

Not included, and why:
- Grid-India coal stocks (same compiler): a handful of national totals with unexplained
  jumps.
- CPCB air quality and Agmarknet mandi prices: need an account or API key (OpenAQ,
  data.gov.in). Candidates if the set needs to grow.
- Headway bus data: no Delhi OTD real-time key yet, so no data.

**Publishing:** series ids, the manifest and scores only. The electricity compilation has
no stated licence, so its values are not republished.
