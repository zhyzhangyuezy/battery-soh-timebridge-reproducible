# Data provenance and preparation

Source: CALCE battery data, University of Maryland:
https://calce.umd.edu/battery-data . The four cells are CS2_35, CS2_36,
CS2_37, and CS2_38. The original workbooks are not bundled. The processed
cycle-level CSVs are included unchanged; their SHA-256 checksums, row counts,
accepted cycle range, and chronological boundaries are in `data_manifest.json`.

Each CSV contains the full extraction output (ten `HI` columns, `SOH`, `cycle`,
capacity and diagnostic columns). The model selects only `HI1`, `HI3`, `HI4`,
`HI5`, `HI8`, `HI9`, `HI10`, and historical `SOH`, in that order. In manuscript
order these seven columns correspond to constant-current charge time,
constant-voltage charge time, IC peak magnitude, voltage at the IC peak,
maximum absolute discharge-voltage slope, discharge time from 3.8 to 3.4 V,
and mean discharge resistance. Manuscript HI1-HI7 labels are presentation
labels; they must not be substituted for the CSV column names.

`SOH` is cycle discharge capacity divided by the nominal 1.1 Ah capacity.
Rows are ordered by the extracted `cycle` column. A single isolated terminal
CS2_38 cycle (1067) is excluded under the documented gap rule; its raw CSV row
is retained. No model input uses future measurements. Chronological boundaries
are `[50%, 60%, 70%, 80%]` of accepted rows, rounded as in the code. The first
50% fits imputation and normalization. The next 10% selects the TimeBridge
backbone; the next 10% trains the residual MLP; the next 10% validates it and
supplies the DBO fitness; the final 20% is held out for test. Forecast origins
advance by eight records at validation and test. At each origin, the residual
history uses only earlier predictions whose true targets are already observed.

To repeat extraction after obtaining the CALCE workbooks, put the raw files
for one cell in a separate directory and run:

```bash
python scripts/run.py extract --dataset CS2_35 --raw-dir /path/to/CS2_35
```

This uses the archived extractor and settings. Match its output to the
manifest before claiming numerical replication; source file ordering, sheet
choice, units and quality flags matter. Extraction needs raw cycle, step,
time, voltage, current and resistance fields. The published processed CSVs
are the authoritative inputs for the recorded experiment metrics.
