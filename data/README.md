# Datasets

The datasets are not redistributed in this repository. Obtain them from their
authors and place the CSV files here under these names:

| File | Dataset | Reference |
|---|---|---|
| `5G-NIDD.csv` | 5G-NIDD (combined flow file, Argus features, `Label`, `Attack Type`, `Attack Tool`) | Samarakoon et al., *5G-NIDD: A comprehensive network intrusion detection dataset generated over 5G wireless network*, 2022 |
| `5GC_PFCP.csv` | 5GC PFCP intrusion detection dataset (CICFlowMeter features, `Label`) | Amponis et al., *5G Core PFCP Intrusion Detection Dataset*, MOCAST 2023 |
| `5GAD.csv` | 5GAD (packet/payload features, `label`, `attack_type`) | Coldwell et al., *Machine Learning 5G Attack Detection in Programmable Logic*, IEEE Globecom Workshops 2022 |

Column names expected by the pipeline are set in `configs/paper.json`. If your copy
uses different names, run

```bash
python inspect_columns.py data/<file>.csv --label "<attack-type column>"
```

and adjust the configuration. Columns listed in the configuration but absent from a
file are ignored with a warning.
