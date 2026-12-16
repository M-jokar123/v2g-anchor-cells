# Case-study inputs

The authorized input filenames and SHA-256 fingerprints of the reference run are in [`../results/input_file_checksums.csv`](../results/input_file_checksums.csv). Run `python check_inputs.py --data-dir data` from the repository root. Retain the previously released input CSVs if their redistribution is authorized; the exact reference fingerprints are required for reproduction. Site locations are from the LTE Italy map cited in the manuscript.

The original `07_bs_hourly_traffic_profiles.csv` is restricted and must not be committed. Its expected schema includes `bs_id`, `hour`, `dl_volume` (or `demand`), and optionally `ul_volume` and `nominal_power_kw`. The other inputs are site metadata, distance and transfer-feasibility matrices, radio-mode parameters and EV availability. The optional EV-scenario CSV was present in the reference run. Without authorized inputs, use the synthetic demonstration in the root README.

The code license does not license restricted or third-party data. The released results omit absolute traffic volumes; redistribution of derived data requires the owner's approval.
