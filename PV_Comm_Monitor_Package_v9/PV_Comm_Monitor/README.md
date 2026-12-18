# Communication-aware PV fault monitoring - code package

Final model: multilayer perceptron (StandardScaler + MLP 64-32, random_state 42). results_rf.json / replay_results_rf.json keep the earlier Random Forest run for comparison.

Files
- pvmon_core.py   : features, receiver-side channel gate (loss/outage/reduced sampling/CRC noise), alarm confirmation, stream replay
- generate_comm_csv.py : makes the communication-fault stream CSV
- evaluate.py     : week-blocked 5-fold CV, ablation, channel experiments (writes results.json)
- test_replay.py  : replays the stream CSV through the same code as the dashboard
- app.py          : Streamlit dashboard
- Solar_Fault_Dataset_SAM_Regenerated.csv : main dataset (four SAM scenarios w1_normal_default, w1_soiling_25, w1_dcwiring_10, w1_inv_6kw; 34,764 daylight records; no communication flags)
- Solar_PV_Comm_Stream_Test.csv : generated stream (8 scenarios, seed 42)

Run
    pip install streamlit scikit-learn pandas numpy
    python generate_comm_csv.py Solar_Fault_Dataset_SAM_Regenerated.csv Solar_PV_Comm_Stream_Test.csv 42
    python test_replay.py Solar_Fault_Dataset_SAM_Regenerated.csv Solar_PV_Comm_Stream_Test.csv replay_results.json
    python evaluate.py        # see script header for arguments
    streamlit run app.py

Notes: the channel is simulated; the dashboard was run in Streamlit by the author, and its logic shares pvmon_core.py with the evaluation scripts.

Algorithm comparison (same week-blocked 5-fold protocol):
    python compare_models.py Solar_Fault_Dataset_SAM_Regenerated.csv compare_results.json
    python mlp_check.py Solar_Fault_Dataset_SAM_Regenerated.csv mlp_check.json


---- Added for the revised paper (Sections V-C, VI-A, VI-E, VI-F, VI-G) ----
Files
- extra_eval.py        : bootstrap intervals, ablations, onset / recovery / outage tests, false alarms  -> extra_results.json
- sensor_fault_eval.py : invalid sensor values inside a valid frame (gate passes them)                  -> sensor_results.json
- severity_eval.py     : severity sweep + second site; reads sam_scenarios_manifest.csv and sam_runs/    -> severity_results.json
- sam_runs/            : 22 SAM exports (SAM 2026.7.3): the four main scenarios (w1_normal_default, w1_soiling_25, w1_dcwiring_10, w1_inv_6kw), the severity runs, and the second site (w1 = Tripoli, w2 = Sebha)
- sam_config.md, requirements.txt : SAM settings and software versions

Reproduce (seeds: network random_state 42; channel seeds 0-19; bootstrap seed 0, B = 2000)
    pip install -r requirements.txt
    python evaluate.py Solar_Fault_Dataset_SAM_Regenerated.csv results.json
    python extra_eval.py Solar_Fault_Dataset_SAM_Regenerated.csv extra_results.json
    python sensor_fault_eval.py Solar_Fault_Dataset_SAM_Regenerated.csv sensor_results.json
    python severity_eval.py sam_scenarios_manifest.csv severity_results.json

The false-alarm episodes of the paper (one episode = a maximal run of non-Normal confirmed statuses inside one day) are in extra_results.json, transitions -> false_alarms_normal_days (days, days_with_alarm, alarm_events, records, alarm_record_rate).
Dependencies: requirements-lock.txt (exact versions).
    streamlit run app.py
(see each script header for arguments)

Other result files: aux_eval.py -> aux_results.json; chrono_seeds.py -> chrono_seeds.json; make_figures.py regenerates figs/. PVMON_MODEL=rf selects the Random Forest (results_rf.json).
This version (v8) replaces the earlier export used by v7; v7 remains the archive cited by the conference paper.

## Version 9 (ICASTI 2026 revision)
- Dashboard: history (feature and confirmation windows) is flushed when an outage is declared (`StreamProcessor(flush_on_outage=True)`); optional minimum duration `min_dur`.
- New scripts: `alarm_eval.py` (policies, Wilson and day-cluster intervals, threshold sensitivity), `baseline_eval.py` (interpolation, reject option, no-data class, break-even cost), `nested_eval.py` (nested selection), `physmodel.py` / `physical_trial.py` (expected-power residual), `run_rest.sh` / `run_rest2.sh` (regeneration chain).
- All result files were regenerated in one run on the regenerated dataset (Python 3.13, NumPy 2.5.3, pandas 3.0.5, scikit-learn 1.9.1). Training is not bit-reproducible across machines; expect differences of a few tenths of a point.
- `linkemu.py` (+ `link_results.json`): emulated link over localhost UDP (sender, impairment proxy, receiver) with loss, noise, down-sampling, outage, jitter, duplicates and reordering; slot compressed to 8 ms. Not MQTT and not a radio channel.
