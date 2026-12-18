#!/bin/bash
# Regenerates every result file of the paper in order (about 1.5-2 hours on two CPU cores).
D=Solar_Fault_Dataset_SAM_Regenerated.csv
python3 evaluate.py $D results.json
python3 extra_eval.py $D extra_results.json
python3 sensor_fault_eval.py $D sensor_results.json
python3 severity_eval.py sam_scenarios_manifest.csv severity_results.json
python3 aux_eval.py $D aux_results.json
python3 chrono_seeds.py $D chrono_seeds.json
python3 compare_models.py $D compare_results.json
python3 mlp_check.py $D mlp_check.json
python3 alarm_eval.py $D alarm_results.json
python3 baseline_eval.py $D baseline_results.json
python3 nested_eval.py $D nested_results.json
python3 physical_trial.py $D sam_scenarios_manifest.csv physical_results.json
python3 generate_comm_csv.py $D Solar_PV_Comm_Stream_Test.csv 42
python3 test_replay.py $D Solar_PV_Comm_Stream_Test.csv replay_results.json
