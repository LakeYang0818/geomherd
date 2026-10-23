# w25/s5/b150/th0.5
cp experiments/E01_lead_time_cws/config.yaml experiments/E01_lead_time_cws/config.yaml.bak
# apply results/wo7/design_1_w25_s5_b150_th0.5.yaml to experiments/E01_lead_time_cws/config.yaml, then:
python -m geomherd_ext.rebuild_cli --config experiments/E01_lead_time_cws/config.yaml --seeds 160 --run --workers 8
python -m geomherd_ext.wo6_gate --cache cache/traces --baseline-steps 150 --out results/wo7/design_1_w25_s5_b150_th0.5

# w50/s5/b150/th0.5
cp experiments/E01_lead_time_cws/config.yaml experiments/E01_lead_time_cws/config.yaml.bak
# apply results/wo7/design_2_w50_s5_b150_th0.5.yaml to experiments/E01_lead_time_cws/config.yaml, then:
python -m geomherd_ext.rebuild_cli --config experiments/E01_lead_time_cws/config.yaml --seeds 160 --run --workers 8
python -m geomherd_ext.wo6_gate --cache cache/traces --baseline-steps 150 --out results/wo7/design_2_w50_s5_b150_th0.5

# w100/s5/b150/th0.5
cp experiments/E01_lead_time_cws/config.yaml experiments/E01_lead_time_cws/config.yaml.bak
# apply results/wo7/design_3_w100_s5_b150_th0.5.yaml to experiments/E01_lead_time_cws/config.yaml, then:
python -m geomherd_ext.rebuild_cli --config experiments/E01_lead_time_cws/config.yaml --seeds 160 --run --workers 8
python -m geomherd_ext.wo6_gate --cache cache/traces --baseline-steps 150 --out results/wo7/design_3_w100_s5_b150_th0.5
