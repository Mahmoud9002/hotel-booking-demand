#!/bin/zsh
set -eu
cd "${0:A:h}"
if curl --silent --max-time 1 http://127.0.0.1:5082/ | grep -q 'Booking forecast · City Hotel'; then
    open http://127.0.0.1:5082/
    exit 0
fi
if [[ -x .venv/bin/python ]]; then
    python_bin=.venv/bin/python
elif [[ -x ../venv/bin/python ]]; then
    python_bin=../venv/bin/python
else
    python_bin=python3
fi
if [[ ! -f artifacts/regression/regression_tuned.joblib || ! -f artifacts/xgb_tuned_pipeline.joblib ]]; then
    echo 'Preparing the missing local pipelines with the saved settings…'
    "$python_bin" -m src.gui prepare
fi
(
  for attempt in {1..60}; do
    if curl --silent --max-time 1 http://127.0.0.1:5082/ | grep -q 'Booking forecast · City Hotel'; then
        open http://127.0.0.1:5082/
        break
    fi
    sleep 1
  done
) &
exec "$python_bin" -m src.gui
