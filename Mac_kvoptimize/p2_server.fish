#!/usr/bin/env fish

cd (dirname (status filename))
or exit 1
set -l python_bin ../vllm-metal/.venv-vllm-metal/bin/python
set -l run_dir ($python_bin p2_reuse.py prepare)
or exit 1

echo "P2 結果目錄：$run_dir"
echo "看到 Application startup complete 後，在另一個 fish 終端機執行："
echo "$python_bin p2_reuse.py bench --run-dir '$run_dir' --phase prefix"

$python_bin p2_reuse.py serve --run-dir "$run_dir" 2>&1 | tee "$run_dir/server.log"
set -l pipeline_status $pipestatus
exit $pipeline_status[1]
