#!/usr/bin/env fish

cd (dirname (status filename))
or exit 1
if test (count $argv) -ne 1
    echo "用法：fish p3_server.fish gpu|host|file"
    exit 1
end
set -l python_bin ../vllm-metal/.venv-vllm-metal/bin/python
set -l run_dir ($python_bin p3_tiers.py prepare --arm $argv[1])
or exit 1
echo "P3 結果目錄：$run_dir"
echo "API ready 後，在另一個 fish 終端機執行："
echo "$python_bin p3_tiers.py bench --run-dir '$run_dir'"
$python_bin p3_tiers.py serve --run-dir "$run_dir" 2>&1 | tee "$run_dir/server.log"
set -l pipeline_status $pipestatus
exit $pipeline_status[1]
