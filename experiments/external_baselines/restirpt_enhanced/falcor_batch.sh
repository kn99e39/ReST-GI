#!/bin/bash
# falcor_batch.sh <root> <plan.jsonl> <scene> [kind ..]: falcor_batch.py in the Python that Falcor was built for
F=/c/Projects/ReSTIR_PT_Enhanced_Falcor9/build/windows-ninja-msvc/bin/Release
export PATH="$F:$PATH" PYTHONPATH="C:/Projects/ReSTIR_PT_Enhanced_Falcor9/build/windows-ninja-msvc/bin/Release/python;C:/Projects/Baseline_Benchmark/bin/falcor_numpy" PYTHONUTF8=1
exec "$F/pythondist/python.exe" "$(cygpath -m "$(dirname "$0")")/falcor_batch.py" "$@"
