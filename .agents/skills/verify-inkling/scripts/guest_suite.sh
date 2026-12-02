#!/usr/bin/env bash
# Run the upstream test driver against each built Mac-facing ELF in its Rosetta guest.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../../../.." && pwd)
server_dir="$repo/llm.asm/00-engine/runtime/http-server"
guest=(limactl shell --workdir /tmp llm-asm-mlx)
files=(test_server.py test_adapter.py build/asm-llm-server build/asm-llm-server-long)

for file in "${files[@]}"; do
    test -r "$server_dir/$file" || { echo "Missing $server_dir/$file" >&2; exit 1; }
done
"${guest[@]}" sh -c 'command -v python3 && command -v readelf && command -v nm' >/dev/null
suite_dir=$("${guest[@]}" mktemp -d /tmp/inkling-suite.XXXXXXXX)
[[ "$suite_dir" == /tmp/inkling-suite.* ]] || exit 1
trap '"${guest[@]}" rm -r "$suite_dir"' EXIT
tar -C "$server_dir" -cf - "${files[@]}" | "${guest[@]}" tar -C "$suite_dir" -xf -
for binary in asm-llm-server asm-llm-server-long; do
    echo "$binary"
    "${guest[@]}" python3 "$suite_dir/test_server.py" "$suite_dir/build/$binary"
done
