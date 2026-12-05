#!/usr/bin/env bash
# Generates configs/pgie_config.txt and configs/sgie_vehicletype_config.txt from the
# nvinfer configs that ship with your installed DeepStream version, rewriting their
# relative model paths to absolute ones. This keeps the model/engine settings
# guaranteed-consistent with whichever DeepStream release you run (6.x / 7.x).
#
#   Primary detector : Primary_Detector      (Car, Bicycle, Person, Roadsign)
#   Secondary model  : Secondary_VehicleTypes (coupe, largevehicle, sedan, suv, truck, van)
set -euo pipefail

DS_ROOT="${DS_ROOT:-/opt/nvidia/deepstream/deepstream}"
SRC="$DS_ROOT/samples/configs/deepstream-app"
MODELS="$DS_ROOT/samples/models"
OUT="$(cd "$(dirname "$0")/.." && pwd)/configs"

[ -d "$SRC" ] || { echo "DeepStream not found at $DS_ROOT (set DS_ROOT)"; exit 1; }

gen() {  # gen <sample-config> <output-config>
  sed -e "s#\.\./\.\./models#$MODELS#g" "$SRC/$1" > "$OUT/$2"
  echo "wrote $OUT/$2"
}

gen config_infer_primary.txt                    pgie_config.txt
gen config_infer_secondary_vehicletypes.txt     sgie_vehicletype_config.txt
echo "Done. The first run builds TensorRT engines (a few minutes); later runs reuse them."
