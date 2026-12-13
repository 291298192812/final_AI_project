#!/bin/bash


src_dir="./src"

source .venv/bin/activate || exit
python "$src_dir/main.py"
