source runenv.sh
export PYTHONPATH=$PYTHONPATH:$PWD/analysis-v1:$PWD/depth-v1
depth_args=(--run "$PWD/prospective-v1" --primary "$PWD/primary-dev-v1" --primary-audit "$PWD/primary-audit.json" --archive "$PWD/prefit-downloaded-v1.zip" --cache "$PWD/teacher-v1" --config "$PWD/pr27/configs/repr-prespecified.json" --out "$PWD/depth-run-v1" --freeze-sha 39ee9553a4c8c1fe9592e0542aa49afd9e9035e53d0799db3d5b7cb4b49eee08)
depth_lock=(--protocol-sha 867dafff986f89998faf34a57c022cdff3ec79951dee4588abd72601840ff599 --package "$PWD/depth-download-v1.zip" --package-sha 5fb387e097f0b8846566bebcc5051edc0caa9f085b6449732924f2953e776e41)
