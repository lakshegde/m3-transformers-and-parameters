.PHONY: setup lint test run-decoding run-encoder run-decoder

setup:
	uv sync

lint:
	uv run ruff check src scripts tests

test:
	uv run pytest -v

run-decoding:
	uv run python scripts/run_decoding_params.py --config configs/model_parameters.yaml

run-encoder:
	uv run python scripts/run_encoder.py --config configs/transformer_encoder.yaml

run-decoder:
	uv run python scripts/run_decoder.py --config configs/transformer_decoder.yaml
