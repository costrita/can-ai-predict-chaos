# Full pipeline: make all  (about 1.5 h on a 32-thread desktop CPU)
#   DEVICE=cpu  (default, always) bit-for-bit reproducible; the committed weights were trained this way
#   DEVICE=cuda or DEVICE=auto (GPU if >= 2 GB free): opt-in, NOT reproducible across devices
PY := uv run python -u
DEVICE ?= cpu
export CHAOS_DEVICE := $(DEVICE)
export PYTHONUNBUFFERED := 1

.PHONY: all data train train-onestep train-multistep evaluate plots plots-svg export report test test-py test-ts clean

all: data train evaluate plots export report test

data:             ## simulate the train / val / test trajectories (data/, not committed)
	$(PY) -m chaos.data

train: train-onestep train-multistep

train-onestep:    ## MLP, neural ODE and HNN, one-step loss (checkpoints/{mlp,node,hnn}.pt)
	$(PY) -m chaos.train --stage onestep

train-multistep:  ## rollout fine-tuning k = 8 -> 32 and its equal-budget control (checkpoints/*_ms.pt, *_ctl.pt)
	$(PY) -m chaos.train --stage multistep

evaluate:         ## forecasts vs truth vs butterfly baseline, paired bootstrap CIs (results/)
	$(PY) -m chaos.evaluate

plots:            ## figures (graphs/*.png, graphs/*.pdf)
	$(PY) -m chaos.plots

plots-svg:        ## language-neutral SVGs keyed for translation (graphs/svg/; svgo through bunx or npx)
	$(PY) -m chaos.plots --svg-neutral

export:           ## browser weights, manifest and test vectors (export/)
	$(PY) -m chaos.export

report:           ## docs/report.pdf from docs/report.typ (Typst compiler from PyPI, no system install)
	$(PY) -m chaos.report

test: test-py test-ts

test-py:
	uv run pytest

test-ts:          ## plain TypeScript inference vs PyTorch (Node >= 23.6)
	node --test export/chaos-model.test.ts

clean:
	rm -rf data
