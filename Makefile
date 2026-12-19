# Full pipeline: make all  (about 30-40 min on a desktop CPU, faster with a free GPU)
PY := uv run python -u
export PYTHONUNBUFFERED := 1

.PHONY: all data train evaluate plots export test test-py test-ts clean

all: data train evaluate plots export test

data:        ## simulate the train / val / test trajectories (data/, not committed)
	$(PY) -m chaos.data

train:       ## train MLP, neural ODE and HNN (checkpoints/)
	$(PY) -m chaos.train

evaluate:    ## forecasts vs truth vs butterfly baseline (results/)
	$(PY) -m chaos.evaluate

plots:       ## figures (graphs/*.png, graphs/*.pdf)
	$(PY) -m chaos.plots

export:      ## browser weights and test vectors (export/)
	$(PY) -m chaos.export

test: test-py test-ts

test-py:
	uv run pytest

test-ts:     ## plain TypeScript inference vs PyTorch (Node >= 23.6)
	node --test export/chaos-model.test.ts

clean:
	rm -rf data
