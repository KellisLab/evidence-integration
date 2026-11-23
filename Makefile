# Level 1: tests and CPU reanalyses. No GPU and no model download.
REANALYSIS = uv run -q --no-project --python 3.14 --with-requirements reanalysis/requirements.txt python
THREADS = OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 POLARS_MAX_THREADS=1
WORKERS ?= 6

.PHONY: sync sync-gpu test reproduce separation heldout unproposed clean

sync:            ## analysis environment (no torch, no vLLM)
	uv sync

sync-gpu:        ## inference environment: vLLM, nnsight, torch (Linux with CUDA)
	uv sync --extra gpu

test:            ## task oracles, answer parsers, runners on fixtures, table regeneration
	uv run pytest -q -n auto

reproduce: separation heldout unproposed   ## rerun the three reanalyses and compare with the released outputs

separation:      ## hierarchy of adoption coefficients, with and without separated fits
	$(THREADS) $(REANALYSIS) reanalysis/separation/refit_excluding_separated.py
	python3 reanalysis/compare.py recomputed/separation reanalysis/separation/results --rtol 1e-5

heldout:         ## held-out items: fitted prior weight against a unit prior weight
	$(THREADS) $(REANALYSIS) reanalysis/heldout/fixed_prior_item_holdout.py --data-root data \
	    --reference reanalysis/heldout/law_fit_all.csv --expected-inputs reanalysis/heldout/local-input-hashes.json \
	    --out recomputed/heldout --n-boot 2000 --split-seeds 20261108,20261109,20261110 --folds 5 \
	    --workers $(WORKERS) --batch 200
	python3 reanalysis/compare.py recomputed/heldout reanalysis/heldout/full

unproposed:      ## slope of unproposed answers against the proposed-candidate prior weight
	$(THREADS) $(REANALYSIS) reanalysis/noncandidate/analyze_noncandidate.py --root reanalysis/noncandidate/raw \
	    --reference reanalysis/noncandidate/locality.csv --out recomputed/noncandidate \
	    --bootstrap 2000 --workers $(WORKERS)
	python3 reanalysis/compare.py recomputed/noncandidate reanalysis/noncandidate/results

clean:
	rm -rf recomputed
