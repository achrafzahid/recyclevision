.PHONY: demo test smoke app

demo:
	python scripts/make_synthetic_demo.py --output data/demo

test:
	pytest -q

smoke:
	python -m recyclevision.evaluation.benchmark --annotations data/demo/annotations.json --images data/demo --methods grabcut box_otsu --limit-images 2 --max-objects-per-image 2 --save-previews 2 --output results/smoke

app:
	streamlit run app/main.py
