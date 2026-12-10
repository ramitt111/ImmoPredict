.PHONY: install dev run test generate train
install:
	python -m pip install -r requirements.txt
dev:
	python -m pip install -r requirements-dev.txt
run:
	python -m streamlit run app.py
test:
	python -m pytest -q
generate:
	python -m scripts.generate_dataset
train:
	python -m scripts.train
