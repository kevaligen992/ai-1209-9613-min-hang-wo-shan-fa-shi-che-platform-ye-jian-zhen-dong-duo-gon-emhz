PYTHONPATH ?= src

.PHONY: test demo bench fault-replay round-replay serve

test:
	PYTHONPATH=$(PYTHONPATH) python3 -m unittest discover -s tests -p "test_*.py" -v

demo:
	PYTHONPATH=$(PYTHONPATH) python3 -m turbofan_tip_vib.cli demo

bench:
	PYTHONPATH=$(PYTHONPATH) python3 -m turbofan_tip_vib.cli bench --items 1200

fault-replay:
	PYTHONPATH=$(PYTHONPATH) python3 -m turbofan_tip_vib.cli fault-replay

round-replay:
	PYTHONPATH=$(PYTHONPATH) python3 -m turbofan_tip_vib.cli round-replay

serve:
	PYTHONPATH=$(PYTHONPATH) python3 -m turbofan_tip_vib.cli serve --host 0.0.0.0 --port 8000
