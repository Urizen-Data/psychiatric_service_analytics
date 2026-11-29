# Команды запуска расчётного пайплайна (см. calculations/main.py).
# Использование: make <цель>

.PHONY: full fact forecast marts semantic row_values list verify

full:
	python calculations/main.py full

fact:
	python calculations/main.py fact

forecast:
	python calculations/main.py forecast

marts:
	python calculations/main.py marts

semantic:
	python calculations/main.py semantic

row_values:
	python calculations/main.py row_values

list:
	python calculations/main.py list

# Верификация рефакторинга: baseline/ vs output_new/
verify:
	python calculations/verify_refactor.py
