MPICC ?= mpicc
CFLAGS ?= -O2 -Wall -Wextra -Wpedantic -std=c11
.PHONY: all test clean report
all: scatter gauss
scatter gauss: %: src/%.c
	$(MPICC) $(CFLAGS) $< -o $@ -lm
test: all
	python3 tests/check.py
report:
	tectonic report/report.tex
clean:
	$(RM) scatter gauss
