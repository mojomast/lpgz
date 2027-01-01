CC      = clang
CFLAGS  ?= -O2 -mcpu=native -ffast-math
LDFLAGS ?= -lm -lpthread
LAKE    ?= /opt/homebrew/bin/lake
PYTHON  ?= python3

LPGZ_BIN := cli/lpgz
LPGZ_SRC := cli/lpgz.c
LPGZ_HDR := $(wildcard cli/*.h)
MODEL    := models/neon_slm.bin

.PHONY: all build test lean bench clean

all: build

build: $(LPGZ_BIN)

$(LPGZ_BIN): $(LPGZ_SRC) $(LPGZ_HDR)
	$(CC) $(CFLAGS) -o $@ $(LPGZ_SRC) $(LDFLAGS)

test: build
	@set -eu; \
	TMPDIR=$$(mktemp -d); \
	trap 'rm -rf "$$TMPDIR"' EXIT; \
	echo "[test] single-file round-trip..."; \
	./$(LPGZ_BIN) compress $(LPGZ_SRC) -o "$$TMPDIR/single.lp.gz" -m $(MODEL); \
	./$(LPGZ_BIN) decompress "$$TMPDIR/single.lp.gz" -d "$$TMPDIR/out_single" -m $(MODEL); \
	cmp -s $(LPGZ_SRC) "$$TMPDIR/out_single/lpgz.c"; \
	echo "[test] directory round-trip..."; \
	mkdir -p "$$TMPDIR/in_dir/sub"; \
	cp README.md Makefile "$$TMPDIR/in_dir/"; \
	cp $(LPGZ_SRC) "$$TMPDIR/in_dir/sub/"; \
	./$(LPGZ_BIN) compress "$$TMPDIR/in_dir" -o "$$TMPDIR/dir.lp.gz" -m $(MODEL); \
	./$(LPGZ_BIN) decompress "$$TMPDIR/dir.lp.gz" -d "$$TMPDIR/out_dir" -m $(MODEL); \
	diff -rq "$$TMPDIR/in_dir" "$$TMPDIR/out_dir"; \
	echo "[test] PASS: bit-exact round-trip verified."

lean:
	cd lean && $(LAKE) build

bench: build
	$(PYTHON) bench/bench_all.py

clean:
	rm -f cli/lpgz cli/neon_fw_proto cli/bench_neon cli/test_codec *.o cli/*.o *.lp.gz
